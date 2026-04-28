"""
neural_strategies.py
====================
Extended Tic-Tac-Toe — Neural Approximation Strategies
Board: 5x5, win condition: 4 in a row (Tictac_general(5, 5, 4, False))

Implements:
  - Strategy_VNeuro   : Deep Q-Network (DQN) — Value-based approach
  - Strategy_PolicyNeuro : Policy Gradient (REINFORCE) — Policy-based approach

Both classes are designed as drop-in replacements for Strategy_Qdict in
board_games.py. They share the same public interface:
  choose_action(state, player) -> (action_no, value)
  set_experience(state, action, reward, state_next)
  to_file(filename)
  from_file(filename)

References (Concept Report - March 25, 2026):
  - Bellman Equation for Q-target computation
  - Experience Replay buffer for decorrelated training
  - Adam optimizer for weight updates
  - MSE loss (Mean Squared Error) between predicted and target Q-values
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


# ---------------------------------------------------------------------------
# Shared MLP backbone used by both strategy classes
# ---------------------------------------------------------------------------

class _MLPNet(nn.Module):
    """
    Multi-Layer Perceptron that maps a flattened board state to output values.

    Input  : board_size neurons  (e.g. 25 for 5x5, encoded as 3 channels)
    Hidden : 256 → 128 → 64 neurons with ReLU activations
    Output : out_size neurons    (25 Q-values for VNeuro, 25 policy logits for PolicyNeuro)

    Input encoding per cell:
      0 (empty)  → [1, 0, 0]
      1 (player X) → [0, 1, 0]
      2 (player O) → [0, 0, 1]
    Total input size = board_rows * board_cols * 3
    """

    def __init__(self, board_rows: int, board_cols: int, out_size: int):
        super().__init__()
        in_size = board_rows * board_cols * 3   # one-hot encoding, 3 channels per cell
        self.net = nn.Sequential(
            nn.Linear(in_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Helper: board state → PyTorch tensor
# ---------------------------------------------------------------------------

def _board_to_tensor(state: np.ndarray) -> torch.Tensor:
    """
    Convert a 2-D numpy board (rows × cols, values 0/1/2) to a 1-D float
    tensor using one-hot encoding with 3 channels per cell.
    Shape: (rows * cols * 3,)
    """
    rows, cols = state.shape
    encoded = np.zeros((rows, cols, 3), dtype=np.float32)
    encoded[:, :, 0] = (state == 0).astype(np.float32)   # empty
    encoded[:, :, 1] = (state == 1).astype(np.float32)   # player 1 (X)
    encoded[:, :, 2] = (state == 2).astype(np.float32)   # player 2 (O)
    return torch.tensor(encoded.flatten(), dtype=torch.float32)


def _canonicalize_state(state: np.ndarray, player: int) -> np.ndarray:
    """
    Encode the board from the current player's perspective.

    Player 1 keeps the original encoding. For player 2, marks are swapped so the
    current player is always represented by channel 1 and the opponent by channel 2.
    """
    if player == 1:
        return state

    canon = np.copy(state)
    canon[state == 1] = 2
    canon[state == 2] = 1
    return canon


# ---------------------------------------------------------------------------
# Strategy_VNeuro — Deep Q-Network (DQN)
# ---------------------------------------------------------------------------

class Strategy_VNeuro:
    """
    Value-based neural strategy using Deep Q-Networks (DQN).

    Key design decisions aligned with the concept report:
      • Bellman equation for Q-target:  Q_target = r + γ · max_a' Q_target_net(s', a')
      • Experience Replay buffer (deque) to break temporal correlations
      • Separate target network updated every `target_update_freq` steps
      • Adam optimizer + MSE loss
      • Epsilon-greedy exploration, epsilon decays linearly over training
    """

    # Public hyperparameters — can be adjusted before training
    GAMMA            = 0.95        # discount factor
    LR               = 1e-3        # Adam learning rate
    BATCH_SIZE       = 64          # mini-batch size from replay buffer
    REPLAY_CAPACITY  = 10_000      # max experiences in replay buffer
    EPSILON_START    = 1.0         # initial exploration rate
    EPSILON_END      = 0.05        # minimum exploration rate
    EPSILON_DECAY    = 0.9995      # multiplicative decay per training step
    TARGET_UPDATE_FREQ = 500       # steps between target network syncs

    def __init__(self, game_obj):
        self.game_obj   = game_obj
        rows  = game_obj.num_of_rows
        cols  = game_obj.num_of_columns
        n_actions = rows * cols                # max possible actions = all cells

        # Online network (updated every step) and target network (updated slowly)
        self.online_net = _MLPNet(rows, cols, n_actions)
        self.target_net = _MLPNet(rows, cols, n_actions)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer   = optim.Adam(self.online_net.parameters(), lr=self.LR)
        self.loss_fn     = nn.MSELoss()

        # Experience Replay buffer: stores (s, a_idx, r, s', done) tuples
        self.replay_buffer = deque(maxlen=self.REPLAY_CAPACITY)

        self.epsilon     = self.EPSILON_START
        self._step       = 0          # global training step counter
        self._last_loss  = 0.0        # for logging

        # Board dimensions stored for convenience
        self._rows = rows
        self._cols = cols

    def _valid_flat_indices(self, state: np.ndarray, player: int):
        actions = self.game_obj.actions(state, player)
        return [r * self._cols + c for r, c in actions]

    # ------------------------------------------------------------------
    # Public interface (matches Strategy_Qdict)
    # ------------------------------------------------------------------

    def choose_action(self, state: np.ndarray, player: int):
        """
        Epsilon-greedy action selection over *valid* actions only.

        Returns (action_no, q_value)  — action_no is the index into the
        list returned by game_obj.actions(state, player).
        """
        valid_actions = self.game_obj.actions(state, player)
        if len(valid_actions) == 0:
            return None, 0.0

        # Build a mask: which flat cell indices are valid moves?
        valid_flat_indices = [r * self._cols + c for r, c in valid_actions]
        canonical_state = _canonicalize_state(state, player)

        if random.random() < self.epsilon:
            # Random exploration
            chosen_list_idx = random.randint(0, len(valid_actions) - 1)
        else:
            # Greedy: pick the valid action with the highest Q-value
            self.online_net.eval()
            with torch.no_grad():
                s_tensor = _board_to_tensor(canonical_state).unsqueeze(0)
                q_all = self.online_net(s_tensor).squeeze(0)

            masked_q = q_all.clone()
            all_flat = set(range(self._rows * self._cols))
            invalid = all_flat - set(valid_flat_indices)
            for idx in invalid:
                masked_q[idx] = -1e9
            best_flat = int(torch.argmax(masked_q).item())

            chosen_list_idx = valid_flat_indices.index(best_flat)

        chosen_flat = valid_flat_indices[chosen_list_idx]
        self.online_net.eval()
        with torch.no_grad():
            q_val = self.online_net(
                _board_to_tensor(canonical_state).unsqueeze(0)
            ).squeeze(0)[chosen_flat].item()

        return chosen_list_idx, q_val

    def set_experience(self, state: np.ndarray, action_list_idx: int,
                       reward: float, state_next: np.ndarray,
                       done: bool = False, player: int = 1):
        """
        Push one (s, a, r, s', done) transition to the replay buffer.
        `action_list_idx` is the index into game_obj.actions(state, player).
        We store the *flat* cell index so we don't need the action list later.
        """
        valid_actions = self.game_obj.actions(state, player)
        if action_list_idx is None or action_list_idx >= len(valid_actions):
            return
        row, col  = valid_actions[action_list_idx]
        flat_idx  = row * self._cols + col
        next_valid = torch.zeros(self._rows * self._cols, dtype=torch.bool)
        for idx in self._valid_flat_indices(state_next, player):
            next_valid[idx] = True

        self.replay_buffer.append(
            (
                _board_to_tensor(_canonicalize_state(state, player)),
                flat_idx,
                float(reward),
                _board_to_tensor(_canonicalize_state(state_next, player)),
                done,
                next_valid,
            )
        )

    def train_step(self) -> float:
        """
        Sample a mini-batch from the replay buffer and perform one gradient
        descent step using the Bellman equation:

            Q_target(s, a) = r  + γ · max_{a'} Q_target_net(s', a')   [non-terminal]
            Q_target(s, a) = r                                          [terminal]

        Returns the scalar loss value.
        """
        if len(self.replay_buffer) < self.BATCH_SIZE:
            return 0.0

        batch = random.sample(self.replay_buffer, self.BATCH_SIZE)
        s_b, a_b, r_b, sn_b, done_b, next_mask_b = zip(*batch)

        s_batch   = torch.stack(s_b)                          # (B, in_size)
        a_batch   = torch.tensor(a_b, dtype=torch.long)       # (B,)
        r_batch   = torch.tensor(r_b, dtype=torch.float32)    # (B,)
        sn_batch  = torch.stack(sn_b)                         # (B, in_size)
        done_batch = torch.tensor(done_b, dtype=torch.float32)# (B,)
        next_mask_batch = torch.stack(next_mask_b)            # (B, n_actions)

        self.online_net.train()
        # Q-values for chosen actions from online network
        q_pred = self.online_net(s_batch).gather(1, a_batch.unsqueeze(1)).squeeze(1)  # (B,)

        # Bellman target using target network (no grad)
        with torch.no_grad():
            q_next_all = self.target_net(sn_batch)
            masked_next = q_next_all.masked_fill(~next_mask_batch, -1e9)
            q_next = masked_next.max(dim=1).values
            q_next = torch.where(next_mask_batch.any(dim=1), q_next, torch.zeros_like(q_next))
            q_target = r_batch + self.GAMMA * q_next * (1.0 - done_batch)

        loss = self.loss_fn(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._step += 1
        self._last_loss = loss.item()

        # Decay epsilon
        if self.epsilon > self.EPSILON_END:
            self.epsilon *= self.EPSILON_DECAY
            self.epsilon  = max(self.epsilon, self.EPSILON_END)

        # Periodically sync target network
        if self._step % self.TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return self._last_loss

    def to_file(self, filename: str):
        torch.save({
            'online_state_dict' : self.online_net.state_dict(),
            'target_state_dict' : self.target_net.state_dict(),
            'optimizer_state'   : self.optimizer.state_dict(),
            'epsilon'           : self.epsilon,
            'step'              : self._step,
        }, filename)
        print(f"[VNeuro] Model saved -> {filename}")

    def from_file(self, filename: str):
        ckpt = torch.load(filename, weights_only=True)
        self.online_net.load_state_dict(ckpt['online_state_dict'])
        self.target_net.load_state_dict(ckpt['target_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.epsilon = ckpt['epsilon']
        self._step   = ckpt['step']
        print(f"[VNeuro] Model loaded <- {filename}  (step={self._step}, eps={self.epsilon:.4f})")

    # Compatibility shim so board_game_test() can call it without crash
    def get_Qtable(self, state, player):
        n = len(self.game_obj.actions(state, player))
        return np.zeros(n, dtype=float)


# ---------------------------------------------------------------------------
# Strategy_PolicyNeuro — Policy Gradient (REINFORCE)
# ---------------------------------------------------------------------------

class Strategy_PolicyNeuro:
    """
    Policy-based neural strategy using the REINFORCE algorithm (Monte-Carlo
    Policy Gradient).

    Key design decisions aligned with the concept report:
      • The network outputs a probability distribution over all board cells
        (softmax). Invalid cells are masked to zero before normalising.
      • Trajectories (state, action, reward) are collected for a full episode,
        then the policy gradient update is performed using the discounted return
        G_t = Σ_{k≥t} γ^{k-t} · r_k  (Monte-Carlo return).
      • Adam optimizer, cross-entropy-style loss (log-probability weighted by return).
      • Entropy bonus to encourage exploration instead of ε-greedy.
    """

    GAMMA         = 0.95
    LR            = 5e-4
    ENTROPY_COEF  = 0.01   # encourages exploration

    def __init__(self, game_obj):
        self.game_obj = game_obj
        rows = game_obj.num_of_rows
        cols = game_obj.num_of_columns
        n_actions = rows * cols

        self.net       = _MLPNet(rows, cols, n_actions)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.LR)

        self._rows = rows
        self._cols = cols

        # Episode trajectory buffer: list of (log_prob, entropy, reward)
        self._trajectory: list = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def choose_action(self, state: np.ndarray, player: int):
        """
        Sample an action from the softmax policy, masking invalid moves.
        Returns (action_list_idx, probability).
        """
        valid_actions = self.game_obj.actions(state, player)
        if len(valid_actions) == 0:
            return None, 0.0

        valid_flat = [r * self._cols + c for r, c in valid_actions]
        canonical_state = _canonicalize_state(state, player)

        self.net.eval()
        s_tensor = _board_to_tensor(canonical_state).unsqueeze(0)
        with torch.no_grad():
            logits = self.net(s_tensor).squeeze(0)   # (n_actions,)

        # Mask invalid actions
        mask = torch.full((self._rows * self._cols,), -1e9)
        for idx in valid_flat:
            mask[idx] = 0.0
        masked_logits = logits + mask

        probs = torch.softmax(masked_logits, dim=0)

        # The board is canonicalized, so greedy inference is always argmax.
        best_flat = int(torch.argmax(probs).item())

        chosen_list_idx = valid_flat.index(best_flat)
        return chosen_list_idx, probs[best_flat].item()

    def choose_action_train(self, state: np.ndarray, player: int):
        """
        Sample action stochastically during training; stores log_prob for
        the gradient update. Returns (action_list_idx, log_prob_tensor).
        """
        valid_actions = self.game_obj.actions(state, player)
        if len(valid_actions) == 0:
            return None, None, None

        valid_flat = [r * self._cols + c for r, c in valid_actions]
        canonical_state = _canonicalize_state(state, player)

        self.net.train()
        s_tensor = _board_to_tensor(canonical_state).unsqueeze(0)
        logits   = self.net(s_tensor).squeeze(0)

        mask = torch.full((self._rows * self._cols,), -1e9)
        for idx in valid_flat:
            mask[idx] = 0.0
        masked_logits = logits + mask
        probs         = torch.softmax(masked_logits, dim=0)

        # Entropy bonus (only over valid actions)
        valid_probs = probs[valid_flat]
        entropy     = -(valid_probs * (valid_probs + 1e-8).log()).sum()

        dist         = torch.distributions.Categorical(probs=probs[valid_flat])
        sampled_idx  = dist.sample().item()       # index within valid_flat
        log_prob     = dist.log_prob(torch.tensor(sampled_idx))

        return sampled_idx, log_prob, entropy

    def push_transition(self, log_prob, entropy, reward: float):
        """Called once per step during training to accumulate the trajectory."""
        if log_prob is not None:
            self._trajectory.append((log_prob, entropy, reward))

    def finish_episode(self) -> float:
        """
        Perform the REINFORCE gradient update after one complete episode.
        Returns scalar loss.
        """
        if len(self._trajectory) == 0:
            return 0.0

        # Compute discounted returns (Monte-Carlo)
        returns = []
        G = 0.0
        for _, _, r in reversed(self._trajectory):
            G = r + self.GAMMA * G
            returns.insert(0, G)

        returns_t = torch.tensor(returns, dtype=torch.float32)
        # Normalise returns for training stability
        if returns_t.std() > 1e-6:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        policy_loss = []
        entropy_loss = []
        for (log_prob, entropy, _), G_t in zip(self._trajectory, returns_t):
            policy_loss.append(-log_prob * G_t)
            entropy_loss.append(-self.ENTROPY_COEF * entropy)

        loss = torch.stack(policy_loss).sum() + torch.stack(entropy_loss).sum()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._trajectory.clear()
        return loss.item()

    def set_experience(self, state, action, reward, state_next, done=False, player=1):
        """Compatibility stub — PolicyNeuro uses push_transition instead."""
        pass

    def to_file(self, filename: str):
        torch.save({
            'net_state_dict'  : self.net.state_dict(),
            'optimizer_state' : self.optimizer.state_dict(),
        }, filename)
        print(f"[PolicyNeuro] Model saved -> {filename}")

    def from_file(self, filename: str):
        ckpt = torch.load(filename, weights_only=True)
        self.net.load_state_dict(ckpt['net_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        print(f"[PolicyNeuro] Model loaded <- {filename}")

    def get_Qtable(self, state, player):
        n = len(self.game_obj.actions(state, player))
        return np.zeros(n, dtype=float)
