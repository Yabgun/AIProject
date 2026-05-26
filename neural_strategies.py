"""
neural_strategies.py
====================
Extended Tic-Tac-Toe — Neural Approximation Strategy (DQN)
Board: 5×5, win condition: 4 in a row (Tictac_general(5, 5, 4, False))

Implements Strategy_VNeuro:
  - CNN + Dueling architecture for spatial feature extraction
  - Double DQN for stable Q-value estimation
  - Experience Replay with large buffer
  - Huber loss for robust gradient updates
  - Reward shaping helpers for richer learning signals

Design Decisions:
  - CNN with 3×3 kernels naturally captures row/column/diagonal patterns
  - Dueling separates "position quality" (V) from "move quality" (A)
  - Double DQN: online net selects actions, target net evaluates values
  - One-hot 3-channel input: [empty, me, opponent] via canonicalization
  - Canonicalization ensures a single network works for both players

References (Concept Report — March 25, 2026):
  - Bellman Equation for Q-target computation
  - Experience Replay buffer for decorrelated training
  - Adam optimizer for weight updates
  - Huber Loss between predicted and target Q-values
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


# ---------------------------------------------------------------------------
# Weight initialization
# ---------------------------------------------------------------------------

def _init_weights(module):
    """Kaiming (He) initialization for Conv2d and Linear layers."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# CNN + Dueling Network Architecture
# ---------------------------------------------------------------------------

class _ConvDuelingNet(nn.Module):
    """
    Convolutional Dueling Network for board-game Q-value approximation.

    Architecture
    ------------
    Input : (batch, 3, rows, cols) — 3-channel one-hot board encoding
    Conv  : Conv2d(3→32, 3×3, pad=1) → BN → ReLU
            Conv2d(32→64, 3×3, pad=1) → BN → ReLU
    FC    : Flatten → Linear(64·R·C → 256) → ReLU → Dropout(0.1)
                     → Linear(256 → 128)   → ReLU
    Dueling:
      Value stream:     Linear(128 → 1)         → V(s)
      Advantage stream: Linear(128 → n_actions)  → A(s,a)
      Output: Q(s,a) = V(s) + A(s,a) − mean_a[A(s,·)]

    Why CNN:
      3×3 kernels naturally detect horizontal, vertical, and diagonal
      patterns. Two conv layers give a receptive field of 5×5 — covering
      the entire board.

    Why Dueling:
      Separates "how good is this position?" from "how much better is
      this action compared to alternatives?". Critical for board positions
      where many moves are equally bad/good.
    """

    def __init__(self, board_rows: int, board_cols: int, n_actions: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        conv_out_size = 64 * board_rows * board_cols  # 64 × 5 × 5 = 1600

        self.shared_fc = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Dueling streams
        self.value_stream     = nn.Linear(128, 1)
        self.advantage_stream = nn.Linear(128, n_actions)

        # Initialize weights
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, 3, R, C) → (B, n_actions) Q-values."""
        features = self.conv(x)                       # (B, 64, R, C)
        features = features.flatten(start_dim=1)      # (B, 64·R·C)
        shared   = self.shared_fc(features)            # (B, 128)

        value     = self.value_stream(shared)          # (B, 1)
        advantage = self.advantage_stream(shared)      # (B, n_actions)

        # Dueling aggregation: Q = V + (A − mean(A))
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


# ---------------------------------------------------------------------------
# Helper: board state → PyTorch tensor (2-D spatial format for CNN)
# ---------------------------------------------------------------------------

def _board_to_tensor(state: np.ndarray) -> torch.Tensor:
    """
    One-hot encode a 2-D board (values 0/1/2) to a (3, R, C) float tensor.

    Channels
    --------
    0 — empty cells
    1 — current player pieces ("me", after canonicalization)
    2 — opponent pieces
    """
    rows, cols = state.shape
    encoded = np.zeros((3, rows, cols), dtype=np.float32)
    encoded[0] = (state == 0).astype(np.float32)   # empty
    encoded[1] = (state == 1).astype(np.float32)   # "me"
    encoded[2] = (state == 2).astype(np.float32)   # opponent
    return torch.tensor(encoded, dtype=torch.float32)


def _canonicalize_state(state: np.ndarray, player: int) -> np.ndarray:
    """
    Encode the board from the current player's perspective.

    Player 1 keeps the original encoding. For player 2, marks are swapped
    so the current player is always represented by value 1 and the opponent
    by value 2.  This lets a single network serve both sides.
    """
    if player == 1:
        return state
    canon = np.copy(state)
    canon[state == 1] = 2
    canon[state == 2] = 1
    return canon


# ---------------------------------------------------------------------------
# Reward Shaping — intermediate reward signals
# ---------------------------------------------------------------------------

def compute_shaped_reward(game_obj, state_before: np.ndarray,
                          state_after: np.ndarray, action,
                          player: int) -> float:
    """
    Compute bonus reward signals beyond terminal ±1.

    Analyses the board around the last move to detect:

    Own threat creation
    ~~~~~~~~~~~~~~~~~~~
    +0.15  created a (win_n - 1)-in-a-row  (one move from winning)
    +0.03  extended a (win_n - 2)-in-a-row  (building toward a threat)

    Opponent blocking (strengthened for defensive awareness)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    +0.30  blocked an opponent would-be win   (critical defensive move)
    +0.15  blocked a strong opponent threat   (proactive defense)

    The total bonus is capped at 0.45 so it never overwhelms the
    terminal +/-1.0 reward.
    """
    row, col = action
    rows = game_obj.num_of_rows
    cols = game_obj.num_of_columns
    win_n = game_obj.num_of_stones
    opponent = 3 - player
    bonus = 0.0

    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]   # H, V, \, /

    # --- Bonus for creating lines of own pieces ---
    for dr, dc in directions:
        count = 1
        r, c = row + dr, col + dc
        while 0 <= r < rows and 0 <= c < cols and state_after[r, c] == player:
            count += 1; r += dr; c += dc
        r, c = row - dr, col - dc
        while 0 <= r < rows and 0 <= c < cols and state_after[r, c] == player:
            count += 1; r -= dr; c -= dc

        if count == win_n - 1:        # e.g. 3-in-a-row for 4-to-win
            bonus += 0.15
        elif count == win_n - 2:      # e.g. 2-in-a-row
            bonus += 0.03

    # --- Bonus for blocking opponent threats ---
    # "What if the opponent had played here instead?"
    for dr, dc in directions:
        count = 1                     # hypothetical opponent stone at (row, col)
        r, c = row + dr, col + dc
        while 0 <= r < rows and 0 <= c < cols and state_before[r, c] == opponent:
            count += 1; r += dr; c += dc
        r, c = row - dr, col - dc
        while 0 <= r < rows and 0 <= c < cols and state_before[r, c] == opponent:
            count += 1; r -= dr; c -= dc

        if count >= win_n:            # blocked a would-be win
            bonus += 0.30
        elif count >= win_n - 1:      # blocked a strong threat
            bonus += 0.15

    return min(bonus, 0.45)


# ---------------------------------------------------------------------------
# Board Symmetry Augmentation (8-fold: 4 rotations x 2 reflections)
# ---------------------------------------------------------------------------

def _apply_board_symmetry(state_t, next_state_t, flat_action, next_valid,
                          rot_k, flip_lr, rows, cols):
    """
    Apply one rotation + optional horizontal flip to board tensors,
    flat action index, and valid-move mask.

    A 5x5 board has 8 symmetries (D4 group). By storing all 8
    transformed versions of each experience, the model learns that
    e.g. the top-left corner is equivalent to any other corner.
    This eliminates the "always starts from the same square" problem.

    Parameters
    ----------
    state_t, next_state_t : (3, R, C) tensors
    flat_action           : int, r * cols + c
    next_valid            : (R*C,) bool tensor
    rot_k                 : int 0-3, number of 90-deg CCW rotations
    flip_lr               : bool, apply left-right flip after rotation
    rows, cols            : board dimensions
    """
    # --- Transform state tensors ---
    s  = torch.rot90(state_t,      rot_k, dims=(1, 2))
    sn = torch.rot90(next_state_t, rot_k, dims=(1, 2))
    if flip_lr:
        s  = torch.flip(s,  dims=(2,))
        sn = torch.flip(sn, dims=(2,))

    # --- Transform action ---
    r, c = divmod(flat_action, cols)
    for _ in range(rot_k):                         # 90-deg CCW each step
        r, c = cols - 1 - c, r
    if flip_lr:
        c = cols - 1 - c
    new_action = r * cols + c

    # --- Transform valid-move mask ---
    new_valid = torch.zeros_like(next_valid)
    for orig_flat in range(rows * cols):
        if next_valid[orig_flat]:
            or_, oc = divmod(orig_flat, cols)
            for _ in range(rot_k):
                or_, oc = cols - 1 - oc, or_
            if flip_lr:
                oc = cols - 1 - oc
            new_valid[or_ * cols + oc] = True

    return s, new_action, sn, new_valid


# ---------------------------------------------------------------------------
# Strategy_VNeuro — Double DQN with CNN + Dueling Architecture
# ---------------------------------------------------------------------------

class Strategy_VNeuro:
    """
    Value-based neural strategy using Double DQN with CNN + Dueling.

    Key features aligned with the concept report:
      • CNN extracts spatial features (rows, diagonals, threats)
      • Dueling architecture separates position value from action advantage
      • Double DQN eliminates Q-value overestimation bias:
            a* = argmax_a' Q_online(s', a')
            Q_target = r + γ · Q_target_net(s', a*)
      • Large experience replay buffer for decorrelated training
      • Slow epsilon decay for thorough exploration
      • Huber loss (SmoothL1) for robust gradient updates

    Hyperparameters (tuned for 5×5, 4-in-a-row)
    --------------------------------------------
    GAMMA            0.99    long-horizon strategic planning
    LR               5e-4    careful learning rate
    BATCH_SIZE       128     stable gradient estimates
    REPLAY_CAPACITY  200 000 large buffer (8x augmentation fills faster)
    EPSILON_DECAY    0.99995 slow exploration decay
    TARGET_UPDATE    200     frequent target network syncs
    """

    # --- Hyperparameters ---
    GAMMA              = 0.99
    LR                 = 5e-4
    BATCH_SIZE         = 128
    REPLAY_CAPACITY    = 200_000
    EPSILON_START      = 1.0
    EPSILON_END        = 0.02
    EPSILON_DECAY      = 0.99995
    TARGET_UPDATE_FREQ = 200

    def __init__(self, game_obj):
        self.game_obj = game_obj
        rows  = game_obj.num_of_rows
        cols  = game_obj.num_of_columns
        n_act = rows * cols                          # 25 for 5×5

        # Online network (updated every step) and target network (synced slowly)
        self.online_net = _ConvDuelingNet(rows, cols, n_act)
        self.target_net = _ConvDuelingNet(rows, cols, n_act)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.LR)
        self.loss_fn   = nn.SmoothL1Loss()           # Huber loss

        # Experience Replay buffer: (s, a_flat, r, s', done, next_valid_mask)
        self.replay_buffer = deque(maxlen=self.REPLAY_CAPACITY)

        self.epsilon    = self.EPSILON_START
        self._step      = 0                          # global training step counter
        self._last_loss = 0.0
        self._rows      = rows
        self._cols      = cols

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _valid_flat_indices(self, state: np.ndarray, player: int):
        """Return flat cell indices for all valid moves."""
        return [r * self._cols + c
                for r, c in self.game_obj.actions(state, player)]

    def set_learning_rate(self, lr: float):
        """Update the optimizer learning rate (used between curriculum phases)."""
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr

    # ------------------------------------------------------------------
    # Tactical helpers — rule-based win/block/fork detection
    # ------------------------------------------------------------------

    def _would_win(self, state: np.ndarray, row: int, col: int,
                   who: int) -> bool:
        """
        Check if placing `who` at (row, col) would create a winning line.

        Scans all 4 directions (H, V, \\, /) counting consecutive pieces
        of `who` through the target cell.  O(4 × board_size) — negligible.
        """
        win_n = self.game_obj.num_of_stones
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1                                  # the stone we place
            r, c = row + dr, col + dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and state[r, c] == who:
                count += 1; r += dr; c += dc
            r, c = row - dr, col - dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and state[r, c] == who:
                count += 1; r -= dr; c -= dc
            if count >= win_n:
                return True
        return False

    def _count_winning_cells(self, state: np.ndarray, who: int) -> int:
        """
        Count how many empty cells would be an instant win for `who`.

        Used by fork detection: if a move creates 2+ winning cells,
        the opponent can only block one → guaranteed win next turn.
        """
        count = 0
        for r in range(self._rows):
            for c in range(self._cols):
                if state[r, c] == 0 and self._would_win(state, r, c, who):
                    count += 1
        return count

    def _find_tactical_move(self, state: np.ndarray, player: int,
                            valid_actions: list):
        """
        Rule-based tactical override with 4-level priority.

        Priority 1 — Win:        Take an immediate winning move.
        Priority 2 — Block:      Block the opponent's winning move.
        Priority 3 — Fork:       Create 2+ winning threats at once
                                 (opponent can only block one → we win).
        Priority 4 — Block fork: Prevent the opponent from creating a fork.

        Returns the action-list index, or None if no tactical move found.
        """
        opponent = 3 - player

        # Priority 1: Win immediately
        for i, (r, c) in enumerate(valid_actions):
            if self._would_win(state, r, c, player):
                return i

        # Priority 2: Block opponent's winning move
        for i, (r, c) in enumerate(valid_actions):
            if self._would_win(state, r, c, opponent):
                return i

        # Priority 3: Create a fork (2+ simultaneous winning threats)
        best_fork_idx = None
        best_threats = 0
        for i, (r, c) in enumerate(valid_actions):
            test = np.copy(state)
            test[r, c] = player
            threats = self._count_winning_cells(test, player)
            if threats >= 2 and threats > best_threats:
                best_threats = threats
                best_fork_idx = i
        if best_fork_idx is not None:
            return best_fork_idx

        # Priority 4: Block opponent's fork
        best_block_idx = None
        best_opp_threats = 0
        for i, (r, c) in enumerate(valid_actions):
            test = np.copy(state)
            test[r, c] = opponent
            threats = self._count_winning_cells(test, opponent)
            if threats >= 2 and threats > best_opp_threats:
                best_opp_threats = threats
                best_block_idx = i
        if best_block_idx is not None:
            return best_block_idx

        return None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def choose_action(self, state: np.ndarray, player: int):
        """
        Hybrid action selection: rule-based tactical layer + DQN.

        1. If a winning move exists       → take it  (rule-based)
        2. If opponent is about to win    → block it (rule-based)
        3. If a fork (2+ threats) exists  → take it  (rule-based)
        4. If opponent can fork           → block it (rule-based)
        5. Otherwise                      → epsilon-greedy DQN

        Returns
        -------
        (action_list_idx, q_value)
            action_list_idx is the index into game_obj.actions(state, player).
            q_value is the estimated Q-value for the chosen action.
        """
        valid_actions = self.game_obj.actions(state, player)
        if not valid_actions:
            return None, 0.0

        valid_flat = [r * self._cols + c for r, c in valid_actions]
        canon = _canonicalize_state(state, player)

        # Forward pass (single inference for both exploration and exploitation)
        self.online_net.eval()
        with torch.no_grad():
            q_all = self.online_net(
                _board_to_tensor(canon).unsqueeze(0)     # (1, 3, R, C)
            ).squeeze(0)                                  # (n_act,)

        # ── Rule-based tactical override ──
        # Always take a winning move or block opponent's win.
        # These moves are never wrong, so they bypass exploration.
        tactical_idx = self._find_tactical_move(state, player, valid_actions)
        if tactical_idx is not None:
            return tactical_idx, q_all[valid_flat[tactical_idx]].item()

        # ── Epsilon-greedy neural network selection ──
        if random.random() < self.epsilon:
            idx = random.randint(0, len(valid_actions) - 1)
        else:
            # Greedy: pick valid action with the highest Q-value
            masked = q_all.clone()
            for f in set(range(self._rows * self._cols)) - set(valid_flat):
                masked[f] = -1e9
            best_flat = int(torch.argmax(masked).item())
            idx = valid_flat.index(best_flat)

        return idx, q_all[valid_flat[idx]].item()

    def set_experience(self, state: np.ndarray, action_list_idx: int,
                       reward: float, state_next: np.ndarray,
                       done: bool = False, player: int = 1):
        """
        Push (s, a, r, s', done) into the replay buffer with 8-fold
        symmetry augmentation.

        For every transition, all 8 board symmetries (4 rotations x 2
        reflections) are stored. This teaches the network that the
        top-left corner is strategically equivalent to any other corner,
        eliminating the fixed-opening problem.
        """
        valid_actions = self.game_obj.actions(state, player)
        if action_list_idx is None or action_list_idx >= len(valid_actions):
            return
        row, col = valid_actions[action_list_idx]
        flat_idx = row * self._cols + col

        # Base tensors
        s_tensor  = _board_to_tensor(_canonicalize_state(state, player))
        sn_tensor = _board_to_tensor(_canonicalize_state(state_next, player))

        next_valid = torch.zeros(self._rows * self._cols, dtype=torch.bool)
        for f in self._valid_flat_indices(state_next, player):
            next_valid[f] = True

        # Store all 8 symmetries (D4 group: 4 rotations x 2 reflections)
        for rot_k in range(4):
            for flip_lr in (False, True):
                s_sym, a_sym, sn_sym, nv_sym = _apply_board_symmetry(
                    s_tensor, sn_tensor, flat_idx, next_valid,
                    rot_k, flip_lr, self._rows, self._cols,
                )
                self.replay_buffer.append((
                    s_sym, a_sym, float(reward), sn_sym, done, nv_sym,
                ))

    def train_step(self) -> float:
        """
        One Double-DQN gradient step from a mini-batch.

        Double DQN update rule
        ~~~~~~~~~~~~~~~~~~~~~~
        1. Online network selects the best next action:
               a* = argmax_a' Q_online(s', a')
        2. Target network evaluates that action:
               Q_target = r + γ · Q_target_net(s', a*)  [non-terminal]
               Q_target = r                              [terminal]
        3. Loss = Huber(Q_online(s, a), Q_target)

        Returns the scalar loss value.
        """
        if len(self.replay_buffer) < self.BATCH_SIZE:
            return 0.0

        batch = random.sample(self.replay_buffer, self.BATCH_SIZE)
        s_b, a_b, r_b, sn_b, d_b, nm_b = zip(*batch)

        s_t   = torch.stack(s_b)                               # (B, 3, R, C)
        a_t   = torch.tensor(a_b,  dtype=torch.long)           # (B,)
        r_t   = torch.tensor(r_b,  dtype=torch.float32)        # (B,)
        sn_t  = torch.stack(sn_b)                               # (B, 3, R, C)
        d_t   = torch.tensor(d_b,  dtype=torch.float32)        # (B,)
        nm_t  = torch.stack(nm_b)                               # (B, n_act)

        # ---- Predicted Q for chosen actions ----
        self.online_net.train()
        q_pred = self.online_net(s_t).gather(
            1, a_t.unsqueeze(1)
        ).squeeze(1)                                           # (B,)

        # ---- Double DQN target ----
        with torch.no_grad():
            # Online net selects best next action (eval mode for determinism)
            self.online_net.eval()
            q_online_next = self.online_net(sn_t)
            masked_online = q_online_next.masked_fill(~nm_t, -1e9)
            best_next_a   = masked_online.argmax(dim=1)        # (B,)
            self.online_net.train()

            # Target net evaluates the selected action
            q_target_next = self.target_net(sn_t)
            q_next = q_target_next.gather(
                1, best_next_a.unsqueeze(1)
            ).squeeze(1)                                       # (B,)

            # Zero out Q-next for terminal states or states with no valid moves
            q_next = torch.where(
                nm_t.any(dim=1), q_next, torch.zeros_like(q_next)
            )
            target = r_t + self.GAMMA * q_next * (1.0 - d_t)

        loss = self.loss_fn(q_pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._step     += 1
        self._last_loss = loss.item()

        # Decay epsilon
        if self.epsilon > self.EPSILON_END:
            self.epsilon = max(self.epsilon * self.EPSILON_DECAY,
                               self.EPSILON_END)

        # Periodically sync target network
        if self._step % self.TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return self._last_loss

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def to_file(self, filename: str):
        """Serialize model, optimizer, and training state to disk."""
        torch.save({
            'online_state_dict': self.online_net.state_dict(),
            'target_state_dict': self.target_net.state_dict(),
            'optimizer_state':   self.optimizer.state_dict(),
            'epsilon':           self.epsilon,
            'step':              self._step,
        }, filename)
        print(f"[VNeuro] Model saved -> {filename}")

    def from_file(self, filename: str):
        """Load a previously saved checkpoint."""
        ckpt = torch.load(filename, weights_only=False)
        self.online_net.load_state_dict(ckpt['online_state_dict'])
        self.target_net.load_state_dict(ckpt['target_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.epsilon = ckpt['epsilon']
        self._step   = ckpt['step']
        print(f"[VNeuro] Model loaded <- {filename}  "
              f"(step={self._step}, eps={self.epsilon:.4f})")
