"""
dqn_train.py
============
Training loops for Extended Tic-Tac-Toe (5×5, 4-in-a-row).

Provides:
  train_vneuro(...)       — single-phase DQN training with reward shaping
  train_curriculum(...)   — 3-phase curriculum training pipeline
  evaluate_vs_random(...) — benchmark against random agent

Training Pipeline (Curriculum)
------------------------------
Phase 1: vs Random opponent       — learn basic tactics (30 % of episodes)
Phase 2: Self-play with snapshots — develop advanced strategies (50 %)
Phase 3: vs Heuristic opponent    — sharpen defensive / tactical play (20 %)

Key training details (from Concept Report):
  - Double-DQN Bellman target updates
  - Experience Replay for stable learning
  - Reward shaping: intermediate bonuses for threats and blocks
  - Curriculum learning for progressively harder opponents
"""

import sys
import os
import time
import copy
import numpy as np
import random as py_random

# Allow importing from the parent PROJE directory
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import board_games_fun as bfun
from tictac_neuro.neural_strategies import (
    Strategy_VNeuro,
    compute_shaped_reward,
)


# ---------------------------------------------------------------------------
# Random-agent strategy (baseline opponent)
# ---------------------------------------------------------------------------

class _RandomStrategy:
    """Chooses a uniformly random valid action — used as the benchmark."""

    def __init__(self, game_obj):
        self.game_obj = game_obj

    def choose_action(self, state, player):
        actions = self.game_obj.actions(state, player)
        if not actions:
            return None, 0.0
        return np.random.randint(len(actions)), 0.0

    def set_experience(self, *args, **kwargs):
        pass


# ---------------------------------------------------------------------------
# Heuristic strategy (curriculum Phase 3 opponent)
# ---------------------------------------------------------------------------

class _HeuristicStrategy:
    """
    Rule-based strategy following a priority hierarchy:
      1. Win immediately if possible
      2. Block opponent's winning move
      3. Create the strongest threat (3-in-a-row)
      4. Block opponent's growing threats
      5. Prefer centre / near-centre positions
      6. Small randomness to avoid being perfectly predictable

    This gives a decent opponent that the DQN must learn real
    tactical and defensive play to beat.
    """

    def __init__(self, game_obj):
        self.game_obj  = game_obj
        self._rows     = game_obj.num_of_rows
        self._cols     = game_obj.num_of_columns
        self._win_n    = game_obj.num_of_stones

    def choose_action(self, state, player):
        actions = self.game_obj.actions(state, player)
        if not actions:
            return None, 0.0

        opponent = 3 - player

        # Priority 1: Win
        for i, (r, c) in enumerate(actions):
            if self._would_win(state, r, c, player):
                return i, 1.0

        # Priority 2: Block opponent win
        for i, (r, c) in enumerate(actions):
            if self._would_win(state, r, c, opponent):
                return i, 0.9

        # Priority 3: Score every move and pick best
        scored = []
        for i, (r, c) in enumerate(actions):
            s = self._score_move(state, r, c, player, opponent)
            scored.append((s, i))
        scored.sort(reverse=True)
        return scored[0][1], scored[0][0]

    # -- internals --

    def _would_win(self, state, row, col, who):
        """Check if placing `who` at (row, col) wins the game."""
        test = np.copy(state)
        test[row, col] = who
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1
            r, c = row + dr, col + dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and test[r, c] == who:
                count += 1; r += dr; c += dc
            r, c = row - dr, col - dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and test[r, c] == who:
                count += 1; r -= dr; c -= dc
            if count >= self._win_n:
                return True
        return False

    def _score_move(self, state, row, col, player, opponent):
        """Rate a move based on threat creation, blocking, and centre proximity."""
        test = np.copy(state)
        test[row, col] = player
        score = 0.0

        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            # Own-line length through this cell
            count = 1
            r, c = row + dr, col + dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and test[r, c] == player:
                count += 1; r += dr; c += dc
            r, c = row - dr, col - dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and test[r, c] == player:
                count += 1; r -= dr; c -= dc
            if count == self._win_n - 1:
                score += 0.50        # strong threat
            elif count == self._win_n - 2:
                score += 0.10

            # Opponent blocking value
            opp_count = 1
            r, c = row + dr, col + dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and state[r, c] == opponent:
                opp_count += 1; r += dr; c += dc
            r, c = row - dr, col - dc
            while 0 <= r < self._rows and 0 <= c < self._cols \
                    and state[r, c] == opponent:
                opp_count += 1; r -= dr; c -= dc
            if opp_count >= self._win_n - 1:
                score += 0.30       # block strong threat

        # Centre proximity
        cr, cc = self._rows // 2, self._cols // 2
        dist = abs(row - cr) + abs(col - cc)
        score += max(0, 4 - dist) * 0.02

        # Tiny randomness so the agent doesn't memorise a single game
        score += py_random.random() * 0.001
        return score

    def set_experience(self, *args, **kwargs):
        pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _reward_for_player(game_reward: float, player: int) -> float:
    """Convert the environment reward (+1 X wins / -1 O wins) to the
    acting player's perspective."""
    return float(game_reward if player == 1 else -game_reward)


def _maybe_store_pending(strategy, pending, next_state, done, player):
    """Flush a delayed transition for the same player if one is waiting."""
    if pending is None or not isinstance(strategy, Strategy_VNeuro):
        return
    strategy.set_experience(
        pending['state'],
        pending['action_idx'],
        pending['reward'],
        next_state,
        done=done,
        player=player,
    )


# ---------------------------------------------------------------------------
# Core DQN Training Loop — Strategy_VNeuro
# ---------------------------------------------------------------------------

def train_vneuro(
    game_object,
    players_to_train=(1,),
    strategy_x=None,
    strategy_o=None,
    number_of_games: int = 50_000,
    train_steps_per_episode: int = 8,
    log_interval: int = 1_000,
    use_reward_shaping: bool = True,
    phase_label: str = "",
) -> tuple:
    """
    Train one player using DQN (Strategy_VNeuro).

    Parameters
    ----------
    game_object            : e.g. Tictac_general(5, 5, 4, False)
    players_to_train       : tuple of player IDs to train (1=X, 2=O)
    strategy_x / _o        : pre-existing strategy objects (None → create new)
    number_of_games        : total training episodes
    train_steps_per_episode: gradient steps per episode
    log_interval           : print progress every N episodes
    use_reward_shaping     : add intermediate reward bonuses
    phase_label            : label for log messages

    Returns
    -------
    strategy_x, strategy_o, history dict
    """
    if strategy_x is None:
        strategy_x = Strategy_VNeuro(game_object) if 1 in players_to_train \
                     else _RandomStrategy(game_object)
    if strategy_o is None:
        strategy_o = _RandomStrategy(game_object)

    history = {
        'episode':   [],
        'loss_x':    [],
        'loss_o':    [],
        'win_x':     [],
        'win_o':     [],
        'draw':      [],
        'epsilon_x': [],
    }

    win_x = win_o = draw = 0
    t0 = time.time()
    prefix = f"  [{phase_label}]" if phase_label else "  "

    for ep in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        done   = False
        step   = 0
        ep_loss_x = ep_loss_o = 0.0
        pending = {1: None, 2: None}

        # ---- Episode rollout ----
        while not done:
            step    += 1
            actions  = game_object.actions(state, player)
            strategy = strategy_x if player == 1 else strategy_o
            opponent = 3 - player
            opponent_strategy = strategy_x if opponent == 1 else strategy_o

            # Flush any pending transition for the current player
            if player in players_to_train:
                _maybe_store_pending(strategy, pending[player],
                                     state, False, player)
                pending[player] = None

            action_idx, _ = strategy.choose_action(state, player)
            if action_idx is None:
                # No valid moves → draw
                _maybe_store_pending(opponent_strategy,
                                     pending[opponent], state, True, opponent)
                pending[opponent] = None
                draw += 1
                break

            next_state, reward = game_object.next_state_and_reward(
                player, state, actions[action_idx]
            )
            terminal = game_object.end_of_game(
                reward, step, next_state, action_idx
            )

            reward_actor    = _reward_for_player(reward, player)
            reward_opponent = _reward_for_player(reward, opponent)

            # ---- Reward shaping for training player ----
            if use_reward_shaping and player in players_to_train:
                shaped = compute_shaped_reward(
                    game_object, state, next_state,
                    actions[action_idx], player,
                )
                reward_actor += shaped

            # Accumulate opponent reward into their pending transition
            if pending[opponent] is not None:
                pending[opponent]['reward'] += reward_opponent

            # Store pending transition for the acting player
            if player in players_to_train \
                    and isinstance(strategy, Strategy_VNeuro):
                pending[player] = {
                    'state':      np.copy(state),
                    'action_idx': action_idx,
                    'reward':     reward_actor,
                }

            if terminal:
                done = True
                if player in players_to_train:
                    _maybe_store_pending(strategy,
                                         pending[player],
                                         next_state, True, player)
                    pending[player] = None
                if opponent in players_to_train:
                    _maybe_store_pending(opponent_strategy,
                                         pending[opponent],
                                         next_state, True, opponent)
                    pending[opponent] = None
                if   reward ==  1: win_x += 1
                elif reward == -1: win_o += 1
                else:              draw  += 1

            state  = next_state
            player = 3 - player

        # ---- Gradient updates after episode ----
        for _ in range(train_steps_per_episode):
            if isinstance(strategy_x, Strategy_VNeuro) \
                    and 1 in players_to_train:
                ep_loss_x += strategy_x.train_step()
            if isinstance(strategy_o, Strategy_VNeuro) \
                    and 2 in players_to_train:
                ep_loss_o += strategy_o.train_step()

        # ---- Logging ----
        if (ep + 1) % log_interval == 0:
            total   = ep + 1
            eps_x   = strategy_x.epsilon \
                      if isinstance(strategy_x, Strategy_VNeuro) else 0.0
            elapsed = time.time() - t0
            total_window = win_x + win_o + draw
            wr = win_x / max(total_window, 1) * 100
            print(f"{prefix}ep={total:6d}/{number_of_games}  "
                  f"X_win={win_x:5d} O_win={win_o:5d} draw={draw:5d}  "
                  f"winrate={wr:.0f}%  "
                  f"loss={ep_loss_x/max(train_steps_per_episode,1):.4f}  "
                  f"eps={eps_x:.4f}  "
                  f"t={elapsed:.1f}s")

            history['episode'].append(total)
            history['loss_x'].append(
                ep_loss_x / max(train_steps_per_episode, 1))
            history['loss_o'].append(
                ep_loss_o / max(train_steps_per_episode, 1))
            history['win_x'].append(win_x)
            history['win_o'].append(win_o)
            history['draw'].append(draw)
            history['epsilon_x'].append(eps_x)

            win_x = win_o = draw = 0

    elapsed = time.time() - t0
    label = phase_label or "VNeuro"
    print(f"\n  [{label}] Done in {elapsed:.1f}s "
          f"({elapsed/max(number_of_games,1)*1000:.2f} ms/ep)")
    return strategy_x, strategy_o, history


# ---------------------------------------------------------------------------
# 3-Phase Curriculum Training Pipeline
# ---------------------------------------------------------------------------

def train_curriculum(
    game_object,
    total_episodes: int = 100_000,
    train_steps_per_episode: int = 8,
    log_interval: int = 1_000,
    selfplay_snapshot_interval: int = 5_000,
) -> tuple:
    """
    Curriculum training in three progressively harder phases.

    Phase 1 — vs Random  (30 % of episodes)
      Learn basic tactics: winning, simple blocking.

    Phase 2 — Self-play  (50 % of episodes)
      Play against frozen snapshots of the training model.
      Snapshots are refreshed every ``selfplay_snapshot_interval`` episodes
      so the opponent gradually improves alongside the learner.

    Phase 3 — vs Heuristic  (20 % of episodes)
      Fine-tune against a rule-based opponent that always wins / blocks
      when possible and creates threats intentionally.

    Returns
    -------
    strategy : Strategy_VNeuro  — the trained agent
    all_history : dict          — combined training history
    """
    ep_p1 = int(total_episodes * 0.30)
    ep_p2 = int(total_episodes * 0.50)
    ep_p3 = total_episodes - ep_p1 - ep_p2

    strategy = Strategy_VNeuro(game_object)
    all_history = {
        'episode': [], 'loss_x': [], 'loss_o': [],
        'win_x': [], 'win_o': [], 'draw': [], 'epsilon_x': [],
    }
    episode_offset = 0

    def _merge(h, offset):
        for key in all_history:
            if key == 'episode':
                all_history[key].extend([v + offset for v in h[key]])
            else:
                all_history[key].extend(h[key])

    # ==================================================================
    #  Phase 1 — vs Random
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 1: vs Random  ({ep_p1} episodes)")
    print(f"{'='*60}")
    random_opp = _RandomStrategy(game_object)
    strategy, _, h1 = train_vneuro(
        game_object,
        players_to_train=(1,),
        strategy_x=strategy,
        strategy_o=random_opp,
        number_of_games=ep_p1,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_p1 // 20),
        use_reward_shaping=True,
        phase_label="Phase1",
    )
    _merge(h1, episode_offset)
    episode_offset += ep_p1

    # ==================================================================
    #  Phase 2 — Self-play with periodic snapshots
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 2: Self-play with snapshots  ({ep_p2} episodes)")
    print(f"{'='*60}")

    # Reduce learning rate slightly for fine-tuning phase
    strategy.set_learning_rate(3e-4)

    num_chunks = max(1, ep_p2 // selfplay_snapshot_interval)
    chunk_size = ep_p2 // num_chunks

    for chunk_idx in range(num_chunks):
        # Create a frozen copy as the opponent
        frozen = Strategy_VNeuro(game_object)
        frozen.online_net.load_state_dict(
            strategy.online_net.state_dict())
        frozen.target_net.load_state_dict(
            strategy.target_net.state_dict())
        frozen.epsilon = 0.05         # slight exploration

        strategy, _, h2 = train_vneuro(
            game_object,
            players_to_train=(1,),
            strategy_x=strategy,
            strategy_o=frozen,
            number_of_games=chunk_size,
            train_steps_per_episode=train_steps_per_episode,
            log_interval=max(1, chunk_size // 10),
            use_reward_shaping=True,
            phase_label=f"Phase2-snap{chunk_idx+1}/{num_chunks}",
        )
        _merge(h2, episode_offset)
        episode_offset += chunk_size
        print(f"  >> Snapshot {chunk_idx+1}/{num_chunks} updated")

    # ==================================================================
    #  Phase 3 — vs Heuristic
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 3: vs Heuristic opponent  ({ep_p3} episodes)")
    print(f"{'='*60}")

    # Further reduce LR for final polish
    strategy.set_learning_rate(1e-4)

    heuristic = _HeuristicStrategy(game_object)
    strategy, _, h3 = train_vneuro(
        game_object,
        players_to_train=(1,),
        strategy_x=strategy,
        strategy_o=heuristic,
        number_of_games=ep_p3,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_p3 // 20),
        use_reward_shaping=True,
        phase_label="Phase3",
    )
    _merge(h3, episode_offset)

    return strategy, all_history


# ---------------------------------------------------------------------------
# Evaluation — neural strategy vs random / heuristic agent
# ---------------------------------------------------------------------------

def evaluate_vs_random(
    game_object,
    strategy_neural,
    neural_is_player: int = 1,
    number_of_games: int = 1_000,
) -> dict:
    """
    Run test games between the trained strategy and a random baseline.
    Returns dict with wins, losses, draws, and corresponding rates.
    """
    random_strat = _RandomStrategy(game_object)

    if neural_is_player == 1:
        strategy_x, strategy_o = strategy_neural, random_strat
    else:
        strategy_x, strategy_o = random_strat, strategy_neural

    # Disable exploration for evaluation
    saved_eps = None
    if isinstance(strategy_neural, Strategy_VNeuro):
        saved_eps = strategy_neural.epsilon
        strategy_neural.epsilon = 0.0

    wins = losses = draws = 0

    for _ in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        step   = 0
        done   = False
        reward = 0

        while not done:
            step   += 1
            actions = game_object.actions(state, player)
            strat   = strategy_x if player == 1 else strategy_o
            idx, _  = strat.choose_action(state, player)
            if idx is None:
                reward = 0
                break
            state, reward = game_object.next_state_and_reward(
                player, state, actions[idx]
            )
            if game_object.end_of_game(reward, step, state, idx):
                done = True
            player = 3 - player

        if neural_is_player == 1:
            if   reward ==  1: wins   += 1
            elif reward == -1: losses += 1
            else:              draws  += 1
        else:
            if   reward == -1: wins   += 1
            elif reward ==  1: losses += 1
            else:              draws  += 1

    if saved_eps is not None:
        strategy_neural.epsilon = saved_eps

    total = number_of_games
    return {
        'wins':      wins,
        'losses':    losses,
        'draws':     draws,
        'win_rate':  wins   / total,
        'loss_rate': losses / total,
        'draw_rate': draws  / total,
    }


def evaluate_vs_heuristic(
    game_object,
    strategy_neural,
    neural_is_player: int = 1,
    number_of_games: int = 1_000,
) -> dict:
    """
    Run test games between the trained strategy and the heuristic opponent.
    """
    heuristic = _HeuristicStrategy(game_object)

    if neural_is_player == 1:
        strategy_x, strategy_o = strategy_neural, heuristic
    else:
        strategy_x, strategy_o = heuristic, strategy_neural

    saved_eps = None
    if isinstance(strategy_neural, Strategy_VNeuro):
        saved_eps = strategy_neural.epsilon
        strategy_neural.epsilon = 0.0

    wins = losses = draws = 0

    for _ in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        step   = 0
        done   = False
        reward = 0

        while not done:
            step   += 1
            actions = game_object.actions(state, player)
            strat   = strategy_x if player == 1 else strategy_o
            idx, _  = strat.choose_action(state, player)
            if idx is None:
                reward = 0
                break
            state, reward = game_object.next_state_and_reward(
                player, state, actions[idx]
            )
            if game_object.end_of_game(reward, step, state, idx):
                done = True
            player = 3 - player

        if neural_is_player == 1:
            if   reward ==  1: wins   += 1
            elif reward == -1: losses += 1
            else:              draws  += 1
        else:
            if   reward == -1: wins   += 1
            elif reward ==  1: losses += 1
            else:              draws  += 1

    if saved_eps is not None:
        strategy_neural.epsilon = saved_eps

    total = number_of_games
    return {
        'wins':      wins,
        'losses':    losses,
        'draws':     draws,
        'win_rate':  wins   / total,
        'loss_rate': losses / total,
        'draw_rate': draws  / total,
    }
