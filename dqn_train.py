"""
dqn_train.py
============
Training loops for Extended Tic-Tac-Toe (5x5, 4-in-a-row).

Provides:
  train_vneuro(...)           — single-phase DQN training with reward shaping
  train_curriculum(...)       — 5-phase curriculum training pipeline
  train_tactical_drills(...)  — dedicated tactical drill training
  evaluate_vs_random(...)     — benchmark against random agent
  evaluate_vs_heuristic(...)  — benchmark against heuristic agent

Training Pipeline (Curriculum)
------------------------------
Phase 1a: vs Random as X         — learn basic tactics as first mover
Phase 1b: vs Random as O         — learn to respond as second mover
Phase 2 : Self-play (snapshots)  — develop advanced strategies (alt. X/O)
Phase 3a: vs Heuristic as X      — sharpen offense against smart opponent
Phase 3b: vs Heuristic as O      — sharpen defense against smart opponent
Phase 4 : Tactical Drills        — explicit win/block pattern training

Key improvements over v3:
  - 8-fold board symmetry augmentation (in neural_strategies.py)
  - Training as BOTH players for adaptive play
  - Tactical drills for explicit win/block learning
  - Stronger blocking rewards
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

    def _would_win(self, state, row, col, who):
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
        test = np.copy(state)
        test[row, col] = player
        score = 0.0

        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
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
                score += 0.50
            elif count == self._win_n - 2:
                score += 0.10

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
                score += 0.30

        cr, cc = self._rows // 2, self._cols // 2
        dist = abs(row - cr) + abs(col - cc)
        score += max(0, 4 - dist) * 0.02
        score += py_random.random() * 0.001
        return score

    def set_experience(self, *args, **kwargs):
        pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _reward_for_player(game_reward: float, player: int) -> float:
    """Convert environment reward (+1 X wins / -1 O wins) to
    the acting player's perspective."""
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
# Tactical Drill Generators
# ---------------------------------------------------------------------------

def _inject_win_drill(strategy, game_obj, player=1):
    """
    Create a position where `player` has (win_n - 1)-in-a-row
    and must place the final stone to win.  Store as a high-reward
    terminal experience so the model learns to finish the game.
    """
    rows = game_obj.num_of_rows
    cols = game_obj.num_of_columns
    win_n = game_obj.num_of_stones
    opponent = 3 - player

    direction = py_random.choice([(0, 1), (1, 0), (1, 1), (1, -1)])
    dr, dc = direction

    valid_starts = []
    for r in range(rows):
        for c in range(cols):
            if all(0 <= r + i * dr < rows and 0 <= c + i * dc < cols
                   for i in range(win_n)):
                valid_starts.append((r, c))
    if not valid_starts:
        return

    sr, sc = py_random.choice(valid_starts)
    positions = [(sr + i * dr, sc + i * dc) for i in range(win_n)]

    gap = py_random.randint(0, win_n - 1)
    winning_cell = positions[gap]

    board = np.zeros((rows, cols), dtype=int)
    for i, (r, c) in enumerate(positions):
        if i != gap:
            board[r, c] = player

    # Add random opponent pieces (not on the winning cell)
    n_opp = py_random.randint(2, 5)
    empties = [(r, c) for r in range(rows) for c in range(cols)
               if board[r, c] == 0 and (r, c) != winning_cell]
    for pos in py_random.sample(empties, min(n_opp, len(empties))):
        board[pos[0], pos[1]] = opponent

    state_before = board.copy()
    state_after = board.copy()
    state_after[winning_cell[0], winning_cell[1]] = player

    actions = game_obj.actions(state_before, player)
    action_idx = None
    for i, a in enumerate(actions):
        if a[0] == winning_cell[0] and a[1] == winning_cell[1]:
            action_idx = i
            break

    if action_idx is not None:
        strategy.set_experience(state_before, action_idx, 1.0,
                                state_after, done=True, player=player)


def _inject_block_drill(strategy, game_obj, player=1):
    """
    Create a position where the opponent has (win_n - 1)-in-a-row
    and `player` must block.  Store as a medium-reward experience
    to teach defensive awareness.
    """
    rows = game_obj.num_of_rows
    cols = game_obj.num_of_columns
    win_n = game_obj.num_of_stones
    opponent = 3 - player

    direction = py_random.choice([(0, 1), (1, 0), (1, 1), (1, -1)])
    dr, dc = direction

    valid_starts = []
    for r in range(rows):
        for c in range(cols):
            if all(0 <= r + i * dr < rows and 0 <= c + i * dc < cols
                   for i in range(win_n)):
                valid_starts.append((r, c))
    if not valid_starts:
        return

    sr, sc = py_random.choice(valid_starts)
    positions = [(sr + i * dr, sc + i * dc) for i in range(win_n)]

    gap = py_random.randint(0, win_n - 1)
    block_cell = positions[gap]

    board = np.zeros((rows, cols), dtype=int)
    for i, (r, c) in enumerate(positions):
        if i != gap:
            board[r, c] = opponent

    # Add some of the player's own pieces
    n_own = py_random.randint(1, 3)
    empties = [(r, c) for r in range(rows) for c in range(cols)
               if board[r, c] == 0 and (r, c) != block_cell]
    for pos in py_random.sample(empties, min(n_own, len(empties))):
        board[pos[0], pos[1]] = player

    state_before = board.copy()
    state_after = board.copy()
    state_after[block_cell[0], block_cell[1]] = player

    actions = game_obj.actions(state_before, player)
    action_idx = None
    for i, a in enumerate(actions):
        if a[0] == block_cell[0] and a[1] == block_cell[1]:
            action_idx = i
            break

    if action_idx is not None:
        # Blocking is critical but not as high as winning
        strategy.set_experience(state_before, action_idx, 0.5,
                                state_after, done=False, player=player)


def _inject_tactical_drills(strategy, game_obj, n_drills=10):
    """Inject a mix of winning and blocking drill experiences
    from both player perspectives."""
    for _ in range(n_drills):
        player = py_random.choice([1, 2])
        if py_random.random() < 0.5:
            _inject_win_drill(strategy, game_obj, player)
        else:
            _inject_block_drill(strategy, game_obj, player)


# ---------------------------------------------------------------------------
# Tactical Drill Training Phase (Phase 4)
# ---------------------------------------------------------------------------

def train_tactical_drills(game_obj, strategy, n_drills=5000,
                          train_steps_per_drill=2, log_interval=500):
    """
    Dedicated tactical drill training phase.

    Generates diverse board positions with clear winning moves or
    blocking requirements and forces the model to learn the correct
    action through focused gradient updates.

    Each drill creates an experience (augmented 8x by symmetry),
    then immediately trains on a mini-batch.
    """
    print(f"\n{'='*60}")
    print(f"  PHASE 4: Tactical Drills  ({n_drills} drills)")
    print(f"{'='*60}")

    saved_eps = strategy.epsilon
    strategy.epsilon = 0.01           # near-greedy for tactical precision

    t0 = time.time()
    for i in range(n_drills):
        player = py_random.choice([1, 2])
        if py_random.random() < 0.5:
            _inject_win_drill(strategy, game_obj, player)
        else:
            _inject_block_drill(strategy, game_obj, player)

        for _ in range(train_steps_per_drill):
            strategy.train_step()

        if (i + 1) % log_interval == 0:
            elapsed = time.time() - t0
            print(f"  [Phase4] drill={i+1:5d}/{n_drills}  "
                  f"loss={strategy._last_loss:.4f}  "
                  f"t={elapsed:.1f}s")

    strategy.epsilon = saved_eps
    elapsed = time.time() - t0
    print(f"\n  [Phase4] Done in {elapsed:.1f}s")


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
    drill_interval: int = 50,
    phase_label: str = "",
) -> tuple:
    """
    Train one or both players using DQN (Strategy_VNeuro).

    Parameters
    ----------
    game_object            : e.g. Tictac_general(5, 5, 4, False)
    players_to_train       : tuple of player IDs to train (1=X, 2=O)
    strategy_x / _o        : pre-existing strategy objects (None -> create new)
    number_of_games        : total training episodes
    train_steps_per_episode: gradient steps per episode
    log_interval           : print progress every N episodes
    use_reward_shaping     : add intermediate reward bonuses
    drill_interval         : inject tactical drills every N episodes (0=off)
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
                # No valid moves -> draw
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

        # ---- Periodic tactical drill injection ----
        if drill_interval > 0 and (ep + 1) % drill_interval == 0:
            # Find which strategy is the VNeuro being trained
            train_strat = None
            if isinstance(strategy_x, Strategy_VNeuro) and 1 in players_to_train:
                train_strat = strategy_x
            elif isinstance(strategy_o, Strategy_VNeuro) and 2 in players_to_train:
                train_strat = strategy_o
            if train_strat is not None:
                _inject_tactical_drills(train_strat, game_object, n_drills=5)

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
# 5-Phase Curriculum Training Pipeline
# ---------------------------------------------------------------------------

def train_curriculum(
    game_object,
    total_episodes: int = 100_000,
    train_steps_per_episode: int = 8,
    log_interval: int = 1_000,
    selfplay_snapshot_interval: int = 5_000,
    n_tactical_drills: int = 5_000,
) -> tuple:
    """
    Curriculum training in five progressively harder phases.

    Phase 1a — vs Random as X  (12.5 % of episodes)
      Learn basic tactics as the first mover.

    Phase 1b — vs Random as O  (12.5 % of episodes)
      Learn to respond and adapt as the second mover.

    Phase 2 — Self-play with snapshots  (50 % of episodes)
      Play against frozen snapshots, alternating X/O roles per chunk.
      Snapshots refreshed every ``selfplay_snapshot_interval`` episodes.

    Phase 3a — vs Heuristic as X  (12.5 % of episodes)
      Sharpen offensive play against a strong rule-based opponent.

    Phase 3b — vs Heuristic as O  (12.5 % of episodes)
      Sharpen defensive play and blocking skills.

    Phase 4 — Tactical Drills  (n_tactical_drills, additional)
      Focused training on specific win/block board positions.

    Returns
    -------
    strategy : Strategy_VNeuro  — the trained agent
    all_history : dict          — combined training history
    """
    ep_p1  = int(total_episodes * 0.25)   # split equally for X and O
    ep_p2  = int(total_episodes * 0.50)
    ep_p3  = total_episodes - ep_p1 - ep_p2
    ep_half_p1 = ep_p1 // 2
    ep_half_p3 = ep_p3 // 2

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
    #  Phase 1a — vs Random as X (first mover)
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 1a: vs Random as X  ({ep_half_p1} episodes)")
    print(f"{'='*60}")
    random_opp = _RandomStrategy(game_object)
    strategy, _, h = train_vneuro(
        game_object,
        players_to_train=(1,),
        strategy_x=strategy,
        strategy_o=random_opp,
        number_of_games=ep_half_p1,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_half_p1 // 10),
        use_reward_shaping=True,
        drill_interval=50,
        phase_label="Phase1a-X",
    )
    _merge(h, episode_offset)
    episode_offset += ep_half_p1

    # ==================================================================
    #  Phase 1b — vs Random as O (second mover)
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 1b: vs Random as O  ({ep_half_p1} episodes)")
    print(f"{'='*60}")
    random_opp2 = _RandomStrategy(game_object)
    _, strategy, h = train_vneuro(
        game_object,
        players_to_train=(2,),
        strategy_x=random_opp2,
        strategy_o=strategy,
        number_of_games=ep_half_p1,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_half_p1 // 10),
        use_reward_shaping=True,
        drill_interval=50,
        phase_label="Phase1b-O",
    )
    _merge(h, episode_offset)
    episode_offset += ep_half_p1

    # ==================================================================
    #  Phase 2 — Self-play with periodic snapshots (alternating roles)
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 2: Self-play with snapshots  ({ep_p2} episodes)")
    print(f"{'='*60}")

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
        frozen.epsilon = 0.05

        # Alternate roles: even chunks as X, odd chunks as O
        if chunk_idx % 2 == 0:
            strategy, _, h = train_vneuro(
                game_object,
                players_to_train=(1,),
                strategy_x=strategy,
                strategy_o=frozen,
                number_of_games=chunk_size,
                train_steps_per_episode=train_steps_per_episode,
                log_interval=max(1, chunk_size // 5),
                use_reward_shaping=True,
                drill_interval=50,
                phase_label=f"Phase2-snap{chunk_idx+1}/{num_chunks}-X",
            )
        else:
            _, strategy, h = train_vneuro(
                game_object,
                players_to_train=(2,),
                strategy_x=frozen,
                strategy_o=strategy,
                number_of_games=chunk_size,
                train_steps_per_episode=train_steps_per_episode,
                log_interval=max(1, chunk_size // 5),
                use_reward_shaping=True,
                drill_interval=50,
                phase_label=f"Phase2-snap{chunk_idx+1}/{num_chunks}-O",
            )

        _merge(h, episode_offset)
        episode_offset += chunk_size
        print(f"  >> Snapshot {chunk_idx+1}/{num_chunks} updated "
              f"(role={'X' if chunk_idx % 2 == 0 else 'O'})")

    # ==================================================================
    #  Phase 3a — vs Heuristic as X
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 3a: vs Heuristic as X  ({ep_half_p3} episodes)")
    print(f"{'='*60}")

    strategy.set_learning_rate(1e-4)

    heuristic = _HeuristicStrategy(game_object)
    strategy, _, h = train_vneuro(
        game_object,
        players_to_train=(1,),
        strategy_x=strategy,
        strategy_o=heuristic,
        number_of_games=ep_half_p3,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_half_p3 // 10),
        use_reward_shaping=True,
        drill_interval=50,
        phase_label="Phase3a-X",
    )
    _merge(h, episode_offset)
    episode_offset += ep_half_p3

    # ==================================================================
    #  Phase 3b — vs Heuristic as O
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  PHASE 3b: vs Heuristic as O  ({ep_half_p3} episodes)")
    print(f"{'='*60}")

    heuristic2 = _HeuristicStrategy(game_object)
    _, strategy, h = train_vneuro(
        game_object,
        players_to_train=(2,),
        strategy_x=heuristic2,
        strategy_o=strategy,
        number_of_games=ep_half_p3,
        train_steps_per_episode=train_steps_per_episode,
        log_interval=max(1, ep_half_p3 // 10),
        use_reward_shaping=True,
        drill_interval=50,
        phase_label="Phase3b-O",
    )
    _merge(h, episode_offset)

    # ==================================================================
    #  Phase 4 — Tactical Drills
    # ==================================================================
    train_tactical_drills(
        game_object, strategy,
        n_drills=n_tactical_drills,
        train_steps_per_drill=2,
        log_interval=max(1, n_tactical_drills // 10),
    )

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
    """Run test games between the trained strategy and a random baseline."""
    random_strat = _RandomStrategy(game_object)

    if neural_is_player == 1:
        strategy_x, strategy_o = strategy_neural, random_strat
    else:
        strategy_x, strategy_o = random_strat, strategy_neural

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
    """Run test games between the trained strategy and the heuristic opponent."""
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
