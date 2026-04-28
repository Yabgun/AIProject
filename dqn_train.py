"""
dqn_train.py
============
Neural training loops for Extended Tic-Tac-Toe (5×5, 4-in-a-row).

Provides two training functions:
  train_vneuro(...)   — DQN training using Strategy_VNeuro
  train_policy(...)   — Policy Gradient training using Strategy_PolicyNeuro

Both functions mirror the structure of the existing board_game_train_Q() in
board_games.py, adapted to call neural network updates at each step.

Key training details (from Concept Report):
  - Bellman-based Q-target updates (VNeuro)
  - Experience Replay for stable learning (VNeuro)
  - Adam optimizer + MSE loss (both)
  - Benchmarking against random agent with win-rate tracking
"""

import sys
import os
import time
import numpy as np

# Allow importing from the parent PROJE directory
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import board_games_fun as bfun
from tictac_neuro.neural_strategies import Strategy_VNeuro, Strategy_PolicyNeuro


# ---------------------------------------------------------------------------
# Random-agent strategy (baseline opponent)
# ---------------------------------------------------------------------------

class _RandomStrategy:
    """Chooses a uniformly random valid action — used as the benchmark opponent."""
    def __init__(self, game_obj):
        self.game_obj = game_obj

    def choose_action(self, state, player):
        actions = self.game_obj.actions(state, player)
        if len(actions) == 0:
            return None, 0.0
        idx = np.random.randint(len(actions))
        return idx, 0.0

    def get_Qtable(self, state, player):
        return np.zeros(len(self.game_obj.actions(state, player)))

    def set_experience(self, *args, **kwargs):
        pass


def _reward_for_player(game_reward: float, player: int) -> float:
    """Convert the environment reward to the acting player's perspective."""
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
# DQN Training — Strategy_VNeuro
# ---------------------------------------------------------------------------

def train_vneuro(
    game_object,
    players_to_train=(1,),
    strategy_x=None,
    strategy_o=None,
    number_of_games: int = 50_000,
    train_steps_per_episode: int = 4,
    log_interval: int = 1_000,
) -> tuple:
    """
    Train one or both players using DQN (Strategy_VNeuro).

    Parameters
    ----------
    game_object        : e.g. Tictac_general(5, 5, 4, False)
    players_to_train   : tuple of player IDs to train (1=X, 2=O, or both)
    strategy_x / _o   : pre-existing strategy objects (None → create new)
    number_of_games    : total training episodes
    train_steps_per_episode : how many gradient steps per episode
    log_interval       : print progress every N episodes

    Returns
    -------
    strategy_x, strategy_o, history dict
    """
    if strategy_x is None:
        strategy_x = Strategy_VNeuro(game_object) if 1 in players_to_train \
                     else _RandomStrategy(game_object)
    if strategy_o is None:
        strategy_o = Strategy_VNeuro(game_object) if 2 in players_to_train \
                     else _RandomStrategy(game_object)

    history = {
        'episode'   : [],
        'loss_x'    : [],
        'loss_o'    : [],
        'win_x'     : [],
        'win_o'     : [],
        'draw'      : [],
        'epsilon_x' : [],
    }

    win_x = win_o = draw = 0
    t0 = time.time()

    for ep in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        done   = False
        step   = 0
        ep_loss_x = ep_loss_o = 0.0
        ep_steps  = 0
        pending = {1: None, 2: None}

        # ---- Episode rollout ----
        while not done:
            step    += 1
            actions  = game_object.actions(state, player)
            strategy = strategy_x if player == 1 else strategy_o
            opponent = 3 - player
            opponent_strategy = strategy_x if opponent == 1 else strategy_o

            # The current state is the player's next decision point, so any
            # previously delayed transition for this same player can now be closed.
            if player in players_to_train:
                _maybe_store_pending(strategy, pending[player], state, False, player)
                pending[player] = None

            action_idx, _ = strategy.choose_action(state, player)
            if action_idx is None:
                # No valid moves -> draw. The opponent's previous move reaches a
                # terminal state from its perspective because the game cannot continue.
                _maybe_store_pending(opponent_strategy, pending[opponent], state, True, opponent)
                pending[opponent] = None
                done = True
                reward = 0
                next_state = state
                draw += 1
                break

            next_state, reward = game_object.next_state_and_reward(
                player, state, actions[action_idx]
            )

            terminal = game_object.end_of_game(reward, step, next_state, action_idx)
            reward_actor = _reward_for_player(reward, player)
            reward_opponent = _reward_for_player(reward, opponent)

            if pending[opponent] is not None:
                pending[opponent]['reward'] += reward_opponent

            if player in players_to_train and isinstance(strategy, Strategy_VNeuro):
                pending[player] = {
                    'state': np.copy(state),
                    'action_idx': action_idx,
                    'reward': reward_actor,
                }

            if terminal:
                done = True
                if player in players_to_train:
                    _maybe_store_pending(strategy, pending[player], next_state, True, player)
                    pending[player] = None
                if opponent in players_to_train:
                    _maybe_store_pending(opponent_strategy, pending[opponent], next_state, True, opponent)
                    pending[opponent] = None
                if   reward ==  1: win_x += 1
                elif reward == -1: win_o += 1
                else:              draw  += 1

            state  = next_state
            player = 3 - player

        # ---- Gradient updates after episode ----
        for _ in range(train_steps_per_episode):
            if isinstance(strategy_x, Strategy_VNeuro) and 1 in players_to_train:
                ep_loss_x += strategy_x.train_step()
            if isinstance(strategy_o, Strategy_VNeuro) and 2 in players_to_train:
                ep_loss_o += strategy_o.train_step()
        ep_steps = train_steps_per_episode

        # ---- Logging ----
        if (ep + 1) % log_interval == 0:
            total = ep + 1
            eps_x = strategy_x.epsilon if isinstance(strategy_x, Strategy_VNeuro) else 0.0
            elapsed = time.time() - t0
            print(f"  ep={total:6d}/{number_of_games}  "
                  f"win_x={win_x:5d} win_o={win_o:5d} draw={draw:5d}  "
                  f"loss_x={ep_loss_x/max(ep_steps,1):.4f}  "
                  f"eps={eps_x:.4f}  "
                  f"t={elapsed:.1f}s")

            history['episode'].append(total)
            history['loss_x'].append(ep_loss_x / max(ep_steps, 1))
            history['loss_o'].append(ep_loss_o / max(ep_steps, 1))
            history['win_x'].append(win_x)
            history['win_o'].append(win_o)
            history['draw'].append(draw)
            history['epsilon_x'].append(eps_x)

            win_x = win_o = draw = 0   # reset window counters

    elapsed = time.time() - t0
    print(f"\n[VNeuro] Training done in {elapsed:.1f}s "
          f"({elapsed/number_of_games*1000:.2f} ms/episode)")
    return strategy_x, strategy_o, history


# ---------------------------------------------------------------------------
# Self-Play DQN Training — both players use Strategy_VNeuro
# ---------------------------------------------------------------------------

def train_vneuro_selfplay(
    game_object,
    number_of_games: int = 50_000,
    train_steps_per_episode: int = 4,
    log_interval: int = 1_000,
) -> tuple:
    """
    Self-play DQN: X (VNeuro) vs O (VNeuro).
    Both networks train simultaneously, each responding to the other.

    Key difference from train_vneuro:
      - O uses its own separate VNeuro network
      - O's reward is NEGATED (game rewards are from X's perspective:
        +1 = X wins = bad for O, -1 = O wins = good for O)
      - Both networks update each episode

    Returns strategy_x, strategy_o, history dict
    """
    strategy_x = Strategy_VNeuro(game_object)
    strategy_o = Strategy_VNeuro(game_object)

    # O can start with slightly higher epsilon to explore more initially
    strategy_o.epsilon = 1.0

    history = {
        'episode'   : [],
        'loss_x'    : [],
        'loss_o'    : [],
        'win_x'     : [],
        'win_o'     : [],
        'draw'      : [],
        'epsilon_x' : [],
    }

    win_x = win_o = draw = 0
    t0 = time.time()

    for ep in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        done   = False
        step   = 0
        ep_loss_x = ep_loss_o = 0.0
        pending = {1: None, 2: None}

        while not done:
            step    += 1
            actions  = game_object.actions(state, player)
            strategy = strategy_x if player == 1 else strategy_o
            opponent = 3 - player
            opponent_strategy = strategy_x if opponent == 1 else strategy_o

            _maybe_store_pending(strategy, pending[player], state, False, player)
            pending[player] = None

            action_idx, _ = strategy.choose_action(state, player)
            if action_idx is None:
                _maybe_store_pending(opponent_strategy, pending[opponent], state, True, opponent)
                pending[opponent] = None
                done = True
                reward = 0
                next_state = state
                draw += 1
                break

            next_state, reward = game_object.next_state_and_reward(
                player, state, actions[action_idx]
            )
            terminal = game_object.end_of_game(reward, step, next_state, action_idx)

            reward_actor = _reward_for_player(reward, player)
            reward_opponent = _reward_for_player(reward, opponent)

            if pending[opponent] is not None:
                pending[opponent]['reward'] += reward_opponent

            pending[player] = {
                'state': np.copy(state),
                'action_idx': action_idx,
                'reward': reward_actor,
            }

            if terminal:
                done = True
                _maybe_store_pending(strategy, pending[player], next_state, True, player)
                pending[player] = None
                _maybe_store_pending(opponent_strategy, pending[opponent], next_state, True, opponent)
                pending[opponent] = None
                if   reward ==  1: win_x += 1
                elif reward == -1: win_o += 1
                else:              draw  += 1

            state  = next_state
            player = 3 - player

        # Gradient updates
        for _ in range(train_steps_per_episode):
            ep_loss_x += strategy_x.train_step()
            ep_loss_o += strategy_o.train_step()

        if (ep + 1) % log_interval == 0:
            total   = ep + 1
            eps_x   = strategy_x.epsilon
            elapsed = time.time() - t0
            print(f"  ep={total:6d}/{number_of_games}  "
                  f"win_x={win_x:5d} win_o={win_o:5d} draw={draw:5d}  "
                  f"loss_x={ep_loss_x/train_steps_per_episode:.4f}  "
                  f"loss_o={ep_loss_o/train_steps_per_episode:.4f}  "
                  f"eps={eps_x:.4f}  t={elapsed:.1f}s")

            history['episode'].append(total)
            history['loss_x'].append(ep_loss_x / train_steps_per_episode)
            history['loss_o'].append(ep_loss_o / train_steps_per_episode)
            history['win_x'].append(win_x)
            history['win_o'].append(win_o)
            history['draw'].append(draw)
            history['epsilon_x'].append(eps_x)

            win_x = win_o = draw = 0

    elapsed = time.time() - t0
    print(f"\n[SelfPlay] Training done in {elapsed:.1f}s "
          f"({elapsed/number_of_games*1000:.2f} ms/episode)")
    return strategy_x, strategy_o, history


# ---------------------------------------------------------------------------
# Policy Gradient Training — Strategy_PolicyNeuro
# ---------------------------------------------------------------------------

def train_policy(
    game_object,
    players_to_train=(1,),
    strategy_x=None,
    strategy_o=None,
    number_of_games: int = 50_000,
    log_interval: int = 1_000,
) -> tuple:
    """
    Train using REINFORCE (Policy Gradient) via Strategy_PolicyNeuro.

    Same interface as train_vneuro.
    Returns strategy_x, strategy_o, history dict.
    """
    if strategy_x is None:
        strategy_x = Strategy_PolicyNeuro(game_object) if 1 in players_to_train \
                     else _RandomStrategy(game_object)
    if strategy_o is None:
        strategy_o = Strategy_PolicyNeuro(game_object) if 2 in players_to_train \
                     else _RandomStrategy(game_object)

    history = {
        'episode' : [],
        'loss_x'  : [],
        'win_x'   : [],
        'win_o'   : [],
        'draw'    : [],
    }

    win_x = win_o = draw = 0
    t0 = time.time()

    for ep in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        done   = False
        step   = 0

        # Store (log_prob, entropy, reward) per player for this episode
        traj_x = []
        traj_o = []

        while not done:
            step    += 1
            actions  = game_object.actions(state, player)
            strategy = strategy_x if player == 1 else strategy_o

            if isinstance(strategy, Strategy_PolicyNeuro) and player in players_to_train:
                action_idx, log_prob, entropy = strategy.choose_action_train(state, player)
            else:
                action_idx, _ = strategy.choose_action(state, player)
                log_prob = entropy = None

            if action_idx is None:
                done = True
                reward = 0
                next_state = state
                break

            next_state, reward = game_object.next_state_and_reward(
                player, state, actions[action_idx]
            )
            terminal = game_object.end_of_game(reward, step, next_state, action_idx)

            if player == 1 and log_prob is not None:
                traj_x.append((log_prob, entropy, reward))
            elif player == 2 and log_prob is not None:
                traj_o.append((log_prob, entropy, -reward))

            if terminal:
                done = True
                if   reward ==  1: win_x += 1
                elif reward == -1: win_o += 1
                else:              draw  += 1

            state  = next_state
            player = 3 - player

        # Push trajectories and update
        ep_loss_x = 0.0
        if isinstance(strategy_x, Strategy_PolicyNeuro) and 1 in players_to_train:
            for item in traj_x:
                strategy_x.push_transition(*item)
            ep_loss_x = strategy_x.finish_episode()

        if isinstance(strategy_o, Strategy_PolicyNeuro) and 2 in players_to_train:
            for item in traj_o:
                strategy_o.push_transition(*item)
            strategy_o.finish_episode()

        if (ep + 1) % log_interval == 0:
            elapsed = time.time() - t0
            print(f"  ep={ep+1:6d}/{number_of_games}  "
                  f"win_x={win_x:5d} win_o={win_o:5d} draw={draw:5d}  "
                  f"loss_x={ep_loss_x:.4f}  t={elapsed:.1f}s")

            history['episode'].append(ep + 1)
            history['loss_x'].append(ep_loss_x)
            history['win_x'].append(win_x)
            history['win_o'].append(win_o)
            history['draw'].append(draw)

            win_x = win_o = draw = 0

    elapsed = time.time() - t0
    print(f"\n[PolicyNeuro] Training done in {elapsed:.1f}s "
          f"({elapsed/number_of_games*1000:.2f} ms/episode)")
    return strategy_x, strategy_o, history


# ---------------------------------------------------------------------------
# Evaluation helper — neural strategy vs random agent
# ---------------------------------------------------------------------------

def evaluate_vs_random(
    game_object,
    strategy_neural,
    neural_is_player: int = 1,
    number_of_games: int = 1_000,
) -> dict:
    """
    Run `number_of_games` test games between the trained neural strategy
    (playing as `neural_is_player`) and a random baseline.

    Returns dict with win_rate, loss_rate, draw_rate.
    """
    random_strat = _RandomStrategy(game_object)

    if neural_is_player == 1:
        strategy_x = strategy_neural
        strategy_o = random_strat
    else:
        strategy_x = random_strat
        strategy_o = strategy_neural

    # Temporarily disable exploration
    saved_eps = None
    if isinstance(strategy_neural, Strategy_VNeuro):
        saved_eps        = strategy_neural.epsilon
        strategy_neural.epsilon = 0.0    # pure greedy for evaluation

    wins = losses = draws = 0

    for _ in range(number_of_games):
        state  = game_object.initial_state()
        player = 1
        step   = 0
        done   = False

        while not done:
            step   += 1
            actions = game_object.actions(state, player)
            strat   = strategy_x if player == 1 else strategy_o
            idx, _  = strat.choose_action(state, player)
            if idx is None:
                done = True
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
        'wins'      : wins,
        'losses'    : losses,
        'draws'     : draws,
        'win_rate'  : wins   / total,
        'loss_rate' : losses / total,
        'draw_rate' : draws  / total,
    }
