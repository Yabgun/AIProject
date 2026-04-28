"""
run_experiment.py
=================
Main entry point for the Extended Tic-Tac-Toe RL experiment.

Board  : 5 × 5  (matches the board image from the concept report)
Win    : 4 marks in a row (horizontal / vertical / diagonal)
Game   : Tictac_general(5, 5, 4, False) from board_games_fun.py

Workflow:
  1. Set up the game environment
  2. Train Strategy_VNeuro  (DQN)  — player X vs random player O
  3. Train Strategy_PolicyNeuro (REINFORCE) — player X vs random player O
  4. Evaluate both agents against a random baseline (1 000 games each)
  5. Plot and save:
       • Loss curves during training
       • Win / loss / draw rates over training
       • Final win-rate bar chart comparing VNeuro vs PolicyNeuro vs Random
  6. Save model weights to models/

Usage:
  python run_experiment.py                     # full run (50 000 ep. each)
  python run_experiment.py --episodes 5000     # quick smoke-test
  python run_experiment.py --algo dqn          # only DQN
  python run_experiment.py --algo policy       # only Policy Gradient
  python run_experiment.py --eval_only         # skip training, load & eval
"""

import sys
import os
import argparse
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')          # non-interactive backend — safe for any environment
import matplotlib.pyplot as plt

# Add parent dir so board_games_fun can be imported
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import board_games_fun as bfun
from tictac_neuro.neural_strategies import Strategy_VNeuro, Strategy_PolicyNeuro
from tictac_neuro.dqn_train import (
    train_vneuro,
    train_vneuro_selfplay,
    train_policy,
    evaluate_vs_random,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR   = os.path.join(_HERE, 'models')
RESULTS_DIR  = os.path.join(_HERE, 'results')
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_VNEURO = os.path.join(MODELS_DIR, 'strategy_vneuro_5x5.pt')
MODEL_POLICY = os.path.join(MODELS_DIR, 'strategy_policy_5x5.pt')
MODEL_SELFPLAY_X = os.path.join(MODELS_DIR, 'strategy_selfplay_x_5x5.pt')
MODEL_SELFPLAY_O = os.path.join(MODELS_DIR, 'strategy_selfplay_o_5x5.pt')


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _smooth(values, window=10):
    """Simple moving average for smoother curves."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_training_history(history: dict, label: str, save_dir: str):
    """
    Generate and save training plots:
      • Loss curve
      • Win / loss / draw counts per log window
    """
    eps     = history['episode']
    loss_x  = history.get('loss_x', [])
    win_x   = history['win_x']
    win_o   = history['win_o']
    draw    = history['draw']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Training History - {label}  (5x5, 4-in-a-row)', fontsize=13)

    # Loss curve
    if loss_x:
        axes[0].plot(eps, loss_x, color='steelblue', linewidth=1.5, label='Loss (X)')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('MSE Loss' if 'VNeuro' in label else 'PG Loss')
        axes[0].set_title('Training Loss')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

    # Win / loss / draw per window
    total_per_window = [w + l + d for w, l, d in zip(win_x, win_o, draw)]
    wr_x = [w / max(t, 1) * 100 for w, t in zip(win_x, total_per_window)]
    wr_o = [w / max(t, 1) * 100 for w, t in zip(win_o, total_per_window)]
    dr   = [d / max(t, 1) * 100 for d, t in zip(draw,  total_per_window)]

    axes[1].plot(eps, wr_x, label='X win %',  color='royalblue')
    axes[1].plot(eps, wr_o, label='O win %',  color='tomato')
    axes[1].plot(eps, dr,   label='Draw %',   color='goldenrod', linestyle='--')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title('Win / Loss / Draw Rate (per log window)')
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fname = os.path.join(save_dir, f'training_{label.replace(" ", "_")}.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f'[Plot] Saved -> {fname}')


def plot_final_comparison(results: dict, save_dir: str):
    """
    Bar chart comparing win / draw / loss rates for all evaluated agents.
    `results` is a dict: agent_name → {win_rate, draw_rate, loss_rate}
    """
    names  = list(results.keys())
    wins   = [results[n]['win_rate']  * 100 for n in names]
    draws  = [results[n]['draw_rate'] * 100 for n in names]
    losses = [results[n]['loss_rate'] * 100 for n in names]

    x = np.arange(len(names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, wins,   width=w, label='Win %',  color='royalblue')
    ax.bar(x,     draws,  width=w, label='Draw %', color='goldenrod')
    ax.bar(x + w, losses, width=w, label='Loss %', color='tomato')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Agent Comparison vs Random Opponent  (1 000 games, 5×5 board)', fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_vs_random.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f'[Plot] Saved -> {fname}')


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Extended Tic-Tac-Toe RL Experiment')
    parser.add_argument('--episodes',  type=int, default=50_000,
                        help='Number of training episodes per algorithm (default: 50000)')
    parser.add_argument('--algo',      choices=['dqn', 'policy', 'both'], default='both',
                        help='Which algorithm to train (default: both)')
    parser.add_argument('--selfplay', action='store_true',
                        help='Train an additional DQN self-play model and save both sides')
    parser.add_argument('--eval_only', action='store_true',
                        help='Skip training, load saved models and evaluate')
    parser.add_argument('--eval_games', type=int, default=1_000,
                        help='Number of evaluation games (default: 1000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible experiments (default: 42)')
    args = parser.parse_args()
    set_seed(args.seed)

    # ---- Game environment - 5x5 board, 4 in a row to win ----
    print("=" * 60)
    print("  Extended Tic-Tac-Toe - 5x5 board, win: 4 in a row")
    print("  Reinforcement Learning with Neural Approximation")
    print("=" * 60)
    game = bfun.Tictac_general(5, 5, 4, False)
    print(f"  Board size : {game.num_of_rows} x {game.num_of_columns}")
    print(f"  Win stones : {game.num_of_stones}")
    print(f"  State space: ~3^25 = {3**25:,} (too large for Q-table -> need NN)")
    print(f"  Seed       : {args.seed}")
    print()

    eval_results = {}
    run_dqn    = (args.algo in ('dqn',    'both'))
    run_policy = (args.algo in ('policy', 'both'))

    # ================================================================
    #  DQN (Strategy_VNeuro)
    # ================================================================
    if run_dqn:
        strat_v = Strategy_VNeuro(game)

        if args.eval_only:
            if os.path.exists(MODEL_VNEURO):
                strat_v.from_file(MODEL_VNEURO)
            else:
                print(f"[WARN] Model not found at {MODEL_VNEURO}. Run without --eval_only first.")
        else:
            print(f"\n{'-'*60}")
            print(f"  Training Strategy_VNeuro (DQN) - {args.episodes} episodes")
            print(f"{'-'*60}")
            strat_v, _, hist_v = train_vneuro(
                game_object       = game,
                players_to_train  = (1,),         # train X; O is random
                strategy_x        = strat_v,
                number_of_games   = args.episodes,
                log_interval      = max(1, args.episodes // 50),
            )
            strat_v.to_file(MODEL_VNEURO)
            plot_training_history(hist_v, 'VNeuro DQN', RESULTS_DIR)

        # Evaluate
        print(f"\n  Evaluating DQN agent ({args.eval_games} games vs random) ...")
        res_v = evaluate_vs_random(game, strat_v, neural_is_player=1,
                                   number_of_games=args.eval_games)
        eval_results['DQN (VNeuro)'] = res_v
        print(f"  Win={res_v['win_rate']*100:.1f}%  "
              f"Draw={res_v['draw_rate']*100:.1f}%  "
              f"Loss={res_v['loss_rate']*100:.1f}%")

    # ================================================================
    #  Policy Gradient (Strategy_PolicyNeuro)
    # ================================================================
    if run_policy:
        strat_p = Strategy_PolicyNeuro(game)

        if args.eval_only:
            if os.path.exists(MODEL_POLICY):
                strat_p.from_file(MODEL_POLICY)
            else:
                print(f"[WARN] Model not found at {MODEL_POLICY}.")
        else:
            print(f"\n{'-'*60}")
            print(f"  Training Strategy_PolicyNeuro (REINFORCE) - {args.episodes} episodes")
            print(f"{'-'*60}")
            strat_p, _, hist_p = train_policy(
                game_object      = game,
                players_to_train = (1,),
                strategy_x       = strat_p,
                number_of_games  = args.episodes,
                log_interval     = max(1, args.episodes // 50),
            )
            strat_p.to_file(MODEL_POLICY)
            plot_training_history(hist_p, 'PolicyNeuro REINFORCE', RESULTS_DIR)

        # Evaluate
        print(f"\n  Evaluating PolicyNeuro agent ({args.eval_games} games vs random) ...")
        res_p = evaluate_vs_random(game, strat_p, neural_is_player=1,
                                   number_of_games=args.eval_games)
        eval_results['PolicyGrad (REINFORCE)'] = res_p
        print(f"  Win={res_p['win_rate']*100:.1f}%  "
              f"Draw={res_p['draw_rate']*100:.1f}%  "
              f"Loss={res_p['loss_rate']*100:.1f}%")

    # ================================================================
    #  Self-Play DQN
    # ================================================================
    if args.selfplay:
        if args.eval_only:
            if os.path.exists(MODEL_SELFPLAY_X) and os.path.exists(MODEL_SELFPLAY_O):
                strat_sp_x = Strategy_VNeuro(game)
                strat_sp_o = Strategy_VNeuro(game)
                strat_sp_x.from_file(MODEL_SELFPLAY_X)
                strat_sp_o.from_file(MODEL_SELFPLAY_O)
            else:
                print("[WARN] Self-play models were not found. Run without --eval_only first.")
                strat_sp_x = strat_sp_o = None
        else:
            print(f"\n{'-'*60}")
            print(f"  Training Self-Play DQN - {args.episodes} episodes")
            print(f"{'-'*60}")
            strat_sp_x, strat_sp_o, hist_sp = train_vneuro_selfplay(
                game_object=game,
                number_of_games=args.episodes,
                log_interval=max(1, args.episodes // 50),
            )
            strat_sp_x.to_file(MODEL_SELFPLAY_X)
            strat_sp_o.to_file(MODEL_SELFPLAY_O)
            plot_training_history(hist_sp, 'VNeuro SelfPlay', RESULTS_DIR)

        if strat_sp_x is not None:
            print(f"\n  Evaluating Self-Play DQN agent ({args.eval_games} games vs random) ...")
            res_sp = evaluate_vs_random(game, strat_sp_x, neural_is_player=1,
                                        number_of_games=args.eval_games)
            eval_results['DQN (SelfPlay-X)'] = res_sp
            print(f"  Win={res_sp['win_rate']*100:.1f}%  "
                  f"Draw={res_sp['draw_rate']*100:.1f}%  "
                  f"Loss={res_sp['loss_rate']*100:.1f}%")

    # ================================================================
    #  Random vs Random baseline
    # ================================================================
    from tictac_neuro.dqn_train import _RandomStrategy
    rnd = _RandomStrategy(game)
    print(f"\n  Evaluating Random baseline ({args.eval_games} games) ...")
    res_rnd = evaluate_vs_random(game, rnd, neural_is_player=1,
                                  number_of_games=args.eval_games)
    eval_results['Random (baseline)'] = res_rnd
    print(f"  Win={res_rnd['win_rate']*100:.1f}%  "
          f"Draw={res_rnd['draw_rate']*100:.1f}%  "
          f"Loss={res_rnd['loss_rate']*100:.1f}%")

    # ================================================================
    #  Final comparison plot
    # ================================================================
    if eval_results:
        plot_final_comparison(eval_results, RESULTS_DIR)

    # ================================================================
    #  Summary table
    # ================================================================
    print(f"\n{'='*60}")
    print("  FINAL RESULTS  (vs random opponent, as player X)")
    print(f"{'='*60}")
    print(f"  {'Agent':<25} {'Win%':>6} {'Draw%':>7} {'Loss%':>7}")
    print(f"  {'-'*47}")
    for name, r in eval_results.items():
        print(f"  {name:<25} {r['win_rate']*100:6.1f} {r['draw_rate']*100:7.1f} {r['loss_rate']*100:7.1f}")
    print()
    print(f"  Results saved to : {RESULTS_DIR}")
    print(f"  Models saved to  : {MODELS_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
