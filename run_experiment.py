"""
run_experiment.py
=================
Main entry point for the Extended Tic-Tac-Toe RL experiment.

Board  : 5 × 5
Win    : 4 marks in a row (horizontal / vertical / diagonal)
Game   : Tictac_general(5, 5, 4, False) from board_games_fun.py

Strategy: DQN with CNN + Dueling architecture (Double DQN)

Workflow:
  1. Set up the game environment
  2. Run 3-phase curriculum training:
       Phase 1: vs Random      — basic tactics
       Phase 2: Self-play      — advanced strategies
       Phase 3: vs Heuristic   — tactical sharpening
  3. Evaluate against Random and Heuristic baselines
  4. Plot training curves and comparison charts
  5. Save model weights

Usage:
  python -m tictac_neuro.run_experiment                    # full curriculum (100k ep.)
  python -m tictac_neuro.run_experiment --episodes 50000   # shorter run
  python -m tictac_neuro.run_experiment --eval_only        # load & evaluate saved model
"""

import sys
import os
import argparse
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')          # non-interactive backend
import matplotlib.pyplot as plt

# Add parent dir so board_games_fun can be imported
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import board_games_fun as bfun
from tictac_neuro.neural_strategies import Strategy_VNeuro
from tictac_neuro.dqn_train import (
    train_curriculum,
    train_vneuro,
    evaluate_vs_random,
    evaluate_vs_heuristic,
    _RandomStrategy,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE       = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(_HERE, 'models')
RESULTS_DIR = os.path.join(_HERE, 'results')
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_DQN = os.path.join(MODELS_DIR, 'strategy_dqn_5x5.pt')


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_training_history(history: dict, save_dir: str):
    """Generate and save training plots: loss curve + win-rate curve."""
    eps    = history['episode']
    loss_x = history.get('loss_x', [])
    win_x  = history['win_x']
    win_o  = history['win_o']
    draw   = history['draw']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('DQN Curriculum Training  (5×5, 4-in-a-row)', fontsize=13)

    # Loss curve
    if loss_x:
        axes[0].plot(eps, loss_x, color='steelblue', linewidth=1.0,
                     alpha=0.7, label='Huber Loss')
        # Smoothed overlay
        if len(loss_x) > 10:
            kernel = np.ones(10) / 10
            smooth = np.convolve(loss_x, kernel, mode='valid')
            axes[0].plot(eps[:len(smooth)], smooth, color='navy',
                         linewidth=2, label='Smoothed')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

    # Win / loss / draw per window
    total_per_w = [w + l + d for w, l, d in zip(win_x, win_o, draw)]
    wr_x = [w / max(t, 1) * 100 for w, t in zip(win_x, total_per_w)]
    wr_o = [w / max(t, 1) * 100 for w, t in zip(win_o, total_per_w)]
    dr   = [d / max(t, 1) * 100 for d, t in zip(draw,  total_per_w)]

    axes[1].plot(eps, wr_x, label='X win %',  color='royalblue')
    axes[1].plot(eps, wr_o, label='O win %',  color='tomato')
    axes[1].plot(eps, dr,   label='Draw %',   color='goldenrod',
                 linestyle='--')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title('Win / Loss / Draw Rate (per log window)')
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fname = os.path.join(save_dir, 'training_DQN_curriculum.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f'[Plot] Saved -> {fname}')


def plot_final_comparison(results: dict, save_dir: str):
    """Bar chart comparing win / draw / loss rates vs different opponents."""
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
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(0, 100)
    ax.set_title('DQN Agent Evaluation  (2 000 games per opponent, 5×5)',
                 fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_evaluation.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f'[Plot] Saved -> {fname}')


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Extended Tic-Tac-Toe — DQN Curriculum Training')
    parser.add_argument('--episodes', type=int, default=100_000,
                        help='Total training episodes across all phases '
                             '(default: 100000)')
    parser.add_argument('--eval_only', action='store_true',
                        help='Skip training, load saved model and evaluate')
    parser.add_argument('--eval_games', type=int, default=2_000,
                        help='Number of evaluation games (default: 2000)')
    parser.add_argument('--drills', type=int, default=5_000,
                        help='Number of tactical drills in Phase 4 '
                             '(default: 5000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    args = parser.parse_args()
    set_seed(args.seed)

    # ---- Game environment ----
    print("=" * 60)
    print("  EXTENDED TIC-TAC-TOE")
    print("  Reinforcement Learning with Neural Approximation")
    print("  DQN: CNN + Dueling | Double DQN | Symmetry Augmentation")
    print("  Curriculum: Random -> Self-play -> Heuristic -> Drills")
    print("=" * 60)
    game = bfun.Tictac_general(5, 5, 4, False)
    print(f"  Board        : {game.num_of_rows}x{game.num_of_columns}")
    print(f"  Win condition: {game.num_of_stones} in a row")
    print(f"  State space  : ~3^25 = {3**25:,}")
    print(f"  Seed         : {args.seed}")
    print()

    eval_results = {}

    # ==================================================================
    #  Training
    # ==================================================================
    if args.eval_only:
        strat = Strategy_VNeuro(game)
        if os.path.exists(MODEL_DQN):
            strat.from_file(MODEL_DQN)
        else:
            print(f"[WARN] Model not found at {MODEL_DQN}. "
                  f"Run without --eval_only first.")
            return
    else:
        strat, history = train_curriculum(
            game_object=game,
            total_episodes=args.episodes,
            train_steps_per_episode=8,
            log_interval=max(1, args.episodes // 100),
            n_tactical_drills=args.drills,
        )
        strat.to_file(MODEL_DQN)
        plot_training_history(history, RESULTS_DIR)

    # ==================================================================
    #  Evaluation
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  EVALUATION  ({args.eval_games} games per opponent)")
    print(f"{'='*60}")

    # vs Random
    print(f"\n  DQN vs Random ...")
    res_rnd = evaluate_vs_random(
        game, strat, neural_is_player=1,
        number_of_games=args.eval_games)
    eval_results['DQN vs Random'] = res_rnd
    print(f"  Win={res_rnd['win_rate']*100:.1f}%  "
          f"Draw={res_rnd['draw_rate']*100:.1f}%  "
          f"Loss={res_rnd['loss_rate']*100:.1f}%")

    # vs Heuristic
    print(f"\n  DQN vs Heuristic ...")
    res_heur = evaluate_vs_heuristic(
        game, strat, neural_is_player=1,
        number_of_games=args.eval_games)
    eval_results['DQN vs Heuristic'] = res_heur
    print(f"  Win={res_heur['win_rate']*100:.1f}%  "
          f"Draw={res_heur['draw_rate']*100:.1f}%  "
          f"Loss={res_heur['loss_rate']*100:.1f}%")

    # Random baseline
    print(f"\n  Random vs Random (baseline) ...")
    rnd = _RandomStrategy(game)
    res_base = evaluate_vs_random(
        game, rnd, neural_is_player=1,
        number_of_games=args.eval_games)
    eval_results['Random baseline'] = res_base
    print(f"  Win={res_base['win_rate']*100:.1f}%  "
          f"Draw={res_base['draw_rate']*100:.1f}%  "
          f"Loss={res_base['loss_rate']*100:.1f}%")

    # ==================================================================
    #  Final comparison plot + summary
    # ==================================================================
    if eval_results:
        plot_final_comparison(eval_results, RESULTS_DIR)

    print(f"\n{'='*60}")
    print("  FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  {'Matchup':<25} {'Win%':>6} {'Draw%':>7} {'Loss%':>7}")
    print(f"  {'-'*47}")
    for name, r in eval_results.items():
        print(f"  {name:<25} "
              f"{r['win_rate']*100:6.1f} "
              f"{r['draw_rate']*100:7.1f} "
              f"{r['loss_rate']*100:7.1f}")
    print()
    print(f"  Model   : {MODEL_DQN}")
    print(f"  Results : {RESULTS_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
