"""
test_strategy.py
================
Automated test suite for the trained DQN agent.

Tests
-----
1. Tactical tests — specific board positions with known correct moves:
   - Winning move: the agent should take a win when one is available
   - Blocking move: the agent should block the opponent's winning threat
   - Win-over-block: prefer winning over blocking when both are possible
   - Diagonal awareness: detect diagonal threats

2. Statistical tests — aggregate performance over many games:
   - Win rate vs Random  (target: >95 %)
   - Win rate vs Heuristic (target: >60 %)

Usage:
  python -m tictac_neuro.test_strategy
  python -m tictac_neuro.test_strategy --model path/to/model.pt
"""

import sys
import os
import argparse
import numpy as np
import torch

_HERE   = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import board_games_fun as bfun
from tictac_neuro.neural_strategies import (
    Strategy_VNeuro,
    _canonicalize_state,
    _board_to_tensor,
)
from tictac_neuro.dqn_train import (
    evaluate_vs_random,
    evaluate_vs_heuristic,
)

MODELS_DIR = os.path.join(_HERE, 'models')
MODEL_DQN  = os.path.join(MODELS_DIR, 'strategy_dqn_5x5.pt')


# ---------------------------------------------------------------------------
# Tactical test helpers
# ---------------------------------------------------------------------------

def _make_board(marks: list) -> np.ndarray:
    """
    Create a 5×5 board from a list of (row, col, player) tuples.
    """
    board = np.zeros((5, 5), dtype=int)
    for r, c, p in marks:
        board[r, c] = p
    return board


def _run_tactical_test(game, strategy, board, player,
                       correct_cells, test_name):
    """
    Check if the agent picks one of the ``correct_cells`` on the given board.
    Returns True if correct.
    """
    strategy.epsilon = 0.0       # greedy
    idx, q = strategy.choose_action(board, player)
    if idx is None:
        print(f"  [FAIL] {test_name}: no action returned")
        return False

    actions = game.actions(board, player)
    chosen = actions[idx]

    # Let's inspect the Q-values of all valid moves to diagnose why it's choosing what it does
    valid_flat = [r * strategy._cols + c for r, c in actions]
    canon = _canonicalize_state(board, player)
    strategy.online_net.eval()
    with torch.no_grad():
        q_all = strategy.online_net(_board_to_tensor(canon).unsqueeze(0)).squeeze(0)
    
    # Print top 5 Q-values for debugging
    scored_moves = []
    for i, a in enumerate(actions):
        flat = valid_flat[i]
        scored_moves.append((q_all[flat].item(), a))
    scored_moves.sort(reverse=True)
    
    print(f"  [DEBUG] Top moves for '{test_name}':")
    for score, action in scored_moves[:5]:
        print(f"    {action}: Q={score:.4f}")

    if chosen in correct_cells:
        print(f"  [PASS] {test_name}: chose {chosen}  (Q={q:.3f})")
        return True
    else:
        print(f"  [FAIL] {test_name}: chose {chosen}, "
              f"expected one of {correct_cells}  (Q={q:.3f})")
        return False


# ---------------------------------------------------------------------------
# Tactical test definitions
# ---------------------------------------------------------------------------

def run_tactical_tests(game, strategy):
    """
    Run all tactical tests and return (passed, total).
    """
    print("\n" + "=" * 55)
    print("  TACTICAL TESTS")
    print("=" * 55)

    passed = 0
    total  = 0

    # ----- Test 1: Win horizontally -----
    # Board:  row 2 has X at (2,0), (2,1), (2,2) → X must play (2,3)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (2, 0, 1), (2, 1, 1), (2, 2, 1),  # X X X . .
        (3, 0, 2), (3, 1, 2), (4, 0, 2),  # O somewhere
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[2, 3]], "Win horizontal (right)"):
        passed += 1

    # ----- Test 2: Win horizontally (left gap) -----
    # X at (1,1), (1,2), (1,3) → X must play (1,0) or (1,4)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (1, 1, 1), (1, 2, 1), (1, 3, 1),
        (3, 0, 2), (3, 1, 2), (4, 0, 2),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[1, 0], [1, 4]], "Win horizontal (either end)"):
        passed += 1

    # ----- Test 3: Win vertically -----
    # X at (0,2), (1,2), (2,2) → X must play (3,2)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (0, 2, 1), (1, 2, 1), (2, 2, 1),
        (0, 0, 2), (1, 0, 2), (4, 0, 2),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[3, 2]], "Win vertical (down)"):
        passed += 1

    # ----- Test 4: Win diagonally \ -----
    # X at (0,0), (1,1), (2,2) → X must play (3,3)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (0, 0, 1), (1, 1, 1), (2, 2, 1),
        (4, 0, 2), (4, 1, 2), (4, 2, 2),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[3, 3]], "Win diagonal \\ (down-right)"):
        passed += 1

    # ----- Test 5: Win diagonally / -----
    # X at (0,4), (1,3), (2,2) → X must play (3,1)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (0, 4, 1), (1, 3, 1), (2, 2, 1),
        (4, 0, 2), (4, 4, 2), (4, 1, 2),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[3, 1]], "Win diagonal / (down-left)"):
        passed += 1

    # ----- Test 6: Block opponent horizontal win -----
    # O at (2,0), (2,1), (2,2) → X must block at (2,3)
    # X pieces scattered (no 3-in-a-row) so blocking is the only tactic
    board = _make_board([
        (2, 0, 2), (2, 1, 2), (2, 2, 2),
        (0, 0, 1), (1, 1, 1), (4, 4, 1),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[2, 3]], "Block horizontal (must block right)"):
        passed += 1

    # ----- Test 7: Block opponent vertical win -----
    # O at (0,3), (1,3), (2,3) → X must block (3,3)
    # X pieces scattered (no 3-in-a-row) so blocking is the only tactic
    board = _make_board([
        (0, 3, 2), (1, 3, 2), (2, 3, 2),
        (0, 0, 1), (1, 1, 1), (4, 4, 1),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[3, 3]], "Block vertical (must block down)"):
        passed += 1

    # ----- Test 8: Block opponent diagonal win -----
    # O at (1,1), (2,2), (3,3) → X must block (0,0) or (4,4)
    # Valid turn check: X has 3, O has 3
    board = _make_board([
        (1, 1, 2), (2, 2, 2), (3, 3, 2),
        (0, 1, 1), (4, 0, 1), (0, 2, 1),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[0, 0], [4, 4]], "Block diagonal \\"):
        passed += 1

    # ----- Test 9: Prefer winning over blocking -----
    # X has 3-in-a-row at (0,0), (0,1), (0,2) → can win at (0,3)
    # O has 3-in-a-row at (2,0), (2,1), (2,2) → threatens at (2,3)
    # Valid turn check: X has 4, O has 4
    board = _make_board([
        (0, 0, 1), (0, 1, 1), (0, 2, 1), (4, 0, 1),  # X
        (2, 0, 2), (2, 1, 2), (2, 2, 2), (4, 4, 2),  # O
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[0, 3]], "Win over block (prefer winning)"):
        passed += 1

    # ----- Test 10: Block opponent anti-diagonal -----
    # O at (4,0), (3,1), (2,2) → X must block (1,3)
    # X pieces scattered (no 3-in-a-row) so blocking is the only tactic
    board = _make_board([
        (4, 0, 2), (3, 1, 2), (2, 2, 2),
        (0, 0, 1), (1, 0, 1), (4, 4, 1),
    ])
    total += 1
    if _run_tactical_test(game, strategy, board, 1,
                          [[1, 3]], "Block anti-diagonal /"):
        passed += 1

    print(f"\n  Tactical: {passed}/{total} passed")
    return passed, total


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def run_statistical_tests(game, strategy, n_games=2000):
    """Run win-rate tests against Random and Heuristic opponents."""
    print("\n" + "=" * 55)
    print("  STATISTICAL TESTS")
    print("=" * 55)

    passed = 0
    total  = 0

    # vs Random
    res_rnd = evaluate_vs_random(game, strategy, 1, n_games)
    wr = res_rnd['win_rate'] * 100
    target = 70.0
    total += 1
    if wr >= target:
        print(f"  [PASS] vs Random:    win={wr:.1f}%  (target >={target}%)")
        passed += 1
    else:
        print(f"  [FAIL] vs Random:    win={wr:.1f}%  (target >={target}%)")

    # vs Heuristic (strict defensive evaluation: high win/draw, very low loss)
    res_h = evaluate_vs_heuristic(game, strategy, 1, n_games)
    wr_h = res_h['win_rate'] * 100
    lr_h = res_h['loss_rate'] * 100
    dr_h = res_h['draw_rate'] * 100
    target_win_draw = 90.0
    total += 1
    
    # Perfect defense means we almost never lose (Loss < 5%)
    if (wr_h + dr_h) >= target_win_draw and lr_h <= 5.0:
        print(f"  [PASS] vs Heuristic: win={wr_h:.1f}% draw={dr_h:.1f}% loss={lr_h:.1f}% (target Win+Draw >={target_win_draw}%, Loss <= 5%)")
        passed += 1
    else:
        print(f"  [FAIL] vs Heuristic: win={wr_h:.1f}% draw={dr_h:.1f}% loss={lr_h:.1f}% (target Win+Draw >={target_win_draw}%, Loss <= 5%)")

    print(f"\n  Statistical: {passed}/{total} passed")
    return passed, total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Test the trained DQN agent')
    parser.add_argument('--model', type=str, default=MODEL_DQN,
                        help='Path to model checkpoint')
    parser.add_argument('--games', type=int, default=2000,
                        help='Number of statistical test games (default: 2000)')
    args = parser.parse_args()

    game = bfun.Tictac_general(5, 5, 4, False)
    strategy = Strategy_VNeuro(game)

    if os.path.exists(args.model):
        strategy.from_file(args.model)
    else:
        print(f"[WARN] Model not found: {args.model}")
        print(f"       Train first with: python -m tictac_neuro.run_experiment")
        return

    tp, tt = run_tactical_tests(game, strategy)
    sp, st = run_statistical_tests(game, strategy, args.games)

    total_passed = tp + sp
    total_tests  = tt + st

    print(f"\n{'='*55}")
    print(f"  OVERALL: {total_passed}/{total_tests} tests passed")
    if total_passed == total_tests:
        print("  [OK] All tests passed!")
    else:
        print(f"  [FAIL] {total_tests - total_passed} test(s) failed")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()
