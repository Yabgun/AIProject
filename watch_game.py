"""
watch_game.py
=============
Watch visually or play against the trained DQN agent.

Usage:
  python -m tictac_neuro.watch_game              # Watch DQN vs Random
  python -m tictac_neuro.watch_game --mode human  # You (O) vs DQN (X)
  python -m tictac_neuro.watch_game --speed 0.5   # waiting time between moves
"""

import sys
import os
import argparse
import time
import numpy as np

# --- path setup ---
_HERE   = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import pygame as pg
from pygame.locals import QUIT, KEYDOWN, K_BACKSPACE, MOUSEBUTTONDOWN

import board_games_fun as bfun
import board_graphical_interface as bgra
from tictac_neuro.neural_strategies import Strategy_VNeuro

# Model file
MODELS_DIR = os.path.join(_HERE, 'models')
MODEL_DQN  = os.path.join(MODELS_DIR, 'strategy_dqn_5x5.pt')


class _RandomStrategy:
    def __init__(self, game_obj):
        self.game_obj = game_obj
    def choose_action(self, state, player):
        actions = self.game_obj.actions(state, player)
        if not actions:
            return None, 0.0
        return np.random.randint(len(actions)), 0.0


def run_ai_vs_random(game, strategy, interface, speed):
    """Watch DQN agent play against Random visually."""
    random_strat = _RandomStrategy(game)

    # Disable exploration for visual evaluation
    if isinstance(strategy, Strategy_VNeuro):
        strategy.epsilon = 0.0

    game_count = 0
    running = True

    while running:
        game_count += 1
        state  = game.initial_state()
        player = 1
        step   = 0
        done   = False
        winner = None

        interface.graphical_board_initiating()
        interface.draw_status(player, None,
                              f"Game {game_count} | X=DQN  O=Random | Speed={speed}s")

        while not done:
            for event in pg.event.get():
                if event.type == QUIT:
                    pg.quit(); sys.exit()
                if event.type == KEYDOWN and event.key == K_BACKSPACE:
                    running = False; done = True; break
            if not running:
                break

            step += 1
            actions  = game.actions(state, player)
            strat    = strategy if player == 1 else random_strat
            idx, _   = strat.choose_action(state, player)
            if idx is None:
                done = True; break

            state, reward = game.next_state_and_reward(player, state, actions[idx])
            interface.drawXO(actions[idx][0], actions[idx][1], player)

            if game.end_of_game(reward, step, state, idx):
                done = True
                if   reward ==  1: winner = 1
                elif reward == -1: winner = 2
                else:              winner = 0
                interface.draw_end_of_game(state, player, winner)

            who_next = 3 - player
            interface.draw_status(who_next, winner,
                f"Game {game_count} | X=DQN  O=Random | ESC/BSP=exit")
            pg.display.update()

            time.sleep(speed)
            player = 3 - player

        if running:
            time.sleep(1.5)


def run_human_vs_ai(game, strategy, interface):
    """Play against DQN agent (X) as human (O)."""
    if isinstance(strategy, Strategy_VNeuro):
        strategy.epsilon = 0.0

    human_player = 2
    ai_player    = 1

    running = True
    game_count = 0

    while running:
        game_count += 1
        state  = game.initial_state()
        player = 1
        step   = 0
        done   = False
        winner = None

        interface.graphical_board_initiating()
        interface.draw_status(player, None,
                              f"Game {game_count} | X=DQN  O=YOU | Click to play")

        while not done:
            for event in pg.event.get():
                if event.type == QUIT:
                    pg.quit(); sys.exit()

            step    += 1
            actions  = game.actions(state, player)

            if player == ai_player:
                time.sleep(0.4)
                idx, _ = strategy.choose_action(state, player)
                if idx is None:
                    done = True; break
                state, reward = game.next_state_and_reward(
                    player, state, actions[idx])
                interface.drawXO(actions[idx][0], actions[idx][1], player)

            else:
                interface.draw_status(player, None,
                    f"Game {game_count} | YOUR TURN (O) - click on board")
                chosen = False
                while not chosen:
                    for event in pg.event.get():
                        if event.type == QUIT:
                            pg.quit(); sys.exit()
                        if event.type == MOUSEBUTTONDOWN:
                            row, col = interface.user_click()
                            if row is not None and col is not None \
                                    and [row, col] in actions:
                                for i, a in enumerate(actions):
                                    if a == [row, col]:
                                        idx = i; break
                                state, reward = game.next_state_and_reward(
                                    player, state, actions[idx])
                                interface.drawXO(
                                    actions[idx][0], actions[idx][1], player)
                                chosen = True

            if game.end_of_game(reward, step, state, idx):
                done = True
                if   reward ==  1: winner = 1
                elif reward == -1: winner = 2
                else:              winner = 0
                interface.draw_end_of_game(state, player, winner)

            who_next = 3 - player
            interface.draw_status(who_next, winner,
                f"Game {game_count} | X=DQN  O=YOU | Close=exit")
            pg.display.update()
            player = 3 - player

        if running:
            time.sleep(2.5)


def main():
    parser = argparse.ArgumentParser(
        description='Extended Tic-Tac-Toe — Play or Watch')
    parser.add_argument('--mode', choices=['ai', 'human'], default='ai',
                        help='ai: watch DQN vs Random | human: play vs DQN')
    parser.add_argument('--speed', type=float, default=0.6,
                        help='Delay between AI moves in seconds (default: 0.6)')
    parser.add_argument('--model', type=str, default=MODEL_DQN,
                        help='Path to model checkpoint')
    args = parser.parse_args()

    # --- Game environment ---
    game = bfun.Tictac_general(5, 5, 4, False)

    # --- Load model ---
    strategy = Strategy_VNeuro(game)
    if os.path.exists(args.model):
        strategy.from_file(args.model)
        print(f"[OK] DQN model loaded: {args.model}")
    else:
        print(f"[WARN] Model not found at {args.model}, using random weights.")
        print(f"       Train first: python -m tictac_neuro.run_experiment")

    # --- Graphical interface ---
    os.chdir(_PARENT)
    interface = bgra.Interface_Tictac_general(game)

    print()
    print("=" * 55)
    if args.mode == 'ai':
        print(f"  MODE: DQN Agent (X) vs Random Agent (O)")
        print("  Wait between moves:", args.speed, "seconds")
        print("  To exit: close window or BACKSPACE")
        print("=" * 55)
        run_ai_vs_random(game, strategy, interface, args.speed)
    else:
        print(f"  MODE: You (O) vs DQN Agent (X)")
        print("  CLICK on a square on the board to make a move")
        print("  Close window to exit")
        print("=" * 55)
        run_human_vs_ai(game, strategy, interface)

    pg.quit()


if __name__ == '__main__':
    main()
