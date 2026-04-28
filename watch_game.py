"""
watch_game.py
=============
Egitilmis DQN ajanini gorselde izle veya karsisindan oyna.

Kullanim:
  python tictac_neuro/watch_game.py              # DQN vs Random izle
  python tictac_neuro/watch_game.py --mode human # Sen (O) vs DQN (X)
  python tictac_neuro/watch_game.py --mode ai    # DQN vs Random  (varsayilan)
  python tictac_neuro/watch_game.py --algo policy  # PolicyNeuro kullan
  python tictac_neuro/watch_game.py --speed 0.5  # hamle arasi bekleme suresi (sn)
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
from tictac_neuro.neural_strategies import Strategy_VNeuro, Strategy_PolicyNeuro

# Model dosyalari
MODELS_DIR        = os.path.join(_HERE, 'models')
MODEL_VNEURO     = os.path.join(MODELS_DIR, 'strategy_vneuro_5x5.pt')
MODEL_POLICY     = os.path.join(MODELS_DIR, 'strategy_policy_5x5.pt')
MODEL_SELFPLAY_X = os.path.join(MODELS_DIR, 'strategy_selfplay_x_5x5.pt')
MODEL_SELFPLAY_O = os.path.join(MODELS_DIR, 'strategy_selfplay_o_5x5.pt')


class _RandomStrategy:
    def __init__(self, game_obj):
        self.game_obj = game_obj
    def choose_action(self, state, player):
        actions = self.game_obj.actions(state, player)
        if not actions:
            return None, 0.0
        return np.random.randint(len(actions)), 0.0


def run_ai_vs_random(game, strategy, interface, speed):
    """DQN / Policy ajanini Random'a karsi gorselde oynat (siz izleyerek seyrediyorsunuz)."""
    random_strat = _RandomStrategy(game)

    # Disable exploration for visual evaluation.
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
            # --- pygame quit eventi ---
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
                f"Game {game_count} | X=DQN  O=Random | ESC/BSP=cikis")
            pg.display.update()

            time.sleep(speed)
            player = 3 - player

        if running:
            time.sleep(1.5)  # oyun bitmeden sonra kisa bekleme


def run_human_vs_ai(game, strategy, interface):
    """Sen (O taslari) vs DQN ajanina (X taslari) karsi oyna."""
    if isinstance(strategy, Strategy_VNeuro):
        strategy.epsilon = 0.0

    human_player = 2   # insan O oynar
    ai_player    = 1   # DQN X oynar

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
                              f"Game {game_count} | X=DQN  O=SEN | Tikla hamle yap")

        while not done:
            for event in pg.event.get():
                if event.type == QUIT:
                    pg.quit(); sys.exit()

            step    += 1
            actions  = game.actions(state, player)

            if player == ai_player:
                # AI move with a small delay so the board remains readable.
                time.sleep(0.4)
                idx, _ = strategy.choose_action(state, player)
                if idx is None:
                    done = True; break
                state, reward = game.next_state_and_reward(player, state, actions[idx])
                interface.drawXO(actions[idx][0], actions[idx][1], player)

            else:
                # Wait for the human move.
                interface.draw_status(player, None,
                    f"Game {game_count} | SENIN SIRAN (O) - tahtaya tikla")
                chosen = False
                while not chosen:
                    for event in pg.event.get():
                        if event.type == QUIT:
                            pg.quit(); sys.exit()
                        if event.type == MOUSEBUTTONDOWN:
                            row, col = interface.user_click()
                            if row is not None and col is not None and [row, col] in actions:
                                for i, a in enumerate(actions):
                                    if a == [row, col]:
                                        idx = i; break
                                state, reward = game.next_state_and_reward(
                                    player, state, actions[idx])
                                interface.drawXO(actions[idx][0], actions[idx][1], player)
                                chosen = True

            if game.end_of_game(reward, step, state, idx):
                done = True
                if   reward ==  1: winner = 1
                elif reward == -1: winner = 2
                else:              winner = 0
                interface.draw_end_of_game(state, player, winner)

            who_next = 3 - player
            interface.draw_status(who_next, winner,
                f"Game {game_count} | X=DQN  O=SEN | ESC/kapat=cikis")
            pg.display.update()
            player = 3 - player

        if running:
            time.sleep(2.5)


def main():
    parser = argparse.ArgumentParser(description='Extended Tic-Tac-Toe Gorsel Oyun')
    parser.add_argument('--mode',  choices=['ai', 'human'], default='ai',
                        help='ai: DQN vs Random izle | human: Sen vs DQN oyna')
    parser.add_argument('--model', choices=['dqn', 'policy', 'selfplay'], default='dqn',
                        help='Hangi egitilmis model kullanilsin (varsayilan: dqn)')
    parser.add_argument('--speed', type=float, default=0.6,
                        help='AI vs Random modda hamle arasi bekleme suresi sn (varsayilan: 0.6)')
    args = parser.parse_args()

    # --- Oyun ortami ---
    game = bfun.Tictac_general(5, 5, 4, False)

    # --- Modeli yukle ---
    if args.model == 'dqn':
        strategy = Strategy_VNeuro(game)
        if os.path.exists(MODEL_VNEURO):
            strategy.from_file(MODEL_VNEURO)
            print(f"[OK] DQN modeli yuklendi: {MODEL_VNEURO}")
        else:
            print(f"[WARN] Model bulunamadi, rastgele agirliklar kullaniliyor.")
    elif args.model == 'selfplay':
        strategy = Strategy_VNeuro(game)
        if os.path.exists(MODEL_SELFPLAY_X):
            strategy.from_file(MODEL_SELFPLAY_X)
            print(f"[OK] Self-Play modeli yuklendi: {MODEL_SELFPLAY_X}")
        else:
            print(f"[WARN] Self-play model bulunamadi ({MODEL_SELFPLAY_X}).")
            print(f"       Once egitim yapmaniz gerekiyor:")
            print(f"       python -m tictac_neuro.run_experiment --selfplay --algo dqn")
            # Fallback: normal DQN
            if os.path.exists(MODEL_VNEURO):
                strategy.from_file(MODEL_VNEURO)
                print(f"[FALLBACK] Normal DQN modeli yuklendi.")
    else:  # policy
        strategy = Strategy_PolicyNeuro(game)
        if os.path.exists(MODEL_POLICY):
            strategy.from_file(MODEL_POLICY)
            print(f"[OK] PolicyNeuro modeli yuklendi: {MODEL_POLICY}")
        else:
            print(f"[WARN] Model bulunamadi, rastgele agirliklar kullaniliyor.")

    # --- Gorsel arayuz ---
    os.chdir(_PARENT)   # PNG dosyalari icin calisma dizinini PROJE klasorune al
    interface = bgra.Interface_Tictac_general(game)

    print()
    print("=" * 55)
    model_label = "SelfPlay-DQN" if args.model == 'selfplay' else ("DQN" if args.model == 'dqn' else "PolicyNeuro")
    if args.mode == 'ai':
        print(f"  MOD: {model_label} Ajani (X) vs Rastgele Ajan (O)")
        print("  Hamle arasi bekleme:", args.speed, "saniye")
        print("  Cikis icin: pencereyi kapat veya BACKSPACE")
        print("=" * 55)
        run_ai_vs_random(game, strategy, interface, args.speed)
    else:
        print(f"  MOD: Sen (O) vs {model_label} Ajani (X)")
        print("  Hamle yapmak icin tahtadaki kareye TIKLA")
        print("  Cikis icin pencereyi kapat")
        print("=" * 55)
        run_human_vs_ai(game, strategy, interface)

    pg.quit()


if __name__ == '__main__':
    main()
