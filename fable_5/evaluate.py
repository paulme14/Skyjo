"""Greedy-Evaluation eines fable_5-Checkpoints.

Spielt den Checkpoint rein deterministisch in drei Szenarien:
  self   — alle drei Sitze mit derselben Policy (Self-Play)
  random — Checkpoint gegen zwei frisch initialisierte Zufallsnetze
Ausgegeben werden Completion-Rate, Score und selbst aufgedeckte Karten.

Nutzung: python evaluate.py [checkpoints/center_best.npz] [n_games]
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import VecSkyjo, NUM_PLAYERS
from policy import init_params, stack_views, forward_multi, encode, greedy_draw, greedy_play
from train_es import MAX_TURNS_PER_PLAYER


def play(P_all, row_of_seat, n_games, rng):
    """row_of_seat: (3,) Parameterzeile je Sitz. Sitz 0 ist der Fokus-Spieler."""
    views = stack_views(P_all)
    eng = VecSkyjo(n_games, rng)
    eng.reset()
    cap = MAX_TURNS_PER_PLAYER * NUM_PLAYERS
    acts = np.zeros(n_games, dtype=np.int64)
    row_lut = np.asarray(row_of_seat)
    while True:
        act = ~eng.done & (eng.turns < cap)
        idx = np.where(act)[0]
        if idx.size == 0:
            break
        cidx = row_lut[eng.cur[idx]]
        X = encode(eng, idx, 1)
        acts[idx] = greedy_draw(forward_multi(views, cidx, X))
        eng.step_draw(acts, act)
        X = encode(eng, idx, 2)
        logits = forward_multi(views, cidx, X)
        mask = eng.legal_play_mask(act)[idx]
        acts[idx] = greedy_play(logits, mask)
        eng.step_play(acts, act)
    forced = ~eng.done
    own_cards = eng.cards_opened()[:, 0]
    eng.force_finish()
    s = eng.scores()
    return s, forced, own_cards


def report(label, s, forced, own_cards):
    compl = 100 * (1 - forced.mean())
    own = s[:, 0]
    opp = s[:, 1:].mean(axis=1)
    print(f"{label:>8}: completion {compl:5.1f}%, eigener Score {own.mean():6.1f}, "
          f"Gegner {opp.mean():6.1f}, eigene Karten {own_cards.mean():4.1f}/12")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "checkpoints", "center_best.npz")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    rng = np.random.default_rng(3)
    theta = np.load(path)["theta"]
    print(f"Checkpoint: {path}")

    # Self-Play: alle Sitze dieselbe Policy
    s, f, c = play(theta[None, :], [0, 0, 0], n, rng)
    report("self", s, f, c)

    # Gegen zwei Zufallsnetze
    P = np.vstack([theta[None, :], init_params(rng)[None, :], init_params(rng)[None, :]])
    s, f, c = play(P, [0, 1, 2], n, rng)
    report("random", s, f, c)
