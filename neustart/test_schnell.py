"""Vergleicht schnell.c mit dem NumPy-Weg. Start: python neustart/test_schnell.py (braucht gcc oder clang)"""
import time
from pathlib import Path

import numpy as np

import schnell
import tisch_fitness as fit
from spalten_net import random_columns
from tisch_engine import make_table_rounds

BOTS = Path(__file__).parent / "bots_trainiert"


def compare(genomes, n, seed, lowest=-1):
    rng = np.random.default_rng(seed)
    rounds, seats = make_table_rounds(n, rng), rng.integers(lowest, len(genomes), (n, 3))
    start = time.perf_counter()
    slow = fit.play_table(genomes, seats, rounds)
    middle = time.perf_counter()
    fast = schnell.play_table(genomes, seats, rounds)
    end = time.perf_counter()
    different = np.zeros(n, bool)
    for name in ("score", "raw", "turns", "finisher"):
        different |= (slow[name] != fast[name]).reshape(n, -1).any(axis=1)
    print(f"  {different.sum()} von {n} Runden verschieden, {(middle - start) / (end - middle):.0f}-mal so schnell, "
          f"Stillstand {np.mean(slow['finisher'] < 0):.0%}, verdoppelt {np.mean(slow['score'] != slow['raw']):.0%}")
    return different.mean()


def main():
    best = fit.load_table_bot(BOTS / "tisch_bot_spalten.npz")
    rng = np.random.default_rng(1)
    noisy = best + rng.normal(0, 0.1, (8, 992)).astype(np.float32)          # auch Gewichte für den Vorspieler
    loose = random_columns(8, rng)
    loose[:, 928:960] = rng.normal(0, 0.3, (8, 32))
    # Nur wenn zwei Züge genau an der Grenze TIE liegen, darf die Rundung entscheiden.
    assert compare(best[None], 4000, 2) <= 0.001
    assert compare(noisy, 6000, 3) <= 0.001
    assert compare(loose, 3000, 4) <= 0.001
    assert compare(best[None], 2000, 5, lowest=-1) <= 0.001
    rounds = make_table_rounds(3000, rng)
    rules = [play(best[None], np.full((3000, 3), -1), rounds) for play in (fit.play_table, schnell.play_table)]
    assert all((rules[0][k] == rules[1][k]).all() for k in rules[0])        # Regelbots rechnen ganzzahlig
    print("OK, beide Wege spielen gleich")


if __name__ == "__main__":
    main()
