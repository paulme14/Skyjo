"""Vergleicht schnell.c mit dem NumPy-Weg. Start: python neustart/test_schnell.py (braucht gcc oder clang)"""
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np

import schnell
import tisch_fitness as fit
import schnell_training
from spalten_net import column_scores, grow, random_columns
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


def test_grow():
    """Mehr Neuronen, gleiche Züge, mit und ohne zufällige Eingabegewichte."""
    rng = np.random.default_rng(6)
    small, rounds = fit.load_table_bot(BOTS / "tisch_bot_profi.npz"), make_table_rounds(4000, rng)
    X = rng.normal(0, 1, (50, 102)).astype(np.float32)
    seats = np.zeros((4000, 3), int)
    want = schnell.play_table(small[None], seats, rounds)["score"]
    for big in (grow(small, 64), grow(small, 64, rng)):
        assert big.shape == (1984,) and np.allclose(column_scores(small, X), column_scores(big, X), atol=1e-4)
        assert (schnell.play_table(big[None], seats, rounds)["score"] != want).any(axis=1).mean() <= 0.001


def test_resume(**more):
    """Ein abgebrochener Lauf endet genauso wie einer ohne Unterbrechung."""
    options = dict(rounds=60, population=20, neurons=64, before=False, growth=2.0, **more)
    class Stop(Exception):
        pass
    real = schnell_training.make_table_rounds
    with tempfile.TemporaryDirectory() as folder:
        whole = schnell_training.train(25, 3, Path(folder) / "a", **options)
        calls = []
        def broken(n, rng):
            calls.append(n)
            if len(calls) == 18:
                raise Stop
            return real(n, rng)
        schnell_training.make_table_rounds = broken
        try:
            schnell_training.train(25, 3, Path(folder) / "b", **options)
        except Stop:
            pass
        finally:
            schnell_training.make_table_rounds = real
        assert len(calls) == 18
        again = schnell_training.train(25, 3, Path(folder) / "b", **options)
        ends = [pickle.loads((Path(folder) / f"{n}.stand").read_bytes()) for n in "ab"]
    assert (whole == again).all() and (ends[0]["middle"] == ends[1]["middle"]).all()
    assert [r[:5] for r in ends[0]["rows"]] == [r[:5] for r in ends[1]["rows"]] and len(ends[0]["rows"]) == 26
    assert not (whole[17 * 64:18 * 64] if more else whole[26 * 64:29 * 64]).any()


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
    big = random_columns(8, rng, 64)
    big[:, 29 * 64:30 * 64] = rng.normal(0, 0.3, (8, 64))
    assert compare(big, 3000, 7) <= 0.001
    test_grow()
    test_resume()
    test_resume(full=True)
    rounds = make_table_rounds(3000, rng)
    rules = [play(best[None], np.full((3000, 3), -1), rounds) for play in (fit.play_table, schnell.play_table)]
    assert all((rules[0][k] == rules[1][k]).all() for k in rules[0])        # Regelbots rechnen ganzzahlig
    print("OK, beide Wege spielen gleich")


if __name__ == "__main__":
    main()
