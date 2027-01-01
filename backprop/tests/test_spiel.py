"""Prüft, dass spiel.c hier genauso spielt wie in mehrstufig/ und die Messung stimmig ist.
Start: python backprop/tests/test_spiel.py"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from netz import lade  # noqa: E402
from spiel import gegenprobe, luft, neue_runden, spiele  # noqa: E402

spec = importlib.util.spec_from_file_location("spiel_alt", HERE.parent / "mehrstufig" / "spiel.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

genome, rng = lade("tisch_bot_grossmeister"), np.random.default_rng(1)
rounds, seats = neue_runden(20_000, rng), rng.integers(-1, 1, (20_000, 3))
a, b = spiele([genome[None]], seats, rounds), old.spiele([genome[None]], seats, rounds)
assert all((a[k] == b[k]).all() for k in a)

# Ohne Hilfe (keine verdeckte Karte ist nie erreicht) spielt die Gegenprobe wie drei normale Bots.
few = neue_runden(2000, rng)
score, changed = gegenprobe(genome, few, -1, 10, 10, 1)
plain = spiele([genome[None]], np.zeros((2000, 3), dtype=int), few)
stalemate = 20 * (plain["finisher"] < 0)[:, None] * (np.arange(3) == np.arange(2000)[:, None] % 3)
assert changed == 0 and (score == plain["score"] + stalemate).all()

d, count = luft(genome, neue_runden(40, rng), 20, 20, 40, 40, 1)
same = d["bot"] == d["bester"]
assert 0 < len(same) < count and (d["gewinn"][same] == 0).all() and (d["score_abstand"] >= -2e-3).all()
print("OK, gleiche Regeln wie in mehrstufig/, Messung stimmig")
