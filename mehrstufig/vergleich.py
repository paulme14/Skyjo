"""Misst Bots auf frischen Runden, je einer allein gegen zwei gleiche Gegner.

    python mehrstufig/vergleich.py 300000 lauf.npz:tisch_bot_grossmeister tisch_bot_grossmeister:lauf.npz

Bots sind Dateien oder Namen aus bots/, als Gegner geht auch "regel".
"""
import sys

import numpy as np

from netz import lade
from spiel import REGELBOT, neue_runden, spiele


def partien(scores, rng, m=100_000):
    """Anteil gewonnener Partien bis 100 Punkte, aus einzelnen Runden zusammengesetzt. Eigene Punkte zuerst."""
    total, active = np.zeros((m, 3)), np.ones(m, bool)
    while active.any():
        i = np.flatnonzero(active)
        total[i] += scores[rng.integers(len(scores), size=len(i))]
        active[i] = total[i].max(axis=1) < 100
    lowest = total == total.min(axis=1, keepdims=True)
    return (lowest[:, 0] / lowest.sum(axis=1)).mean()


def messen(bot, rival, n, seed=55503):
    rounds, i, own = neue_runden(n, np.random.default_rng([seed, 5])), np.arange(n), np.arange(n) % 3
    seats = np.full((n, 3), REGELBOT if rival == "regel" else 1)
    seats[i, own] = 0
    result = spiele([lade(name)[None] for name in (bot, rival) if name != "regel"], seats, rounds)
    s = np.stack([result["score"][i, (own + k) % 3] for k in range(3)], axis=1).astype(float)
    lowest = s == s.min(axis=1, keepdims=True)
    won = lowest[:, 0] / lowest.sum(axis=1) * (result["finisher"] >= 0)
    margin = s[:, 1:].mean(axis=1) - s[:, 0]
    return (f"{bot} gegen 2x {rival}: Runden {100 * won.mean():.2f} ±{200 * won.std() / n**.5:.2f} %, "
            f"Partien {100 * partien(s, np.random.default_rng(1)):.1f} %, Punkte {s[:, 0].mean():.2f}, "
            f"Gegner {s[:, 1:].mean():.2f}, Abstand {margin.mean():.3f} ±{2 * margin.std() / n**.5:.3f}")


if __name__ == "__main__":
    for pair in sys.argv[2:]:
        print(messen(*pair.split(":"), int(sys.argv[1])), flush=True)
