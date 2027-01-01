"""Prüft die Messung aus luft_messen.py im echten Spiel.

    python backprop/gegenprobe.py 3000

Ein Großmeister verbessert seine Züge durch Proben, sobald er höchstens vier verdeckte Karten hat, und spielt gegen
zwei normale. Verglichen wird mit denselben Runden ohne diese Hilfe. Für die App ist das zu langsam.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from netz import lade
from spiel import gegenprobe, library, neue_runden, spiele

n, cores, genome = int(sys.argv[1]), os.cpu_count(), lade("tisch_bot_grossmeister")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
library()


def margin(score):
    i = np.arange(len(score))
    own = score[i, i % 3]
    return (score.sum(axis=1) - own) / 2 - own, own, score.min(axis=1) == own


def part(k):
    rounds = neue_runden(n // cores, np.random.default_rng([seed, k, 43]))
    score, changed = gegenprobe(genome, rounds, 4, 60, 200, seed * 1000 + k)
    plain = spiele([genome[None]], np.zeros((n // cores, 3), dtype=int), rounds)["score"]
    return margin(score), margin(plain), changed


with ThreadPoolExecutor(cores) as workers:
    parts = list(workers.map(part, range(cores)))
helped, plain = (np.concatenate([np.array(p[i], dtype=float) for p in parts], axis=1) for i in (0, 1))
gain = helped[0] - plain[0]
total = len(gain)
print(f"{total} Runden, {sum(p[2] for p in parts) / total:.2f} andere Züge pro Runde")
for name, x in (("mit Proben", helped), ("ohne", plain)):
    print(f"{name:11} Abstand {x[0].mean():6.2f} ± {2 * x[0].std() / total**.5:.2f}, Punkte {x[1].mean():.2f}, am wenigsten Punkte {x[2].mean():.1%}")
print(f"Gewinn auf denselben Runden {gain.mean():.2f} ± {2 * gain.std() / total**.5:.2f}")
