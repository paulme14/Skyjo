"""Prüft spiel.c gegen den einfachen Rechenweg in JavaScript.
Start: python mehrstufig/tests/test_spiel.py (braucht Node.js und gcc oder clang)"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from js import spiele_js  # noqa: E402
from netz import GENOM, NEURONEN, UNBENUTZT, aus_grossmeister, lade  # noqa: E402
from spiel import neue_runden, spiele  # noqa: E402


def compare(name, groups, n, seed):
    rng = np.random.default_rng(seed)
    bots = [g for group in groups for g in group]
    rounds, seats = neue_runden(n, rng), rng.integers(len(bots), size=(n, 3))
    want = spiele(groups, seats, rounds)
    different = 0
    for i, got in enumerate(spiele_js(bots, seats, rounds)[0]):
        expected = [*want["score"][i].tolist(), *want["turns"][i].tolist(), int(want["finisher"][i])]
        different += (got is None) != (expected[-1] == -1) or bool(got and got != expected)
    text = (f"{name}: {n - different} von {n} Runden gleich, Punkte im Schnitt {want['score'].mean():.1f}, "
            f"Stillstand {np.mean(want['finisher'] < 0):.0%}")
    return different <= max(1, n // 500), text          # Rundung darf bei Gleichstand entscheiden


rng = np.random.default_rng(5)
master, old = lade("tisch_bot_grossmeister"), lade("tisch_bot_meister")
neurons = np.load(HERE.parent / "messung" / "neuronen.npz")
start = np.stack([aus_grossmeister(master, rng, neurons["mittel"], neurons["streuung"]) for _ in range(3)])

# 1. Ohne Korrektur spielt das neue Netz genau wie der Großmeister.
rounds, zero = neue_runden(20_000, rng), np.zeros((20_000, 3), dtype=int)
a, b = spiele([master[None]], zero, rounds), spiele([start[:1]], zero, rounds)
same = all((a[k] == b[k]).all() for k in a)
print("Start gleich Großmeister in 20.000 Runden:", same)

# 2. Mit Korrektur stimmen beide Rechenwege überein.
strong = start.copy()
strong[:, -32:] = rng.normal(0, 0.1, (3, 32))
noisy = start + rng.normal(0, 0.1, start.shape).astype(np.float32)
wild = rng.normal(0, 0.2, (4, GENOM)).astype(np.float32)
for g in (noisy, wild):
    g[:, UNBENUTZT * NEURONEN:(UNBENUTZT + 1) * NEURONEN] = 0
c = spiele([strong[:1]], zero, rounds)
changed = np.mean((c["score"] != a["score"]).any(axis=1))
print(f"Eine zufällige Korrektur ändert {changed:.0%} der Runden")
with ThreadPoolExecutor(4) as workers:
    jobs = [workers.submit(compare, *job) for job in (
        ("Großmeister mit Korrektur", [strong], 120, 1), ("Mutiert, dazu Großmeister und Meister", [noisy, master[None], old[None]], 120, 2),
        ("Zufällige Netze", [wild], 50, 3), ("Alte Bots", [master[None], old[None]], 120, 4))]
    results = [j.result() for j in jobs]
for ok, text in results:
    print("OK    " if ok else "FEHLER", text)
sys.exit(not (same and changed > 0.05 and all(ok for ok, _ in results)))
