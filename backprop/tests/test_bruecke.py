"""Prüft die Brücke: PyTorch rechnet für dieselben Boards denselben Netzscore wie C.
Start: python backprop/tests/test_bruecke.py (braucht PyTorch)"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lernnetz import Mehrstufig  # noqa: E402
from netz import GENOM, NEURONEN, UNBENUTZT, lade  # noqa: E402
from spiel import abstand, auspacken, mitschreiben, neue_runden, spiele, vergleiche  # noqa: E402

rng = np.random.default_rng(3)
master = lade("mehrstufig_1")
noisy = master + rng.normal(0, 0.1, GENOM).astype(np.float32)
noisy[UNBENUTZT * NEURONEN:(UNBENUTZT + 1) * NEURONEN] = 0
size = {"karte": 1, "spielen": 1, "anzahl": 1, "zug": 24, "wert": 24, "score": 24}
for name, genome in (("trainiert", master), ("mutiert", noisy)):
    net = Mehrstufig().lade_genom(genome)
    assert (net.genom() == genome).all()
    v = vergleiche(genome, genome, neue_runden(600, rng), 12, 4, 4, 2, 0.1, 5)
    x, part, move, value, position = auspacken(v, np.arange(len(v)))
    with torch.no_grad():
        rows = net(torch.from_numpy(x)).numpy()
    got = np.bincount(move, weights=part * rows)
    tail = np.frombuffer(v[:, -sum(size.values()) * 4:].tobytes(), np.float32).reshape(len(v), -1)
    want = tail[:, -24:][np.arange(24) < np.bincount(position)[:, None]]
    print(f"{name}: {len(v)} Stellungen, {len(got)} Züge, {len(x)} Boards, größte Abweichung {np.abs(got - want).max():.5f}")
    assert len(got) > 5000 and np.abs(got - want).max() < 2e-2 * max(1, np.abs(want).max() / 50)

# Mitgeschriebene Abstände stimmen mit gewöhnlichem Spielen überein.
n = 3000
rounds, seats = neue_runden(n, rng), np.zeros((n, 3), dtype=int)
x, y, r = mitschreiben([master[None]], seats, np.ones((n, 3), dtype=int), rounds, 0.0, 1, 1)
result = spiele([master[None]], seats, rounds)
s = result["score"]
margins = s.sum(axis=1, keepdims=True) / 2 - 1.5 * s - 20 * (result["finisher"] < 0)[:, None]
assert all(y[i] in margins[r[i]] for i in range(0, len(y), 50)) and len(np.unique(r)) == n
print("Mitschreiben:", len(y), "Züge,", "Abstand gegen zwei Kopien %.2f ± %.2f" % abstand(master, [master, master], 50_000, 1))
print("OK")
