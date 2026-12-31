"""Misst, wie groß die über die Spalten addierten Neuronen des Großmeisters im Spiel sind.
Ergebnis: neuronen.npz, gebraucht für den Start in netz.aus_grossmeister."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tests")]
from js import spiele_js  # noqa: E402
from netz import GENOM, NEURONEN, VOLL, ZAHLEN, lade  # noqa: E402
from spiel import neue_runden  # noqa: E402


def block(first):
    genome = np.zeros(GENOM, dtype=np.float32)
    genome[:VOLL] = lade("tisch_bot_grossmeister")
    for i in range(ZAHLEN):                                 # Zahl i ist einfach Neuron first + i
        genome[VOLL + (first + i) * ZAHLEN + i] = 1
    _, zahlen = spiele_js([genome], np.zeros((60, 3), dtype=int), neue_runden(60, np.random.default_rng(first)))
    return np.array(zahlen)


with ThreadPoolExecutor(4) as workers:
    blocks = list(workers.map(block, range(0, NEURONEN, ZAHLEN)))
mittel, streuung = (np.concatenate([f(b, axis=0) for b in blocks]) for f in (np.mean, np.std))
np.savez(HERE / "neuronen.npz", mittel=mittel, streuung=streuung)
print("Mittel", mittel.round(2), "\nStreuung", streuung.round(2))
