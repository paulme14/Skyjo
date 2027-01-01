"""Wie stark spielt jemand, der nur die Faustregeln aus spiel.c befolgt, und was bringt jede einzelne?

    python backprop/faustregeln.py 200000
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from netz import lade
from spiel import FAUSTREGEL, KERNE, REGELBOT, Runden, library, neue_runden, spiele

REGELN = ["Paare nicht auseinanderreißen", "Dreier aus Karten bis 0 liegen lassen", "mit einer verdeckten Karte warten",
          "Paare sammeln", "niedrige Karten in passende Spalten", "niedrige Karten auf Verdecktes", "aufdecken in leeren Spalten"]


def messen(ich, gegner, n, seed=4711):
    """Je Runde Punktabstand, eigene Punkte, Anteil am Rundensieg."""
    netze = [lade(b)[None] for b in (ich, gegner) if isinstance(b, str)]
    nummern = iter(range(len(netze)))
    a, b = (next(nummern) if isinstance(x, str) else x for x in (ich, gegner))
    rounds, i = neue_runden(n, np.random.default_rng([seed, 61])), np.arange(n)
    seats = np.full((n, 3), b)
    seats[i, i % 3] = a
    cuts = np.linspace(0, n, KERNE + 1).astype(int)
    library()
    with ThreadPoolExecutor(KERNE) as w:
        r = list(w.map(lambda c: spiele(netze or [lade("tisch_bot_weltmeister")[None]], seats[cuts[c]:cuts[c + 1]],
                                        Runden(rounds.decks[cuts[c]:cuts[c + 1]], rounds.open_slots[cuts[c]:cuts[c + 1]])), range(KERNE)))
    s, f = (np.concatenate([x[k] for x in r]) for k in ("score", "finisher"))
    own, low = s[i, i % 3], s == s.min(axis=1, keepdims=True)
    return np.array([(s.sum(axis=1) - own) / 2 - own - 20 * (f < 0), own, low[i, i % 3] / low.sum(axis=1)])


def zeile(name, x):
    m, f = x.mean(axis=1), 2 * x.std(axis=1) / x.shape[1]**.5
    print(f"{name:46} Abstand {m[0]:+.2f} ± {f[0]:.2f}   eigene Punkte {m[1]:+.2f}   Rundensiege {100 * m[2]:+.1f} %", flush=True)


if __name__ == "__main__":
    n, W = int(sys.argv[1]), "tisch_bot_weltmeister"
    alle = messen(FAUSTREGEL, W, n)
    zeile("Faustregeln gegen 2 Weltmeister", alle)
    zeile("Alter Regelbot gegen 2 Weltmeister", messen(REGELBOT, W, n))
    zeile("Faustregeln gegen 2 Regelbots", messen(FAUSTREGEL, REGELBOT, n))
    zeile("Weltmeister gegen 2 Faustregeln", messen(W, FAUSTREGEL, n))
    print("Was jede Regel bringt (gegen 2 Weltmeister, dieselben Runden):")
    for k, name in enumerate(REGELN):
        library().regel_weglassen(1 << k)
        zeile("  " + name, alle - messen(FAUSTREGEL, W, n))
    library().regel_weglassen(0)
