"""Wo die zweite Startkarte aufdecken: in der Spalte der ersten oder in einer anderen?

    python backprop/eroeffnung.py 150000 [Startwert]

Für jeden Wert der ersten Karte werden dieselben Runden zweimal gespielt, mit derselben zweiten Karte, nur an anderer
Stelle. Alle drei spielen wie der Weltmeister, die Gegner decken zufällig auf, es beginnt die höchste Summe.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from netz import lade
from spiel import CARDS, KERNE, Runden, library, neue_runden, spiele

BOT = lade("tisch_bot_weltmeister")[None]


def runde(wert, n, rng):
    """Punktabstand, eigene Punkte und 'allein oder geteilt die wenigsten' je Runde, für gleiche und andere Spalte."""
    decks, start = neue_runden(n, rng)
    i = np.arange(n)
    platz = np.argmax(np.where(decks == wert, rng.random(decks.shape), -1), axis=1)     # zufällige Karte mit diesem Wert
    decks[i, platz], decks[:, 0] = decks[:, 0].copy(), wert                              # wird meine erste, Platz 0
    start[:, 0] = (0, 4)
    offen = np.take_along_axis(decks[:, :36].reshape(n, 3, 12), start, axis=2).sum(axis=2)
    beginnt = np.argmax(offen + rng.random((n, 3)) * 0.5, axis=1)                        # bei Gleichstand Zufall
    sitz = (beginnt[:, None] + np.arange(3)) % 3                                         # in C beginnt immer Sitz 0
    ich = (-beginnt) % 3
    aus = []
    for zweite in (4, 1):
        d, s = decks.copy(), start.copy()
        if zweite == 1:                                                                 # dieselbe Karte, andere Spalte
            d[:, [1, 4]] = d[:, [4, 1]]
            s[:, 0] = (0, 1)
        d[:, :36] = d[:, :36].reshape(n, 3, 12)[i[:, None], sitz].reshape(n, 36)
        r = spiele([BOT], np.zeros((n, 3), dtype=int), Runden(d, s[i[:, None], sitz]))
        p = r["score"].astype(float)
        mein = p[i, ich]
        wenigste = p == p.min(axis=1, keepdims=True)
        aus.append([(p.sum(axis=1) - mein) / 2 - mein - 20 * (r["finisher"] < 0), mein, wenigste[i, ich] / wenigste.sum(axis=1)])
    return np.array(aus)


def main():
    n, seed = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    library()
    print("Erste Karte | andere minus gleiche Spalte: Punktabstand, eigene Punkte, gewonnene Runden in Prozentpunkten")
    alle, teile = [], 8
    with ThreadPoolExecutor(KERNE) as workers:
        for wert in range(-2, 13):
            a = np.concatenate(list(workers.map(lambda k: runde(wert, n // teile, np.random.default_rng([seed, wert + 2, k, 59])),
                                                range(teile))), axis=2)
            d = a[1] - a[0]
            m, f = d.mean(axis=1), 2 * d.std(axis=1) / d.shape[1]**.5
            alle.append((np.mean(CARDS == wert), m, f))
            print(f"{wert:3}: {m[0]:+.2f} ± {f[0]:.2f}   {m[1]:+.2f} ± {f[1]:.2f}   {100 * m[2]:+.1f} ± {100 * f[2]:.1f}   "
                  f"(Abstand gleiche {a[0, 0].mean():+.2f}, andere {a[1, 0].mean():+.2f})", flush=True)
    m, f = sum(w * m for w, m, _ in alle), sum((w * f)**2 for w, _, f in alle)**.5
    print(f"Im Schnitt: {m[0]:+.2f} ± {f[0]:.2f}   {m[1]:+.2f} ± {f[1]:.2f}   {100 * m[2]:+.1f} ± {100 * f[2]:.1f}")


if __name__ == "__main__":
    main()
