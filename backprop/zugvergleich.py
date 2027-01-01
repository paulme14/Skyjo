"""Schritt 5: aus direkten Zugvergleichen lernen.

In einer Stellung wird jeder mögliche Zug mehrfach zu Ende gespielt, immer mit denselben verdeckten Karten. So zählt
nur der Unterschied zwischen den Zügen, das Kartenglück fällt heraus. Abwechselnd: Vergleiche sammeln, daraus lernen.
    python backprop/zugvergleich.py --name vergleich --start selbst --runden 4 --minuten 12
"""
import argparse
import time

import numpy as np
import torch

from lernen import BOTS, speichere
from lernnetz import Mehrstufig
from netz import lade
from spiel import abstand, auspacken, neue_runden, vergleiche

AB, JEDE, FRUEH = 4, 2, 6       # mit höchstens 4 verdeckten Karten jede 2. Stellung, sonst jede 6.


def gewicht(v):
    """Wie viele echte Stellungen jede untersuchte vertritt."""
    tisch = v[:, :76]
    dran = np.ascontiguousarray(tisch[:, 72:76]).view(np.int32)[:, 0]
    zu = (tisch[:, 36:72].reshape(-1, 3, 12)[np.arange(len(v)), dran] == 0).sum(axis=1)
    return np.where(zu <= AB, JEDE, FRUEH).astype(np.float32)


def netzscores(netz, v, welche):
    """Netzscore jedes Zuges (beim Aufdecken der Durchschnitt über alle möglichen Karten), gemessener Wert, Stellung."""
    x, anteil, zug, wert, stellung = (torch.from_numpy(a) for a in auspacken(v, welche))
    score = torch.zeros(len(wert)).index_add(0, zug, anteil * netz(x))
    return score, wert, stellung


def verlust(score, wert, stellung, temperatur):
    """Je Stellung: erwarteter Punktabstand, wenn hohe Netzscores häufiger gespielt werden (mit Minus, kleiner ist besser)."""
    n = int(stellung[-1]) + 1
    hoechster = torch.full((n,), -torch.inf).scatter_reduce(0, stellung, score.detach(), "amax")
    kraft = torch.exp((score - hoechster[stellung]) / temperatur)
    anteil = kraft / torch.zeros(n).index_add(0, stellung, kraft)[stellung]
    return -torch.zeros(n).index_add(0, stellung, anteil * wert)


def gespielt(netz, v):
    """Gemessener Punktabstand des Zuges, den das Netz in jeder Stellung spielt."""
    out = []
    with torch.no_grad():
        for teil in np.array_split(np.arange(len(v)), max(1, len(v) // 1000)):
            out.append(-verlust(*netzscores(netz, v, teil), 1e-4))
    return torch.cat(out).numpy()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--start", required=True)
    a.add_argument("--runden", type=int, default=4, help="wie oft sammeln und lernen")
    a.add_argument("--minuten", type=float, default=12, help="Sammeln pro Runde")
    a.add_argument("--proben", type=int, default=8)
    a.add_argument("--durchgaenge", type=int, default=6)
    a.add_argument("--lernrate", type=float, default=5e-4)
    a.add_argument("--temperatur", type=float, default=0.5)
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    torch.manual_seed(a.seed)
    lehrer, netz = lade("tisch_bot_grossmeister"), Mehrstufig().lade_genom(lade(a.start))
    for lauf in range(a.runden):
        beginn, stapel = time.time(), []
        while time.time() - beginn < 60 * a.minuten:
            seed = a.seed * 1_000_000 + lauf * 10_000 + len(stapel)
            genom = netz.genom()
            stapel.append(vergleiche(genom, genom, neue_runden(200, np.random.default_rng([seed, 13])), AB, JEDE, FRUEH,
                                     a.proben, 0.05, seed))
        geprueft = max(1, len(stapel) // 10)                # die letzten Stapel werden nie gelernt
        pruef, v = np.concatenate(stapel[-geprueft:]), np.concatenate(stapel[:-geprueft])
        w, pw = gewicht(v), gewicht(pruef)
        vorher = gespielt(netz, pruef)
        print(f"Lauf {lauf}: {len(v)} Stellungen zum Lernen, {len(pruef)} zum Prüfen", flush=True)
        optimierer = torch.optim.Adam(netz.parameters(), lr=a.lernrate)
        schritte, schritt = a.durchgaenge * (len(v) // 1000 + 1), 0
        for durchgang in range(a.durchgaenge):
            for welche in np.array_split(np.random.default_rng([a.seed, lauf, durchgang]).permutation(len(v)), len(v) // 1000 + 1):
                for gruppe in optimierer.param_groups:
                    gruppe["lr"] = a.lernrate * (1 - 0.95 * schritt / schritte)
                welche = np.sort(welche)
                fehler = (verlust(*netzscores(netz, v, welche), a.temperatur) * torch.from_numpy(w[welche])).mean()
                optimierer.zero_grad()
                fehler.backward()
                optimierer.step()
                schritt += 1
            gewinn = (gespielt(netz, pruef) - vorher) * pw
            # 28 Entscheidungen pro Runde: Gewinn je Stellung mal 28 ist ungefähr der Gewinn pro Runde
            skala = 28 / pw.mean()
            print(f"  Durchgang {durchgang + 1}: neue Stellungen {skala * gewinn.mean():+.2f} ± "
                  f"{2 * skala * gewinn.std() / len(gewinn)**.5:.2f} Punkte pro Runde", flush=True)
        speichere(netz, a.name)
        print("  allein gegen 2 Großmeister %+.2f ± %.2f" % abstand(netz.genom(), [lehrer] * 2, 200_000, 91 + lauf), flush=True)


if __name__ == "__main__":
    main()
