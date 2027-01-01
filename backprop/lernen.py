"""Schritt 3 und 4: Das Netz lernt, den Punktabstand am Rundenende vorherzusagen.

Schritt 3, zusehen beim Großmeister, Netz startet mit Zufallsgewichten:
    python backprop/lernen.py --name zusehen --minuten 8
Schritt 4, selbst spielen und lernen im Wechsel:
    python backprop/lernen.py --name selbst --start zusehen --selbst --minuten 60
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lernnetz import Mehrstufig
from netz import lade
from spiel import REGELBOT, abstand, mitschreiben, neue_runden

BOTS = Path(__file__).resolve().parent / "bots"


def daten(bot, gegner, runden, neugier, jede, seed):
    """Lässt `bot` spielen. In der Hälfte der Runden sitzt er auf allen drei Plätzen, sonst gegen zwei aus `gegner`."""
    rng = np.random.default_rng([seed, 11])
    sitze = np.zeros((runden, 3), dtype=int)
    nummer = [REGELBOT if g is None else 1 + sum(h is not None for h in gegner[:i]) for i, g in enumerate(gegner)]
    gemischt = np.arange(runden // 2)
    for abstand_zum_bot in (1, 2):
        sitze[gemischt, (gemischt + abstand_zum_bot) % 3] = rng.choice(nummer, len(gemischt))
    lernt = sitze == 0
    netze = [bot[None]] + [g[None] for g in gegner if g is not None]
    return mitschreiben(netze, sitze, lernt, neue_runden(runden, rng), neugier, jede, seed)


def pruefe(netz, x, y, runde):
    """Auf nie gesehenen Runden: mittlerer Fehler nach Höhe der Vorhersage und erklärter Anteil."""
    with torch.no_grad():
        p = torch.cat([netz(t) for t in torch.from_numpy(x).split(50_000)]).numpy()
    zehntel = np.array_split(np.argsort(p), 10)
    schief = [p[z].mean() - y[z].mean() for z in zehntel]
    return 1 - ((y - p)**2).mean() / y.var(), np.array(schief)


def speichere(netz, name):
    np.savez(BOTS / f"{name}.npz", genome=netz.genom(), nullpunkt=netz.nullpunkt.detach().numpy())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--start", help="Bot, dessen Gewichte am Anfang stehen; sonst Zufall")
    a.add_argument("--lehrer", default="tisch_bot_grossmeister")
    a.add_argument("--selbst", action="store_true", help="das lernende Netz spielt selbst")
    a.add_argument("--minuten", type=float, default=8)
    a.add_argument("--lernrate", type=float, default=2e-3)
    a.add_argument("--neugier", type=float, default=0.05)
    a.add_argument("--runden", type=int, default=40_000, help="neue Runden pro Block")
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    torch.manual_seed(a.seed)
    lehrer = lade(a.lehrer)
    netz = Mehrstufig()
    if a.start:
        netz.lade_genom(lade(a.start))
        with np.load(BOTS / f"{a.start}.npz") as f:
            netz.nullpunkt.data.fill_(float(f["nullpunkt"].sum()) if "nullpunkt" in f else 0)
    optimierer = torch.optim.Adam(netz.parameters(), lr=a.lernrate)

    def spieler():
        return netz.genom() if a.selbst else lehrer

    gegner = [lehrer, None]                     # None: Regelbot
    beginn, block = time.time(), 0
    while (anteil := (time.time() - beginn) / (60 * a.minuten)) < 1:
        for gruppe in optimierer.param_groups:  # Lernrate sinkt gleichmäßig auf ein Zwanzigstel
            gruppe["lr"] = a.lernrate * (1 - 0.95 * anteil)
        x, y, runde = daten(spieler(), gegner, a.runden, a.neugier, 4, a.seed * 100_000 + block)
        if block % 25 == 0:                     # dieser Block ist noch nie gelernt worden: erst prüfen
            erklaert, schief = pruefe(netz, x, y, runde)
            m, f = abstand(netz.genom(), [lehrer, lehrer], 40_000, 5)
            print(f"{(time.time() - beginn) / 60:5.1f} min  Block {block:4d}  erklärt {100 * erklaert:5.1f} %  "
                  f"Fehler je Zehntel {' '.join('%+.1f' % s for s in schief)}  gegen 2 Großmeister {m:+.2f} ± {f:.2f}", flush=True)
            speichere(netz, a.name)
            if a.selbst and block and block % 100 == 0:
                gegner = gegner[:2] + gegner[2:][-3:] + [netz.genom()]   # ältere eigene Stände als Gegner
        reihenfolge = torch.randperm(len(x))
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        for i in reihenfolge.split(4096):
            vorhersage = netz(x[i])                     # 1. Netz rechnet
            fehler = ((vorhersage - y[i])**2).mean()    # 2. wie weit daneben?
            optimierer.zero_grad()
            fehler.backward()                           # 3. Richtung für jedes Gewicht
            optimierer.step()                           # 4. kleiner Schritt
        block += 1
    speichere(netz, a.name)
    m, f = abstand(netz.genom(), [lehrer, lehrer], 100_000, 77)
    r, g = abstand(lehrer, [netz.genom()] * 2, 100_000, 78)
    print(f"Fertig: {block} Blöcke. Allein gegen 2 Großmeister {m:+.2f} ± {f:.2f}, Großmeister gegen 2 davon {r:+.2f} ± {g:.2f}")


if __name__ == "__main__":
    main()
