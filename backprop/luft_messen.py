"""Schritt 1: Wie viele Punkte verschenkt der Großmeister pro Runde?

    python backprop/luft_messen.py --runden 4000 --out backprop/messung/luft.npz

In ausgewählten Stellungen wird jeder mögliche Zug viele Male zu Ende gespielt, alle Züge mit denselben neu
verteilten unbekannten Karten. Danach spielen alle wie der Großmeister. Zwei Proben suchen den besten Zug,
eine dritte misst mit neuen Karten, was er gegenüber dem Zug des Großmeisters bringt.

Ergebnis ist der Gewinn pro Spieler und Runde, wenn einer den gefundenen Zug macht, sobald er in der zweiten
Probe deutlich vorne lag (mehr als zwei Standardfehler). Ohne diese Bedingung wechselt er oft nur aus Zufall.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from netz import lade
from spiel import library, luft, neue_runden


def zusammenfassung(d, per_round, name, mask):
    """Gewinn pro Spieler und Runde aus den Entscheidungen in `mask`, mit doppeltem Standardfehler."""
    switch = d["vorne"] > 2 * np.sqrt(np.maximum(d["vorne_varianz"], 0))
    gain = np.where(mask & switch, d["gewinn"], 0.0)
    print(f"{name:34} {mask.mean() * per_round:5.1f} je Runde, anderer Zug {np.mean(switch[mask]):4.0%}, "
          f"Gewinn {gain.mean() * per_round:6.3f} ± {2 * gain.std() / len(gain)**.5 * per_round:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot", default="tisch_bot_grossmeister")
    parser.add_argument("--runden", type=int, default=4000)
    parser.add_argument("--jede", type=int, default=20, help="etwa jede wievielte Entscheidung untersuchen")
    parser.add_argument("--proben", type=int, nargs=3, default=[100, 400, 400], help="alle Züge, beste vier, Messung")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    a = parser.parse_args()
    genome, cores = lade(a.bot), os.cpu_count()
    library()                                       # einmal übersetzen, bevor mehrere Kerne es brauchen
    start = time.time()

    def part(i):
        rounds = neue_runden(a.runden // cores, np.random.default_rng([a.seed, i, 41]))
        return luft(genome, rounds, a.jede, *a.proben, seed=a.seed * 1000 + i)

    with ThreadPoolExecutor(cores) as workers:
        parts = list(workers.map(part, range(cores)))
    d = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    per_round = sum(p[1] for p in parts) / (a.runden // cores * cores) / 3      # Entscheidungen je Spieler und Runde
    print(f"{len(d['gewinn'])} Stellungen, {per_round:.1f} Entscheidungen je Spieler und Runde, {time.time() - start:.0f} s")
    everything = np.ones(len(d["gewinn"]), bool)
    zusammenfassung(d, per_round, "Alle", everything)
    zusammenfassung(d, per_round, "Ablage nehmen oder ziehen", d["phase"] == 0)
    zusammenfassung(d, per_round, "Gezogene Karte legen", d["phase"] == 1)
    for low, high in ((9, 12), (5, 8), (2, 4), (1, 1)):
        zusammenfassung(d, per_round, f"{low} bis {high} eigene Karten verdeckt",
                        (d["verdeckt"] >= low) & (d["verdeckt"] <= high) & (d["letzte"] == 0))
    zusammenfassung(d, per_round, "Letzte Runde", d["letzte"] == 1)
    zusammenfassung(d, per_round, "Bot beendet, besser nicht", (d["bot_endet"] == 1) & (d["bester_endet"] == 0))
    zusammenfassung(d, per_round, "Bot beendet nicht, besser doch", (d["bot_endet"] == 0) & (d["bester_endet"] == 1))
    if a.out:
        np.savez_compressed(a.out, entscheidungen_je_runde=per_round, proben=a.proben, **d)


if __name__ == "__main__":
    main()
