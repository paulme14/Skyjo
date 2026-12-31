"""Trainiert das mehrstufige Netz (netz.py), Start ist der Großmeister.

    python mehrstufig/training.py --seed 31 --kerne 4 --out lauf.npz

- Jede Generation besteht aus der Mitte (Durchschnitt des besten Fünftels) und mutierten Kopien.
- Alle spielen dieselben Runden gegen Großmeister und Meister, die Elite, frühere Mitten und Regelbots.
- Fitness ist 100 + Punktabstand zu den Gegnern, 20 Strafpunkte bei Stillstand.
- Die Gewichte vom Großmeister sind schon gut und mutieren nur halb so stark wie die neuen.
- Die Mutationsstärke sinkt, die Zahl der Runden wächst.
- Gespeichert wird die Mitte mit der besten Fitness auf festen Validierungsrunden.
- Mit `--ohne-stufe2` bleibt die Korrektur 0: der Vergleich, ob die zweite Stufe etwas bringt.

Alle zehn Generationen wird der Stand neben der Zieldatei gesichert (`.stand`). Derselbe Aufruf setzt
einen abgebrochenen Lauf fort, mit demselben Ergebnis wie ohne Abbruch.
"""
import argparse
import csv
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from netz import NEURONEN, UNBENUTZT, ZWEITE_STUFE, aus_grossmeister, lade
from spiel import REGELBOT, Runden, neue_runden, spiele

ELITE, FREEZE_EVERY, MAX_FROZEN, CHECK_EVERY = 5, 10, 10, 10
BLOCK = 10                              # so viele Bots spielen auf einmal, spart Speicher
SCHONUNG = 0.5                          # Mutationsstärke der alten Gewichte gegenüber den neuen
STRAFE = 20                             # bei Stillstand
RIVALE = lade("tisch_bot_grossmeister")[None]
STARK = [RIVALE, lade("tisch_bot_meister")[None]]       # immer unter den Gegnern
# Nur zum Auswählen des besten Bots, nie zum Trainieren oder für die Endmessung.
VALIDIERUNG = neue_runden(36_000, np.random.default_rng([779, 7]))


def abstaende(genomes, pool, opponents, rounds, kerne=1):
    """Punktabstand (B, R) samt Strafpunkten. pool: Liste von Arrays, opponents (R, 2): Nummer darin."""
    r = len(rounds.decks)
    table, own_seat = np.arange(r), np.arange(r) % 3

    def block(i):
        bots = genomes[i:i + BLOCK]
        b = len(bots)
        seats = np.zeros((b, r, 3), dtype=np.int64)
        seats[:, table, own_seat] = np.arange(b)[:, None]
        for k in range(2):
            seats[:, table, (own_seat + 1 + k) % 3] = np.where(
                opponents[:, k] == REGELBOT, REGELBOT, b + opponents[:, k])
        many = Runden(np.tile(rounds.decks, (b, 1)), np.tile(rounds.open_slots, (b, 1, 1)))
        result = spiele([bots, *pool], seats.reshape(-1, 3), many)
        score = result["score"].reshape(b, r, 3)
        own = score[:, table, own_seat]
        return (score.sum(axis=2) - own) / 2 - own - STRAFE * (result["finisher"].reshape(b, r) < 0)

    with ThreadPoolExecutor(kerne) as workers:
        return np.concatenate(list(workers.map(block, range(0, len(genomes), BLOCK))))


def validiere(genome):
    """100 + Punktabstand: je ein Drittel gegen zwei Großmeister, zwei Regelbots und einen von beiden."""
    n = len(VALIDIERUNG.decks)
    opponents = np.zeros((n, 2), dtype=np.int64)
    opponents[n // 3:2 * n // 3] = REGELBOT
    mixed = np.arange(2 * n // 3, n)
    opponents[mixed, mixed // 3 % 2] = REGELBOT
    return 100 + abstaende(genome[None], [RIVALE], opponents, VALIDIERUNG).mean()


def trainiere(generations, seed, out, rounds=1000, growth=2.0, population=400, rule_bots=0.3,
              sigma_start=0.04, sigma_end=0.15, stufe2=True, kerne=1):
    """sigma_end: Anteil der Mutationsstärke am Ende. growth: so viel mal mehr Runden am Ende."""
    rng = np.random.default_rng([seed, 9])
    neurons = np.load(Path(__file__).parent / "messung" / "neuronen.npz")
    middle = aus_grossmeister(RIVALE[0], rng, neurons["mittel"], neurons["streuung"])
    trained = np.ones(len(middle), dtype=np.float32)
    trained[:ZWEITE_STUFE.start] = SCHONUNG
    trained[UNBENUTZT * NEURONEN:(UNBENUTZT + 1) * NEURONEN] = 0
    if not stufe2:
        trained[ZWEITE_STUFE] = 0
    elite, frozen, best, best_validation, rows, first = middle[None], [], middle, -np.inf, [], 0
    settings = [generations, seed, rounds, growth, population, rule_bots, sigma_start, sigma_end, stufe2, SCHONUNG]
    out = Path(str(out).removesuffix(".npz") + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    state = out.with_suffix(".stand")
    if state.exists():
        saved = pickle.loads(state.read_bytes())
        if saved["settings"] != settings:
            raise ValueError(f"{state} gehört zu einem Lauf mit anderen Einstellungen.")
        first, middle, elite, frozen, best, best_validation, rows = (
            saved[k] for k in ("first", "middle", "elite", "frozen", "best", "best_validation", "rows"))
        rng.bit_generator.state = saved["rng"]

    def save(generation):
        part = state.with_suffix(".teil")
        part.write_bytes(pickle.dumps(dict(
            settings=settings, first=generation, middle=middle, elite=elite, frozen=frozen, best=best,
            best_validation=best_validation, rows=rows, rng=rng.bit_generator.state)))
        part.replace(state)
        with open(out.with_suffix(".csv"), "w", newline="") as file:
            log = csv.writer(file)
            log.writerow(["generation", "best_fitness", "middle_fitness", "sigma", "rounds", "seconds", "validation"])
            log.writerows(rows)

    for generation in range(first, generations + 1):
        begin, validation = time.perf_counter(), ""
        if generation % CHECK_EVERY == 0 or generation == generations:
            if generation > first:
                save(generation)
            validation = round(float(validiere(middle)), 3)
            if validation > best_validation:
                best, best_validation = middle, validation
                np.savez(out, genome=best, generation=generation, seed=seed, validation_fitness=validation)
        if generation == generations:
            rows.append([generation, "", "", "", "", "", validation])
            save(generation + 1)
            break
        progress = generation / generations
        sigma, many = sigma_start * sigma_end ** progress, round(rounds * growth ** progress)
        noise = rng.standard_normal((population - 1, len(middle)), dtype=np.float32)
        genomes = np.concatenate([middle[None], middle + noise * trained * np.float32(sigma)])
        pool = [*STARK, elite, *(f[None] for f in frozen)]
        opponents = rng.integers(sum(map(len, pool)), size=(many, 2))
        opponents[rng.random(opponents.shape) < rule_bots] = REGELBOT
        fit = 100 + abstaende(genomes, pool, opponents, neue_runden(many, rng), kerne).mean(axis=1)
        ranking = np.argsort(-fit, kind="stable")
        elite, middle = genomes[ranking[:ELITE]], genomes[ranking[:population // 5]].mean(axis=0)
        if (generation + 1) % FREEZE_EVERY == 0:
            frozen = [*frozen, middle][-MAX_FROZEN:]
        rows.append([generation, round(float(fit.max()), 2), round(float(fit[0]), 2), round(sigma, 4), many,
                     round(time.perf_counter() - begin, 2), validation])
    return best


def main():
    parser = argparse.ArgumentParser(description="Trainiert das mehrstufige Netz.")
    parser.add_argument("--generations", type=int, default=400)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", default="lauf.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--runden", type=int, default=1000, help="Runden pro Bot und Generation, am Anfang")
    parser.add_argument("--wachstum", type=float, default=2.0, help="Faktor für die Runden bis zum Ende")
    parser.add_argument("--bots", type=int, default=400, help="Bots pro Generation")
    parser.add_argument("--regelbots", type=float, default=0.3, help="Anteil der Regelbots unter den Gegnern")
    parser.add_argument("--sigma", type=float, default=0.04, help="Mutationsstärke am Anfang")
    parser.add_argument("--sigma-ende", type=float, default=0.15, help="Anteil davon, der am Ende übrig ist")
    parser.add_argument("--ohne-stufe2", action="store_true", help="zum Vergleich: Korrektur bleibt 0")
    parser.add_argument("--kerne", type=int, default=1, help="Prozessorkerne, am Ergebnis ändert das nichts")
    a = parser.parse_args()
    trainiere(a.generations, a.seed, a.out, a.runden, a.wachstum, a.bots, a.regelbots, a.sigma, a.sigma_ende,
              not a.ohne_stufe2, a.kerne)


if __name__ == "__main__":
    main()
