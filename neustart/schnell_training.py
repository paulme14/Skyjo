"""Ausführliches Training des Spaltennetzes mit dem schnellen Weg in C (schnell.py, braucht gcc oder clang).

    python neustart/schnell_training.py --seed 1 --neuronen 64 --generations 1000 --out lauf.npz

Gleicher Gedanke wie spalten_evolution.py, aber mit viel mehr Runden:
- Jede Generation besteht aus der Mitte (Durchschnitt des besten Fünftels) und mutierten Kopien.
- Alle spielen dieselben Runden gegen starke Bots, die Elite, frühere Mitten und Regelbots.
- Fitness ist der Punktabstand zu den Gegnern (`ziel="partie"`).
- Die Mutationsstärke sinkt gleichmäßig auf ein Zehntel (`--sigma-ende`). Dabei werden die
  Unterschiede zwischen den Bots kleiner, also kann die Zahl der Runden wachsen (`--wachstum`).
- Mit `--voll` wird ein volles Netz trainiert (voll_net.py), auch aus einem Spaltennetz als Start.
- Gespeichert wird die Mitte mit der besten Fitness auf festen Validierungsrunden.

Alle zehn Generationen wird der Stand neben der Zieldatei gesichert (`.stand`). Derselbe Aufruf
setzt einen abgebrochenen Lauf dort fort, mit demselben Ergebnis wie ohne Abbruch.
"""
import argparse
import csv
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import schnell
from spalten_net import BEFORE, INPUTS, NEURONS, grow, random_columns
from tisch_engine import PLAYERS, TableRounds, make_table_rounds
from tisch_fitness import RULE_BOT, STALEMATE_PENALTY, load_table_bot
from voll_net import NEURONS_ALL, UNUSED, VOLL, add_full, random_full

BOTS = Path(__file__).parent / "bots_trainiert"
RIVAL = BOTS / "tisch_bot_meister.npz"                  # Gegner in der Validierung
STRONG = [RIVAL, BOTS / "tisch_bot_profi.npz"]          # immer im Pool
ELITE, FREEZE_EVERY, MAX_FROZEN, CHECK_EVERY = 5, 10, 10, 10
KERNE = 1                                           # so viele Blöcke rechnen gleichzeitig (`--kerne`)
BLOCK = 10                                          # so viele Bots spielen auf einmal, spart Speicher
# Nur zum Auswählen des besten Bots, nie zum Trainieren oder für die Endmessung.
VALIDATION = make_table_rounds(36_000, np.random.default_rng([778, 7]))


def play_against(genomes, pool, opponents, rounds):
    """Punktabstand (B, R) samt Strafpunkten. pool: ein Array oder eine Liste davon.
    Sitze wie in `tisch_fitness.evaluate_against`."""
    pool = pool if isinstance(pool, list) else [pool]
    r = len(rounds.decks)
    table, own_seat = np.arange(r), np.arange(r) % PLAYERS

    def margins(i):
        block = genomes[i:i + BLOCK]
        b = len(block)
        seats = np.zeros((b, r, PLAYERS), dtype=np.int64)
        seats[:, table, own_seat] = np.arange(b)[:, None]
        for k in range(PLAYERS - 1):
            seats[:, table, (own_seat + 1 + k) % PLAYERS] = np.where(
                opponents[:, k] == RULE_BOT, RULE_BOT, b + opponents[:, k])
        many = TableRounds(np.tile(rounds.decks, (b, 1)), np.tile(rounds.open_slots, (b, 1, 1)))
        result = schnell.play_table([block, *pool], seats.reshape(-1, PLAYERS), many)
        score = result["score"].reshape(b, r, PLAYERS)
        own = score[:, table, own_seat]
        stalemate = result["finisher"].reshape(b, r) < 0
        return (score.sum(axis=2) - own) / (PLAYERS - 1) - own - STALEMATE_PENALTY * stalemate

    with ThreadPoolExecutor(KERNE) as workers:                  # C rechnet ohne Sperre, Reihenfolge bleibt
        return np.concatenate(list(workers.map(margins, range(0, len(genomes), BLOCK))))


def validate(genomes, rival):
    """100 + Punktabstand: je ein Drittel gegen zwei `rival`, zwei Regelbots und einen von beiden."""
    n = len(VALIDATION.decks)
    opponents = np.zeros((n, 2), dtype=np.int64)
    opponents[n // 3:2 * n // 3] = RULE_BOT
    mixed = np.arange(2 * n // 3, n)
    opponents[mixed, mixed // PLAYERS % 2] = RULE_BOT
    return 100 + play_against(genomes, rival[None], opponents, VALIDATION).mean(axis=1)


def load(path, neurons):
    genome = load_table_bot(path)
    return genome if NEURONS_ALL[len(genome)] == neurons else grow(genome, neurons)


def train(generations, seed, out, start=None, rounds=1000, population=400, rule_bots=0.3,
          sigma_start=0.1, before=True, neurons=32, sigma_end=0.1, growth=1.0, full=False):
    """full: volles Netz mit 58 Eingaben je Spalte, `before` gilt dann nicht.
    before=False: Die Gewichte der drei Eingaben zum Vorspieler bleiben 0.

    sigma_end: Anteil der Mutationsstärke, der am Ende übrig ist.
    growth: So viel mal mehr Runden spielt die letzte Generation als die erste.
    """
    rng = np.random.default_rng([seed, 8])
    if start:
        middle = load_table_bot(start)
        if NEURONS_ALL[len(middle)] != neurons:
            middle = grow(middle, neurons, rng)
        if full and len(middle) not in VOLL:
            middle = add_full(middle[None])[0]
    else:
        middle = (random_full if full else random_columns)(1, rng, neurons)[0]
    trained = np.ones(len(middle), dtype=np.float32)
    if full:
        trained[UNUSED * neurons:(UNUSED + 1) * neurons] = 0
    elif not before:
        trained[BEFORE * neurons:INPUTS * neurons] = 0
    middle, rival = middle * trained, load(RIVAL, neurons)
    strong = np.stack([load(path, neurons) for path in STRONG])
    elite, frozen, best, best_validation, rows, first = middle[None], [], middle, -np.inf, [], 0
    settings = [generations, seed, str(start), rounds, population, rule_bots, sigma_start, before, neurons,
                sigma_end, growth, full]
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
        begin = time.perf_counter()
        validation = ""
        if generation % CHECK_EVERY == 0 or generation == generations:
            if generation > first:
                save(generation)
            validation = round(float(validate(middle[None], rival)[0]), 3)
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
        pool = [strong, elite, *(f[None] for f in frozen)]
        opponents = rng.integers(sum(map(len, pool)), size=(many, 2))
        opponents[rng.random(opponents.shape) < rule_bots] = RULE_BOT
        fit = 100 + play_against(genomes, pool, opponents, make_table_rounds(many, rng)).mean(axis=1)
        ranking = np.argsort(-fit, kind="stable")
        elite, middle = genomes[ranking[:ELITE]], genomes[ranking[:population // 5]].mean(axis=0)
        if (generation + 1) % FREEZE_EVERY == 0:
            frozen = [*frozen, middle][-MAX_FROZEN:]
        rows.append([generation, round(float(fit.max()), 2), round(float(fit[0]), 2), round(sigma, 4), many,
                     round(time.perf_counter() - begin, 2), validation])
    return best


def main():
    parser = argparse.ArgumentParser(description="Ausführliches Training des Spaltennetzes in C.")
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="lauf.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--start", help="Spaltennetz, mit dem das Training beginnt, sonst zufällig")
    parser.add_argument("--neuronen", type=int, choices=sorted(NEURONS.values()), default=32)
    parser.add_argument("--runden", type=int, default=1000, help="Runden pro Bot und Generation, am Anfang")
    parser.add_argument("--wachstum", type=float, default=1.0, help="Faktor für die Runden bis zum Ende")
    parser.add_argument("--bots", type=int, default=400, help="Bots pro Generation")
    parser.add_argument("--regelbots", type=float, default=0.3, help="Anteil der Regelbots unter den Gegnern")
    parser.add_argument("--sigma", type=float, default=0.1, help="Mutationsstärke am Anfang")
    parser.add_argument("--sigma-ende", type=float, default=0.1, help="Anteil davon, der am Ende übrig ist")
    parser.add_argument("--ohne-vorspieler", action="store_true", help="Eingaben zum Vorspieler nicht nutzen")
    parser.add_argument("--voll", action="store_true", help="volles Netz mit 58 Eingaben je Spalte")
    parser.add_argument("--kerne", type=int, default=1, help="Prozessorkerne, am Ergebnis ändert das nichts")
    args = parser.parse_args()
    global KERNE
    KERNE = args.kerne
    train(args.generations, args.seed, args.out, args.start, args.runden, args.bots, args.regelbots,
          args.sigma, not args.ohne_vorspieler, args.neuronen, args.sigma_ende, args.wachstum, args.voll)


if __name__ == "__main__":
    main()
