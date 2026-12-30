"""Ausführliches Training des Spaltennetzes mit dem schnellen Weg in C (schnell.py, braucht gcc oder clang).

    python neustart/schnell_training.py --seed 1 --out lauf.npz --start neustart/bots_trainiert/tisch_bot_spalten.npz

Gleicher Gedanke wie spalten_evolution.py, aber mit viel mehr Runden:
- Jede Generation besteht aus der Mitte (Durchschnitt des besten Fünftels) und mutierten Kopien.
- Alle spielen dieselben Runden gegen `RIVAL`, die Elite, frühere Mitten und Regelbots.
- Fitness ist der Punktabstand zu den Gegnern (`ziel="partie"`).
- Die Mutationsstärke sinkt gleichmäßig auf ein Zehntel.
- Gespeichert wird die Mitte mit der besten Fitness auf festen Validierungsrunden.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import schnell
from spalten_net import BEFORE, HIDDEN_DIM, INPUTS, random_columns
from tisch_engine import PLAYERS, TableRounds, make_table_rounds
from tisch_fitness import RULE_BOT, STALEMATE_PENALTY, load_table_bot

RIVAL = Path(__file__).parent / "bots_trainiert" / "tisch_bot_spalten.npz"
ELITE, FREEZE_EVERY, MAX_FROZEN, CHECK_EVERY = 5, 10, 10, 5
BLOCK = 10                                          # so viele Bots spielen auf einmal, spart Speicher
# Nur zum Auswählen des besten Bots, nie zum Trainieren oder für die Endmessung.
VALIDATION = make_table_rounds(18_000, np.random.default_rng([778, 7]))


def play_against(genomes, pool, opponents, rounds):
    """Punktabstand (B, R) samt Strafpunkten. Sitze wie in `tisch_fitness.evaluate_against`."""
    r = len(rounds.decks)
    table, own_seat = np.arange(r), np.arange(r) % PLAYERS
    margins = []
    for i in range(0, len(genomes), BLOCK):
        block = genomes[i:i + BLOCK]
        b = len(block)
        seats = np.zeros((b, r, PLAYERS), dtype=np.int64)
        seats[:, table, own_seat] = np.arange(b)[:, None]
        for k in range(PLAYERS - 1):
            seats[:, table, (own_seat + 1 + k) % PLAYERS] = np.where(
                opponents[:, k] == RULE_BOT, RULE_BOT, b + opponents[:, k])
        many = TableRounds(np.tile(rounds.decks, (b, 1)), np.tile(rounds.open_slots, (b, 1, 1)))
        result = schnell.play_table([block, pool], seats.reshape(-1, PLAYERS), many)
        score = result["score"].reshape(b, r, PLAYERS)
        own = score[:, table, own_seat]
        stalemate = result["finisher"].reshape(b, r) < 0
        margins.append((score.sum(axis=2) - own) / (PLAYERS - 1) - own - STALEMATE_PENALTY * stalemate)
    return np.concatenate(margins)


def validate(genomes, rival):
    """100 + Punktabstand: je ein Drittel gegen zwei `rival`, zwei Regelbots und einen von beiden."""
    n = len(VALIDATION.decks)
    opponents = np.zeros((n, 2), dtype=np.int64)
    opponents[n // 3:2 * n // 3] = RULE_BOT
    mixed = np.arange(2 * n // 3, n)
    opponents[mixed, mixed // PLAYERS % 2] = RULE_BOT
    return 100 + play_against(genomes, rival[None], opponents, VALIDATION).mean(axis=1)


def train(generations, seed, out, start=None, rounds=1000, population=400, rule_bots=0.3,
          sigma_start=0.1, before=True):
    """before=False: Die Gewichte der drei Eingaben zum Vorspieler bleiben 0."""
    rng = np.random.default_rng([seed, 8])
    middle = load_table_bot(start) if start else random_columns(1, rng)[0]
    trained = np.ones(len(middle), dtype=np.float32)
    if not before:
        trained[BEFORE * HIDDEN_DIM:INPUTS * HIDDEN_DIM] = 0
    middle, rival = middle * trained, load_table_bot(RIVAL)
    elite, frozen, best_validation = middle[None], [], -np.inf
    out = Path(str(out).removesuffix(".npz") + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["generation", "best_fitness", "middle_fitness", "sigma", "seconds", "validation"])
        for generation in range(generations + 1):
            begin = time.perf_counter()
            validation = ""
            if generation % CHECK_EVERY == 0 or generation == generations:
                validation = round(float(validate(middle[None], rival)[0]), 3)
                if validation > best_validation:
                    best_validation = validation
                    np.savez(out, genome=middle, generation=generation, seed=seed, validation_fitness=validation)
            if generation == generations:
                log.writerow([generation, "", "", "", "", validation])
                break
            sigma = sigma_start * 0.1 ** (generation / generations)
            noise = rng.standard_normal((population - 1, len(middle)), dtype=np.float32)
            genomes = np.concatenate([middle[None], middle + noise * trained * np.float32(sigma)])
            pool = np.concatenate([rival[None], elite, *(f[None] for f in frozen)])
            opponents = rng.integers(len(pool), size=(rounds, 2))
            opponents[rng.random(opponents.shape) < rule_bots] = RULE_BOT
            fit = 100 + play_against(genomes, pool, opponents, make_table_rounds(rounds, rng)).mean(axis=1)
            ranking = np.argsort(-fit, kind="stable")
            elite, middle = genomes[ranking[:ELITE]], genomes[ranking[:population // 5]].mean(axis=0)
            if (generation + 1) % FREEZE_EVERY == 0:
                frozen = [*frozen, middle][-MAX_FROZEN:]
            log.writerow([generation, round(fit.max(), 2), round(fit[0], 2), round(sigma, 4),
                          round(time.perf_counter() - begin, 2), validation])
            file.flush()
    with np.load(out) as saved:
        return saved["genome"]


def main():
    parser = argparse.ArgumentParser(description="Ausführliches Training des Spaltennetzes in C.")
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="lauf.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--start", help="Spaltennetz, mit dem das Training beginnt, sonst zufällig")
    parser.add_argument("--runden", type=int, default=1000, help="Runden pro Bot und Generation")
    parser.add_argument("--bots", type=int, default=400, help="Bots pro Generation")
    parser.add_argument("--regelbots", type=float, default=0.3, help="Anteil der Regelbots unter den Gegnern")
    parser.add_argument("--sigma", type=float, default=0.1, help="Mutationsstärke am Anfang")
    parser.add_argument("--ohne-vorspieler", action="store_true", help="Eingaben zum Vorspieler nicht nutzen")
    args = parser.parse_args()
    train(args.generations, args.seed, args.out, args.start, args.runden, args.bots, args.regelbots,
          args.sigma, not args.ohne_vorspieler)


if __name__ == "__main__":
    main()
