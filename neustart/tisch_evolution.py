"""Training am Dreiertisch durch Evolution, ausgehend vom Solo-Bot.

    python neustart/tisch_evolution.py --generations 200 --seed 1 --out tisch.npz

Ablauf wie in `evolution.py`, nur spielen die Kandidaten gegen Gegner aus einem
Pool: der Solo-Bot, die Elite der letzten Generation und eingefrorene frühere Bots.
Jede Runde lost zwei Gegner aus, für alle Kandidaten dieselben.

Der beste Bot wird auf festen Validierungsrunden gegen zwei Solo-Bots bestimmt.
TABLE_TEST_ROUNDS dienen nur der Anzeige.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from evolution import (CHECK_EVERY, CHUNKS, ELITE, POPULATION, ROUNDS, evaluate_parallel,
                       next_generation, sigma_at)
from tisch_engine import make_table_rounds
from tisch_fitness import TABLE_TEST_ROUNDS, evaluate_against, fitness, load_table_bot

FREEZE_EVERY = 20       # alle so viele Generationen kommt der beste Bot in den Pool
MAX_FROZEN = 10         # nur die jüngsten bleiben
START_BOT = Path(__file__).parent / "bots_trainiert" / "bester_bot.npz"

# Feste Runden zur Auswahl des besten Bots, getrennt von Training und Test.
TABLE_VALIDATION_ROUNDS = make_table_rounds(1000, np.random.default_rng(778))

TEST_COLUMNS = ["points", "win_rate", "stalemate", "turns", "finished", "doubled"]


def evaluate_against_two(pool, genomes, opponent, rounds):
    """Alle Kandidaten gegen zwei Kopien von `opponent` (2593,)."""
    both = np.zeros((len(rounds.decks), 2), dtype=np.int64)
    return evaluate_parallel(pool, genomes, opponent[None], both, rounds, evaluate_fn=evaluate_against)


def summary(result, prefix):
    """Mittelwerte für die Anzeige. `finished` und `doubled` sind Anteile aller Runden."""
    doubled = result["score"] != result["raw"]
    values = [result["score"], result["won"], result["stalemate"], result["turns"],
              result["finished"], doubled]
    return {f"{prefix}_{name}": round(float(v.mean()), 3) for name, v in zip(TEST_COLUMNS, values)}


def train(generations, seed, out, start=START_BOT, workers=1):
    """Trainiert und speichert den besten Bot und den Verlauf. Gibt sein Genom zurück."""
    rng = np.random.default_rng(seed)
    solo = load_table_bot(start)
    noise = rng.standard_normal((POPULATION - 1, len(solo)), dtype=np.float32)
    genomes = np.concatenate([solo[None], solo + noise * np.float32(sigma_at(0))])
    elite, frozen = solo[None], []
    out = Path(out).with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    pool = mp.Pool(workers) if workers > 1 else None
    best, best_validation = solo, -np.inf
    columns = ["generation", "best_fitness", "mean_fitness", "sigma", "seconds", "validation_fitness",
               *(f"solo_{c}" for c in TEST_COLUMNS), *(f"self_{c}" for c in TEST_COLUMNS)]
    try:
        with open(out.with_suffix(".csv"), "w", newline="") as file:
            log = csv.DictWriter(file, columns)
            log.writeheader()
            for generation in range(generations):
                start_time = time.perf_counter()
                sigma = sigma_at(generation)
                rivals = np.concatenate([solo[None], *(f[None] for f in frozen), elite])
                opponents = rng.integers(len(rivals), size=(ROUNDS, 2))
                fit = fitness(evaluate_parallel(pool, genomes, rivals, opponents,
                                                make_table_rounds(ROUNDS, rng),
                                                evaluate_fn=evaluate_against))
                elite = genomes[np.argsort(-fit, kind="stable")[:ELITE]]
                if (generation + 1) % FREEZE_EVERY == 0:
                    frozen = [*frozen, elite[0]][-MAX_FROZEN:]
                genomes = next_generation(genomes, fit, sigma, rng)
                row = {"generation": generation, "best_fitness": round(fit.max(), 2),
                       "mean_fitness": round(fit.mean(), 2), "sigma": round(sigma, 4),
                       "seconds": round(time.perf_counter() - start_time, 3)}

                if generation % CHECK_EVERY == 0 or generation == generations - 1:
                    # In der ersten Prüfung tritt auch der Startbot an, er ist die Messlatte.
                    candidates = elite if generation else np.concatenate([solo[None], elite])
                    validation = fitness(evaluate_against_two(pool, candidates, solo,
                                                              TABLE_VALIDATION_ROUNDS))
                    if validation.max() > best_validation:
                        best, best_validation = candidates[validation.argmax()], validation.max()
                        np.savez(out, genome=best, generation=generation, seed=seed,
                                 validation_fitness=best_validation)
                    row["validation_fitness"] = round(best_validation, 2)
                    for prefix, rival in (("solo", solo), ("self", best)):      # nur zur Anzeige
                        test = evaluate_against_two(pool, best[None], rival, TABLE_TEST_ROUNDS)
                        row |= summary(test, prefix)
                    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                log.writerow(row)
                file.flush()
    finally:
        if pool:
            pool.terminate()
    return best


def main():
    parser = argparse.ArgumentParser(description="Trainiert den Skyjo-Bot am Dreiertisch.")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="tisch.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--start", default=START_BOT, help="Bot, mit dem das Training beginnt")
    parser.add_argument("--workers", type=int, default=min(CHUNKS, os.cpu_count() or 1))
    args = parser.parse_args()
    train(args.generations, args.seed, args.out, args.start, args.workers)


if __name__ == "__main__":
    main()
