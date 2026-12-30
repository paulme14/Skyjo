"""Training des Spaltennetzes am Dreiertisch, von null oder von einem Spaltennetz aus.

    python neustart/spalten_evolution.py --generations 300 --seed 1 --out spalten.npz

Fitness ist der Punktabstand zu den Gegnern (`ziel="partie"` in tisch_fitness.py).
Jede Generation besteht aus der Mitte (dem Durchschnitt der 20 besten der letzten
Generation) und 99 mutierten Kopien davon. Gegner kommen aus einem Pool: feste starke
Bots, die Elite der letzten Generation, eingefrorene frühere Mitten. Dazu Regelbots.

Der beste Bot wird auf festen Validierungsrunden gegen `RIVAL` und Regelbots bestimmt,
nie auf den Testrunden.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from evolution import CHECK_EVERY, CHUNKS, ELITE, PARENTS, POPULATION, evaluate_parallel
from spalten_net import random_columns
from tisch_engine import make_table_rounds
from tisch_evolution import FREEZE_EVERY, MAX_FROZEN, validate
from tisch_fitness import RULE_BOT, evaluate_against, fitness, load_table_bot

BOTS = Path(__file__).parent / "bots_trainiert"
RIVAL = BOTS / "tisch_bot_sieg.npz"             # Gegner in der Validierung
STRONG = [RIVAL, BOTS / "tisch_bot_lang.npz"]   # immer im Pool
SIGMA_DECAY, SIGMA_FLOOR = 0.99, 0.15           # Abklingen pro Generation, untere Grenze


def sigma_at(generation, start):
    return start * max(SIGMA_FLOOR, SIGMA_DECAY ** generation)


def children(middle, sigma, rng):
    """Die Mitte unverändert und 99 mutierte Kopien."""
    noise = rng.standard_normal((POPULATION - 1, len(middle)), dtype=np.float32)
    return np.concatenate([middle[None], middle + noise * np.float32(sigma)])


def train(generations, seed, out, start=None, workers=1, rounds=600, rule_bots=0.3, sigma_start=0.1):
    """Trainiert, speichert den besten Bot und den Verlauf und gibt sein Genom zurück."""
    rng = np.random.default_rng([seed, 6])      # nie derselbe Strom wie bei den festen Prüfrunden
    middle = load_table_bot(start) if start else random_columns(1, rng)[0]
    strong, rival = np.stack([load_table_bot(p) for p in STRONG]), load_table_bot(RIVAL)
    genomes, elite, frozen = children(middle, sigma_at(0, sigma_start), rng), middle[None], []
    best, best_validation = middle, -np.inf
    out = Path(str(out).removesuffix(".npz") + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    pool = mp.Pool(workers) if workers > 1 else None
    try:
        with open(out.with_suffix(".csv"), "w", newline="") as file:
            log = csv.DictWriter(file, ["generation", "best_fitness", "mean_fitness", "sigma",
                                        "seconds", "validation", "best_validation"])
            log.writeheader()
            for generation in range(generations):
                start_time, sigma = time.perf_counter(), sigma_at(generation, sigma_start)
                own = np.concatenate([elite, *(f[None] for f in frozen)])
                opponents = rng.integers(len(strong) + len(own), size=(rounds, 2))
                opponents[rng.random(opponents.shape) < rule_bots] = RULE_BOT
                fit = fitness(evaluate_parallel(pool, genomes, [strong, own], opponents,
                                                make_table_rounds(rounds, rng),
                                                evaluate_fn=evaluate_against), "partie")
                ranking = np.argsort(-fit, kind="stable")
                elite, middle = genomes[ranking[:ELITE]], genomes[ranking[:PARENTS]].mean(axis=0)
                if (generation + 1) % FREEZE_EVERY == 0:
                    frozen = [*frozen, middle][-MAX_FROZEN:]
                genomes = children(middle, sigma_at(generation + 1, sigma_start), rng)
                row = {"generation": generation, "best_fitness": round(fit.max(), 2),
                       "mean_fitness": round(fit.mean(), 2), "sigma": round(sigma, 4)}
                if generation % CHECK_EVERY == 0 or generation == generations - 1:
                    candidates = np.concatenate([middle[None], elite])
                    validation = validate(pool, candidates, rival, True, "partie")
                    if validation.max() > best_validation:
                        best, best_validation = candidates[validation.argmax()], validation.max()
                        np.savez(out, genome=best, generation=generation, seed=seed,
                                 validation_fitness=best_validation)
                    row |= {"validation": round(validation[0], 2), "best_validation": round(best_validation, 2)}
                row["seconds"] = round(time.perf_counter() - start_time, 2)
                if "validation" in row:
                    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                log.writerow(row)
                file.flush()
    finally:
        if pool:
            pool.terminate()
    return best


def main():
    parser = argparse.ArgumentParser(description="Trainiert das Spaltennetz am Dreiertisch.")
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="spalten.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--start", help="Spaltennetz, mit dem das Training beginnt, sonst zufällig")
    parser.add_argument("--runden", type=int, default=600, help="Runden pro Generation")
    parser.add_argument("--regelbots", type=float, default=0.3, help="Anteil der Regelbots unter den Gegnern")
    parser.add_argument("--sigma", type=float, default=0.1, help="Mutationsstärke am Anfang")
    parser.add_argument("--workers", type=int, default=min(CHUNKS, os.cpu_count() or 1))
    args = parser.parse_args()
    train(args.generations, args.seed, args.out, args.start, args.workers, args.runden,
          args.regelbots, args.sigma)


if __name__ == "__main__":
    main()
