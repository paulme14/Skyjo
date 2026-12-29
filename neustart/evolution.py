"""Training durch Evolution.

    python neustart/evolution.py --generations 200 --seed 1 --out bot.npz

Pro Generation spielen alle 100 Bots dieselben 100 neuen Runden. Die besten 5
bleiben unverändert, die besten 20 sind Eltern der 95 Kinder (Kopie + Mutation).

Gespeichert werden der beste Bot (`bot.npz`, Schlüssel `genome`) und der Verlauf
(`bot.csv`). Welcher Bot der beste ist, entscheiden eigene Validierungsrunden:
Dort tritt regelmäßig die Elite an. TEST_ROUNDS dienen nur der Anzeige.

Fitness und Validierung enthalten die Strafpunkte für verdeckte Karten,
`test_points` ist die reine Punktzahl.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from engine import make_rounds
from fitness import TEST_ROUNDS, evaluate, fitness, goal_rate
from net import random_genomes

POPULATION = 100
ROUNDS = 100
ELITE = 5
PARENTS = 20
CHECK_EVERY = 10        # alle so viele Generationen Validierung und Test
CHUNKS = 4              # Teile, in die die Population für die Prozesse zerlegt wird

# Mutationsstärke: Auf jedes Gewicht kommt eine normalverteilte Zufallszahl mit
# dieser Streuung. Startwert etwa ein Drittel der anfänglichen Gewichte (0,16),
# dann langsam kleiner bis zur Untergrenze. Ein Startwert zum Ausprobieren.
SIGMA_START, SIGMA_END, SIGMA_DECAY = 0.05, 0.01, 0.995

# Feste Runden zur Auswahl des besten Bots, getrennt von Training und Test.
VALIDATION_ROUNDS = make_rounds(1000, np.random.default_rng(777))


def sigma_at(generation):
    """Mutationsstärke in dieser Generation."""
    return max(SIGMA_END, SIGMA_START * SIGMA_DECAY ** generation)


def next_generation(genomes, fit, sigma, rng):
    """Elite unverändert, dazu mutierte Kopien zufällig gewählter Eltern."""
    ranking = np.argsort(-fit, kind="stable")
    elite = genomes[ranking[:ELITE]]
    parents = genomes[rng.choice(ranking[:PARENTS], size=len(genomes) - ELITE)]
    noise = rng.standard_normal(parents.shape, dtype=np.float32) * np.float32(sigma)
    return np.concatenate([elite, parents + noise])


def evaluate_parallel(pool, genomes, *args, evaluate_fn=None):
    """Wie `evaluate(genomes, *args)`, auf mehrere Prozesse verteilt. Gleiches Ergebnis.

    Mit `evaluate_fn` läuft statt `evaluate` eine andere Funktion, z. B. am Dreiertisch.
    """
    evaluate_fn = evaluate_fn or evaluate
    if pool is None:
        return evaluate_fn(genomes, *args)
    chunks = np.array_split(genomes, min(CHUNKS, len(genomes)))
    parts = pool.starmap(evaluate_fn, [(chunk, *args) for chunk in chunks])
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def train(generations, seed, out, workers=1):
    """Trainiert und speichert den besten Bot und den Verlauf. Gibt sein Genom zurück."""
    rng = np.random.default_rng(seed)
    genomes = random_genomes(POPULATION, rng)
    best, best_validation = genomes[0], -np.inf
    out = Path(str(out).removesuffix(".npz") + ".npz")      # Punkte im Namen bleiben erhalten
    out.parent.mkdir(parents=True, exist_ok=True)
    pool = mp.Pool(workers) if workers > 1 else None
    columns = ["generation", "best_fitness", "mean_fitness", "sigma", "seconds",
               "validation_fitness", "test_points", "test_revealed", "test_goal_rate"]
    try:
        with open(out.with_suffix(".csv"), "w", newline="") as file:
            log = csv.DictWriter(file, columns)
            log.writeheader()
            for generation in range(generations):
                start = time.perf_counter()
                sigma = sigma_at(generation)
                fit = fitness(evaluate_parallel(pool, genomes, make_rounds(ROUNDS, rng)))
                elite = genomes[np.argsort(-fit, kind="stable")[:ELITE]]
                genomes = next_generation(genomes, fit, sigma, rng)
                row = {"generation": generation, "best_fitness": round(fit.max(), 2),
                       "mean_fitness": round(fit.mean(), 2), "sigma": round(sigma, 4),
                       "seconds": round(time.perf_counter() - start, 3)}

                if generation % CHECK_EVERY == 0 or generation == generations - 1:
                    validation = fitness(evaluate(elite, VALIDATION_ROUNDS))
                    if validation.max() > best_validation:
                        best, best_validation = elite[validation.argmax()], validation.max()
                        np.savez(out, genome=best, generation=generation, seed=seed,
                                 validation_fitness=best_validation)
                    test = evaluate(best[None], TEST_ROUNDS)        # nur zur Anzeige
                    row |= {"validation_fitness": round(best_validation, 2),
                            "test_points": round(test["score"].mean(), 2),
                            "test_revealed": round(test["revealed"].mean(), 3),
                            "test_goal_rate": round(goal_rate(test)[0], 3)}
                    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                log.writerow(row)
                file.flush()
    finally:
        if pool:
            pool.terminate()
    return best


def main():
    parser = argparse.ArgumentParser(description="Trainiert den Skyjo-Bot durch Evolution.")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="bot.npz", help="Zieldatei, der Verlauf kommt daneben als .csv")
    parser.add_argument("--workers", type=int, default=min(CHUNKS, os.cpu_count() or 1))
    args = parser.parse_args()
    train(args.generations, args.seed, args.out, args.workers)


if __name__ == "__main__":
    main()
