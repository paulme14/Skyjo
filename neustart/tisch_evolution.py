"""Training am Dreiertisch durch Evolution, ausgehend vom Solo-Bot.

    python neustart/tisch_evolution.py --generations 200 --seed 1 --out tisch.npz

Ablauf wie in `evolution.py`, nur spielen die Kandidaten gegen Gegner aus einem
Pool: der Solo-Bot, die Elite der letzten Generation und eingefrorene frühere Bots.
Jede Runde lost zwei Gegner aus, für alle Kandidaten dieselben.

Mit `--regelbots 0.3` ist jeder Gegnerplatz mit 30 % Wahrscheinlichkeit ein Regelbot.
Er beendet früh, so lernt der Bot, auf fast fertige Gegner zu reagieren.

Mit `--druck` wählt man, wie der Bot die Gegner sieht: `rueckstand` (Standard, wie viele
Karten er nach dem Zug noch hinter dem schnellsten Gegner liegt) oder `gegner` (nur
dessen verdeckte Karten). Die Gewichte der anderen Eingabe sind 0 und bleiben es.

Mit `--ziel siege` zählt statt der Punkte der Anteil gewonnener Runden, mit
`--ziel partie` der Punktabstand zu den Gegnern. In beiden Fällen ist der
Startbot der feste Gegner, im Pool zusätzlich und in der Validierung statt des Solo-Bots:
Gewinnen soll der Bot gegen starke Gegner. `--ausblick` trainiert die zehn Eingaben zu
Paaren und zum Vorsprung beim Beenden mit (`outlook` in net.py).

Mit `--mitteln` haben alle Kinder dasselbe Elternteil: den Durchschnitt der Gewichte der
20 besten Bots. Glückstreffer einzelner Bots mitteln sich so heraus. `--sigma` stellt die
Mutationsstärke am Anfang ein.

Der beste Bot wird auf festen Validierungsrunden gegen feste Gegner bestimmt: zwei
Solo-Bots, mit Regelbots im Training je zu einem Drittel gegen zwei Solo-Bots, zwei
Regelbots und einen von jedem.
TABLE_TEST_ROUNDS dienen nur der Anzeige.

Drei Einstellungen weichen vom Solotraining ab, gewählt in Vergleichsläufen:
- Kleinere Mutationen (0,015 statt 0,05): Der Start ist ein fertiger Bot, große
  Änderungen machen ihn meist schlechter.
- Größere Mutationen (0,05) nur für die Gewichte der beiden Druck-Eingaben: Sie
  beginnen bei 0 und müssen erst gelernt werden.
- 300 statt 100 Runden pro Generation: Die Bots unterscheiden sich wenig, mit
  mehr Runden entscheidet seltener das Kartenglück über die Auswahl.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from evolution import (CHECK_EVERY, CHUNKS, ELITE, PARENTS, POPULATION, evaluate_parallel,
                       next_generation)
from net import (BACKLOG, FASTEST, GENOME_DIM_TISCH, HIDDEN_DIM, INPUT_DIM, LAST_ROUND, OUTLOOK,
                 TABLE_INPUTS)
from tisch_engine import TableRounds, make_table_rounds
from tisch_fitness import (RULE_BOT, TABLE_TEST_ROUNDS, evaluate_against, fitness,
                           load_table_bot)

ROUNDS = 300
SIGMA_START, SIGMA_PRESSURE = 0.015, 0.05       # alle Gewichte / Gewichte der Druck-Eingaben
SIGMA_DECAY, SIGMA_FLOOR = 0.995, 0.2           # Abklingen pro Generation, höchstens auf ein Fünftel
FREEZE_EVERY = 20       # alle so viele Generationen kommt der beste Bot in den Pool
MAX_FROZEN = 10         # nur die jüngsten bleiben
SOLO_BOT = Path(__file__).parent / "bots_trainiert" / "bester_bot.npz"     # immer im Pool
START_BOT = SOLO_BOT

# Feste Runden zur Auswahl des besten Bots, getrennt von Training und Test.
TABLE_VALIDATION_ROUNDS = make_table_rounds(1000, np.random.default_rng(778))

TEST_COLUMNS = ["points", "win_rate", "stalemate", "turns", "finished", "doubled"]


def trained_weights(druck, ausblick=False):
    """Index der trainierten Gewichte im Genom (2945,), 2593 oder mit Ausblick 2913.

    Die gewählte Druck-Eingabe steht immer an derselben Stelle, vor der letzten Runde.
    So bekommen alle übrigen Gewichte bei beiden Varianten dieselben Zufallszahlen.
    """
    inputs = [*range(INPUT_DIM), {"gegner": FASTEST, "rueckstand": BACKLOG}[druck], LAST_ROUND]
    if ausblick:
        inputs += range(OUTLOOK, TABLE_INPUTS)
    blocks = np.arange(GENOME_DIM_TISCH)[:TABLE_INPUTS * HIDDEN_DIM].reshape(-1, HIDDEN_DIM)
    return np.concatenate([blocks[inputs].ravel(), np.arange(blocks.size, GENOME_DIM_TISCH)])


def expand(weights, index):
    """Trainierte Gewichte -> vollständige Genome (B, 2945), der Rest ist 0."""
    genomes = np.zeros((len(weights), GENOME_DIM_TISCH), dtype=np.float32)
    genomes[:, index] = weights
    return genomes


def sigma_at(generation):
    """Mutationsstärke in dieser Generation, ohne die Eingaben zum Tisch."""
    return SIGMA_START * max(SIGMA_FLOOR, SIGMA_DECAY ** generation)


def sigma_per_weight(sigma, size):
    """Mutationsstärke je trainiertem Gewicht (size,), bei Druck und Ausblick größer."""
    sigmas = np.full(size, sigma, dtype=np.float32)
    sigmas[INPUT_DIM * HIDDEN_DIM:size - 2 * HIDDEN_DIM - 1] *= SIGMA_PRESSURE / SIGMA_START
    return sigmas


def evaluate_against_two(pool, genomes, opponent, rounds, opponents=None):
    """Alle Kandidaten gegen zwei Kopien von `opponent` (2945,).

    `opponents (R, 2)` ändert das: 0 steht für `opponent`, RULE_BOT für den Regelbot.
    """
    if opponents is None:
        opponents = np.zeros((len(rounds.decks), 2), dtype=np.int64)
    return evaluate_parallel(pool, genomes, opponent[None], opponents, rounds,
                             evaluate_fn=evaluate_against)


def validate(pool, genomes, rival, with_rule_bots, ziel="punkte"):
    """Validierungsfitness der Kandidaten gegen `rival` und Regelbots, siehe oben."""
    rounds = TABLE_VALIDATION_ROUNDS
    if not with_rule_bots:
        return fitness(evaluate_against_two(pool, genomes, rival, rounds), ziel)
    third = len(rounds.decks) // 3      # drei gleich große Teile, ein Rest bleibt ungenutzt
    opponents = np.zeros((3 * third, 2), dtype=np.int64)
    opponents[third:2 * third] = RULE_BOT
    mixed = np.arange(2 * third, 3 * third)
    opponents[mixed, mixed % 2] = RULE_BOT
    rounds = TableRounds(*(part[:3 * third] for part in rounds))
    return fitness(evaluate_against_two(pool, genomes, rival, rounds, opponents), ziel)


def summary(result, prefix):
    """Mittelwerte für die Anzeige. `finished` und `doubled` sind Anteile aller Runden."""
    doubled = result["score"] != result["raw"]
    values = [result["score"], result["won"], result["stalemate"], result["turns"],
              result["finished"], doubled]
    return {f"{prefix}_{name}": round(float(v.mean()), 3) for name, v in zip(TEST_COLUMNS, values)}


def train(generations, seed, out, start=START_BOT, workers=1, rule_bots=0.0,
          druck="rueckstand", ziel="punkte", ausblick=False,
          runden=None, mitteln=False, sigma_start=SIGMA_START):
    """Trainiert und speichert den besten Bot und den Verlauf. Gibt sein Genom zurück.

    rule_bots: Wahrscheinlichkeit, dass ein Gegnerplatz ein Regelbot ist.
    druck: "rueckstand" oder "gegner", ziel: "punkte", "siege" oder "partie", ausblick: siehe oben.
    runden: Runden pro Generation, sonst ROUNDS. mitteln, sigma_start: siehe oben.
    """
    rng, runden = np.random.default_rng(seed), runden or ROUNDS
    index = trained_weights(druck, ausblick)
    solo, first = load_table_bot(SOLO_BOT), load_table_bot(start)[index]
    rival = load_table_bot(start) if ziel != "punkte" else solo
    noise = rng.standard_normal((POPULATION - 1, len(first)), dtype=np.float32)
    weights = np.concatenate([first[None], first + noise * np.float32(sigma_at(0) * sigma_start / SIGMA_START)])
    first = expand(first[None], index)[0]       # Startbot ohne die nicht genutzte Eingabe
    elite, frozen = first[None], []
    out = Path(str(out).removesuffix(".npz") + ".npz")      # Punkte im Namen bleiben erhalten
    out.parent.mkdir(parents=True, exist_ok=True)
    pool = mp.Pool(workers) if workers > 1 else None
    best, best_validation = first, -np.inf
    columns = ["generation", "best_fitness", "mean_fitness", "sigma", "seconds", "validation_fitness",
               *(f"{prefix}_{c}" for prefix in ("solo", "self", "rule") for c in TEST_COLUMNS)]
    try:
        with open(out.with_suffix(".csv"), "w", newline="") as file:
            log = csv.DictWriter(file, columns)
            log.writeheader()
            for generation in range(generations):
                start_time = time.perf_counter()
                sigma = sigma_at(generation) * sigma_start / SIGMA_START
                genomes = expand(weights, index)
                strong = [rival[None]] if ziel != "punkte" else []
                rivals = np.concatenate([solo[None], *strong, *(f[None] for f in frozen), elite])
                opponents = rng.integers(len(rivals), size=(runden, 2))
                if rule_bots > 0:
                    opponents[rng.random(opponents.shape) < rule_bots] = RULE_BOT
                fit = fitness(evaluate_parallel(pool, genomes, rivals, opponents,
                                                make_table_rounds(runden, rng),
                                                evaluate_fn=evaluate_against), ziel)
                elite = genomes[np.argsort(-fit, kind="stable")[:ELITE]]
                if (generation + 1) % FREEZE_EVERY == 0:
                    frozen = [*frozen, elite[0]][-MAX_FROZEN:]
                sigmas = sigma_per_weight(sigma, len(index))
                if mitteln:
                    middle = weights[np.argsort(-fit, kind="stable")[:PARENTS]].mean(axis=0)
                    noise = rng.standard_normal((POPULATION - 1, len(index)), dtype=np.float32)
                    weights = np.concatenate([middle[None], middle + noise * sigmas])
                else:
                    weights = next_generation(weights, fit, sigmas, rng)
                row = {"generation": generation, "best_fitness": round(fit.max(), 2),
                       "mean_fitness": round(fit.mean(), 2), "sigma": round(sigma, 4),
                       "seconds": round(time.perf_counter() - start_time, 3)}

                if generation % CHECK_EVERY == 0 or generation == generations - 1:
                    # In der ersten Prüfung tritt auch der Startbot an, er ist die Messlatte.
                    candidates = elite if generation else np.concatenate([first[None], elite])
                    if mitteln:
                        candidates = np.concatenate([candidates, expand(middle[None], index)])
                    validation = validate(pool, candidates, rival, rule_bots > 0, ziel)
                    if validation.max() > best_validation:
                        best, best_validation = candidates[validation.argmax()], validation.max()
                        np.savez(out, genome=best, generation=generation, seed=seed,
                                 validation_fitness=best_validation)
                    row["validation_fitness"] = round(best_validation, 2)
                    two_rule_bots = np.full((len(TABLE_TEST_ROUNDS.decks), 2), RULE_BOT)
                    for prefix, shown, seats in (("solo", solo, None), ("self", best, None),
                                                 ("rule", solo, two_rule_bots)):    # nur zur Anzeige
                        test = evaluate_against_two(pool, best[None], shown, TABLE_TEST_ROUNDS, seats)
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
    parser.add_argument("--start", default=START_BOT, help="Solo- oder Tisch-Bot, mit dem das Training beginnt")
    parser.add_argument("--regelbots", type=float, default=0.0, metavar="P",
                        help="Wahrscheinlichkeit, dass ein Gegnerplatz ein Regelbot ist (0 bis 1)")
    parser.add_argument("--druck", choices=["gegner", "rueckstand"], default="rueckstand",
                        help="womit der Bot die Gegner sieht")
    parser.add_argument("--ziel", choices=["punkte", "siege", "partie"], default="punkte",
                        help="wenige eigene Punkte, viele gewonnene Runden oder gewonnene Partien")
    parser.add_argument("--ausblick", action="store_true",
                        help="Paare und Vorsprung beim Beenden als Eingaben mittrainieren")
    parser.add_argument("--runden", type=int, default=ROUNDS,
                        help="Runden pro Generation, mehr heißt weniger Glück bei der Auswahl")
    parser.add_argument("--mitteln", action="store_true",
                        help="Kinder aus dem Durchschnitt der besten Bots statt aus einzelnen Eltern")
    parser.add_argument("--sigma", type=float, default=SIGMA_START, help="Mutationsstärke am Anfang")
    parser.add_argument("--workers", type=int, default=min(CHUNKS, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 0 <= args.regelbots <= 1:
        parser.error("--regelbots muss zwischen 0 und 1 liegen")
    train(args.generations, args.seed, args.out, args.start, args.workers, args.regelbots,
          args.druck, args.ziel, args.ausblick, args.runden, args.mitteln, args.sigma)


if __name__ == "__main__":
    main()
