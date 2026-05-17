import numpy as np
from skyjo_engine_for_one_hot import SkyjoGame
from skyjo_brain_two_hidden import SkyjoBrain_TwoHidden
import os
from train_with_one_hot import evaluate_population
INPUT_SIZE = 644 # 36 Karten * 17 One-Hot-Encoded Werte + 15 Ablagestapel + 15 gehaltene Karte + 1 Letzte Runde Flag + 1 Phase Flag
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 64

POPULATION_SIZE = 50
import time


def test_evaluate_population():
    population = [SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1, hidden_size_2=HIDDEN_SIZE_2, output_size=26) for _ in range(POPULATION_SIZE)]
    print("✅ Dummy population initialisiert")
    parents = [SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1, hidden_size_2=HIDDEN_SIZE_2, output_size=26) for _ in range(POPULATION_SIZE)]
    print("✅ Dummy parents initialisiert")
    start = time.time()
    fitness_scores, games_not_finished = evaluate_population(population, parents, 0.1)
    print(f"✅ Population evaluiert in {time.time() - start} seconds")   


if __name__ == "__main__":
    test_evaluate_population()