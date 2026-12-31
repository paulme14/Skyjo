"""Das volle Netz: ein Spaltennetz, das alles Wichtige sieht, was am Tisch bekannt ist.

Aufbau wie in spalten_net.py: vier Spalten, dieselben Gewichte, Netzscore = Summe der Spaltenwerte.
Jede Spalte bekommt 58 statt 29 Eingaben. Die ersten 29 sind unverändert, dazu kommen:

    29-43  Anteil der Werte -2..12 an den unbekannten Karten, minus Anteil im vollen Kartensatz, mal 10
    44-46  wie oft meine höchste, zweithöchste, niedrigste offene Karte dieser Spalte
           noch unbekannt ist                                  (÷ 5)
    47-49  wie oft sie beim Spieler direkt nach mir offen liegt (Anzahl)
       50  wie viele andere Spalten noch offen zum Sammeln sind (÷ 3): nicht entfernt und
           keine offene Karte bis 0
    51-52  Nachspieler: verdeckte Karten (÷ 12), offene Punkte (÷ 36)
    53-54  Vorspieler: verdeckte Karten (÷ 12), offene Punkte (÷ 36)
       55  die Karte, die ich ablege, macht beim Nachspieler einen Dreier voll (0 oder 1)
       56  ihr Wert                                             (÷ 12)
       57  sie ist unbekannt, weil ich eine verdeckte tausche   (0 oder 1)

Unbekannt sind Karten im Stapel und verdeckte bei allen Spielern, gezählt vor dem Zug. Alles andere
gilt wie bisher auf dem Board nach dem Zug. Wird durch den Zug mein eigener Dreier voll, liegt danach
dessen Karte auf der Ablage. Beim Ziehen vom Stapel sind 55 bis 57 null.

Aufdecken wird ausgerechnet statt geschätzt: Netzscore für jeden der 15 möglichen Werte, gewichtet
damit, wie oft dieser Wert noch unbekannt ist. Eingabe 17 ("wird gerade aufgedeckt") bleibt deshalb 0.

Gerechnet wird das Netz in schnell.c (Training) und handy/spiel.js (App).
"""
import numpy as np

from spalten_net import INPUTS, NEURONS

FULL_INPUTS = 58
UNUSED = 17
VOLL = {(FULL_INPUTS + 2) * n: n for n in NEURONS.values()}     # 1920 und 3840 Gewichte
NEURONS_ALL = {**NEURONS, **VOLL}


def add_full(genomes):
    """Spaltennetze (B, 992 oder 1984) -> (B, 1920 oder 3840), die neuen Gewichte sind 0."""
    n = NEURONS[genomes.shape[1]]
    zeros = np.zeros((len(genomes), (FULL_INPUTS - INPUTS) * n), dtype=np.float32)
    return np.concatenate([genomes[:, :INPUTS * n], zeros, genomes[:, INPUTS * n:]], axis=1)


def random_full(n, rng, neurons):
    """n zufällige volle Netze, Bias 0."""
    W1 = rng.normal(0, np.sqrt(2 / FULL_INPUTS), (n, FULL_INPUTS, neurons))
    W1[:, UNUSED] = 0
    W2 = rng.normal(0, np.sqrt(2 / neurons), (n, neurons))
    return np.concatenate([W1.reshape(n, -1), np.zeros((n, neurons)), W2], axis=1).astype(np.float32)
