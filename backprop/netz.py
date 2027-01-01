"""Das mehrstufige Netz: erst jede Spalte für sich, dann das ganze Board.

    Stufe 1, viermal mit denselben Gewichten:
        58 Eingaben -> 64 Neuronen (ReLU) -> 1 Spaltenwert und 8 Zahlen
    Stufe 2, einmal für das Board:
        die 8 Zahlen, über die vier Spalten addiert -> 32 Neuronen (ReLU) -> 1 Korrektur

    Netzscore = Summe der vier Spaltenwerte + Korrektur

Ohne Korrektur ist das genau der Großmeister (neustart/voll_net.py), der die Spalten nur addiert.
Erst die zweite Stufe kann lernen, dass der Wert einer Spalte von den anderen abhängt. Weil die
8 Zahlen addiert werden, bleibt die Reihenfolge der Spalten egal. Was sie bedeuten, lernt das Netz selbst.

Aufbau des Genoms, 4672 Gewichte:
    58 x 64 Eingabegewichte, 64 Bias, 64 Ausgabegewichte      wie beim Großmeister (3840)
    64 x 8  Neuronen -> 8 Zahlen                              (512)
    8 x 32  Zahlen -> Neuronen der zweiten Stufe, 32 Bias     (288)
    32      Ausgabegewichte der zweiten Stufe, am Anfang 0    (32)

Die 58 Eingaben je Spalte:
     0-14  wie oft liegt der Wert -2..12 offen                 (÷ 3)
    15-16  verdeckte, entfernte Karten                         (÷ 3)
       17  unbenutzt, immer 0
       18  Summe der offenen Karten                            (÷ 36)
    19-20  genau zwei gleiche offene Karten: 1 und ihr Wert    (÷ 12)
       21  1 beim Ziehen vom Stapel
       22  letzte Runde läuft
       23  so viele verdeckte Karten mehr als der schnellste Gegner, mindestens 0 (÷ 12)
    24-25  der Zug beendet die Runde: 1 und der Vorsprung      (÷ 36)
    26-28  wie oft meine höchste, zweithöchste, niedrigste offene Karte dieser Spalte
           beim Vorspieler offen liegt                         (Anzahl)
    29-43  Anteil der Werte -2..12 an den unbekannten Karten, minus Anteil im Kartensatz, mal 10
    44-46  wie oft meine drei Karten (Reihenfolge wie 26-28) noch unbekannt sind (÷ 5)
    47-49  wie oft sie beim Nachspieler offen liegen           (Anzahl)
       50  wie viele andere Spalten noch frei zum Sammeln sind (÷ 3): nicht entfernt, keine
           offene Karte bis 0
    51-54  Nachspieler und Vorspieler: verdeckte Karten (÷ 12), offene Punkte (÷ 36)
    55-57  abgelegte Karte: macht beim Nachspieler einen Dreier voll (0 oder 1), Wert (÷ 12),
           ist unbekannt (0 oder 1)

Alles gilt für das Board nach dem Zug, unbekannte Karten sind vor dem Zug gezählt. Aufdecken ist der
Mittelwert der Netzscores über alle Karten, die noch kommen können.
"""
from pathlib import Path

import numpy as np

BOTS = Path(__file__).parent / "bots"
EINGABEN, NEURONEN, ZAHLEN, STUFE2, UNBENUTZT = 58, 64, 8, 32, 17
VOLL = (EINGABEN + 2) * NEURONEN                                # 3840, Großmeister
GENOM = VOLL + NEURONEN * ZAHLEN + ZAHLEN * STUFE2 + 2 * STUFE2  # 4672
SPALTEN = 31 * NEURONEN                                         # 1984, Meister: nur die ersten 29 Eingaben
ART = {SPALTEN: 0, VOLL: 1, GENOM: 2}
ZWEITE_STUFE = slice(VOLL, GENOM)


def lade(name):
    """Genom aus einer Datei oder nach Namen aus bots/, etwa "tisch_bot_grossmeister"."""
    path = Path(name) if str(name).endswith(".npz") else BOTS / f"{name}.npz"
    return np.load(path)["genome"]


def einheitlich(genomes):
    """Genome (B, D) einer beliebigen Art -> (B, 4672), fehlende Gewichte sind 0."""
    if genomes.shape[1] == SPALTEN:
        n = 29 * NEURONEN
        genomes = np.concatenate([genomes[:, :n], np.zeros((len(genomes), VOLL - SPALTEN)), genomes[:, n:]], axis=1)
    return np.concatenate([genomes, np.zeros((len(genomes), GENOM - genomes.shape[1]))], axis=1).astype(np.float32)


def aus_grossmeister(genome, rng, mittel, streuung):
    """Mehrstufiges Netz, das genau wie das volle Netz `genome` spielt.

    Die Gewichte vor der Korrektur sind zufällig, die Ausgabegewichte 0. `mittel` und `streuung` (64,)
    der addierten Neuronen im Spiel (messung/neuronen.npz) sorgen dafür, dass die 8 Zahlen etwa um 1
    schwanken und jedes Neuron der zweiten Stufe mal an und mal aus ist.
    """
    V = rng.normal(0, 1 / np.sqrt(NEURONEN), (NEURONEN, ZAHLEN)) / np.maximum(streuung, 0.05)[:, None]
    U = rng.normal(0, 1 / np.sqrt(ZAHLEN), (ZAHLEN, STUFE2))
    bias = -(mittel @ V) @ U
    return np.concatenate([genome, V.ravel(), U.ravel(), bias, np.zeros(STUFE2)]).astype(np.float32)
