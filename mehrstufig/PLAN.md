# Mehrstufiges Netz

Pauls Auftrag (31.12.2026): 8 Ausgaben pro Spalte, danach ein weiteres Netz mit 32 Neuronen, als eigenes Programm in einem neuen Ordner. Der bisherige Ansatz (Großmeister) bleibt unverändert in `neustart/`.

**Warum:** Der Großmeister bewertet jede Spalte für sich und addiert. Wie gut eine Spalte zu den anderen passt, kann er nur über die Eingabe "freie andere Spalten" ahnen.

**Netz** (Einzelheiten in `netz.py`): Jede Spalte läuft wie bisher durch 58 Eingaben und 64 Neuronen, gleiche Gewichte für alle vier. Heraus kommen der Spaltenwert und zusätzlich 8 Zahlen. Die 8 Zahlen werden über die Spalten addiert und gehen in ein zweites Netz mit 32 Neuronen, das eine Korrektur für das ganze Board ausgibt. Netzscore = Summe der Spaltenwerte + Korrektur. 4672 statt 3840 Gewichte.

**Start:** Die Korrektur beginnt bei 0, der neue Bot spielt also anfangs genau wie der Großmeister.

## Ordner

| Datei | Inhalt |
|---|---|
| `netz.py` | Aufbau des Netzes, Eingaben, Start aus dem Großmeister |
| `spiel.c`, `spiel.py` | Regeln und schnelles Spielen vieler Runden |
| `training.py` | Training, lässt sich nach Abbruch fortsetzen |
| `vergleich.py` | Bots auf frischen Runden gegeneinander messen |
| `tests/` | `test_spiel.py` (C gegen JavaScript), `test_training.py` |
| `bots/` | Großmeister und Meister als Gegner, später der neue Bot |
| `messung/` | gemessene Größen für den Start, später Ergebnisse |

Der Ordner braucht nichts aus `neustart/`.
