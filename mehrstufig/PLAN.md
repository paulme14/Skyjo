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

## Ergebnis des ersten Trainings (1.1.2027): kaum besser

`training.py --seed 31 --kerne 4`: 400 Generationen in sechs Stunden. Auf den Validierungsrunden stieg die Fitness von 105,83 auf etwa 105,9, seit Generation 180 nicht weiter.

Je 300.000 frische Runden, Abstand in Punkten pro Runde (+- 0,05), Partien bis 100 nachgestellt:

| | Runden gewonnen | Partien gewonnen | Abstand |
|---|---|---|---|
| Großmeister gegen 2 Großmeister | 33,2 % | 33,5 % | 0,00 |
| Mehrstufig (Ende) gegen 2 Großmeister | 33,4 % | 34,0 % | 0,10 |
| Großmeister gegen 2 Mehrstufige (Ende) | 32,9 % | 32,5 % | -0,13 |
| Mehrstufig (Generation 180, beste Validierung) gegen 2 Großmeister | 33,3 % | 33,7 % | 0,05 |
| Mehrstufig gegen 2 Regelbots | 54,0 % | 78,7 % | 10,94 |
| Großmeister gegen 2 Regelbots | 54,0 % | 78,5 % | 10,87 |

Der Stand am Ende (`bots/mehrstufig_1.npz`) ist etwa 0,1 Punkte besser. Das ist knapp messbar, im Spiel aber nicht zu merken, zumal er erst nach dieser Messung dem Stand aus Generation 180 vorgezogen wurde. Ob die zweite Stufe oder nur das weitere Training dahintersteckt, ist offen (Vergleich wäre `--ohne-stufe2`). In der App bleibt der Großmeister.
