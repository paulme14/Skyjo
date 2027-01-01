# Training mit Backpropagation

Der ausführliche Plan steht im Dokument "Plan: Skyjo-Bot mit Backpropagation trainieren": https://claude.ai/artifact/VnLjt5XPkrnJcz8a67YSPy
Kurz: Das mehrstufige Netz lernt mit PyTorch vorherzusagen, mit wie viel Punktabstand eine Runde endet. `neustart/` und `mehrstufig/` bleiben unverändert.

## Schritt 1: Was verschenkt der Großmeister? (1.1.2027)

**Ergebnis: 2,3 ± 0,3 Punkte Abstand pro Runde.** Die Grenze zum Weitermachen war 0,5, also lohnt sich Schritt 2.

**Messung** (`luft_messen.py`, `messung/luft_2.npz`): 9.971 Stellungen aus 2.400 Runden. Jeder Zug wurde 100-mal zu Ende gespielt, die besten vier 400-mal, immer mit denselben neu verteilten unbekannten Karten. Gezählt wird nur, wo ein anderer Zug deutlich vorne lag, gemessen mit weiteren 400 neuen Verteilungen.

| Eigene verdeckte Karten | Entscheidungen je Runde | Gewinn je Runde |
|---|---|---|
| 9 bis 12 | 3,6 | 0,03 ± 0,03 |
| 5 bis 8 | 9,2 | 0,13 ± 0,06 |
| 2 bis 4 | 8,3 | 0,55 ± 0,13 |
| 1 | 5,8 | 1,45 ± 0,28 |
| letzte Runde | 1,2 | 0,12 ± 0,06 |

Etwa 1,3 von 28 Entscheidungen pro Runde sind deutlich falsch und kosten im Schnitt je 1,7 Punkte. Am meisten verschenkt er mit nur noch einer verdeckten Karte, oft weil er die Runde nicht beendet oder die Ablagekarte liegen lässt.

**Gegenprobe im echten Spiel** (`gegenprobe.py`, 2.000 Runden): Ein Großmeister, der ab vier verdeckten Karten jeden Zug durch Proben prüft, holt auf denselben Runden 1,29 ± 0,35 Punkte mehr Abstand und hat in 37,5 statt 33,8 % der Runden die wenigsten Punkte. Mit weniger Proben als in der Messung ist er etwas ungenauer.

**Grenze:** Das ist der Wert, wenn man jeden Zug tausendfach durchspielt. Ein Netz wird davon nur einen Teil lernen.

## Schritte 2 bis 6 (1.1.2027)

**Ergebnis: Der Weltmeister (`bots/tisch_bot_weltmeister.npz`) holt 1,23 ± 0,05 Punkte pro Runde mehr als zwei Großmeister.** Umgekehrt verliert der Großmeister 1,27. Er ist in der App.

| Schritt | Programm | Zeit | Allein gegen 2 Großmeister |
|---|---|---|---|
| 2 Brücke | `spiel.c` (`eingaben`), `lernnetz.py`, `tests/test_bruecke.py` | | gleicher Netzscore bis 0,00001 |
| 3 Zusehen, ab Zufall | `lernen.py --name zusehen` | 7 min | +0,19 ± 0,09 |
| 4 Selbstspiel | `lernen.py --name selbst --start zusehen --selbst` | 40 min | +0,78 ± 0,09 |
| 5 Zugvergleiche | `zugvergleich.py --name vergleich --start selbst`, dann `vergleich2` mit Lernrate 0,0003 | 60 min | +1,12, dann +1,19 ± 0,06 |

Genaue Aufrufe und Verläufe stehen in `messung/*.log`. `vergleich2` wurde nach zwei von vier Durchläufen beendet, weil die letzten vier Messungen zwischen +1,12 und +1,19 lagen. Schritt 5 lief, obwohl Schritt 4 nicht ganz stecken geblieben war.

**Endmessung** (`vergleich.py 300000`, neue Runden, `messung/endmessung.txt`)

| | Runden | Partien | Abstand |
|---|---|---|---|
| Weltmeister gegen 2 Großmeister | 37,2 % | 41,4 % | +1,23 ± 0,05 |
| Großmeister gegen 2 Weltmeister | 29,4 % | 25,5 % | -1,27 ± 0,05 |
| Weltmeister gegen 2 Regelbots | 55,9 % | 80,4 % | +11,05 ± 0,05 |
| Großmeister gegen 2 Regelbots | 53,8 % | 78,4 % | +10,87 ± 0,06 |

**Noch verschenkt:** 0,71 ± 0,23 Punkte pro Runde statt 2,27 (`messung/luft_weltmeister.txt`, 3.930 Stellungen), mit einer verdeckten Karte 0,28 statt 1,45.

**Handyversion:** `handy/` ist eine Kopie von `neustart/handy/` mit der zweiten Netzstufe. `test_handy.py` vergleicht App und C.

**PyTorch einrichten:** `python -m venv /opt/lernen && /opt/lernen/bin/pip install numpy torch`. Nur `lernen.py`, `zugvergleich.py` und `tests/test_bruecke.py` brauchen es.
Achtung: Zwei Trainings gleichzeitig bremsen sich stark aus.

**App-Runden prüfen:** `python backprop/runden_pruefen.py RUNDEN.json 3000` spielt jeden Zug in C zu Ende und zählt den Punktabstand (zwei Runden in zwei Minuten).

**Eröffnung** (`eroeffnung.py 100000`, `messung/eroeffnung.txt`): Die zweite Startkarte gehört immer in eine andere Spalte, egal was die erste war. Vorteil im Schnitt 0,57 ± 0,03 Punkte Abstand und 1,7 Prozentpunkte Rundensiege, bei -2 rund 1,1, ab 5 noch 0,3 bis 0,4. Danach spielen alle wie der Weltmeister.

**Faustregeln für Menschen** (`faustregeln.py 150000`, `messung/faustregeln.txt`, Code `faustregel` in `spiel.c`): aus 77.000 Stellungen des Weltmeisters abgeleitet, Grenzen gegen ihn abgestimmt, auf neuen Runden gemessen. Gegen zwei Weltmeister -3,03 ± 0,07 Punkte und 24,9 % der Runden, der alte Regelbot -12,4. Am meisten bringt es, mit einer verdeckten Karte zu warten.

**Weiter trainiert ohne Gewinn** (1.1.2027, `messung/vergleich3.log`, `vergleich3_end.txt`): zwei weitere Durchläufe Zugvergleiche, 30 Minuten Sammeln. Gegen zwei Weltmeister +0,01 ± 0,05, umgekehrt -0,02. Mit diesem Netz und dieser Methode ist Schluss. Nächster Hebel: größeres Netz (z. B. 128 Neuronen) oder mehr Vergleiche auf einmal.
