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
