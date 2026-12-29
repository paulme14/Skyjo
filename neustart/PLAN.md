# Skyjo-Bot: Plan für den Neuanfang

Stand: 29.12.2026. Besprochen mit Paul, noch nicht umgesetzt.
**Mit der Umsetzung erst beginnen, wenn Paul das Startsignal gibt.**

## Ziel der ersten Version

Ein möglichst einfacher Bot, der allein spielt und lernt, mit wenigen Punkten aus einer Runde zu gehen. Gegner, bereits gesehene Karten und die letzte Runde sieht er noch nicht.

## Encoding: 77 Eingaben pro Spielfeld

Pro Spalte 19 Zahlen, bei 4 Spalten also 76:

| Zahlen | Inhalt | Skalierung |
|---|---|---|
| 15 | wie oft jeder Wert von -2 bis 12 offen liegt | ÷ 3 |
| 1 | Anzahl verdeckter Karten | ÷ 3 |
| 1 | Anzahl entfernter Karten | ÷ 3 |
| 1 | Karte wird durch diesen Zug aufgedeckt, Wert noch unbekannt | 0 oder 1 |
| 1 | Summe der offenen Karten | ÷ 36 |

Dazu 1 Zahl für das ganze Spielfeld: "unbekannte Karte" (1 beim Ziehen vom Stapel, sonst 0).

- Die Position innerhalb einer Spalte wird weggelassen, weil sie im Spiel keine Rolle spielt.
- Nur teilen, nicht verschieben. Null bleibt null, Minuspunkte bleiben negativ.
- Kein Erwartungswert verdeckter Karten als Eingabe. Er übersieht, dass man eine 10 später noch tauschen oder kombinieren kann, eine weggelegte -2 aber verloren ist.

## Netz und Zugauswahl

- 77 Eingaben, 32 Neuronen mit ReLU, 1 Ausgabe: der **Netzscore**. Rund 2.500 Gewichte.
- Eingabe ist eine Matrix mit einer Zeile pro möglichem Zug. Jede Zeile ist das Spielfeld **nach** diesem Zug.
- Gespielt wird der Zug mit dem höchsten Netzscore. Verbotene Züge werden mit minus unendlich maskiert.

Ein Zug besteht aus bis zu zwei Entscheidungen mit demselben Netz:

1. **13 Zeilen:** Ablagekarte auf Platz 1 bis 12 legen oder vom Stapel ziehen.
2. **24 Zeilen, nur nach dem Ziehen:** gezogene Karte auf Platz 1 bis 12 legen, oder abwerfen und eine von bis zu 12 verdeckten Karten aufdecken.

## Spielablauf im Training

- Der Bot spielt allein, höchstens 25 Züge pro Runde.
- Die Runde endet früher, wenn keine Karte mehr verdeckt ist.
- Am Ende zählen alle Karten, auch die verdeckten. Entfernte Spalten zählen 0.
- Ablage: Rein zufällige Karten wären unrealistisch gut. Deshalb (von Paul bestätigt): Ein gedachter Mitspieler zieht nach jedem Zug zwei Karten und legt die höhere ab (im Schnitt etwa 7,5 statt 5,1).

## Fitness

- **Fitness = 100 − durchschnittliche Spielpunkte** über 100 Runden.
- Nach oben nicht begrenzt: Bei negativem Durchschnitt sind Werte über 100 richtig.
- Keine Boni für Paare, Dreier oder das Beenden. Das soll der Bot selbst lernen.

## Evolution (Startwerte, Vorschlag)

- 100 Bots pro Generation, alle mit denselben 100 Kartenstapeln
- jede Generation neue Stapel
- die besten 5 kommen unverändert weiter
- die besten 20 sind Eltern der übrigen 95, nur Mutation, kein Mischen zweier Eltern

Fortschritt messen: Der beste Bot spielt regelmäßig 1.000 feste Teststapel, die nie im Training vorkommen. Zum Vergleich spielen dort ein Zufallsbot und ein einfacher Regelbot.

## Parallele Spiele

- 100 Bots × 100 Runden = 10.000 Spiele gleichzeitig, eine Array-Zeile pro Spiel
- Arrays: Werte (N × 12), Sichtbarkeit (N × 12), Stapel (N × 150), Stapelposition, Ablage, fertig
- Schleife nur über die höchstens 25 Züge, unterschiedliche Verläufe über Masken
- Fertige Spiele bleiben im Array, werden aber nicht mehr verändert

Formen bei Entscheidung 1 (bei Entscheidung 2: 2400 statt 1300 Zeilen):

```
X (100 × 1300 × 77) · W1 (100 × 77 × 32) + b1, ReLU  =  H (100 × 1300 × 32)
H (100 × 1300 × 32) · W2 (100 × 32 × 1)  + b2        =  Netzscores (100 × 1300 × 1)
Netzscores als 100 × 100 × 13, Maske, argmax         =  ein Zug pro Spiel (100 × 100)
```

## Aktueller Stand

- Entwurf `encoding.py` mit `test_encoding.py`, rechnet schon für viele Spiele gleichzeitig.
- Im Entwurf fehlen noch die Spaltensumme und die Skalierung (bisher 18 statt 19 Zahlen pro Spalte).
- Engine, Netz und Training gibt es noch nicht.
- Branch `claude/project-thread-fd0pis` liegt nur lokal. Der Push wurde abgelehnt, weil Claude der Zugriff auf `paulme14/Skyjo` fehlt. Kopie der Dateien: `/mnt/project-files/neustart/`.
- Bekannter Fehler im alten Code: `reset()` setzt `round_finished`, `finisher_id` und `turns_left` nicht zurück. Alte One-Hot-Ergebnisse sind deshalb kein brauchbarer Vergleich.

## Nächste Schritte

1. Paul gibt das Startsignal.
2. Encoding ergänzen, dann parallele Engine, Netz und Evolution in NumPy bauen und testen.
3. Zeit pro Generation messen, trainieren, mit Zufalls- und Regelbot vergleichen.

## Später

- Umstieg auf PyTorch. Paul möchte es dabei lernen, also Schritt für Schritt erklären.
- Gegen andere Bots spielen, damit der Bot Zeitdruck lernt
- Gegner und gesehene Karten als Eingaben ergänzen und messen, was sie bringen
- Vergleich mit und ohne Spaltensumme
