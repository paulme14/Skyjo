# Skyjo-Bot: Plan für den Neuanfang

Stand: 29.12.2026. Von Paul freigegeben und umgesetzt, Ergebnisse unten.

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

- **Fitness = 100 − durchschnittliche Spielpunkte** über 100 Runden, dazu **20 Strafpunkte** für jede Runde, in der am Ende noch etwas verdeckt ist (von Paul am 29.12. gewählt).
- Nach oben nicht begrenzt: Bei negativem Durchschnitt sind Werte über 100 richtig.
- Sonst keine Boni, auch nicht für Paare oder Dreier. Das soll der Bot selbst lernen.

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

Encoding, Engine, Netz, Fitness, Vergleichsbots und Evolution sind gebaut und getestet (`SCHNITTSTELLEN.md`).

**Ziel von Paul:** In höchstens 25 Zügen alle Karten aufgedeckt und unter 20 Punkte.

| Bot | Punkte | alles aufgedeckt | Ziel erreicht |
|---|---|---|---|
| **`bots_trainiert/bester_bot.npz`** (Startwert 2, 800 Generationen) | **7,9** | **95 %** | **91 %** |
| Regelbot | 15,3 | 100 % | 70,5 % |
| Zufallsbot | 83,3 | 29 % | 0 % |

Gemessen auf 1.000 festen Testrunden. Auf 20.000 frischen Runden: 8,1 Punkte, Ziel in 90 %.
Mit drei Startwerten und 400 Generationen lag das Ziel bei 85 bis 89 %. 800 Generationen sind nur mit Startwert 2 gelaufen.

**Warum Strafpunkte:** Ohne sie hielt der Bot oft eine Karte verdeckt, um weiter tauschen zu können, und erreichte
das Ziel nur in 64 % der Runden (7,2 Punkte). Eine Fristregel im Spiel (93 %) hat Paul nicht gewählt.

Ausprobieren: `python neustart/zeige_spiel.py --runde 5` spielt eine Testrunde Zug für Zug.

## Dreiertisch (Stufe 2)

Drei Bots spielen gegeneinander, Ziel sind möglichst wenige eigene Punkte. Regeln und Eingaben stehen in `SCHNITTSTELLEN.md`.

- **79 Eingaben:** die 77 bisherigen, dazu die kleinste Zahl verdeckter Karten bei einem Gegner und ob die letzte Runde läuft. Keine Zugnummer (Paul): Der Druck soll von den Gegnern kommen.
- **Zugzwang:** Beendet nach 25 Zügen je Spieler niemand die Runde, bekommen alle drei 20 Strafpunkte in der Fitness.
- **Verdopplung:** Wer beendet und nicht allein die wenigsten Punkte hat, zahlt doppelt (nur positive Punkte).
- **Training:** Start mit dem Solo-Bot, 300 Runden pro Generation, Mutationsstärke 0,015, für die beiden neuen Eingaben 0,05.

Ein Bot gegen zwei Solo-Bots, 9.000 bis 9.999 frische Runden:

| Bot | Punkte | Siege | beendet selbst |
|---|---|---|---|
| Solo-Bot | 16,1 bis 16,3 | 33 % | 33 % |
| **`bots_trainiert/tisch_bot.npz`** (Startwert 1, 72 Generationen) | **15,1** | 32 % | 22 bis 23 % |

- Drei gleiche neue Bots: 13,5 bis 13,7 Punkte statt 16,1 bis 16,3. Über 99 % der Runden beendet ein Spieler.
- Auf die letzte Runde reagiert der Bot, auf einen fast fertigen Gegner kaum. Der Gewinn kommt vor allem daher, dass er seltener beendet und verdoppelt.
- Gegen den schnellen Regelbot (13 bis 14 Züge) ist er kaum besser als der Solo-Bot.
- Eine 80. Zahl (offene Punktsumme des besseren Gegners) brachte bei drei Startwerten keinen messbaren Vorteil.

## Schnelle Gegner (Stufe 3)

Im Training war jeder Gegnerplatz zur Hälfte mit dem schnellen Regelbot besetzt (`--regelbots 0.5`, Start mit `tisch_bot.npz`, 70 Generationen, je 3 Startwerte).
Punkte auf 6.000 frischen Runden, Standardfehler etwa 0,15:

| Gegner | Solo-Bot | `tisch_bot.npz` | `tisch_bot_schnell.npz` |
|---|---|---|---|
| zwei Regelbots | 20,6 | 20,8 | **20,2** |
| zwei Solo-Bots | 16,3 | 15,5 | 15,3 |
| zwei Kopien von sich | 16,3 | **13,9** | 14,9 |

- Im Mittel über 3 Startwerte: 0,58 ± 0,07 Punkte weniger gegen Regelbots, ohne Regelbots im Training kein Gewinn. Das gilt auch gegen schnelle Bots, die im Training nicht vorkamen.
- Auf die 78. Zahl (verdeckte Karten des schnellsten Gegners) reagiert nur einer von drei Bots messbar. Meist spielt der Bot insgesamt zügiger, statt auf den Gegner zu achten.
- Vermuteter Grund: Die Zahl ist für alle Züge einer Entscheidung gleich und verschiebt deshalb erst einmal alle Netzscores gemeinsam.

## Rückstand (Stufe 4)

Statt der verdeckten Karten des schnellsten Gegners sieht das Netz jetzt für jeden Zug den Rückstand:
eigene verdeckte Karten nach dem Zug minus die des schnellsten Gegners, mindestens 0, geteilt durch 12. Es bleiben 79 genutzte Eingaben.

Aufbau wie in Stufe 3, je 6 Startwerte, Punkte auf 9.999 frischen Runden:

| Gegner | Gegnerzahl (alt) | Rückstand (neu) | Unterschied |
|---|---|---|---|
| zwei Regelbots | 19,96 | **19,74** | −0,22 ± 0,12 |
| zwei Solo-Bots | 15,29 | **14,92** | −0,37 ± 0,16 |
| zwei Kopien von sich | 14,87 | **14,03** | −0,81 ± 0,35 |

- Alle sechs Bots reagieren jetzt sinnvoll: Hat ein Gegner 1 statt 8 verdeckte Karten, öffnen sie 4,9 Prozentpunkte häufiger eine eigene (vorher 0,2).
- Der Punktgewinn ist klein und je Messung statistisch knapp oder nicht gesichert.
- Bester Bot: `bots_trainiert/tisch_bot_rueckstand.npz` (Startwert 3): 19,4 gegen Regelbots, 14,6 gegen Solo-Bots, 14,4 unter Kopien. Er ist ein Ausreißer nach oben. Nur unter Kopien ist `tisch_bot.npz` mit 13,9 besser.

## Langes Training (Stufe 5)

Drei Läufe wie in Stufe 4, aber mit 500 statt 70 Generationen. Punkte auf 9.000 frischen Runden, Standardfehler etwa 0,1:

| Gegner | Solo-Bot | `tisch_bot.npz` | `tisch_bot_rueckstand.npz` | **`tisch_bot_lang.npz`** |
|---|---|---|---|---|
| zwei Regelbots | 20,6 | 20,6 | 19,3 | **19,2** |
| zwei Solo-Bots | 16,0 | 15,0 | 14,5 | **13,9** |
| zwei Kopien von sich | 16,0 | 13,6 | 14,2 | **12,7** |

- **Aktueller Bot: `tisch_bot_lang.npz`** (Startwert 2, Generation 210). Startwert 1 (`tisch_bot_lang_gegen_schnelle.npz`) lag in der Validierung minimal vorn (nicht gesichert) und ist gegen Regelbots besser (18,9), unter Kopien aber schlechter (13,8). Ausgewählt wurde nach Pauls Ziel: wenige Punkte im Spiel gegeneinander.
- Im Mittel über drei Startwerte bringt das lange Training 0,4 bis 0,5 Punkte, unter Kopien 0,8.
- Die Reaktion auf fast fertige Gegner ist etwa doppelt so stark wie nach 70 Generationen.
- Drei Viertel des Gewinns kommen bis Generation 150. Noch länger mit denselben Einstellungen lohnt sich kaum.
- Mehr als die Hälfte der 32 Neuronen trägt einzeln kaum etwas bei. Ein größeres Netz ist also vermutlich nicht der nächste Hebel.
- Stillstand unter Kopien: 0,9 % der Runden.

## Nächste Schritte

Noch offen, mit Paul zu besprechen. Vorschlag: dem Bot eine zusätzliche Information geben, welche Karten schon gesehen wurden, und mit dem gleichen Aufbau vergleichen.

## Später

- Umstieg auf PyTorch. Paul möchte es dabei lernen, also Schritt für Schritt erklären.
- Karten der Gegner und gesehene Karten als Eingaben ergänzen und messen, was sie bringen
- Vergleich mit und ohne Spaltensumme

## Handyspiel

`handy/` enthält eine Webseite, auf der man gegen zwei Kopien von `tisch_bot_lang.npz` spielt: `index.html` (Oberfläche), `spiel.js` (Regeln und Netz), `bot.js` (Gewichte).
Ein neuer Bot kommt mit `python neustart/handy/bot_exportieren.py BOT.npz` hinein. `test_handy.py` vergleicht JavaScript und Python: 1.500 von 1.500 Runden gleich.
Spielbar unter https://claude.ai/artifact/RXiWgtKRe6WJSmwzmxqP6A (nur für Paul sichtbar, solange er sie nicht teilt).

### Runden aufzeichnen und auswerten

Die App speichert jede beendete Runde mit allen Zügen und Pauls Notizen in der Datenbank des Artifacts (Sammlung `runden`, nur der Besitzer darf lesen und schreiben). In der App gibt es dazu einen Rückblick Zug für Zug mit dem Zug, den der Bot gespielt hätte.

`node neustart/handy/analyse.js RUNDEN.json [Proben] [Spieler]` spielt jeden möglichen Zug viele Male mit neu verteilten unbekannten Karten zu Ende und zeigt, wie viele Punkte der gespielte Zug kostet. `--selbst N` lässt den Bot gegen sich selbst spielen. Die Kosten gelten unter der Annahme, dass danach alle wie der Bot weiterspielen. `test_analyse.js` prüft Aufzeichnung und Auswertung.

Erster Befund (rund 20.000 Runden des Bots gegen sich selbst): In 38 % der Runden zählen die Punkte des Beenders doppelt. Das kostet im Schnitt 1,3 der 12,9 Punkte je Spieler und Runde. Viele der teuersten Züge decken die letzten Karten auf, obwohl Warten besser wäre. Das Netz sieht die Punkte der Gegner nicht.

## Stufe 5: aufs Gewinnen trainieren (30.12.2026)

Pauls Wunsch: Der Bot soll gewinnen, nicht nur wenige Punkte haben. Bester Bot: `bots_trainiert/tisch_bot_sieg.npz`, er spielt jetzt in der App.

**Neue Eingaben (zehn, am Tisch jetzt 90):** je Spalte, ob dort zwei gleiche offene Karten liegen und welchen Wert sie haben, dazu ob der Zug die Runde beendet und wie groß dann der geschätzte Vorsprung ist (verdeckte Karten zählen 5).

**Ziel:** Zuerst zählte der Anteil gewonnener Runden (`--ziel siege`). Diese Bots gewannen 40 % der Runden, sammelten aber mehr Punkte (rund 17 statt 13) und gewannen weniger ganze Partien bis 100 Punkte. Deshalb zählt jetzt der Punktabstand zu den Gegnern (`--ziel partie`). Damit steigen beide Quoten.

**Lernen:** Alle Kinder stammen vom Durchschnitt der 20 besten Bots (`--mitteln`), das lernte deutlich schneller als einzelne Eltern.

Aufruf: `tisch_evolution.py --start bots_trainiert/tisch_bot_lang.npz --regelbots 0.3 --mitteln --sigma 0.04 --runden 800 --generations 121 --ziel partie --ausblick --seed 3`

| Auf frischen Runden | tisch_bot_lang | tisch_bot_sieg |
|---|---|---|
| Runden gewonnen gegen 2 tisch_bot_lang (15.000) | 33,7 % | 42,8 % |
| Partien bis 100 gewonnen (daraus nachgestellt) | 33,9 % | 57,9 % |
| Punkte pro Runde dabei | 12,8 | 11,1 |
| Runden gewonnen gegen 2 Solo-Bots (6.000) | 34,2 % | 43,0 % |
| Runden gewonnen gegen 2 Regelbots (6.000) | 31,4 % | 36,9 % |

Drei Startwerte mit den neuen Eingaben: 38,0 bis 41,8 % Rundensiege. Derselbe Lauf ohne die neuen Eingaben (ein Startwert): 32,8 %, also kein Fortschritt.

**Offen:** Im letzten Zug ist weiter etwa jeder achte Tausch offener Karten nicht der beste (vorher jeder zehnte). Vermutliche Ursache: Das Netz lernt jede Spalte einzeln, obwohl alle vier gleich sind. Nächste Idee: gemeinsame Gewichte für alle Spalten. Das macht das Netz auch kleiner.

## Stufe 6: gleiche Gewichte für alle Spalten (30.12.2026)

Pauls Entscheidung: Die Spalten sind gleichwertig und nutzen dieselben Gewichte. Bester Bot: `bots_trainiert/tisch_bot_spalten.npz`, er spielt jetzt in der App.

**Das Netz** (`spalten_net.py`): Ein kleines Netz bewertet eine Spalte (26 Eingaben, 32 Neuronen, 1 Zahl). Es läuft für alle vier Spalten, die vier Werte werden addiert. Das sind 896 statt 2945 Gewichte.

**Training** (`spalten_evolution.py`): ganz von null, 201 Generationen mit je 600 Runden, etwa 20 bis 25 Minuten. Nach rund 40 Generationen spielt es so gut wie `tisch_bot_sieg`.
Aufruf: `spalten_evolution.py --generations 201 --seed 2`

| Auf frischen Runden | tisch_bot_sieg | tisch_bot_spalten |
|---|---|---|
| Runden gewonnen gegen 2 tisch_bot_sieg (15.000) | 33,4 % | 44,8 % |
| Partien bis 100 gewonnen (daraus nachgestellt) | 33,9 % | 59,3 % |
| Punkte pro Runde dabei | 13,4 | 11,6 |
| Runden gewonnen gegen 2 tisch_bot_lang (9.000) | 42,4 % | 53,8 % |
| Runden gewonnen gegen 2 Regelbots (6.000) | 37,9 % | 49,3 % |

Alle drei Startwerte sind besser als `tisch_bot_sieg`: 41,7, 45,7 und 40,3 % Rundensiege auf denselben 9.000 Runden.

**Letzter Zug:** Die Vermutung aus Stufe 5 stimmt nur zum Teil. Von den Tauschen offener Karten sind 11,3 % nicht optimal (vorher 12,9 %, bei Startwert 1 nur 7,5 %). Rechnet man den letzten Zug statt ihn dem Netz zu überlassen, spart das 0,33 Punkte pro Runde, bringt aber keine messbar anderen Siege (32,6 statt 32,8 %, 12.000 Runden).

## Stufe 7: Karten des Vorspielers (30.12.2026), bringt nichts

Pauls Idee: Hat der Spieler direkt vor mir dieselbe hohe Karte offen wie ich, kann ich sie sammeln, weil er sie noch abwirft. Die Beobachtung stimmt: Eine offene 8 liegt später mit 87 % auf der Ablage, wenn er sie offen hat, sonst mit 51 % (40.000 Runden).

**Drei neue Eingaben je Spalte** (`spalten_net.py`, jetzt 29 Eingaben und 992 Gewichte): wie oft meine höchste, zweithöchste und niedrigste offene Karte der Spalte beim Vorspieler offen liegt. Ältere Bots werden mit 0 aufgefüllt und spielen wie vorher.

| Runden gewonnen (15.000 frische Runden) | gegen 2 tisch_bot_sieg | gegen 2 tisch_bot_spalten |
|---|---|---|
| Ohne Vorspieler, Startwerte 1 bis 3 (Stufe 6) | 41,4 / 45,5 / 40,5 % | Startwert 2: 33,8 % |
| Mit Vorspieler, Startwerte 1 bis 3 | 38,7 / 39,6 / 41,7 % | 27,3 / 28,4 / 29,3 % |
| Mit Vorspieler, vom besten Bot aus weitergelernt | 44,2 % | 31,5 % |

**Von Hand** (12.000 Runden): Ein fester Bonus für ein Paar, dessen dritte Karte beim Vorspieler liegt, bringt 0,3 +- 0,2 Prozentpunkte Rundensiege. Derselbe Bonus für einzelne Karten schadet.

**Ergebnis:** Kein besserer Bot. Die Eingaben bleiben im Code, die besten Bots nutzen sie nicht (auch nicht in Stufe 8). Messdaten: `/mnt/project-files/neustart/messung_vorspieler/`.

## Stufe 8: ausführliches Training (30.12.2026)

Damals bester Bot: `bots_trainiert/tisch_bot_profi.npz`.

**Schneller Weg** (`schnell.c`, `schnell.py`): der Dreiertisch in C, 11- bis 16-mal so schnell wie NumPy, nur für Spaltennetze und Regelbots. Er ist freiwillig und braucht gcc oder clang. `test_schnell.py` vergleicht ihn Runde für Runde mit dem NumPy-Weg (15.000 von 15.000 gleich).

**Training** (`schnell_training.py`): 400 Bots mit je 1.000 Runden pro Generation (vorher 100 mit je 600), 300 Generationen, Gegner ist auch `tisch_bot_spalten`. Ein Lauf dauert auf einem Kern etwa eine Stunde.
Aufruf für den besten Bot: `schnell_training.py --seed 1 --ohne-vorspieler`

| 100.000 frische Runden | Runden gewonnen gegen 2 tisch_bot_spalten | Partien bis 100 (nachgestellt) | Punktabstand | Runden gegen 2 Regelbots |
|---|---|---|---|---|
| tisch_bot_spalten | 33,4 % | 33,2 % | 0,0 | 48,5 % |
| A: von null, ohne Vorspieler (**profi**) | 34,2 % | 37,6 % | 0,6 | 50,3 % |
| B: von null, mit Vorspieler | 31,6 % | 31,0 % | -0,4 | 47,2 % |
| C: von tisch_bot_spalten aus, ohne Vorspieler | 34,6 % | 38,0 % | 0,7 | 50,3 % |
| D: von tisch_bot_spalten aus, mit Vorspieler | 34,5 % | 37,9 % | 0,6 | 50,2 % |

A, C und D sind gleich stark. Gewählt wurde A nach den Validierungsrunden. Ab etwa Generation 250 stieg die Kurve kaum noch. Die Vermutung, das Netz sei damit an seiner Grenze, war falsch, siehe Stufe 9.

## Stufe 9: 64 Neuronen über Nacht (31.12.2026)

Bester Bot: `bots_trainiert/tisch_bot_meister.npz` (Lauf C), er spielt jetzt in der App. 1984 Gewichte.

**Training:** vier Läufe mit je 900 Generationen, zusammen gut neun Stunden. Jeder der 400 Bots spielt am Anfang 1.000, am Ende 4.000 Runden pro Generation. Gegner im Pool sind auch `tisch_bot_profi` und `tisch_bot_spalten`.
Gemeinsam: `schnell_training.py --generations 900 --runden 1000 --wachstum 4 --ohne-vorspieler`

- A, B: `--neuronen 64 --sigma-ende 0.07`, Startwerte 11 und 12, von null
- C: `--neuronen 64 --start tisch_bot_profi.npz --sigma 0.04 --sigma-ende 0.15 --seed 13`
- D: wie C, aber mit `--neuronen 32`

| 300.000 frische Runden | Runden gegen 2 profi | Partien bis 100 (nachgestellt) | Punktabstand | Runden gegen 2 Regelbots | Punktabstand gegen 2 D |
|---|---|---|---|---|---|
| tisch_bot_profi | 33,0 % | 33,4 % | 0,00 | 50,2 % | |
| A, 64 von null | 36,4 % | 40,0 % | 0,92 | 52,8 % | 0,00 |
| B, 64 von null | 37,1 % | 40,6 % | 1,03 | 52,6 % | 0,10 |
| C, 64 vom Profi aus (**meister**) | 36,7 % | 40,6 % | 1,04 | 52,7 % | 0,11 |
| D, 32 vom Profi aus | 35,9 % | 39,4 % | 0,90 | 52,6 % | -0,04 |

Unsicherheit: Runden +- 0,2 Prozentpunkte, Abstand +- 0,05.

**Ergebnis:** Der größte Teil des Fortschritts kommt vom längeren und genaueren Training, denn auch D mit 32 Neuronen schafft ihn. Das größere Netz bringt nur wenig dazu (etwa 0,1 Punkte). Gewählt wurde C nach den Validierungsrunden, fast gleichauf mit D. In den letzten 200 Generationen stieg keine Kurve mehr nennenswert.

## Stufe 10: volles Netz (31.12.2026)

Pauls Wunsch: Das Netz soll alle verfügbaren Informationen sehen. Bester Bot: `bots_trainiert/tisch_bot_grossmeister.npz`, 64 Neuronen, 3840 Gewichte, in der App als "Großmeister".

**58 statt 29 Eingaben je Spalte**, genaue Liste in `voll_net.py`: Anteile der unbekannten Karten, wie oft die eigenen Karten noch unbekannt sind und beim Nachspieler liegen, freie andere Spalten, Stand beider Gegner, die abgelegte Karte. Bewusst nicht dabei: Zugnummer, Partiestand bis 100.

**Aufdecken wird ausgerechnet:** Mittelwert der Netzscores über alle 15 möglichen Karten, gewichtet mit den unbekannten Karten. Die alte Eingabe "wird gerade aufgedeckt" entfällt.

**Code:** Volle Netze rechnen in `schnell.c` und `handy/spiel.js`, nicht in NumPy. `handy/test_handy.py` vergleicht beide.

**Training:** `schnell_training.py --voll --start bots_trainiert/tisch_bot_meister.npz --seed 21 --neuronen 64 --generations 600 --wachstum 3 --sigma 0.04 --sigma-ende 0.15 --kerne 4`, gut vier Stunden auf vier Kernen. Drei weitere Läufe (größere Mutationen, von null, alte Eingaben zum Vergleich) wurden nach 20 bis 120 Generationen angehalten, damit dieser alle Kerne bekam. Der Vergleichslauf mit alten Eingaben war bis dahin nicht besser geworden als sein Start.

| 300.000 frische Runden | Runden gewonnen | Partien bis 100 (nachgestellt) | Punktabstand |
|---|---|---|---|
| Meister gegen 2 Meister | 33,3 % | 33,3 % | -0,02 |
| Großmeister gegen 2 Meister | 33,4 % | 32,9 % | 0,26 |
| Meister gegen 2 Großmeister | 31,8 % | 29,2 % | -0,61 |
| Großmeister gegen 2 Regelbots | 54,0 % | 78,9 % | 10,90 |

Unsicherheit: Runden +- 0,2 Prozentpunkte, Abstand +- 0,05.

**Ergebnis:** Allein zwischen zwei Meistern gewinnt der Großmeister nicht öfter, er macht vor allem den anderen das Leben schwerer. Zwei Großmeister am Tisch drücken den Meister deutlich unter ein Drittel. Bekannte dritte Karten für den Dreier des Nachspielers legt er nur noch 0,28-mal pro Runde und Tisch ab (Meister 1,36). In Pauls Beispiel (-2 zur -1 legen) wählt er jetzt Pauls Zug.

Messdaten: `/mnt/project-files/neustart/messung_voll/`.
