# Schnittstellen im Ordner `neustart/`

Festgelegt vom Product Owner. Regeln und Zahlen stehen in `PLAN.md`, hier steht nur, wie die Teile zusammenpassen.
G = Zahl der Spiele, B = Bots, R = Runden. Nur NumPy und die Standardbibliothek.

## encoding.py
- `encode_draw(values, visible, discard_card) -> (X (G, 13, 77), legal (G, 13))`
- `encode_play(values, visible, drawn_card) -> (X (G, 24, 77), legal (G, 24))`
- Reihenfolge der 77 Zahlen: Spalte 0 (19), Spalte 1 (19), Spalte 2 (19), Spalte 3 (19), dann „unbekannte Karte“.
- Innerhalb einer Spalte: 15 Werte (-2..12) ÷ 3, verdeckt ÷ 3, entfernt ÷ 3, „wird aufgedeckt“ 0/1, offene Summe ÷ 36.

## engine.py
- `make_rounds(n, rng) -> Rounds(decks (n, 150), open_slots (n, 2))`: gemischte Stapel, Kartenverteilung wie im Original,
  dazu zwei verschiedene zufällige Startplätze, die offen liegen. `Rounds` ist ein NamedTuple.
- `SoloGames(rounds)`. Alles folgt eindeutig aus den Runden: Karten 0-11 sind das Board, Karte 12 die erste Ablage,
  danach wird der Reihe nach gezogen (höchstens 88 Karten in 25 Zügen, der Stapel reicht also immer).
- Felder: `values (G,12)`, `visible (G,12)` (0 verdeckt, 1 offen, 2 entfernt), `deck_pos`, `discard`, `turns`, `done`.
- Ein Zug besteht aus zwei Aufrufen:
  - `draw(choice)`: choice (G,) 0-11 legt die Ablage auf den Slot (Zug fertig), 12 zieht vom Stapel. Gibt `need_play (G,)` zurück.
  - `play(choice)`: nur für Spiele mit `need_play`. 0-11 gezogene Karte auf Slot, 12-23 abwerfen und Slot aufdecken.
- Nach jedem fertigen Zug: Dreier entfernen, `turns += 1`, dann `done`, falls nichts mehr verdeckt ist oder 25 Züge erreicht sind.
  Läuft das Spiel weiter, zieht der gedachte Mitspieler zwei Karten und legt die höhere ab.
- `scores() -> (G,)`: alle Karten zählen, auch verdeckte, entfernte zählen 0.
- `all_revealed() -> (G,)` bool: nichts mehr verdeckt.
- Fertige Spiele ändern sich nie mehr. Verbotene Züge lösen einen Fehler aus.

## net.py
- Gewichte einer Population als ein Array `genomes (B, 2529)`; `scores(genomes, X)` mit X (B, n, 77) -> (B, n).

## fitness.py
- `play_games(choose, rounds, record=False)`: spielt alle Spiele; `choose(X, legal) -> Index je Spiel`.
- `evaluate(genomes, rounds) -> dict` mit `score`, `revealed`, `turns`, je (B, R). Alle Bots spielen dieselben Runden.
- `fitness(result) = 100 - mean(score + HIDDEN_PENALTY * (nicht revealed))` über die Runden, ungekappt.
  `HIDDEN_PENALTY = 20`: einmal pro Runde, wenn am Ende noch etwas verdeckt ist, egal wie viele Karten. Sonst keine Boni.
  `score` und `goal_rate` enthalten die Strafe nicht.
- `goal_rate`: Anteil der Runden mit `revealed` und `score < 20`.
- `TEST_ROUNDS`: 1.000 feste Runden aus eigenem Seed, nie im Training.

## bots.py
- `random_bot` und `rule_bot`, spielbar über dieselbe Spielschleife.

## evolution.py
- `python neustart/evolution.py --generations N --seed S --out DATEI`, Startwerte aus `PLAN.md`, Verlauf als CSV, bester Bot als `.npz`.

## zeige_spiel.py
- `python neustart/zeige_spiel.py --bot DATEI --runde N`: druckt eine Runde aus `TEST_ROUNDS` (0-999) Zug für Zug.

# Dreiertisch (Stufe 2)

Das Solospiel oben bleibt unverändert, als Startpunkt und Vergleich. Neue Dateien: `tisch_engine.py`, `tisch_fitness.py`, `tisch_evolution.py`, `zeige_tisch.py`.

## Regeln
- 3 Spieler, ein Stapel, eine gemeinsame Ablage. Sitz 0 beginnt, dann reihum. Kein gedachter Mitspieler mehr.
- Beim Tausch kommt die alte Karte auf die Ablage. Entsteht ein Dreier, liegt danach eine Karte des Dreiers oben (sie wird nach der Tauschkarte abgelegt).
- Hat ein Spieler nach seinem Zug nichts mehr verdeckt, beendet er die Runde. Die beiden anderen haben noch genau je einen Zug (nach einem Ende im 25. Zug kann das ein 26. sein).
- Danach werden alle Karten aufgedeckt. Auch dabei entstehende Dreier werden entfernt.
- Der Beender verdoppelt seine Punkte, wenn er nicht allein die niedrigste Punktzahl hat (Gleichstand zählt als „nicht allein“). Verdoppelt werden nur positive Punkte.
- **Zugzwang:** Hat nach 25 Zügen je Spieler niemand beendet, ist die Runde vorbei („Stillstand“), und alle drei bekommen in der Fitness 20 Strafpunkte. Sonst gibt es keine Strafe für verdeckte Karten.

## Eingaben: 79
Die 77 bisherigen in derselben Reihenfolge, dann für alle Zeilen einer Entscheidung gleich:
- 78. Zahl: kleinste Zahl verdeckter Karten bei einem der beiden Gegner ÷ 12
- 79. Zahl: 1, wenn die letzte Runde läuft (ein Gegner hat beendet), sonst 0
Weitere Angaben über die Gegner bekommt das Netz nicht.

## tisch_engine.py
- `make_table_rounds(n, rng) -> TableRounds(decks (n, 150), open_slots (n, 3, 2))`. Karten 0-11 Sitz 0, 12-23 Sitz 1, 24-35 Sitz 2, 36 erste Ablage, dann der Reihe nach (höchstens 77 weitere, reicht immer).
- `TableGames(rounds)`: `values`, `visible` (G, 3, 12), `discard`, `drawn`, `deck_pos`, `player` (G,), `turns` (G, 3), `finisher` (G,) mit -1 für niemand, `done`, `need_play`.
- `draw(choice)`, `play(choice)` wie beim Solospiel, immer für den Spieler am Zug.
- `pressure() -> (G, 2)`: die 78. und 79. Zahl aus Sicht des Spielers am Zug.
- `raw_scores() -> (G, 3)` ohne Verdopplung, `scores() -> (G, 3)` mit Verdopplung, beide erst nach Spielende gültig.

## net.py
- `GENOME_DIM_TISCH = 2593`. `add_pressure(genomes (B, 2529)) -> (B, 2593)`: neue Gewichte 0, spielt also exakt wie vorher.
- `scores` funktioniert mit 77 und 79 Eingaben, `FastNet` bekommt den Druck als zusätzliches Argument.

## tisch_fitness.py
- `play_table(genomes, seats, rounds) -> dict`: `seats (G, 3)` = Index in `genomes` für jeden Sitz. Ergebnis je (G, 3): `score`, `raw`, `turns`; je (G,): `finisher` (-1 bei Stillstand).
- `play_table_simple(choosers, rounds, record=False)`: der einfache Weg mit drei Funktionen `choose(X, legal)`, auch für `rule_bot` und `random_bot`.
- `evaluate_against(genomes, pool, opponents, rounds) -> dict`: Jeder Kandidat spielt dieselben R Runden gegen dieselben Gegner. `pool (P, 2593)`, `opponents (R, 2)` = Index im Pool, reihum auf die beiden freien Sitze. Kandidat in Runde r auf Sitz r % 3. Ergebnis für den Kandidaten je (B, R): `score`, `raw`, `won` (allein die niedrigste Endpunktzahl; Gleichstand anteilig), `finished`, `stalemate`, `turns`.
- `fitness = 100 - mean(score + 20 * stalemate)`.

## tisch_evolution.py
- `python neustart/tisch_evolution.py --generations N --seed S --out DATEI [--start neustart/bots_trainiert/bester_bot.npz]`
- Start: Population aus dem Solo-Bot (eine unveränderte Kopie, 99 mutierte). 300 Runden pro Generation, Mutationsstärke 0,015, ab der zweiten Generation 0,05 für die Gewichte der beiden Druck-Eingaben. Sonst wie beim Solotraining.
- Gegner kommen aus einem Pool: aktuelle Elite, alle 20 Generationen ein eingefrorener bester Bot (höchstens 10, die jüngsten) und der Solo-Bot. Pro Generation für alle Kandidaten dieselben.
- Validierung auf eigenen festen Runden gegen feste Gegner (zwei Solo-Bots). Testrunden (`TABLE_TEST_ROUNDS`, 1.000 feste Runden) nie zur Auswahl.

## Schnelle Gegner (Stufe 3)
- `RULE_BOT = -1` (in `tisch_fitness.py`): Steht dieser Wert in `seats` oder `opponents`, spielt dort der Regelbot statt eines Netzes. Er macht exakt dieselben Züge wie `rule_bot` aus `bots.py`, nur ohne den Umweg über die Eingabematrix.
- `tisch_evolution.py --regelbots P`: Jeder Gegnerplatz ist mit Wahrscheinlichkeit P ein Regelbot, sonst wie bisher ein Bot aus dem Pool. Für alle Kandidaten dieselben. Bei P = 0 bleibt das Training genau wie bisher.
- `--start` nimmt Solo- und Tisch-Bots. Der Solo-Bot bleibt immer im Pool, auch wenn das Training mit einem anderen Bot beginnt.
- Validierung: Mittel der Fitness aus drei gleich großen Teilen der festen Validierungsrunden, gegen zwei Solo-Bots, gegen zwei Regelbots und gegen einen von jedem (Platz des Regelbots abwechselnd). Bei P = 0 wie bisher nur gegen zwei Solo-Bots.

## Rückstand (Stufe 4)
Neue Tisch-Bots sehen statt der 78. Zahl (verdeckte Karten des schnellsten Gegners) den **Rückstand**:
`max(0, eigene verdeckte Karten nach diesem Zug − kleinste Zahl verdeckter Karten bei einem Gegner) ÷ 12`.
Er wird für jede Zeile einzeln berechnet. Eine Karte, die der Zug gerade aufdeckt, zählt nicht mehr als verdeckt. Bei „vom Stapel ziehen“ bleibt das eigene Board gleich, also auch die Zahl der verdeckten Karten.

- Damit alte und neue Bots an einem Tisch spielen können, hat die Eingabematrix am Tisch 80 Spalten: 78 schnellster Gegner, 79 letzte Runde, 80 Rückstand. Ein Bot nutzt entweder die 78. oder die 80. Spalte, die Gewichte der anderen sind 0. Genutzt werden also 79 Eingaben.
- `GENOME_DIM_TISCH = 2625`. `add_pressure` füllt Solo-Bots (2529) und bisherige Tisch-Bots (2593) mit Nullen auf. Sie spielen danach exakt wie vorher, die gespeicherten Dateien bleiben gültig.
- `tisch_evolution.py --druck gegner|rueckstand` (Standard `rueckstand`): Die Gewichte der nicht genutzten Spalte werden zu Beginn auf 0 gesetzt und nie mutiert. `--druck gegner` trainiert mit gleichem Seed genau wie bisher (gleiche Zufallszahlen, gleiche Bots).
- Gegner im Pool behalten ihre eigene Eingabe.

## Aufs Gewinnen trainieren (Stufe 5)
**Fitness:** `fitness(result, ziel="punkte")` wie bisher. `ziel="siege"`: `100 * mean(won * ~stalemate)`, also der Anteil gewonnener Runden in Prozent. Gewonnen hat, wer die wenigsten Endpunkte (mit Verdopplung) hat, Gleichstand zählt anteilig, bei Stillstand gewinnt niemand.

**Zehn neue Eingaben**, am Tisch sind es damit 90 (Index 80 bis 89, alle je Zeile auf dem Board NACH dem Zug):
- 80 bis 87: je Spalte c zwei Zahlen, `80 + 2c` und `81 + 2c`: 1 und Wert ÷ 12, wenn in der Spalte genau zwei offene Karten gleich sind (die dritte ist anders, verdeckt oder wird gerade aufgedeckt), sonst 0 und 0. Ein Dreier ist entfernt und zählt nicht.
- 88: 1, wenn dieser Zug die Runde beendet (eigenes Board danach ohne verdeckte Karte, noch kein Beender), sonst 0. Bei „vom Stapel ziehen“ immer 0.
- 89: Vorsprung beim Beenden ÷ 36, sonst 0: `min über die Gegner (offene Summe + 5 * verdeckte Karten) - eigene offene Summe nach dem Zug`. Eine gerade aufgedeckte, unbekannte Karte zählt auf der eigenen Seite 5.

Technik:
- `TableGames.rivals() -> (G,)` float32: das Minimum über die Gegner aus Zahl 89, ohne geteilt zu werden. `pressure()` bleibt (G, 2).
- `net.outlook(values, visible, card, pressure, rivals, options) -> (G, options, 10)`: die zehn Zahlen für alle Züge (13 oder 24). Zeilen verbotener Züge sind beliebig.
- `add_table_inputs(X, values, visible, card, pressure, rivals, before) -> (G, Züge, 102)`, die letzten zwölf nur fürs Spaltennetz (Stufe 7).
- `FastNet.draw_scores/play_scores(bots, values, visible, card, pressure=None, rivals=None)`.
- `GENOME_DIM_TISCH = 2945`. `add_pressure` füllt alle älteren Bots (2529, 2593, 2625) mit Nullen auf, sie spielen exakt wie vorher.
- `tisch_evolution.py --ziel punkte|siege` (Standard `punkte`) und `--ausblick` (Schalter): Nur mit `--ausblick` werden die zehn neuen Gewichtsblöcke trainiert, mit der größeren Mutationsstärke 0,05. Ohne beides trainiert das Programm wie bisher, bis auf Rundung mit gleichen Bots.
- `--start` nimmt auch neue Bots.
- Bei `--ziel siege` ist der Startbot (`--start`) der feste starke Gegner: Er ist zusätzlich im Pool und ersetzt in der Validierung den Solo-Bot.
- `--runden N`: Runden pro Generation (Standard 300).
- `--mitteln`: Alle Kinder entstehen aus dem Durchschnitt der Gewichte der 20 besten Bots (eine unveränderte Kopie, 99 mutierte), `--sigma S`: Mutationsstärke am Anfang (Standard 0,015).
- `--ziel partie`: `100 + Mittel(Punkte der Gegner - eigene Punkte - 20 bei Stillstand)`. `evaluate_against` gibt dafür `rival_score` zurück. Der Startbot ist auch hier der feste starke Gegner.

## Spaltennetz (Stufe 6)
Alle vier Spalten nutzen dieselben Gewichte. Netzscore = Summe über die Spalten von `W2 · ReLU(W1 · x_c + b1)`, 29 Eingaben je Spalte: ihre 19 Zahlen aus `encoding.py`, die zwei Paar-Zahlen aus Stufe 5, dann fünf Zahlen zum Tisch, für alle Spalten gleich: Eingabe 76 (unbekannte Karte), 78 (letzte Runde), 79 (Rückstand), 88 (Zug beendet), 89 (Vorsprung) der Eingabematrix (Index ab 0), zuletzt 90+3c bis 92+3c: wie oft die höchste, zweithöchste, niedrigste offene Karte der Spalte c beim Vorspieler offen liegt (`before_inputs`, `TableGames.before()`).
- `spalten_net.py`: Genom (992,) = W1 (29, 32), b1 (32), W2 (32), ältere mit 896 füllt `load_table_bot` auf. `split_columns(X (..., 102)) -> (..., 4, 29)`, `column_scores(genome, X) -> (...)` ist der einfache Weg, `ColumnNet(genomes).draw_scores/play_scores(bots, values, visible, card, pressure, rivals, before)` der schnelle. `first_best(scores, legal)`: erster erlaubter Zug höchstens `TIE = 0,001` unter dem besten.
- Folge: Vertauscht man Spalten oder Karten innerhalb einer Spalte, bleiben die Netzscores bis auf Rundung gleich.
- `play_table`, `evaluate_against`: `genomes` bzw. `pool` dürfen Listen aus Arrays verschiedener Netze sein, durchnummeriert über alle Gruppen. `load_table_bot` lädt beide Netzarten.
- `spalten_evolution.py`: `train(generations, seed, out, start, workers, rounds, rule_bots, sigma_start)`, Fitness `partie`, Kinder aus der Mitte (Durchschnitt der 20 besten) mit einer unveränderten Kopie. Gleicher Seed, gleiches Ergebnis, unabhängig von der Zahl der Prozesse. Eine neue Mitte entsteht nach jeder Generation, validiert werden Mitte und Elite.

## Schneller Weg in C (Stufe 8)
- `schnell.py`: `play_table(genomes, seats, rounds)` wie in `tisch_fitness.py`, nur Spaltennetze (B, 992 oder 1984, alle gleich groß, sonst `grow`) und `RULE_BOT`. Übersetzt `schnell.c` beim ersten Aufruf. Ändern sich die Regeln oder das Spaltennetz, muss `schnell.c` mitgeändert werden, `test_schnell.py` merkt es.
- `schnell_training.py`: `train(generations, seed, out, start, rounds, population, rule_bots, sigma_start, before, neurons, sigma_end, growth)`. Setzt einen abgebrochenen Lauf aus der Datei `.stand` fort. `before=False` lässt die Gewichte zum Vorspieler bei 0.

## Volles Netz: 58 Eingaben je Spalte

Reihenfolge und Skalierung stehen in `voll_net.py`. Genome haben 1920 oder 3840 Gewichte. `schnell.play_table` nimmt sie an, auch gemischt mit Spaltennetzen gleicher Neuronenzahl, `tisch_fitness.play_table` lehnt sie ab.
