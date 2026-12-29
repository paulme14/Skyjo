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
