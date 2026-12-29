"""Skyjo für einen einzelnen Spieler, viele Spiele gleichzeitig.

Die Regeln in `Games` gelten auch am Dreiertisch (`tisch_engine.py`).

Jede Array-Zeile ist ein eigenes Spiel. Der ganze Zufall steckt in den Runden
(`make_rounds`): gleiche Runde und gleiche Züge ergeben immer dasselbe Spiel.
"""
from typing import NamedTuple

import numpy as np

from encoding import DRAW_DECK, NUM_COLS, NUM_SLOTS, legal_draw, legal_play

MAX_TURNS = 25
# 150 Karten: 5x -2, 10x -1, 15x 0, je 10x 1 bis 12
CARDS = np.repeat(np.arange(-2, 13), [5, 10, 15] + [10] * 12).astype(np.int8)


class Rounds(NamedTuple):
    decks: np.ndarray           # (n, 150) gemischte Stapel
    open_slots: np.ndarray      # (n, 2) zwei Slots, die am Anfang offen liegen


def make_rounds(n, rng):
    """n zufällige Runden aus dem Zufallsgenerator `rng`."""
    decks = rng.permuted(np.tile(CARDS, (n, 1)), axis=1)
    open_slots = rng.permuted(np.tile(np.arange(NUM_SLOTS), (n, 1)), axis=1)[:, :2]
    return Rounds(decks, open_slots)


def remove_triples(values, visible):
    """Entfernt Spalten aus drei gleichen offenen Karten, Eingaben (N, 12).

    Gibt die neue Sichtbarkeit (N, 12) und die entfernten Spalten (N, 4) zurück.
    """
    values = values.reshape(-1, 3, NUM_COLS)
    visible = visible.reshape(-1, 3, NUM_COLS)
    triple = (visible == 1).all(axis=1) & (values == values[:, :1]).all(axis=1)
    return np.where(triple[:, None], np.int8(2), visible).reshape(-1, NUM_SLOTS), triple


class Games:
    """Gemeinsame Regeln für Solospiel und Dreiertisch, G Spiele gleichzeitig.

    Ein Zug ist `draw(choice)` und, wo nötig, danach `play(choice)`.
    values, visible: Karten und Sichtbarkeit (0 verdeckt, 1 offen, 2 entfernt)
    discard: oberste Ablagekarte, drawn: zuletzt gezogene Karte

    Unterklassen legen `values` und `visible` an, sagen mit `board`, um welches
    Board es geht, und regeln mit `_finish_turn`, was nach einem Zug passiert.
    """

    def __init__(self, decks, dealt):
        """`dealt` Karten vom Anfang des Stapels liegen auf den Boards."""
        self.decks = np.asarray(decks)
        g = len(self.decks)
        self.games = np.arange(g)
        self.discard = self.decks[:, dealt].copy()
        self.drawn = np.zeros(g, dtype=self.decks.dtype)
        self.deck_pos = np.full(g, dealt + 1)
        self.done = np.zeros(g, dtype=bool)
        self.need_play = np.zeros(g, dtype=bool)

    def board(self, games):
        """Index des Boards am Zug: `values[self.board(games)]` hat die Form (n, 12)."""
        raise NotImplementedError

    def _finish_turn(self, games):
        raise NotImplementedError

    def draw(self, choice):
        """0-11: Ablage auf den Slot legen (Zug fertig). 12: vom Stapel ziehen.

        Gibt zurück, welche Spiele noch `play` brauchen. Fertige Spiele werden ignoriert.
        """
        if self.need_play.any():
            raise ValueError("Erst play() aufrufen: Es gibt noch gezogene Karten.")
        games = np.flatnonzero(~self.done)
        choice = self._check(choice, games, legal_draw)
        from_deck = choice == DRAW_DECK
        self.need_play[games[from_deck]] = True
        self.drawn[games[from_deck]] = self._next_card(games[from_deck])
        swap = games[~from_deck]
        self._put(swap, choice[~from_deck], self.discard[swap])
        self._finish_turn(swap)
        return self.need_play.copy()

    def play(self, choice):
        """0-11: gezogene Karte auf den Slot. 12-23: abwerfen und Slot 0-11 aufdecken.

        Gilt nur für Spiele mit `need_play`, alle anderen werden ignoriert.
        """
        games = np.flatnonzero(self.need_play)
        choice = self._check(choice, games, legal_play)
        swap = choice < NUM_SLOTS
        self._put(games[swap], choice[swap], self.drawn[games[swap]])
        self.discard[games[~swap]] = self.drawn[games[~swap]]
        self.visible[(*self.board(games[~swap]), choice[~swap] - NUM_SLOTS)] = 1
        self.need_play[games] = False
        self._finish_turn(games)

    def _check(self, choice, games, legal_moves):
        """Züge der betroffenen Spiele; Fehler, wenn einer davon verboten ist."""
        choice = np.asarray(choice)
        if choice.shape != self.games.shape:
            raise ValueError(f"choice braucht die Form {self.games.shape}, nicht {choice.shape}")
        choice = choice[games]
        legal = legal_moves(self.visible[self.board(games)])
        in_range = (choice >= 0) & (choice < legal.shape[1])
        if not in_range.all() or not legal[np.arange(len(games)), choice].all():
            raise ValueError("Verbotener Zug")
        return choice

    def _next_card(self, games):
        """Zieht in jedem der Spiele die nächste Karte vom Stapel."""
        cards = self.decks[games, self.deck_pos[games]]
        self.deck_pos[games] += 1
        return cards

    def _put(self, games, slots, cards):
        """Legt die Karten auf die Slots, die alten Karten kommen auf die Ablage."""
        place = (*self.board(games), slots)
        self.discard[games] = self.values[place]
        self.values[place] = cards
        self.visible[place] = 1


class SoloGames(Games):
    """G Spiele mit einem Spieler. values, visible (G, 12), turns (G,)."""

    def __init__(self, rounds):
        super().__init__(rounds.decks, dealt=NUM_SLOTS)
        self.values = self.decks[:, :NUM_SLOTS].copy()
        self.visible = np.zeros(self.values.shape, dtype=np.int8)
        self.visible[self.games[:, None], rounds.open_slots] = 1
        self.turns = np.zeros(len(self.games), dtype=np.int64)

    def board(self, games):
        return (games,)

    def scores(self):
        """Punkte je Spiel: alle Karten zählen, auch verdeckte. Entfernte zählen 0."""
        return np.where(self.visible == 2, 0, self.values).sum(axis=1)

    def all_revealed(self):
        """True, wenn im Spiel keine Karte mehr verdeckt ist."""
        return (self.visible != 0).all(axis=1)

    def _finish_turn(self, games):
        """Dreier entfernen, Zug zählen, Ende prüfen, neue Ablage durch den Mitspieler."""
        self.visible[games], _ = remove_triples(self.values[games], self.visible[games])
        self.turns[games] += 1
        self.done[games] = ((self.visible[games] != 0).all(axis=1)
                            | (self.turns[games] >= MAX_TURNS))
        # Der gedachte Mitspieler zieht zwei Karten und legt die höhere ab.
        running = games[~self.done[games]]
        self.discard[running] = np.maximum(self._next_card(running), self._next_card(running))
