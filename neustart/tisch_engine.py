"""Skyjo zu dritt, viele Tische gleichzeitig.

Ein Stapel und eine gemeinsame Ablage, Sitz 0 beginnt, dann reihum. Wer zuerst
alles aufgedeckt hat, beendet die Runde, die anderen haben noch je einen Zug.
Ziehen, Tauschen und Dreier kommen unverändert aus `engine.py`.
"""
from typing import NamedTuple

import numpy as np

from encoding import NUM_SLOTS
from engine import CARDS, MAX_TURNS, Games, remove_triples
from net import UNKNOWN_POINTS

PLAYERS = 3
NOBODY = -1


class TableRounds(NamedTuple):
    decks: np.ndarray           # (n, 150) gemischte Stapel
    open_slots: np.ndarray      # (n, 3, 2) zwei offene Slots je Sitz


def make_table_rounds(n, rng):
    """n zufällige Runden aus dem Zufallsgenerator `rng`."""
    decks = rng.permuted(np.tile(CARDS, (n, 1)), axis=1)
    open_slots = rng.permuted(np.tile(np.arange(NUM_SLOTS), (n, PLAYERS, 1)), axis=2)[..., :2]
    return TableRounds(decks, open_slots)


class TableGames(Games):
    """G Tische. `draw` und `play` gelten immer für den Spieler am Zug.

    values, visible (G, 3, 12): Boards der drei Sitze
    player (G,): Sitz am Zug, turns (G, 3): gespielte Züge
    finisher (G,): Sitz, der die Runde beendet hat, sonst -1
    """

    def __init__(self, rounds):
        super().__init__(rounds.decks, dealt=PLAYERS * NUM_SLOTS)
        g = len(self.games)
        self.values = self.decks[:, :PLAYERS * NUM_SLOTS].reshape(g, PLAYERS, NUM_SLOTS).copy()
        self.visible = np.zeros(self.values.shape, dtype=np.int8)
        np.put_along_axis(self.visible, np.asarray(rounds.open_slots), 1, axis=2)
        self.player = np.zeros(g, dtype=np.int64)
        self.turns = np.zeros((g, PLAYERS), dtype=np.int64)
        self.finisher = np.full(g, NOBODY)

    def board(self, games):
        return games, self.player[games]

    def pressure(self):
        """(G, 2) aus Sicht des Spielers am Zug, der Zugzwang.

        Die 80. Eingabe, der Rückstand, entsteht daraus je Zug (`backlog` in net.py).

        0: kleinste Zahl verdeckter Karten bei einem Gegner / 12
        1: 1, wenn die letzte Runde läuft, sonst 0
        """
        hidden = (self.visible == 0).sum(axis=2)
        hidden[self.games, self.player] = NUM_SLOTS     # sich selbst nicht mitzählen
        return np.stack([hidden.min(axis=1) / NUM_SLOTS, self.finisher != NOBODY],
                        axis=1).astype(np.float32)

    def rivals(self):
        """(G,) geschätzte Punkte des besseren Gegners: offene Summe + 5 je verdeckter Karte."""
        points = np.where(self.visible == 1, self.values, 0).sum(axis=2, dtype=np.float32)
        points += UNKNOWN_POINTS * (self.visible == 0).sum(axis=2)
        points[self.games, self.player] = np.inf        # sich selbst nicht mitzählen
        return points.min(axis=1)

    def before(self):
        """(G, 15) wie oft liegt der Wert -2..12 beim Spieler vor dem Spieler am Zug offen."""
        seat = (self.player - 1) % PLAYERS
        values, visible = self.values[self.games, seat], self.visible[self.games, seat]
        kind = np.where(visible == 1, values + 2, 15) + 16 * self.games[:, None]
        return np.bincount(kind.ravel(), minlength=16 * len(self.games)).reshape(-1, 16)[:, :15]

    def raw_scores(self):
        """Punkte (G, 3) ohne Verdopplung, erst nach Spielende gültig."""
        return np.where(self.visible == 2, 0, self.values).sum(axis=2)

    def scores(self):
        """Punkte (G, 3) mit Verdopplung, erst nach Spielende gültig.

        Der Beender zahlt doppelt, wenn er nicht allein die wenigsten Punkte hat.
        Null und Minuspunkte werden nicht verdoppelt.
        """
        raw = self.raw_scores()
        is_finisher = np.arange(PLAYERS) == self.finisher[:, None]
        lowest = raw == raw.min(axis=1, keepdims=True)
        alone_lowest = lowest & (lowest.sum(axis=1, keepdims=True) == 1)
        return np.where(is_finisher & ~alone_lowest & (raw > 0), 2 * raw, raw)

    def _finish_turn(self, games):
        """Dreier entfernen, Beender merken, Ende prüfen, sonst ist der Nächste dran."""
        player = self.player[games]
        values = self.values[games, player]
        visible, triple = remove_triples(values, self.visible[games, player])
        self.visible[games, player] = visible
        row, col = np.nonzero(triple)
        self.discard[games[row]] = values[row, col]     # Dreier kommt zuletzt auf die Ablage

        self.turns[games, player] += 1
        first = (visible != 0).all(axis=1) & (self.finisher[games] == NOBODY)
        self.finisher[games[first]] = player[first]

        # Ende: Die Reihe kommt zum Beender zurück, oder alle haben 25 Züge ohne Beender.
        next_player = (player + 1) % PLAYERS
        finisher = self.finisher[games]
        stalemate = (finisher == NOBODY) & (self.turns[games] >= MAX_TURNS).all(axis=1)
        over = (next_player == finisher) | stalemate
        self.player[games[~over]] = next_player[~over]
        self._end_round(games[over])

    def _end_round(self, games):
        """Alle Karten aufdecken. Auch dabei entstehende Dreier werden entfernt."""
        self.done[games] = True
        values = self.values[games].reshape(-1, NUM_SLOTS)
        visible = np.maximum(self.visible[games], 1).reshape(-1, NUM_SLOTS)
        self.visible[games] = remove_triples(values, visible)[0].reshape(-1, PLAYERS, NUM_SLOTS)
