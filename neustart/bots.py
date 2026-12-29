"""Vergleichsbots ohne Netz, spielbar mit `play_games(bot, rounds)`.

Beide sehen genau dasselbe wie das Netz: X (G, Züge, 77) und die erlaubten Züge.
"""
import numpy as np

from encoding import (COL_DIM, HIDDEN, NUM_COLS, NUM_SLOTS, REMOVED, REVEALING, SLOTS, SUM,
                      UNKNOWN_CARD, card_kind)
from net import best_legal

_RNG = np.random.default_rng(0)


def random_bot(X, legal, rng=_RNG):
    """Wählt gleichmäßig einen der erlaubten Züge."""
    return np.where(legal, rng.random(legal.shape), -1).argmax(axis=1)


def rule_bot(X, legal):
    """Schätzt die Punkte jedes Boards nach dem Zug und nimmt das niedrigste.

    - Offene Karten zählen ihren Wert, unbekannte Karten zählen 5 (etwa der Mittelwert).
    - Aufdecken zählt 4,5, also etwas besser als liegen lassen, damit das Spiel vorankommt.
    - Ein Paar aus positiven Karten zählt nur 3/4, weil daraus ein Dreier werden kann.
    - Vom Stapel ziehen ist 2 Punkte wert. Die Ablage wird also nur genommen,
      wenn sie das Board um mindestens 2 Punkte verbessert.

    Gerechnet wird mit doppelten Punkten, damit alles ganzzahlig ist. Bei
    Gleichstand gewinnt so immer der erste Zug und nie ein Rundungsfehler.
    """
    columns = X[..., :UNKNOWN_CARD].reshape(*legal.shape, NUM_COLS, COL_DIM)
    points = (2 * np.rint(36 * columns[..., SUM]) + 10 * np.rint(3 * columns[..., HIDDEN])
              + 9 * columns[..., REVEALING])
    counts = np.rint(3 * columns[..., 3:HIDDEN])            # Werte 1 bis 12
    pair_value = (counts == 2) @ np.arange(1, 13)           # ein Viertel von 2 Karten, doppelt
    estimate = (points - pair_value).sum(axis=-1) - 4 * X[..., UNKNOWN_CARD]
    return best_legal(-estimate, legal)


def _column_table():
    """Schätzung von `rule_bot` (doppelte Punkte) für jede Spalte aus drei Kartenarten."""
    points = np.zeros(SUM, dtype=np.int64)
    points[:HIDDEN] = 2 * np.arange(-2, 13)
    points[HIDDEN], points[REMOVED], points[REVEALING] = 10, 0, 9
    kinds = np.arange(SUM)
    a, b, c = kinds[:, None, None], kinds[:, None], kinds
    pair_kind = np.where((a == b) | (a == c), a, np.where(b == c, b, REMOVED))
    pair_value = np.where((pair_kind > 2) & (pair_kind < HIDDEN), points[pair_kind] // 2, 0)
    triple = (a == b) & (b == c) & (a < HIDDEN)             # wird entfernt
    return np.where(triple, 0, points[a] + points[b] + points[c] - pair_value)


_COLUMN = _column_table()                                   # (18, 18, 18)


def _rule_swap(values, visible, card):
    """Schätzung jetzt (G,), nach dem Tausch (G, 12) und nach dem Aufdecken (G, 12)."""
    kind = card_kind(values, visible)
    second, third = kind[:, (SLOTS + 4) % NUM_SLOTS], kind[:, (SLOTS + 8) % NUM_SLOTS]
    column = _COLUMN[kind, second, third]                   # Spalte jedes Slots
    now = column[:, :NUM_COLS].sum(axis=1)
    rest = now[:, None] - column
    new_kind = np.asarray(card).astype(np.int64)[:, None] + 2
    return now, rest + _COLUMN[new_kind, second, third], rest + _COLUMN[REVEALING, second, third]


def rule_draw_scores(values, visible, discard_card):
    """Schneller Weg für `rule_bot`, Entscheidung 1: (G, 13), der höchste Wert gewinnt."""
    now, swaps, _ = _rule_swap(values, visible, discard_card)
    return -np.concatenate([swaps, now[:, None] - 4], axis=1)


def rule_play_scores(values, visible, drawn_card):
    """Schneller Weg für `rule_bot`, Entscheidung 2: (G, 24), der höchste Wert gewinnt."""
    _, swaps, reveals = _rule_swap(values, visible, drawn_card)
    return -np.concatenate([swaps, reveals], axis=1)
