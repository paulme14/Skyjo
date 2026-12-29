"""Vergleichsbots ohne Netz, spielbar mit `play_games(bot, rounds)`.

Beide sehen genau dasselbe wie das Netz: X (G, Züge, 77) und die erlaubten Züge.
"""
import numpy as np

from encoding import COL_DIM, HIDDEN, NUM_COLS, REVEALING, SUM, UNKNOWN_CARD

_RNG = np.random.default_rng(0)


def random_bot(X, legal, rng=_RNG):
    """Wählt gleichmäßig einen der erlaubten Züge."""
    return np.where(legal, rng.random(legal.shape), -1).argmax(axis=1)


def rule_bot(X, legal):
    """Schätzt die Punkte jedes Boards nach dem Zug und nimmt das niedrigste.

    - Offene Karten zählen ihren Wert, unbekannte Karten zählen 5 (etwa der Mittelwert).
    - Aufdecken ist etwas besser als liegen lassen, damit das Spiel vorankommt.
    - Ein Paar aus positiven Karten zählt nur 3/4, weil daraus ein Dreier werden kann.
    - Vom Stapel ziehen ist 2 Punkte wert. Die Ablage wird also nur genommen,
      wenn sie das Board um mehr als 2 Punkte verbessert.
    """
    columns = X[..., :UNKNOWN_CARD].reshape(*legal.shape, NUM_COLS, COL_DIM)
    points = 36 * columns[..., SUM] + 5 * 3 * columns[..., HIDDEN] + 4.5 * columns[..., REVEALING]
    counts = np.rint(3 * columns[..., 3:HIDDEN])            # Werte 1 bis 12
    pair_sum = 2 * ((counts == 2) @ np.arange(1, 13))
    estimate = (points - pair_sum / 4).sum(axis=-1) - 2 * X[..., UNKNOWN_CARD]
    return np.where(legal, estimate, np.inf).argmin(axis=1)
