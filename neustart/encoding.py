"""Encoding: das eigene Spielfeld NACH einem möglichen Zug als 77 Zahlen.

Für jeden möglichen Zug gibt es eine Zeile. Das Netz bewertet jede Zeile mit
einer Zahl, gespielt wird der Zug mit der höchsten.

Pro Spalte 19 Zahlen (4 Spalten = 76):
     0-14  wie oft liegt der Wert -2..12 offen       (geteilt durch 3)
       15  Anzahl verdeckter Karten                  (geteilt durch 3)
       16  Anzahl entfernter Karten                  (geteilt durch 3)
       17  Karte wird durch diesen Zug aufgedeckt, Wert noch unbekannt (0 oder 1)
       18  Summe der offenen Karten                  (geteilt durch 36)
Zahl 76: "unbekannte Karte", 1 beim Ziehen vom Stapel, sonst 0.

Spalte c besteht aus den Slots c, c+4, c+8.
Sichtbarkeit: 0 = verdeckt, 1 = offen, 2 = entfernt.
Alle Funktionen arbeiten auf G Spielen gleichzeitig.
"""
import numpy as np

NUM_COLS = 4
NUM_SLOTS = 12
HIDDEN, REMOVED, REVEALING, SUM = 15, 16, 17, 18
COL_DIM = 19
UNKNOWN_CARD = NUM_COLS * COL_DIM       # Index 76
INPUT_DIM = UNKNOWN_CARD + 1            # 77

DRAW_DECK = 12      # Option 12 in encode_draw: vom Stapel ziehen
SLOTS = np.arange(NUM_SLOTS)
SLOT_COL = SLOTS % NUM_COLS             # Spalte jedes Slots


def card_kind(values, visible):
    """Art jeder Karte: 0-14 = offener Wert -2..12, HIDDEN oder REMOVED.

    Hier wird der Wert verdeckter Karten verworfen, das Netz sieht ihn nie.
    """
    values, visible = np.asarray(values), np.asarray(visible)
    return np.where(visible == 1, values + 2,
                    np.where(visible == 0, HIDDEN, REMOVED)).astype(np.int64)


def _count(kind):
    """Kartenarten (N, 12) -> Zählungen (N, 4, 19), noch ohne Summe und Skalierung.

    Drei gleiche offene Karten werden wie im Spiel sofort entfernt.
    """
    one_hot = np.eye(COL_DIM, dtype=np.float32)[kind]
    boards = one_hot.reshape(-1, 3, NUM_COLS, COL_DIM).sum(axis=1)
    triple = (boards[..., :HIDDEN] == 3).any(axis=-1)
    boards[triple] = 0
    boards[triple, REMOVED] = 3
    return boards


def _swap_boards(kind, card):
    """Zählungen nach dem Tausch von `card` in jeden Slot: (G, 12, 4, 19)."""
    after = np.repeat(kind[:, None], NUM_SLOTS, axis=1)
    after[:, SLOTS, SLOTS] = np.asarray(card).astype(np.int64)[:, None] + 2
    return _count(after.reshape(-1, NUM_SLOTS)).reshape(-1, NUM_SLOTS, NUM_COLS, COL_DIM)


def _finish(boards, legal):
    """Summe ergänzen, skalieren, flach machen. Verbotene Züge werden zu Nullen."""
    g, options = boards.shape[:2]
    boards[..., SUM] = boards[..., :HIDDEN] @ np.arange(-2, 13, dtype=np.float32) / 36
    boards[..., :REVEALING] /= 3
    X = np.zeros((g, options, INPUT_DIM), dtype=np.float32)
    X[..., :UNKNOWN_CARD] = boards.reshape(g, options, UNKNOWN_CARD)
    X[~legal] = 0
    return X, legal


def legal_draw(visible):
    """(G, 13): Tauschen geht auf jeden nicht entfernten Slot, Ziehen immer."""
    return np.concatenate([visible != 2, np.ones((len(visible), 1), dtype=bool)], axis=1)


def legal_play(visible):
    """(G, 24): Tauschen auf nicht entfernte, Aufdecken nur auf verdeckte Slots."""
    return np.concatenate([visible != 2, visible == 0], axis=1)


def encode_draw(values, visible, discard_card):
    """Entscheidung 1: Ablagekarte auf Slot 0-11 legen oder (12) vom Stapel ziehen.

    Rückgabe: X (G, 13, 77), legal (G, 13).
    """
    visible = np.asarray(visible)
    kind = card_kind(values, visible)
    boards = np.concatenate([_swap_boards(kind, discard_card), _count(kind)[:, None]], axis=1)
    X, legal = _finish(boards, legal_draw(visible))
    X[:, DRAW_DECK, UNKNOWN_CARD] = 1
    return X, legal


def encode_play(values, visible, drawn_card):
    """Entscheidung 2, nur nach dem Ziehen.

    0-11: gezogene Karte auf Slot legen. 12-23: abwerfen und Slot 0-11 aufdecken.
    Rückgabe: X (G, 24, 77), legal (G, 24).
    """
    visible = np.asarray(visible)
    kind = card_kind(values, visible)
    reveals = np.repeat(_count(kind)[:, None], NUM_SLOTS, axis=1)
    reveals[:, SLOTS, SLOT_COL, HIDDEN] -= 1
    reveals[:, SLOTS, SLOT_COL, REVEALING] = 1
    boards = np.concatenate([_swap_boards(kind, drawn_card), reveals], axis=1)
    return _finish(boards, legal_play(visible))
