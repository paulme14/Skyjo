"""Einfaches Skyjo-Encoding: nur die eigenen 12 Karten, spaltenweise gezählt.

Jede mögliche Aktion wird als das eigene Board dargestellt, das sie hinterlässt.
Ein Netz bewertet jedes dieser Boards mit einer Zahl, die höchste gewinnt.
Die Karte des Zuges (Ablage oder Hand) ist kein eigener Eingang, sie steckt im
Board nach dem Tausch.

Ein Board sind 4 Spalten mit je 18 Zahlen:
     0-14  wie oft liegt der Wert -2..12 offen in der Spalte (0 bis 3)
       15  Anzahl verdeckter Karten
       16  Anzahl Karten, die diese Aktion aufdeckt (Wert noch unbekannt)
       17  Anzahl entfernter Karten

Bewusst nicht enthalten: Gegner, letzte Runde, bereits gesehene Karten.

Alle Funktionen arbeiten auf N Spielen gleichzeitig. Slots wie in der Engine:
Spalte c besteht aus den Slots c, c+4, c+8. Sichtbarkeit: 0 = verdeckt,
1 = offen, 2 = entfernt.
"""
import numpy as np

NUM_COLS = 4
NUM_SLOTS = 12
HIDDEN, REVEALING, REMOVED = 15, 16, 17
COL_DIM = 18

DRAW_DECK = 12      # Option in encode_draw: vom Deck ziehen (0-11: Ablage in Slot 0-11)


def encode_board(values, visible):
    """(N, 12) Werte und Sichtbarkeit -> (N, 4, 18) Zählungen."""
    values, visible = np.asarray(values), np.asarray(visible)
    # Verdeckte Werte werden hier verworfen, das Netz bekommt sie nie zu sehen.
    kind = np.where(visible == 1, values + 2, np.where(visible == 0, HIDDEN, REMOVED))
    one_hot = np.eye(COL_DIM, dtype=np.float32)[kind.astype(np.int64)]
    return one_hot.reshape(-1, 3, NUM_COLS, COL_DIM).sum(axis=1)


def _encode_swaps(values, visible, card):
    """Board nach dem Tausch von `card` in jeden Slot: (N, 12, 4, 18)."""
    n = len(values)
    new_values = np.repeat(np.asarray(values)[:, None], NUM_SLOTS, axis=1)
    new_visible = np.repeat(np.asarray(visible)[:, None], NUM_SLOTS, axis=1)
    slots = np.arange(NUM_SLOTS)
    new_values[:, slots, slots] = np.asarray(card)[:, None]
    new_visible[:, slots, slots] = 1
    boards = encode_board(new_values.reshape(-1, NUM_SLOTS),
                          new_visible.reshape(-1, NUM_SLOTS))
    # Drei gleiche offene Karten: Die Spalte wird entfernt.
    triple = (boards[..., :HIDDEN] == 3).any(axis=-1)
    boards[triple] = 0
    boards[triple, REMOVED] = 3
    return boards.reshape(n, NUM_SLOTS, NUM_COLS, COL_DIM)


def encode_draw(values, visible, discard_card):
    """Phase 1, 13 Optionen: Ablagekarte in Slot 0-11 legen oder vom Deck ziehen.

    Rückgabe: boards (N, 13, 4, 18), unknown_card (N, 13), legal (N, 13).
    Beim Ziehen vom Deck bleibt das Board gleich und unknown_card ist 1.
    Gewinnt eine Option 0-11, lautet die Engine-Aktion 0 (Ablage), sonst 1 (Deck).
    """
    visible = np.asarray(visible)
    n = len(visible)
    boards = np.concatenate([_encode_swaps(values, visible, discard_card),
                             encode_board(values, visible)[:, None]], axis=1)
    unknown_card = np.zeros((n, 13), dtype=np.float32)
    unknown_card[:, DRAW_DECK] = 1
    legal = np.concatenate([visible != 2, np.ones((n, 1), dtype=bool)], axis=1)
    return boards, unknown_card, legal


def encode_play(values, visible, held_card, from_deck):
    """Phase 2, 24 Optionen mit derselben Nummerierung wie in der Engine.

    0-11: Handkarte in Slot tauschen. 12-23: Handkarte abwerfen, Slot aufdecken.
    Rückgabe: boards (N, 24, 4, 18), unknown_card (N, 24), legal (N, 24).
    unknown_card ist hier immer 0, damit beide Phasen dasselbe Netz nutzen können.
    """
    visible = np.asarray(visible)
    n = len(visible)
    reveals = np.repeat(encode_board(values, visible)[:, None], NUM_SLOTS, axis=1)
    slots = np.arange(NUM_SLOTS)
    reveals[:, slots, slots % NUM_COLS, HIDDEN] -= 1
    reveals[:, slots, slots % NUM_COLS, REVEALING] += 1
    can_reveal = (visible == 0) & np.asarray(from_deck, dtype=bool)[:, None]
    reveals[~can_reveal] = 0        # nicht erlaubt, Inhalt ohne Bedeutung
    boards = np.concatenate([_encode_swaps(values, visible, held_card), reveals], axis=1)
    legal = np.concatenate([visible != 2, can_reveal], axis=1)
    return boards, np.zeros((n, 24), dtype=np.float32), legal
