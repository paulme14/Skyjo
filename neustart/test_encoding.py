"""Prüft encoding.py gegen von Hand gerechnete Zahlen und eine schlichte
Schleifenrechnung. Start: python neustart/test_encoding.py"""
import sys
import traceback

import numpy as np

from encoding import encode_draw, encode_play

# Aufbau einer Zeile laut PLAN.md: 4 Spalten zu je 19 Zahlen, dann "unbekannte Karte"
HIDDEN, REMOVED, REVEALING, SUM, UNKNOWN = 15, 16, 17, 18, 76


def at(col, feature):
    return col * 19 + feature


def val(col, value):
    return col * 19 + value + 2


def row(entries):
    """Zeile aus 77 Zahlen, in der nur die genannten Plätze nicht null sind."""
    out = np.zeros(77)
    for index, number in entries.items():
        out[index] = number
    return out


def ref_encode(values, visible, revealing=None, unknown=0):
    """Schlichte Rechnung für EIN Spielfeld. revealing = Slot, der aufgedeckt wird."""
    out = [0.0] * 77
    for col in range(4):
        for slot in (col, col + 4, col + 8):
            if slot == revealing:
                out[at(col, REVEALING)] = 1.0
            elif visible[slot] == 0:
                out[at(col, HIDDEN)] += 1 / 3
            elif visible[slot] == 2:
                out[at(col, REMOVED)] += 1 / 3
            else:
                out[val(col, int(values[slot]))] += 1 / 3
                out[at(col, SUM)] += int(values[slot]) / 36
    out[UNKNOWN] = float(unknown)
    return np.array(out)


def ref_place(values, visible, slot, card):
    """Karte auf den Slot legen, Dreier entfernen."""
    values, visible = [int(v) for v in values], [int(v) for v in visible]
    values[slot], visible[slot] = int(card), 1
    trio = [slot % 4, slot % 4 + 4, slot % 4 + 8]
    if all(visible[s] == 1 for s in trio) and len({values[s] for s in trio}) == 1:
        for s in trio:
            visible[s] = 2
    return values, visible


def ref_draw(values, visible, card):
    """13 Zeilen und Legalität für ein Spiel; verbotene Zeilen sind None."""
    rows = [None if visible[s] == 2 else ref_encode(*ref_place(values, visible, s, card))
            for s in range(12)]
    rows.append(ref_encode(values, visible, unknown=1))
    return rows, [r is not None for r in rows]


def ref_play(values, visible, card):
    rows = [None if visible[s] == 2 else ref_encode(*ref_place(values, visible, s, card))
            for s in range(12)]
    rows += [ref_encode(values, visible, revealing=s) if visible[s] == 0 else None
             for s in range(12)]
    return rows, [r is not None for r in rows]


def close(actual, expected, info=""):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    assert actual.shape == expected.shape, (info, actual.shape, expected.shape)
    bad = np.flatnonzero(np.abs(actual - expected) > 1e-6)
    assert len(bad) == 0, (f"{info}: Index {bad.tolist()} ist {actual[bad].tolist()}, "
                           f"erwartet {expected[bad].tolist()}")


# Das Beispielfeld (? = verdeckt, x = entfernt):
#   Spalte 0: 5 ? 5   Spalte 1: -2 12 ?   Spalte 2: x x x   Spalte 3: ? ? ?
VALUES = np.array([[5, -2, 7, 3,
                    9, 12, 7, 4,
                    5, 8, 7, 0]])
VISIBLE = np.array([[1, 1, 2, 0,
                     0, 1, 2, 0,
                     1, 0, 2, 0]])
COL0 = {val(0, 5): 2 / 3, at(0, HIDDEN): 1 / 3, at(0, SUM): 10 / 36}
COL1 = {val(1, -2): 1 / 3, val(1, 12): 1 / 3, at(1, HIDDEN): 1 / 3, at(1, SUM): 10 / 36}
COL2 = {at(2, REMOVED): 1.0}
COL3 = {at(3, HIDDEN): 1.0}


def test_index_layout():
    """Die festen Plätze, einmal ganz ohne Hilfsfunktionen ausgeschrieben."""
    X, _ = encode_draw(VALUES, VISIBLE, np.array([5]))
    expected = np.zeros(77)
    expected[7] = 2 / 3                                 # Spalte 0: zweimal die 5
    expected[15], expected[18] = 1 / 3, 10 / 36         # verdeckt, Summe
    expected[19], expected[33] = 1 / 3, 1 / 3           # Spalte 1: -2 und 12
    expected[34], expected[37] = 1 / 3, 10 / 36
    expected[54] = 1                                    # Spalte 2: entfernt
    expected[72] = 1                                    # Spalte 3: verdeckt
    expected[76] = 1                                    # unbekannte Karte
    close(X[0, 12], expected, "Ziehen vom Stapel")


def test_draw_by_hand():
    X, legal = encode_draw(VALUES, VISIBLE, np.array([5]))
    assert X.shape == (1, 13, 77) and legal.shape == (1, 13)
    # Slot 4: der dritte Fünfer, die Spalte verschwindet
    close(X[0, 4], row({at(0, REMOVED): 1.0, **COL1, **COL2, **COL3}), "Dreier")
    # Slot 0: 5 auf 5, es ändert sich nichts und nichts ist unbekannt
    close(X[0, 0], row({**COL0, **COL1, **COL2, **COL3}), "5 auf 5")
    # Slot 1: die -2 weicht der 5, Summe 5 + 12
    close(X[0, 1], row({**COL0, val(1, 5): 1 / 3, val(1, 12): 1 / 3, at(1, HIDDEN): 1 / 3,
                        at(1, SUM): 17 / 36, **COL2, **COL3}), "5 auf -2")
    # Slot 9: die 5 auf die verdeckte Karte, Summe -2 + 12 + 5
    close(X[0, 9], row({**COL0, val(1, -2): 1 / 3, val(1, 5): 1 / 3, val(1, 12): 1 / 3,
                        at(1, SUM): 15 / 36, **COL2, **COL3}), "5 auf verdeckt")
    # Slot 7: Spalte 3 hat danach eine offene und zwei verdeckte Karten
    close(X[0, 7], row({**COL0, **COL1, **COL2, val(3, 5): 1 / 3, at(3, HIDDEN): 2 / 3,
                        at(3, SUM): 5 / 36}), "5 in Spalte 3")
    assert np.asarray(legal[0]).astype(bool).tolist() == [
        True, True, False, True, True, True, False, True, True, True, False, True, True]


def test_play_by_hand():
    X, legal = encode_play(VALUES, VISIBLE, np.array([-1]))
    assert X.shape == (1, 24, 77) and legal.shape == (1, 24)
    # Slot 3: -1 in Spalte 3, die Summe wird negativ
    close(X[0, 3], row({**COL0, **COL1, **COL2, val(3, -1): 1 / 3, at(3, HIDDEN): 2 / 3,
                        at(3, SUM): -1 / 36}), "-1 in Spalte 3")
    # Aufdecken Slot 4: das Paar bleibt, der verdeckte Wert (9) taucht nirgends auf
    close(X[0, 12 + 4], row({val(0, 5): 2 / 3, at(0, REVEALING): 1.0, at(0, SUM): 10 / 36,
                             **COL1, **COL2, **COL3}), "Slot 4 aufdecken")
    # Aufdecken Slot 11: zwei bleiben verdeckt
    close(X[0, 12 + 11], row({**COL0, **COL1, **COL2, at(3, HIDDEN): 2 / 3,
                              at(3, REVEALING): 1.0}), "Slot 11 aufdecken")
    t, f = True, False
    assert np.asarray(legal[0]).astype(bool).tolist() == (
        [t, t, f, t, t, t, f, t, t, t, f, t] + [f, f, f, t, t, f, f, t, f, t, f, t])


def test_extremes():
    """Skalierung am Rand: Spaltensumme 35/36 und -5/36, Dreier aus -2 und aus 0."""
    values = np.array([[12, -2, -2, 0, 12, -2, -2, 0, 0, 0, 0, 5]])
    visible = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1]])
    X, _ = encode_play(values, visible, np.array([11]))
    assert abs(X[0, 8, at(0, SUM)] - 35 / 36) < 1e-6
    X, _ = encode_play(values, visible, np.array([-1]))
    assert abs(X[0, 9, at(1, SUM)] - -5 / 36) < 1e-6
    X, _ = encode_play(values, visible, np.array([-2]))
    close(X[0, 9, 19:38], row({REMOVED: 1.0})[:19], "Dreier aus -2")
    X, _ = encode_draw(values, visible, np.array([0]))
    close(X[0, 11, 57:76], row({REMOVED: 1.0})[:19], "Dreier aus 0")
    # Verdeckt liegende gleiche Karten sind kein Dreier (Slot 9 trägt verdeckt eine 0)
    values = np.array([[4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1]])
    visible = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    X, _ = encode_play(values, visible, np.array([4]))
    close(X[0, 4, :19], row({val(0, 4): 2 / 3, HIDDEN: 1 / 3, SUM: 8 / 36})[:19],
          "verdeckter Drilling")


def random_boards(rng, n):
    """Auch Felder mit vielen Paaren und mit entfernten Spalten."""
    values = rng.integers(-2, 13, (n, 12))
    visible = rng.integers(0, 2, (n, 12))
    grid_v, grid_s = values.reshape(n, 3, 4), visible.reshape(n, 3, 4)
    pair = rng.random((n, 4)) < 0.5
    grid_v[:, 1] = np.where(pair, grid_v[:, 0], grid_v[:, 1])
    same = (grid_v == grid_v[:, :1]).all(1) & (grid_s == 1).all(1)
    gone = same | (rng.random((n, 4)) < 0.15)       # kein offener Dreier bleibt liegen
    grid_s[np.broadcast_to(gone[:, None], grid_s.shape)] = 2
    return values, visible


def test_against_loops():
    rng = np.random.default_rng(1)
    n = 1500
    values, visible = random_boards(rng, n)
    # Karte oft passend zum Paar in einer Spalte, damit Dreier häufig sind
    card = np.where(rng.random(n) < 0.5, values[np.arange(n), rng.integers(0, 4, n)],
                    rng.integers(-2, 13, n))
    keep = values.copy(), visible.copy(), card.copy()
    triples = 0
    for encode, ref in ((encode_draw, ref_draw), (encode_play, ref_play)):
        X, legal = encode(values, visible, card)
        assert np.isfinite(X).all()
        for g in range(n):
            rows, ok = ref(values[g], visible[g], card[g])
            assert np.asarray(legal[g]).astype(bool).tolist() == ok, (g, legal[g], ok)
            for a, expected in enumerate(rows):
                if expected is not None:
                    close(X[g, a], expected, f"{encode.__name__} Spiel {g} Zug {a}")
                    triples += (a < 12 and expected[[16, 35, 54, 73]].sum()
                                > (visible[g] == 2).sum() / 3 + 0.5)
    assert triples > 100, triples
    for before, after in zip(keep, (values, visible, card)):
        assert (before == after).all(), "Encoding verändert seine Eingaben"
    print(f"  {n} Spielfelder, {triples} Züge mit Dreier")


def test_single_equals_batch():
    """Ein Spiel allein ergibt dasselbe wie im Stapel."""
    rng = np.random.default_rng(2)
    values, visible = random_boards(rng, 50)
    card = rng.integers(-2, 13, 50)
    for encode in (encode_draw, encode_play):
        X, legal = encode(values, visible, card)
        for g in range(50):
            x, ok = encode(values[g:g + 1], visible[g:g + 1], card[g:g + 1])
            assert (x[0] == X[g]).all() and (ok[0] == legal[g]).all()


def test_row_order_is_irrelevant():
    """Zeilen je Spalte unabhängig vertauschen: gleiche Zahlen am mitgewanderten Slot."""
    rng = np.random.default_rng(3)
    n = 400
    values, visible = random_boards(rng, n)
    card = rng.integers(-2, 13, n)
    # source[slot] = Slot, von dem die Karte kommt (je Spalte eine eigene Reihenfolge)
    source = np.stack([rng.permutation(3) * 4 + c for c in range(4)], 1).ravel()
    assert sorted(source) == list(range(12)) and (source != np.arange(12)).any()
    moved = values[:, source], visible[:, source]
    X, ok = encode_draw(values, visible, card)
    Y, ok2 = encode_draw(*moved, card)
    order = np.append(source, 12)
    assert (ok2 == ok[:, order]).all() and np.allclose(Y[ok2], X[:, order][ok2], atol=1e-6)
    X, ok = encode_play(values, visible, card)
    Y, ok2 = encode_play(*moved, card)
    order = np.append(source, source + 12)
    assert (ok2 == ok[:, order]).all() and np.allclose(Y[ok2], X[:, order][ok2], atol=1e-6)


def test_hidden_values_never_leak():
    """Auch nicht über verbotene Zeilen; Werte entfernter Karten sind ebenfalls egal."""
    rng = np.random.default_rng(4)
    values, visible = random_boards(rng, 1000)
    card = rng.integers(-2, 13, 1000)
    other = np.where(visible != 1, rng.integers(-2, 13, values.shape), values)
    assert (other != values).any()
    for encode in (encode_draw, encode_play):
        for a, b in zip(encode(values, visible, card), encode(other, visible, card)):
            assert (a == b).all(), encode.__name__


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
                print(f"OK     {name}", flush=True)
            except Exception:
                failed += 1
                traceback.print_exc()
                print(f"FEHLER {name}", flush=True)
    sys.exit(failed > 0)
