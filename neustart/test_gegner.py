"""Prüft die schnellen Gegner: Regelbot am Tisch, --regelbots und die neue Validierung.
Start: python neustart/test_gegner.py"""
import contextlib
import csv
import io
import subprocess
import sys
import tempfile
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np

import tisch_evolution as evo
import tisch_fitness as fit
from bots import rule_bot, rule_draw_scores, rule_play_scores
from encoding import encode_draw, encode_play
from test_encoding import random_boards, ref_place
from test_tisch import chooser, patched, recorded, refs_for, small, table_bots
from tisch_engine import TableRounds, make_table_rounds

HERE = Path(__file__).resolve().parent
SOLO = HERE / "bots_trainiert" / "bester_bot.npz"
TABLE_BOT = HERE / "bots_trainiert" / "tisch_bot.npz"
BEFORE = "ea9b7bf"          # letzter Commit vor den schnellen Gegnern
RULE = -1


# ---------------------------------------------------------------- Regelbot

def estimate(values, visible, revealing=None):
    """Punkte eines Boards laut Docstring von rule_bot, exakt mit Brüchen."""
    total = Fraction(0)
    for col in range(4):
        opened = []
        for s in (col, col + 4, col + 8):
            if s == revealing:
                total += Fraction(9, 2)     # "etwas besser" als 5; die Zahl nennt nur der Code
            elif visible[s] == 0:
                total += 5
            elif visible[s] == 1:
                opened.append(int(values[s]))
        total += sum(opened)
        for v in set(opened):
            if v > 0 and opened.count(v) == 2:
                total -= Fraction(2 * v, 4)     # ein Paar zählt nur 3/4
    return total


def loop_rule(values, visible, card, drawing):
    """Zug des Regelbots für ein Board, mit Schleifen. Gleichstand: der erste Zug."""
    options = [(estimate(*ref_place(values, visible, s, card)), s)
               for s in range(12) if visible[s] != 2]
    if drawing:
        options.append((estimate(values, visible) - 2, 12))
    else:
        options += [(estimate(values, visible, s), 12 + s) for s in range(12) if visible[s] == 0]
    return min(options)[1]


def test_rule_bot_by_hand():
    #         Spalte 0: 9 9 ?   Spalte 1: 1 2 3   Spalte 2: -2 -2 ?   Spalte 3: 0 12 ?
    values = np.array([[9, 1, -2, 0, 9, 2, -2, 12, 6, 3, 6, 6]])
    visible = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0]])

    def move(encode, card):
        return int(rule_bot(*encode(values, visible, np.array([card])))[0])
    assert move(encode_draw, 9) == 8        # Dreier: 18 * 3/4 + 5 Punkte fallen weg
    assert move(encode_draw, 3) == 7        # 3 statt 12 spart 9
    assert move(encode_draw, 12) == 12      # -12 durch das Zwölferpaar: 6 statt 5 + 3, spart nichts
    assert move(encode_play, 12) == 12 + 8  # abwerfen, erste verdeckte Karte aufdecken
    assert move(encode_play, 0) == 7        # 0 statt 12


def test_rule_bot_against_loops():
    """rule_bot und der schnelle Weg gegen die Schleifenfassung, auch mit 90 Eingaben."""
    rng = np.random.default_rng(1)
    n = 3000
    values, visible = random_boards(rng, n)
    card = np.where(rng.random(n) < 0.4, values[np.arange(n), rng.integers(0, 12, n)],
                    rng.integers(-2, 13, n))
    moves = set()
    for encode, quick, drawing in ((encode_draw, rule_draw_scores, True),
                                   (encode_play, rule_play_scores, False)):
        X, legal = encode(values, visible, card)
        expected = [loop_rule(values[g], visible[g], card[g], drawing) if legal[g].any() else 0
                    for g in range(n)]
        wide = np.concatenate([X, rng.random((n, X.shape[1], 13), np.float32)], 2)
        fast = np.where(legal, quick(values, visible, card), -np.inf).argmax(1)
        for name, got in (("rule_bot", rule_bot(X, legal)), ("90 Eingaben", rule_bot(wide, legal)),
                          ("schneller Weg", fast)):
            wrong = np.flatnonzero(got != expected)
            assert not len(wrong), (name, len(wrong), values[wrong[0]], visible[wrong[0]],
                                    card[wrong[0]], got[wrong[0]], expected[wrong[0]])
        moves |= {(drawing, m) for m in expected}
    assert len(moves) > 30, len(moves)      # hintere Slots deckt er selten auf, vordere gewinnen Gleichstände


def test_rule_tables_against_reference():
    """Drei Regelbots ganz ohne den geprüften Code nachgespielt."""
    rounds = make_table_rounds(150, np.random.default_rng(2))
    seats = np.full((150, 3), RULE)
    assert fit.RULE_BOT == RULE
    result, moves = recorded(lambda: fit.play_table(table_bots(1, 2), seats, rounds))
    for g, ref in enumerate(refs_for(rounds)):
        played = []
        while not ref.done:
            me, draw = ref.player, ref.held is None
            c = loop_rule(ref.values[me], ref.visible[me], ref.discard if draw else ref.held, draw)
            played.append(c if draw else 100 + c)
            (ref.draw if draw else ref.play)(c)
        assert moves[g] == played, g
        assert result["score"][g].tolist() == ref.score() and result["turns"][g].tolist() == ref.turns
        assert result["finisher"][g] == (RULE if ref.finisher is None else ref.finisher)


# ---------------------------------------------------------------- Regelbot am Tisch

def simple_chooser(who, genomes):
    return rule_bot if who == RULE else chooser(genomes[who])


def test_mixed_tables():
    """Netze und Regelbots auf allen Sitzen: Zug für Zug wie der einfache Weg mit rule_bot."""
    genomes = table_bots(4, 3)
    trios = [(a, b, c) for a in (RULE, 0) for b in (RULE, 1) for c in (RULE, 2)]
    trios += [(3, RULE, 3), (RULE, 3, 0)]
    rounds = make_table_rounds(60, np.random.default_rng(4))
    n = len(trios)
    order = np.random.default_rng(5).permutation(60 * n)     # Tische bunt gemischt
    seats = np.repeat(trios, 60, axis=0)[order]
    many = TableRounds(np.tile(rounds.decks, (n, 1))[order], np.tile(rounds.open_slots, (n, 1, 1))[order])
    fast, moves = recorded(lambda: fit.play_table(genomes, seats, many))
    back = np.argsort(order)
    different = []
    for t, trio in enumerate(trios):
        simple, slow = recorded(lambda: fit.play_table_simple(
            [simple_chooser(w, genomes) for w in trio], rounds))
        rows = back[60 * t:60 * t + 60]
        different += [(trio, r) for r in range(60) if moves[rows[r]] != slow[r]]
        different += [(trio, key) for key in ("score", "raw", "turns", "finisher")
                      if (fast[key][rows] != simple[key]).any()]
    assert not different, f"{len(different)} Abweichungen auf {60 * n} Tischen, z.B. {different[:3]}"


def test_evaluate_against_with_rule_bots():
    """-1 in opponents ist der Regelbot auf dem richtigen Sitz, nie ein Netz von hinten."""
    r = 90
    rounds = make_table_rounds(r, np.random.default_rng(6))
    genomes, pool = table_bots(3, 6), table_bots(2, 7)
    opponents = np.random.default_rng(8).integers(-1, 2, (r, 2))
    result = fit.evaluate_against(genomes, pool, opponents, rounds)
    checked = 0
    for b in range(3):
        for start in range(3):
            for first in (RULE, 0, 1):
                for second in (RULE, 0, 1):
                    rows = np.flatnonzero((np.arange(r) % 3 == start) & (opponents[:, 0] == first)
                                          & (opponents[:, 1] == second))
                    if not len(rows):
                        continue
                    seat = [None] * 3
                    seat[start] = chooser(genomes[b])
                    seat[(start + 1) % 3] = simple_chooser(first, pool)
                    seat[(start + 2) % 3] = simple_chooser(second, pool)
                    table = fit.play_table_simple(seat, TableRounds(*(x[rows] for x in rounds)))
                    points = table["score"]
                    low = points.min(1)
                    won = (points[:, start] == low) / (points == low[:, None]).sum(1)
                    expected = {"score": points[:, start], "raw": table["raw"][:, start],
                                "turns": table["turns"][:, start], "won": won,
                                "finished": table["finisher"] == start,
                                "stalemate": table["finisher"] == -1}
                    for key, value in expected.items():
                        assert np.allclose(result[key][b, rows].astype(float), value.astype(float)), key
                    checked += len(rows)
    assert checked == 3 * r


# ---------------------------------------------------------------- Training

def train(folder, name, generations, seed, **options):
    with contextlib.redirect_stdout(io.StringIO()):
        best = evo.train(generations, seed, Path(folder) / name, **options)
    with np.load(Path(folder) / f"{name}.npz") as file:
        saved = {k: file[k] for k in file.files}
    with open(Path(folder) / f"{name}.csv") as file:
        log = [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(file)]
    assert (saved["genome"] == best).all()
    return best, saved, log


def kind_of(rounds):
    """Training, Validierung oder Test, an den Karten erkannt (auch gekürzte Runden)."""
    for name, fixed in (("validation", evo.TABLE_VALIDATION_ROUNDS), ("test", evo.TABLE_TEST_ROUNDS)):
        n = min(len(rounds.decks), len(fixed.decks))
        if (rounds.decks[:n] == fixed.decks[:n]).all():
            return name
    return "training"


def fake_training(p, generations=30, test_points=0.0, start=SOLO, seed=3):
    """Training mit ausgedachten Punkten. Gibt den besten Bot und alle Aufrufe zurück."""
    rng = np.random.default_rng(9)
    calls = []

    def fake(genomes, pool, opponents, rounds):
        kind = kind_of(rounds)
        calls.append((kind, genomes.copy(), pool.copy(), opponents.copy(), rounds))
        score = np.full(len(genomes), test_points) if kind == "test" else rng.permutation(len(genomes))
        table = np.repeat(np.asarray(score, float)[:, None], len(opponents), 1)
        return {"score": table, "raw": table, "won": table, "turns": table,
                "finished": table > 0, "stalemate": table < -1}
    with tempfile.TemporaryDirectory() as folder, patched(evaluate_against=fake, FREEZE_EVERY=5):
        best, _, _ = train(folder, "x", generations, seed, start=start, rule_bots=p)
    return best, calls


def test_share_of_rule_bots():
    solo, table_bot = fit.load_table_bot(SOLO), fit.load_table_bot(TABLE_BOT)
    test, validation = ({d.tobytes() for d in x.decks}
                        for x in (evo.TABLE_TEST_ROUNDS, evo.TABLE_VALIDATION_ROUNDS))
    for p, start in ((0.0, SOLO), (0.3, SOLO), (0.3, TABLE_BOT), (1.0, TABLE_BOT)):
        _, calls = fake_training(p, start=start)
        runs = [c for c in calls if c[0] == "training"]
        assert len(runs) == 30
        # Ein Aufruf mit allen 100 Kandidaten und EINER Gegnerliste: alle haben dieselben
        assert all(len(c[1]) == 100 and c[3].shape == (evo.ROUNDS, 2) for c in runs)
        spots = np.concatenate([c[3] for c in runs])
        rule = spots == RULE
        limit = 4 * (p * (1 - p) / len(spots)) ** 0.5
        assert (abs(rule.mean(0) - p) <= limit).all(), (p, rule.mean(0))        # je Gegnerplatz
        assert abs(rule.all(1).mean() - p * p) <= 0.015, rule.all(1).mean()     # unabhängig gelost
        shares = [(c[3] == RULE).mean() for c in runs]
        assert p in (0, 1) or len(set(shares)) > 10                             # jede Generation neu
        for generation, (_, genomes, pool, opponents, rounds) in enumerate(runs):
            assert (pool == solo).all(1).any(), "Solo-Bot fehlt im Pool"
            assert opponents.max() < len(pool) and opponents.min() >= RULE
            if p < 1 and generation > 5:        # die übrigen Plätze nutzen den ganzen Pool
                assert set(opponents[opponents >= 0].tolist()) == set(range(len(pool)))
            assert not {d.tobytes() for d in rounds.decks} & (test | validation)
        first = (table_bot if start == TABLE_BOT else solo).copy()
        first[77 * 32:78 * 32] = 0          # Standard --druck rueckstand: 78. Eingabe ungenutzt
        assert (runs[0][1] == first).all(1).sum() == 1
        assert {g.tobytes() for g in runs[0][2]} == {solo.tobytes(), first.tobytes()}
    assert (solo != table_bot).any()


def test_command_line():
    seen = []

    def spy(generations, seed, out, start, workers, rule_bots, druck, ziel, ausblick, runden,
            mitteln, sigma):
        seen.append((generations, seed, str(start), rule_bots, ziel, ausblick, runden, mitteln, sigma))
    old = sys.argv
    try:
        with patched(train=spy), contextlib.redirect_stderr(io.StringIO()):
            sys.argv = ["x", "--generations", "7", "--seed", "2", "--start", str(TABLE_BOT),
                        "--regelbots", "0.3"]
            evo.main()
            sys.argv = ["x"]
            evo.main()
            for bad in ("1.5", "-0.1"):
                sys.argv = ["x", "--regelbots", bad]
                try:
                    evo.main()
                    raise AssertionError(f"--regelbots {bad} angenommen")
                except SystemExit:
                    pass
    finally:
        sys.argv = old
    assert seen == [(7, 2, str(TABLE_BOT), 0.3, "punkte", False, 300, False, 0.015),
                    (200, 0, str(SOLO), 0.0, "punkte", False, 300, False, 0.015)], seen


def test_validation_parts():
    solo = fit.load_table_bot(SOLO)
    genomes = table_bots(3, 10)
    calls = []

    def fake(genomes, pool, opponents, rounds):
        calls.append((pool, opponents.copy(), rounds))
        rule = opponents == RULE
        points = np.select([rule.all(1), rule[:, 0], rule[:, 1]], [40.0, 90.0, 113.0], 10.0)
        score = np.repeat(points[None], len(genomes), 0) + np.arange(len(genomes))[:, None]
        return {"score": score, "stalemate": (rule.sum(1) == 1) & (score > 0)}
    with patched(evaluate_against=fake):
        mixed = evo.validate(None, genomes, solo, True)
        plain = evo.validate(None, genomes, solo, False)
    # Regelbot vorn 90, hinten 113, im Wechsel (333 Runden: 167 zu 166), dazu 20 Strafpunkte
    pool, opponents, rounds = calls[0]
    third = len(opponents) // 3
    assert third == 333 and len(rounds.decks) == 999 and (pool == solo).all()
    kinds = (opponents == RULE).sum(1)
    assert sorted(np.bincount(kinds).tolist()) == [333, 333, 333]
    single = opponents[kinds == 1] == RULE
    assert (single[1:, 0] != single[:-1, 0]).all(), "Platz des Regelbots wechselt nicht ab"
    fronts = int(single[:, 0].sum())
    assert fronts in (166, 167)
    third_part = (90 * fronts + 113 * (333 - fronts)) / 333 + 20
    expected = 100 - (10 + 40 + third_part) / 3
    assert np.allclose(mixed, expected - np.arange(3)), (mixed, expected)
    assert np.allclose(plain, 90 - np.arange(3))
    assert calls[1][2] is evo.TABLE_VALIDATION_ROUNDS and (calls[1][1] == 0).all()
    # Jeder Sitz trägt den Regelbot gleich oft: Sitz des Kandidaten und Platz sind nicht gekoppelt
    seats = np.flatnonzero(kinds == 1) % 3
    counts = [((seats == s) & single[:, 0]).sum() for s in range(3)]
    assert max(counts) - min(counts) <= 1, counts
    # Echt gespielt: dasselbe wie drei getrennt bewertete Teile, gleich gewichtet
    parts = []
    for k in (0, 2, 1):
        rows = np.flatnonzero(kinds == k)
        assert rows[0] % 3 == 0 and (np.diff(rows) == 1).all()
        part = fit.evaluate_against(genomes, solo[None], opponents[rows],
                                    TableRounds(*(x[rows] for x in evo.TABLE_VALIDATION_ROUNDS)))
        parts.append(100 - (part["score"] + 20 * part["stalemate"]).mean(1))
    assert np.allclose(evo.validate(None, genomes, solo, True), np.mean(parts, 0))


def test_test_rounds_change_nothing():
    """Ganz andere Testpunkte, gleiche Auswahl; Validierung nur auf Validierungsrunden."""
    one, a = fake_training(0.3, 25, 0.0, TABLE_BOT)
    two, b = fake_training(0.3, 25, -500.0, TABLE_BOT)
    assert (one == two).all() and len(a) == len(b)
    assert all(x[0] == y[0] and (x[1] == y[1]).all() for x, y in zip(a, b) if x[0] != "test")
    assert {c[0] for c in a} == {"training", "validation", "test"}
    solo = fit.load_table_bot(SOLO)
    for kind, _, pool, opponents, rounds in a:
        if kind == "validation":            # feste Gegner: Solo-Bot, auch bei anderem Startbot
            assert (pool == solo).all() and len(opponents) == len(rounds.decks) == 999


def shortened():
    return patched(TABLE_VALIDATION_ROUNDS=small(evo.TABLE_VALIDATION_ROUNDS),
                   TABLE_TEST_ROUNDS=small(evo.TABLE_TEST_ROUNDS), ROUNDS=30)


def test_same_seed_same_result():
    with tempfile.TemporaryDirectory() as folder, shortened():
        one = train(folder, "a", 3, 1, start=TABLE_BOT, rule_bots=0.3)
        four = train(folder, "b", 3, 1, start=TABLE_BOT, rule_bots=0.3, workers=4)
        other = train(folder, "c", 3, 1, start=TABLE_BOT, rule_bots=0.6)
    assert (one[0] == four[0]).all() and one[2] == four[2]
    assert one[2] != other[2]


SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
import tisch_evolution as evo
from tisch_engine import TableRounds
assert evo.__file__.startswith(sys.argv[1]), evo.__file__
cut = lambda x: TableRounds(x.decks[:60], x.open_slots[:60])
evo.TABLE_VALIDATION_ROUNDS, evo.TABLE_TEST_ROUNDS = cut(evo.TABLE_VALIDATION_ROUNDS), cut(evo.TABLE_TEST_ROUNDS)
evo.ROUNDS, evo.CHECK_EVERY, evo.FREEZE_EVERY = 30, 1, 2
options = {"druck": "gegner"} if hasattr(evo, "trained_weights") else {}
evo.train(5, 4, sys.argv[2], **options)
"""


def test_zero_is_the_old_training():
    """P = 0 gegen den Stand vor der Änderung: gleiche Bots und gleicher Verlauf.

    Der alte Stand kennt nur `--druck gegner` und Genome ohne Rückstand und Ausblick (2593)."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder).resolve()
        archive = subprocess.run(["git", "-C", str(HERE.parent), "archive", BEFORE, "neustart"],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)
        assert "regelbots" not in (folder / "neustart" / "tisch_evolution.py").read_text()
        logs, bests = [], []
        runs = [subprocess.Popen([sys.executable, "-c", SCRIPT, str(code), str(folder / name)],
                                 stdout=subprocess.DEVNULL, cwd=folder)
                for name, code in (("alt", folder / "neustart"), ("neu", HERE))]
        assert [run.wait() for run in runs] == [0, 0]
        for name in ("alt", "neu"):
            with np.load(folder / f"{name}.npz") as file:
                bests.append({k: file[k] for k in file.files})
            with open(folder / f"{name}.csv") as file:
                logs.append(list(csv.DictReader(file)))
    old, new = logs
    assert len(old) == len(new) == 5
    for a, b in zip(old, new):
        assert all(b[k] == v for k, v in a.items() if k != "seconds"), (a, b)
    assert bests[0]["genome"].shape == (2593,)
    bests[0]["genome"] = np.insert(bests[0]["genome"], [79 * 32] * (11 * 32), 0)
    assert all(np.array_equal(bests[0][k], bests[1][k]) for k in bests[0])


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
