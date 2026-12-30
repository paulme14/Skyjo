"""Prüft die 80. Eingabe (Rückstand) und --druck. Start: python neustart/test_rueckstand.py"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

import net
import tisch_evolution as evo
import tisch_fitness as fit
from bots import random_bot, rule_bot
from encoding import encode_draw, encode_play
from test_gegner import HERE, SOLO, TABLE_BOT, shortened, train
from test_tisch import check_inputs, chooser, patched, recorded, table_bots
from tisch_engine import TableGames, TableRounds, make_table_rounds

FAST_BOT = HERE / "bots_trainiert" / "tisch_bot_schnell.npz"
BEFORE = "b677251"                  # letzter Stand ohne Rückstand
COL78, COL79, COL80 = (slice(i * 32, (i + 1) * 32) for i in (77, 78, 79))


# ---------------------------------------------------------------- Eingabe

def inputs(games, encode, card):
    """Eingabe des Spielers am Zug, wie play_table_simple sie baut."""
    rows = np.arange(len(games.player))
    values, visible = games.values[rows, games.player], games.visible[rows, games.player]
    X, legal = encode(values, visible, card)
    return fit.add_table_inputs(X, values, visible, card, games.pressure(), games.rivals(), games.before()), legal


def test_by_hand():
    """Slots 0 und 1 offen, Slot 11 verdeckt, Sitz 1 ist am Zug (Zahlen: verdeckte Karten)."""
    cases = [   # Sitz 0, ich, Sitz 2, letzte Runde, Rückstand mit offener und mit verdeckter Karte
        (1, 4, 6, False, 3, 2),
        (6, 4, 1, False, 3, 2),
        (5, 2, 7, False, 0, 0),         # Vorsprung
        (3, 3, 9, False, 0, 0),         # gleichauf
        (2, 3, 9, False, 1, 0),
        (10, 10, 1, False, 9, 8),
        (0, 4, 5, True, 4, 3),          # letzte Runde, Sitz 0 hat beendet
        (0, 1, 5, True, 1, 0)]
    games = TableGames(make_table_rounds(len(cases), np.random.default_rng(1)))
    values = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])       # keine Paare
    for g, (a, me, c, last, *_) in enumerate(cases):
        for seat, hidden in enumerate((a, me, c)):
            games.values[g, seat] = values
            games.visible[g, seat] = [1] * (12 - hidden) + [0] * hidden
        games.finisher[g] = 0 if last else -1
    games.player[:] = 1
    card = np.full(len(cases), 12)
    X, _ = inputs(games, encode_draw, card)
    Y, _ = inputs(games, encode_play, card)
    assert X.shape == (8, 13, 102) and Y.shape == (8, 24, 102)
    for g, (a, me, c, last, opened, closed) in enumerate(cases):
        near = np.isclose(X[g, [0, 11, 12], 79] * 12, [opened, closed, opened])
        assert near.all(), (cases[g], X[g, [0, 11, 12], 79] * 12)       # tauschen, tauschen, ziehen
        near = np.isclose(Y[g, [0, 11, 23], 79] * 12, [opened, closed, closed])
        assert near.all(), (cases[g], Y[g, [0, 11, 23], 79] * 12)       # tauschen, tauschen, aufdecken
        for Z in (X, Y):                                                # für alle Zeilen gleich
            assert np.allclose(Z[g, :, 77], min(a, c) / 12) and (Z[g, :, 78] == last).all()


def test_triple_by_hand():
    """Ein Dreier über eine verdeckte Karte zählt wie jede geöffnete Karte, entfernte nie."""
    games = TableGames(make_table_rounds(1, np.random.default_rng(2)))
    games.player[:] = 2
    games.values[0, 2] = [5, 1, 7, 2, 5, 3, 7, 4, 9, 6, 7, 8]
    games.visible[0] = [[1] * 11 + [0], [0] * 12, [1, 1, 2, 0, 1, 1, 2, 1, 0, 0, 2, 0]]
    # Ich habe 4 verdeckt (Slots 3, 8, 9, 11), der schnellste Gegner 1
    X, legal = inputs(games, encode_draw, np.array([5]))
    assert np.allclose(X[0, 8, [16, 79]], [1, 2 / 12])                  # Dreier 5 auf Slot 8
    assert np.allclose(X[0, [0, 1, 3, 9, 12], 79] * 12, [3, 3, 2, 2, 3])
    X, legal = inputs(games, encode_play, np.array([5]))
    assert np.allclose(X[0, 8, [16, 79]], [1, 2 / 12])
    assert np.allclose(X[0, [12 + 3, 12 + 8], 79] * 12, 2)
    assert not legal[0, [2, 6, 10, 14]].any()


def test_all_rows_against_reference():
    """Jede Zeile beider Entscheidungen gegen die Referenz-Engine."""
    rounds = make_table_rounds(80, np.random.default_rng(3))
    for g in range(0, 80, 2):                           # Dreier einbauen
        seat, col = g % 6 // 2, g % 4
        rounds.decks[g, 12 * seat + np.array([col, col + 4, col + 8])] = g % 13 - 2
    rng = np.random.default_rng(4)

    def rule(X, legal):
        return rule_bot(X[:, :, :77], legal)

    def lucky(X, legal):
        return random_bot(X, legal, rng)
    total = {}
    for trio in ([rule, chooser(table_bots(1, 5)[0]), lucky], [lucky, rule, rule]):
        for key, n in check_inputs(trio, rounds).items():
            total[key] = total.get(key, 0) + n
    assert min(total.values()) > 100, total
    print("  geprüft:", {k: int(v) for k, v in total.items()})


def test_no_hidden_values():
    """Verdeckte Karten ändern weder Eingabe noch Netzscores. Offene Karten der Gegner
    ändern nur die 90. Zahl (Vorsprung), und die nur bei Zügen, die die Runde beenden."""
    rng = np.random.default_rng(6)
    n = 500
    games = TableGames(make_table_rounds(n, rng))
    games.visible[:] = rng.integers(0, 3, games.visible.shape) * (rng.random(games.visible.shape) < 0.8)
    games.player[:] = rng.integers(0, 3, n)
    card = rng.integers(-2, 13, n)
    rows = np.arange(n)
    own = np.zeros(games.values.shape, bool)
    own[rows, games.player] = True
    fast, who = net.FastNet(table_bots(6, 7)), rng.integers(0, 6, n)

    def everything():
        values, visible = games.values[rows, games.player], games.visible[rows, games.player]
        return [*inputs(games, encode_draw, card), *inputs(games, encode_play, card),
                fast.draw_scores(who, values, visible, card, games.pressure(), games.rivals()),
                fast.play_scores(who, values, visible, card, games.pressure(), games.rivals())]
    before = everything()
    legal = [before[1], before[3]]
    secret = games.visible != 1
    games.values[secret] = rng.integers(-2, 13, secret.sum())
    for i, (a, b) in enumerate(zip(before, everything())):
        ok = np.ones_like(a, bool) if i < 4 else legal[i - 4]
        assert (a[ok] == b[ok]).all(), i
    # Welche Karten der Gegner offen liegen, zählt sonst nicht, nur die Anzahl
    games.values[~own] = rng.integers(-2, 13, (~own).sum())
    mixed = rng.permuted(games.visible, axis=2)
    games.visible[:] = np.where(own, games.visible, mixed)
    after = everything()
    for k in (0, 1):
        X, Y, ok = before[2 * k], after[2 * k], legal[k]
        ends = X[..., 88] == 1
        assert (X[..., :89] == Y[..., :89])[ok].all() and (ends & ok).any()
        assert (X[..., 89] == Y[..., 89])[ok & ~ends].all()
        assert (before[2 * k + 1] == after[2 * k + 1]).all()
        assert (before[4 + k] == after[4 + k])[ok & ~ends].all()


# ---------------------------------------------------------------- Netze

def backlog_bots(n, seed):
    """Tisch-Netze, gerade mit starkem Rückstand (80.), ungerade mit starker 78. Eingabe."""
    genomes = table_bots(n, seed)
    noise = np.random.default_rng(seed).normal(0, 3, (n, 32)).astype(np.float32)
    genomes[:, COL78] = genomes[:, COL80] = 0
    genomes[::2, COL80] = noise[::2]
    genomes[1::2, COL78] = noise[1::2]
    return genomes


def test_fast_equals_simple():
    """Gemischte Tische aus Rückstand-, Gegner- und Regelbots: Zug für Zug gleich."""
    genomes = backlog_bots(12, 8)
    trios = [(0, 2, 4), (6, 8, 10), (0, 1, 2), (3, 4, -1), (-1, 6, -1), (5, 7, 8), (10, 10, 11)]
    n, t = 80, len(trios)
    rounds = make_table_rounds(n, np.random.default_rng(9))
    many = TableRounds(np.tile(rounds.decks, (t, 1)), np.tile(rounds.open_slots, (t, 1, 1)))
    seats = np.repeat(trios, n, axis=0)
    fast, moves = recorded(lambda: fit.play_table(genomes, seats, many))
    different = []
    for k, trio in enumerate(trios):
        players = [(lambda X, l: rule_bot(X, l)) if i < 0 else chooser(genomes[i]) for i in trio]
        simple, slow = recorded(lambda: fit.play_table_simple(players, rounds))
        part = slice(n * k, n * k + n)
        different += [(trio, r, next(p for p in zip(a, b) if p[0] != p[1]))
                      for r, (a, b) in enumerate(zip(moves[part], slow)) if a != b]
        different += [(trio, key) for key in ("score", "raw", "turns", "finisher")
                      if (fast[key][part] != simple[key]).any()]
    assert not different, f"{len(different)} Abweichungen auf {n * t} Tischen, z.B. {different[:3]}"
    blind = genomes.copy()
    blind[:, COL80] = 0
    _, other = recorded(lambda: fit.play_table(blind, seats, many))
    changed = [np.mean([moves[g] != other[g] for g in range(n * k, n * k + n)]) for k in range(t)]
    assert changed[0] > 0.5 and changed[1] > 0.5, changed       # der Rückstand wirkt wirklich


def in_both_versions(script, *args):
    """Führt ein Skript mit dem Stand BEFORE und mit dem jetzigen aus, gibt beide Ordner zurück."""
    folder = tempfile.TemporaryDirectory()
    root = Path(folder.name).resolve()
    archive = subprocess.run(["git", "-C", str(HERE.parent), "archive", BEFORE, "neustart"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    assert "druck" not in (root / "neustart" / "tisch_evolution.py").read_text()
    runs = []
    for name, code in (("alt", root / "neustart"), ("neu", HERE)):
        (root / name).mkdir()
        head = f"import sys\nsys.path.insert(0, {str(code)!r})\nOLD = {name == 'alt'}\n"
        runs.append(subprocess.Popen([sys.executable, "-c", head + script, str(root / name), *args],
                                     stdout=subprocess.DEVNULL, cwd=root))
    assert [run.wait() for run in runs] == [0, 0]
    return folder, root / "alt", root / "neu"


PLAY = """
import json, numpy as np, tisch_fitness as fit
from tisch_engine import TableGames, make_table_rounds
log = []
class Recorder(TableGames):
    def draw(self, choice):
        log.append(np.where(self.done, -9, choice).tolist())
        return super().draw(choice)
    def play(self, choice):
        log.append(np.where(self.need_play, choice, -9).tolist())
        super().play(choice)
fit.TableGames = Recorder
genomes = np.stack([fit.load_table_bot(p) for p in sys.argv[2:]])
assert genomes.shape == (3, 2593 if OLD else 2945)
seats = np.random.default_rng(1).integers(-1, 3, (1500, 3))
seats[:300] = np.arange(300)[:, None] % 3
result = fit.play_table(genomes, seats, make_table_rounds(1500, np.random.default_rng(2)))
result = {k: v.tolist() for k, v in result.items()}
open(sys.argv[1] + "/spiel.json", "w").write(json.dumps([log, result]))
"""


def test_old_bots_play_as_before():
    """Die gespeicherten Bots, gemischt mit Regelbots, gegen den alten Stand: jeder Zug gleich."""
    paths = [SOLO, TABLE_BOT, FAST_BOT]
    folder, old, new = in_both_versions(PLAY, *map(str, paths))
    with folder:
        a, b = (json.loads((x / "spiel.json").read_text()) for x in (old, new))
    assert len(a[0]) > 20 and a == b
    for path in paths:                                  # aufgefüllt wird nur mit Nullen
        genome, full = np.load(path)["genome"], fit.load_table_bot(path)
        inputs_ = (len(genome) - 65) // 32
        assert inputs_ in (77, 79) and full.shape == (2945,)
        assert (full[:inputs_ * 32] == genome[:inputs_ * 32]).all() and (full[2880:] == genome[-65:]).all()
        assert (full[inputs_ * 32:2880] == 0).all()
        assert (net.add_pressure(full[None])[0] == full).all()


# ---------------------------------------------------------------- Training

TRAIN = """
import tisch_evolution as evo
from tisch_engine import TableRounds
cut = lambda x: TableRounds(x.decks[:60], x.open_slots[:60])
evo.TABLE_VALIDATION_ROUNDS, evo.TABLE_TEST_ROUNDS = cut(evo.TABLE_VALIDATION_ROUNDS), cut(evo.TABLE_TEST_ROUNDS)
evo.ROUNDS, evo.CHECK_EVERY, evo.FREEZE_EVERY = 30, 1, 2
options = {} if OLD else {"druck": "gegner"}
evo.train(4, 5, sys.argv[1] + "/a", start=sys.argv[2], rule_bots=0.3, **options)
"""


def test_druck_gegner_is_the_old_training():
    folder, old, new = in_both_versions(TRAIN, str(FAST_BOT))
    with folder:
        a, b = ({k: v for k, v in np.load(x / "a.npz").items()} for x in (old, new))
        logs = [[line.split(",") for line in (x / "a.csv").read_text().splitlines()] for x in (old, new)]
    assert a["genome"].shape == (2593,) and b["genome"].shape == (2945,)
    assert (np.insert(a.pop("genome"), [79 * 32] * (11 * 32), 0) == b.pop("genome")).all() and a == b
    seconds = logs[0][0].index("seconds")
    for x, y in zip(*logs, strict=True):
        assert x[:seconds] + x[seconds + 1:] == y[:seconds] + y[seconds + 1:]


def fake_training(druck, start):
    """Training mit ausgedachten Punkten; sammelt alle Bots, die irgendwo mitspielen."""
    rng = np.random.default_rng(10)
    populations, others = [], []

    def fake(genomes, pool, opponents, rounds):
        (populations if len(genomes) == evo.POPULATION else others).append(genomes.copy())
        others.append(pool.copy())
        table = np.repeat(rng.permutation(len(genomes))[:, None].astype(float), len(opponents), 1)
        return {"score": table, "raw": table, "won": table, "turns": table,
                "finished": table > 0, "stalemate": table < 0}
    options = {} if druck is None else {"druck": druck}
    with tempfile.TemporaryDirectory() as folder, patched(evaluate_against=fake, FREEZE_EVERY=5):
        best, _, _ = train(folder, "x", 25, 3, start=start, **options)
    return best, populations, others


def test_unused_column_stays_zero():
    """Auch wenn der Startbot dort Gewichte hat; die genutzten Spalten werden trainiert."""
    with tempfile.TemporaryDirectory() as folder:
        full = fit.load_table_bot(FAST_BOT)
        assert (full[COL78] != 0).all()
        full[COL80] = 1
        start = Path(folder) / "beide.npz"
        np.savez(start, genome=full)
        for druck, unused, used in ((None, COL78, COL80), ("rueckstand", COL78, COL80),
                                    ("gegner", COL80, COL78)):
            best, populations, others = fake_training(druck, start)
            assert len(populations) == 25 and best.shape == (2945,)
            for genomes in (*populations, *others, best[None]):
                assert (genomes[:, unused] == 0).all(), druck
            first = full.copy()
            first[unused] = 0
            assert (populations[0] == first).all(1).sum() == 1
            for genomes in populations:
                for column in (used, COL79):
                    assert len(np.unique(genomes[:, column], axis=0)) > 90, druck
            # Kinder gegen ihr Elternteil: 0,05 bei beiden genutzten Druck-Eingaben, sonst 0,015
            old, children = populations[0], populations[1][5:]
            step = np.stack([c - old[((c - old) ** 2).sum(1).argmin()] for c in children])
            assert 0.04 < step[:, used].std() < 0.06 and 0.04 < step[:, COL79].std() < 0.06
            assert 0.013 < step[:, :77 * 32].std() < 0.017


def test_same_seed_same_result():
    with tempfile.TemporaryDirectory() as folder, shortened():
        logs = {}
        for druck in ("rueckstand", "gegner"):
            one = train(folder, "a", 3, 1, start=TABLE_BOT, rule_bots=0.3, druck=druck)
            four = train(folder, "b", 3, 1, start=TABLE_BOT, rule_bots=0.3, druck=druck, workers=4)
            assert (one[0] == four[0]).all() and one[2] == four[2], druck
            logs[druck] = one[2]
        default = train(folder, "c", 3, 1, start=TABLE_BOT, rule_bots=0.3)
    assert logs["rueckstand"] == default[2] != logs["gegner"]


def test_command_line():
    seen, old = [], sys.argv
    try:
        with patched(train=lambda *a, **k: seen.append(a + tuple(k.values()))), \
                contextlib.redirect_stderr(io.StringIO()):
            for extra in ([], ["--druck", "gegner"], ["--druck", "rueckstand"]):
                sys.argv = ["x", *extra]
                evo.main()
            sys.argv = ["x", "--druck", "nichts"]
            try:
                evo.main()
                raise AssertionError("--druck nichts angenommen")
            except SystemExit:
                pass
    finally:
        sys.argv = old
    assert [call[6] for call in seen] == ["rueckstand", "gegner", "rueckstand"]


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
