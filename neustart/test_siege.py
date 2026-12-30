"""Prüft Stufe 5: die zehn neuen Eingaben (Ausblick), das Ziel "siege" und das Training damit.
Start: python neustart/test_siege.py"""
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
from test_encoding import random_boards, ref_draw, ref_play
from test_gegner import kind_of
from test_tisch import first_twin, patched, recorded, refs_for, small
from tisch_engine import TableGames, TableRounds, make_table_rounds

HERE = Path(__file__).resolve().parent
TRAINED = HERE / "bots_trainiert"
OLD_BOTS = [TRAINED / f"{name}.npz" for name in ("bester_bot", "tisch_bot", "tisch_bot_lang")]
BEFORE = "f42f927"                      # letzter Stand vor dem Ausblick
INPUTS, GENOME = 90, 2945
NEW = slice(80 * 32, 90 * 32)           # Gewichte der zehn neuen Eingaben


# ---------------------------------------------------------------- Referenz

def ref_outlook(values, visible, card, choice, drawing, rivals, finisher):
    """Die zehn Zahlen für EINEN Zug. rivals: [(values, visible), ...], finisher: None = niemand."""
    values, seen = [int(v) for v in values], [int(s) for s in visible]
    unknown = None                      # Slot, der gerade aufgedeckt wird
    if choice < 12:
        values[choice], seen[choice] = int(card), 1
    elif not drawing:
        unknown = choice - 12
    from_deck = drawing and choice == 12
    out = []
    for col in range(4):
        opened = [values[s] for s in (col, col + 4, col + 8) if seen[s] == 1 and s != unknown]
        if len(opened) == 3 and opened[0] == opened[1] == opened[2]:
            for s in (col, col + 4, col + 8):
                seen[s] = 2             # Dreier: entfernt
            opened = []
        pair = [v for v in opened if opened.count(v) == 2]
        out += [1, pair[0] / 12] if pair else [0, 0]
    hidden = [s for s in range(12) if seen[s] == 0 and s != unknown]
    if hidden or from_deck or finisher is not None:
        return out + [0, 0]
    own = sum(5 if s == unknown else values[s] for s in range(12) if seen[s] == 1 or s == unknown)
    lead = min(sum(v if s == 1 else 5 if s == 0 else 0 for v, s in zip(*board)) for board in rivals)
    return out + [1, (lead - own) / 36]


def table_inputs(games, card):
    """Alle 102 Eingaben des Spielers am Zug für beide Entscheidungen, dazu die Legalität."""
    rows = np.arange(len(games.player))
    values, visible = games.values[rows, games.player], games.visible[rows, games.player]
    pressure, rivals = games.pressure(), games.rivals()
    out = []
    for encode in (encode_draw, encode_play):
        X, legal = encode(values, visible, card)
        out += [fit.add_table_inputs(X, values, visible, card, pressure, rivals, games.before()), legal]
    return out


def set_table(cases):
    """Tische aus (Boards der drei Sitze als (values, visible), Sitz am Zug, Beender)."""
    games = TableGames(make_table_rounds(len(cases), np.random.default_rng(1)))
    for g, (boards, player, finisher) in enumerate(cases):
        for seat, (values, visible) in enumerate(boards):
            games.values[g, seat], games.visible[g, seat] = values, visible
        games.player[g], games.finisher[g] = player, finisher
    return games


# ---------------------------------------------------------------- von Hand

LOW = ([1] * 12, [1, 0, 0, 0] * 3)              # offen 3 + 9 * 5 = 48
HIGH = ([9] * 12, [1, 1, 0, 2] * 3)             # offen 54 + 3 * 5 = 69


def test_pairs_by_hand():
    #         Spalte 0: 5 5 ?   Spalte 1: -2 3 -2   Spalte 2: 0 ? 0   Spalte 3 entfernt
    values = [5, -2, 0, 7, 5, 3, 9, 7, 12, -2, 0, 7]
    visible = [1, 1, 1, 2, 1, 1, 0, 2, 0, 1, 1, 2]
    games = set_table([([LOW, (values, visible), HIGH], 1, -1)])
    now = [1, 5 / 12, 1, -2 / 12, 1, 0, 0, 0]

    def check(X, row, expected):
        assert X.shape[2] == INPUTS + 12 and np.allclose(X[0, row, 80:88], expected), (row, X[0, row, 80:88])
        assert (X[0, row, 88:90] == 0).all()                  # beendet nichts
    X, _, Y, _ = table_inputs(games, np.array([5]))
    check(X, 12, now)                                       # ziehen: Board bleibt
    check(X, 8, [0, 0] + now[2:])                           # Dreier 5: entfernt, kein Paar
    check(X, 0, now)                                        # 5 auf 5
    check(X, 5, now)                                        # 5 statt 3: Paar -2 bleibt
    check(X, 1, now[:2] + [0, 0] + now[4:])                 # 5 statt -2: Paar zerstört
    check(X, 6, now)                                        # 5 zwischen die Nullen
    check(Y, 12 + 8, now)                                   # aufdecken: Paar zählt weiter
    check(Y, 12 + 6, now)
    X, _, Y, _ = table_inputs(games, np.array([-2]))
    for Z in (X, Y):
        check(Z, 5, now[:2] + [0, 0] + now[4:])             # Dreier -2
        check(Z, 0, [0, 0] + now[2:])                       # Paar 5 zerstört
    X, _, _, _ = table_inputs(games, np.array([3]))
    check(X, 1, now[:2] + [1, 3 / 12] + now[4:])            # aus -2 3 -2 wird 3 3 -2: neues Paar
    X, _, _, _ = table_inputs(games, np.array([0]))
    check(X, 6, now[:4] + [0, 0] + now[6:])                 # Dreier 0


def test_finish_by_hand():
    """Letzte verdeckte Karte ist Slot 11. Offene Summe 0+1+...+10 = 55, Gegner 48 und 69."""
    values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    visible = [1] * 11 + [0]
    me = (values, visible)
    games = set_table([([LOW, me, HIGH], 1, -1), ([HIGH, me, LOW], 1, 2), ([me, HIGH, HIGH], 0, -1),
                       ([LOW, HIGH, (values, [1] * 10 + [0, 0])], 2, -1)])
    assert games.rivals().dtype == np.float32
    assert games.rivals().tolist() == [48, 48, 69, 48] and games.pressure().shape == (4, 2)
    X, _, Y, _ = table_inputs(games, np.array([-1] * 4))
    # Tauschen auf Slot 11: eigene Summe 54. Aufdecken: 55 + 5 = 60.
    for Z in (X, Y):
        assert np.allclose(Z[:, 11, 88], [1, 0, 1, 0])      # Tisch 1: letzte Runde, Tisch 3: noch eine zu
        assert np.allclose(Z[:, 11, 89] * 36, [48 - 54, 0, 69 - 54, 0], atol=1e-5), Z[:, 11, 89] * 36
        assert (Z[:, :11, 88:90] == 0).all()                  # offene Karte tauschen beendet nicht
    assert (X[:, 12, 88:90] == 0).all()                       # ziehen beendet nie
    assert np.allclose(Y[:, 12 + 11, 88], [1, 0, 1, 0])
    assert np.allclose(Y[:, 12 + 11, 89] * 36, [48 - 60, 0, 69 - 60, 0], atol=1e-5)
    assert (Y[3, 12 + 10, 88:90] == 0).all()


def test_finish_with_triple_by_hand():
    """Beenden durch einen Dreier: Die Spalte zählt danach 0, entfernte Spalten auch."""
    #         Spalte 0: 12 12 ?   Spalte 1 entfernt   Spalte 2: 1 2 3   Spalte 3: -1 -1 4
    values = [12, 9, 1, -1, 12, 9, 2, -1, 6, 9, 3, 4]
    visible = [1, 2, 1, 1, 1, 2, 1, 1, 0, 2, 1, 1]
    X, _, Y, _ = table_inputs(set_table([([(values, visible), HIGH, LOW], 0, -1)]), np.array([12]))
    for Z in (X, Y):                                        # eigene Summe 6 + 2 = 8
        assert np.allclose(Z[0, 8, 80:90], [0, 0, 0, 0, 0, 0, 1, -1 / 12, 1, (48 - 8) / 36])
    # Aufdecken: 24 + 5 + 8 = 37, das Paar 12 zählt noch
    assert np.allclose(Y[0, 12 + 8, 80:90], [1, 1, 0, 0, 0, 0, 1, -1 / 12, 1, (48 - 37) / 36])


# ---------------------------------------------------------------- gegen die Referenz

def random_tables(n, seed):
    """Zufällige Tische, oft kurz vor dem Ende, mit vielen Paaren und entfernten Spalten."""
    rng = np.random.default_rng(seed)
    games = TableGames(make_table_rounds(n, rng))
    values, visible = random_boards(rng, 3 * n)
    nearly = rng.random(3 * n) < 0.7                        # fast alles offen
    keep = rng.integers(0, 12, (3 * n, 2))
    for b in np.flatnonzero(nearly):
        for s in range(12):
            if visible[b, s] == 0 and s not in keep[b, :rng.integers(0, 3)]:
                visible[b, s] = 1
        for col in range(4):                                # kein offener Dreier bleibt liegen
            trio = [col, col + 4, col + 8]
            if (visible[b, trio] == 1).all() and len(set(values[b, trio].tolist())) == 1:
                visible[b, trio] = 2
    games.values[:], games.visible[:] = values.reshape(n, 3, 12), visible.reshape(n, 3, 12)
    games.player[:] = rng.integers(0, 3, n)
    rival = (games.player + rng.integers(1, 3, n)) % 3
    games.finisher[:] = np.where(rng.random(n) < 0.25, rival, -1)
    pick = games.values[np.arange(n), games.player, rng.integers(0, 12, n)]
    return games, np.where(rng.random(n) < 0.5, pick, rng.integers(-2, 13, n)), rng


def test_rows_against_reference():
    """Jede erlaubte Zeile auf 2.000 zufälligen Tischen, auch direkt aus net.outlook."""
    n = 2000
    games, card, _ = random_tables(n, 2)
    tables = table_inputs(games, card)
    counts = dict.fromkeys(("Zeilen", "Paare", "beendet", "beendet mit Dreier", "letzte Runde"), 0)
    rows = np.arange(n)
    own_values, own_visible = games.values[rows, games.player], games.visible[rows, games.player]
    for X, legal, drawing in ((*tables[:2], True), (*tables[2:], False)):
        options = 13 if drawing else 24
        direct = net.outlook(own_values, own_visible, card, games.pressure(), games.rivals(), options)
        assert direct.shape == (n, options, 10) and X.shape == (n, options, INPUTS + 12)
        assert (X[..., 80:90] == direct)[legal].all()
        for g in range(n):
            me = int(games.player[g])
            others = [(games.values[g, s], games.visible[g, s]) for s in range(3) if s != me]
            finisher = None if games.finisher[g] < 0 else int(games.finisher[g])
            for a in np.flatnonzero(legal[g]):
                expected = ref_outlook(own_values[g], own_visible[g], card[g], int(a), drawing,
                                       others, finisher)
                assert np.allclose(X[g, a, 80:90], expected, atol=1e-6), (
                    g, a, drawing, own_values[g], own_visible[g], card[g], X[g, a, 80:90], expected)
                counts["Zeilen"] += 1
                counts["Paare"] += sum(expected[:8:2])
                counts["beendet"] += expected[8]
                removed = X[g, a, [16, 35, 54, 73]].sum() * 3
                counts["beendet mit Dreier"] += expected[8] and removed > (own_visible[g] == 2).sum() + 0.5
                counts["letzte Runde"] += finisher is not None
    assert min(counts.values()) > 50, counts
    print("  geprüft:", {k: int(v) for k, v in counts.items()})


def simple(genome):
    """Der einfache Weg: scores auf allen Eingaben, bei bitgleichen Zeilen die erste."""
    def choose(X, legal):
        assert X.shape[2] == INPUTS + 12
        X = X[..., :INPUTS]             # den Vorspieler kennt nur das Spaltennetz
        s = net.scores(genome[None], X.reshape(1, -1, INPUTS)).reshape(legal.shape)
        return first_twin(X, legal, np.where(legal, s, -np.inf).argmax(1))
    return choose


def test_played_games_against_reference():
    """Ganze Runden: alle 90 Eingaben jeder Entscheidung, nachgespielt in der Referenz-Engine."""
    rounds = make_table_rounds(50, np.random.default_rng(3))
    rng, seen = np.random.default_rng(4), []

    def watch(choose):
        def inner(X, legal):
            choice = choose(X, legal)
            seen.append((X.copy(), legal.copy(), np.array(choice)))
            return choice
        return inner
    choosers = [lambda X, l: rule_bot(X[:, :, :77], l), simple(wide_bots(1, 5)[0]),
                lambda X, l: random_bot(X, l, rng)]
    result = fit.play_table_simple([watch(c) for c in choosers], rounds, record=True)
    refs, ending = refs_for(rounds), 0
    assert len(seen) == len(result["history"])
    for (X, legal, choice), step in zip(seen, result["history"]):
        draw = step["phase"] == "draw"
        for i, g in enumerate(step["games"]):
            ref = refs[g]
            me = ref.player
            card = ref.discard if draw else ref.held
            values, visible = ref.values[me], ref.visible[me]
            rows, ok = (ref_draw if draw else ref_play)(values, visible, card)
            assert step["player"] == me and legal[i].tolist() == ok
            others = [(ref.values[s], ref.visible[s]) for s in range(3) if s != me]
            for a, row in enumerate(rows):
                if row is not None:
                    new = ref_outlook(values, visible, card, a, draw, others, ref.finisher)
                    full = [*row, *ref.table_inputs(a), *new]
                    assert np.allclose(X[i, a, :90], full, atol=1e-6), (g, a, X[i, a, 77:], full[77:])
            had_finisher, flag = ref.finisher is not None, X[i, int(choice[i]), 88]
            (ref.draw if draw else ref.play)(int(choice[i]))
            assert flag == (ref.finisher is not None and not had_finisher)      # hält, was es verspricht
            ending += flag
    assert all(r.done for r in refs) and result["score"].tolist() == [r.score() for r in refs]
    assert ending > 20


def test_no_hidden_values():
    """Verdeckte und entfernte Karten ändern keine Eingabe, bei niemandem."""
    games, card, rng = random_tables(1000, 6)
    before = table_inputs(games, card)
    secret = games.visible != 1
    games.values[secret] = rng.integers(-2, 13, secret.sum())
    for a, b, legal in zip(before[::2], table_inputs(games, card)[::2], before[1::2]):
        assert (a[legal] == b[legal]).all()


# ---------------------------------------------------------------- Netz

def wide_bots(n, seed):
    """Zufällige Gewichte für alle 90 Eingaben, die neuen besonders stark."""
    rng = np.random.default_rng(seed)
    genomes = rng.normal(0, 0.2, (n, GENOME)).astype(np.float32)
    genomes[:, NEW] = rng.normal(0, 1, (n, 320))
    genomes[::3, 77 * 32:80 * 32] = 0                       # auch Bots ohne die alten Druck-Eingaben
    return genomes


def test_fast_scores():
    assert net.GENOME_DIM_TISCH == GENOME
    n = 3000
    games, card, rng = random_tables(n, 7)
    genomes, who = wide_bots(9, 8), rng.integers(0, 9, n)
    rows = np.arange(n)
    values, visible = games.values[rows, games.player], games.visible[rows, games.player]
    fast = net.FastNet(genomes)
    X, legal_x, Y, legal_y = table_inputs(games, card)
    for Z, legal, quick in ((X, legal_x, fast.draw_scores), (Y, legal_y, fast.play_scores)):
        slow = np.concatenate([net.scores(genomes[w][None], z[None]) for w, z in zip(who, Z)])
        got = quick(who, values, visible, card, pressure=games.pressure(), rivals=games.rivals())
        error = np.where(legal, abs(got - slow) / (1 + abs(slow)), 0)
        assert got.shape == legal.shape and error.max() < 1e-4, error.max()


def test_fast_games():
    """play_table = play_table_simple, Zug für Zug, neue, alte und Regelbots gemischt."""
    genomes = np.concatenate([wide_bots(9, 9), [fit.load_table_bot(p) for p in OLD_BOTS]])
    trios = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (0, 11, -1), (-1, 4, 10), (8, 8, 11)]
    n, t = 80, len(trios)
    rounds = make_table_rounds(n, np.random.default_rng(10))
    many = TableRounds(np.tile(rounds.decks, (t, 1)), np.tile(rounds.open_slots, (t, 1, 1)))
    seats = np.repeat(trios, n, axis=0)
    fast, moves = recorded(lambda: fit.play_table(genomes, seats, many))
    different = []
    for k, trio in enumerate(trios):
        players = [rule_bot if i < 0 else simple(genomes[i]) for i in trio]
        slow, slow_moves = recorded(lambda: fit.play_table_simple(players, rounds))
        part = slice(n * k, n * k + n)
        different += [(trio, r, next(p for p in zip(a, b) if p[0] != p[1]))
                      for r, (a, b) in enumerate(zip(moves[part], slow_moves)) if a != b]
        different += [(trio, key) for key in ("score", "raw", "turns", "finisher")
                      if (fast[key][part] != slow[key]).any()]
    assert not different, f"{len(different)} Abweichungen auf {n * t} Tischen, z.B. {different[:3]}"
    blind = genomes.copy()
    blind[:, NEW] = 0
    _, other = recorded(lambda: fit.play_table(blind, seats, many))
    assert np.mean([moves[g] != other[g] for g in range(3 * n)]) > 0.5      # die Eingaben wirken


# ---------------------------------------------------------------- alter Stand

def in_both_versions(script, *args):
    """Führt ein Skript im Stand BEFORE und im jetzigen aus: (Aufräumer, Ordner alt, Ordner neu)."""
    folder = tempfile.TemporaryDirectory()
    root = Path(folder.name).resolve()
    archive = subprocess.run(["git", "-C", str(HERE.parent), "archive", BEFORE, "neustart"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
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
assert genomes.shape == (3, 2625 if OLD else 2945)
seats = np.random.default_rng(1).integers(-1, 3, (1500, 3))
seats[:300] = np.arange(300)[:, None] % 3
result = fit.play_table(genomes, seats, make_table_rounds(1500, np.random.default_rng(2)))
result = {k: v.tolist() for k, v in result.items()}
open(sys.argv[1] + "/spiel.json", "w").write(json.dumps([log, result]))
"""


def test_old_bots_play_as_before():
    folder, old, new = in_both_versions(PLAY, *map(str, OLD_BOTS))
    with folder:
        a, b = (json.loads((x / "spiel.json").read_text()) for x in (old, new))
    assert len(a[0]) > 20 and a == b
    lengths = set()
    for path in OLD_BOTS:                                   # aufgefüllt wird nur mit Nullen
        genome, full = np.load(path)["genome"], fit.load_table_bot(path)
        width = len(genome) - 65
        lengths.add(len(genome))
        assert full.shape == (GENOME,) and (full[:width] == genome[:width]).all()
        assert (full[width:2880] == 0).all() and (full[2880:] == genome[width:]).all()
        assert (net.add_pressure(full[None])[0] == full).all()
    assert lengths == {2529, 2593, 2625}


TRAIN = """
import tisch_evolution as evo
from tisch_engine import TableRounds
cut = lambda x: TableRounds(x.decks[:60], x.open_slots[:60])
evo.TABLE_VALIDATION_ROUNDS, evo.TABLE_TEST_ROUNDS = cut(evo.TABLE_VALIDATION_ROUNDS), cut(evo.TABLE_TEST_ROUNDS)
evo.ROUNDS, evo.CHECK_EVERY, evo.FREEZE_EVERY = 30, 1, 2
sys.argv = ["x", "--generations", "4", "--seed", "5", "--out", sys.argv[1] + "/a", "--start", sys.argv[2],
            "--regelbots", "0.3", "--workers", "1"]
evo.main()
"""


def test_default_training_is_unchanged():
    """Ohne --ziel und --ausblick: bis auf Rundung derselbe Bot und Verlauf wie vorher."""
    folder, old, new = in_both_versions(TRAIN, str(OLD_BOTS[2]))
    with folder:
        a, b = ({**np.load(x / "a.npz")} for x in (old, new))
        logs = [[line.split(",") for line in (x / "a.csv").read_text().splitlines()] for x in (old, new)]
    assert a["genome"].shape == (2625,) and b["genome"].shape == (GENOME,)
    assert (b["genome"][NEW] == 0).all() and a["generation"] == b["generation"]
    assert np.allclose(np.delete(b["genome"], np.r_[NEW]), a["genome"], atol=1e-6)
    assert np.isclose(a["validation_fitness"], b["validation_fitness"])
    names = logs[0][0]
    for x, y in zip(*(log[1:] for log in logs), strict=True):
        x, y = dict(zip(names, x)), dict(zip(logs[1][0], y))
        assert all(y[k] == x[k] for k in names if k != "seconds"), (x, y)


# ---------------------------------------------------------------- Fitness

def win_fitness(result):
    """Prozent gewonnener Runden, von Hand: Stillstand gewinnt niemand."""
    return np.array([100 * sum(0 if s else float(w) for w, s in zip(*rows)) / len(rows[0])
                     for rows in zip(result["won"], result["stalemate"])])


def test_win_fitness_by_hand():
    result = {"score": np.array([[5, 9, 30, 2], [0, 0, 0, 0], [40, 50, 60, 70], [9, 9, 9, 9]]),
              "won": np.array([[1, 1 / 2, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [1 / 3, 1 / 3, 1 / 3, 1 / 2]]),
              "stalemate": np.array([[False, False, False, True], [False] * 4, [False] * 4,
                                     [False, False, True, False]])}
    # (1 + 1/2 + 0 + Stillstand 0) / 4; alles gewonnen; nichts; (1/3 + 1/3 + 0 + 1/2) / 4
    assert np.allclose(fit.fitness(result, ziel="siege"), [37.5, 100, 0, 100 * 7 / 24])
    points = [100 - (46 + 20) / 4, 100, 45, 100 - (36 + 20) / 4]
    assert np.allclose(fit.fitness(result), points)
    assert np.allclose(fit.fitness(result, ziel="punkte"), points)


def test_win_fitness_of_played_rounds():
    """Aus den Endpunkten aller drei Sitze nachgerechnet, mit echten Stillständen."""
    r = 300
    rounds = make_table_rounds(r, np.random.default_rng(11))
    genomes, pool = wide_bots(6, 12), wide_bots(3, 13)
    opponents = np.random.default_rng(14).integers(0, 3, (r, 2))
    result = fit.evaluate_against(genomes, pool, opponents, rounds)
    got = fit.fitness(result, ziel="siege")
    stalemates = ties = 0
    for b in range(6):
        seats = np.zeros((r, 3), int)
        for i in range(r):
            seats[i, [i % 3, (i + 1) % 3, (i + 2) % 3]] = [b, 6 + opponents[i, 0], 6 + opponents[i, 1]]
        table = fit.play_table(np.concatenate([genomes, pool]), seats, rounds)
        total = 0
        for i in range(r):
            points = table["score"][i].tolist()
            first = points[i % 3] == min(points)
            if table["finisher"][i] == -1:
                stalemates += first             # hätte ohne die Regel gewonnen
            elif first:
                total += 1 / points.count(min(points))
                ties += points.count(min(points)) > 1
        assert np.isclose(got[b], 100 * total / r), (b, got[b], 100 * total / r)
    assert stalemates > 20 and ties > 0, (stalemates, ties)


# ---------------------------------------------------------------- Training

def run_main(folder, name, *options, start=OLD_BOTS[2], generations=3):
    """Startet das Training über die Kommandozeile. Gibt gespeicherten Bot und Populationen zurück."""
    populations, others, original = [], [], fit.evaluate_against

    def watch(genomes, pool, opponents, rounds):
        result = original(genomes, pool, opponents, rounds)
        if len(genomes) == evo.POPULATION:
            populations.append((genomes.copy(), result))
        else:
            others.append((genomes.copy(), result))
        return result
    old = sys.argv
    sys.argv = ["x", "--generations", str(generations), "--seed", "2", "--workers", "1", "--start",
                str(start), "--out", str(Path(folder) / name), *options]
    try:
        with (contextlib.redirect_stdout(io.StringIO()),
              patched(evaluate_against=watch, ROUNDS=30, CHECK_EVERY=1,
                      TABLE_VALIDATION_ROUNDS=small(evo.TABLE_VALIDATION_ROUNDS),
                      TABLE_TEST_ROUNDS=small(evo.TABLE_TEST_ROUNDS))):
            evo.main()
    except SystemExit as stop:              # sonst endet die ganze Testdatei
        raise AssertionError(f"Kommandozeile abgelehnt: {options}") from stop
    finally:
        sys.argv = old
    assert len(populations) == generations
    return {**np.load(Path(folder) / f"{name}.npz")}, populations, others


def mutations(populations):
    """Abstand der Kinder der ersten Generation zu ihrem Elternteil."""
    parents, children = populations[0][0], populations[1][0][5:]
    return np.stack([c - parents[((c - parents) ** 2).sum(1).argmin()] for c in children])


def test_training():
    with tempfile.TemporaryDirectory() as folder:
        for ziel in ("punkte", "siege"):                    # ohne Ausblick: neue Gewichte bleiben 0
            saved, populations, others = run_main(folder, ziel, "--ziel", ziel)
            assert saved["genome"].shape == (GENOME,)
            for genomes in [p[0] for p in populations] + [o[0] for o in others] + [saved["genome"][None]]:
                assert (genomes[:, NEW] == 0).all(), ziel
        for ziel, score in (("punkte", None), ("siege", win_fitness)):
            saved, populations, others = run_main(folder, "a_" + ziel, "--ausblick", "--ziel", ziel)
            start = fit.load_table_bot(OLD_BOTS[2])
            assert (populations[0][0] == start).all(1).sum() == 1
            step = mutations(populations)
            for column in range(80, 90):                    # jede der zehn Eingaben wird trainiert
                part = slice(column * 32, column * 32 + 32)
                assert 0.04 < step[:, part].std() < 0.06, (column, step[:, part].std())
                assert len(np.unique(populations[1][0][:, part], axis=0)) > 90
            assert 0.013 < step[:, :77 * 32].std() < 0.017
            assert (populations[2][0][:, 77 * 32:78 * 32] == 0).all()       # 78. bleibt ungenutzt
            for (old, result), (new, _) in zip(populations, populations[1:]):
                points = (score or (lambda r: 100 - (r["score"] + 20 * r["stalemate"]).mean(1)))(result)
                best = np.argsort(-points, kind="stable")[:5]
                assert (new[:5] == old[best]).all(), f"Elite folgt nicht dem Ziel {ziel}"
            if ziel == "siege":
                assert 0 <= saved["validation_fitness"] <= 100
                checks = [win_fitness(r).max() for g, r in others if len(g) > 1]
                assert len(checks) == 3 and np.isclose(saved["validation_fitness"], max(checks))
        # Ein neuer Bot als Start behält seine Ausblick-Gewichte
        path = Path(folder) / "neu.npz"
        new_bot = populations[2][0][7]
        assert (new_bot[NEW] != 0).all()
        np.savez(path, genome=new_bot)
        _, populations, _ = run_main(folder, "b", "--ausblick", start=path, generations=1)
        assert (populations[0][0] == new_bot).all(1).sum() == 1


def test_rounds_per_generation():
    with tempfile.TemporaryDirectory() as folder:
        for options, expected in (((), 30), (("--runden", "17"), 17)):     # Standard hier 30 statt 300
            _, populations, _ = run_main(folder, "r", *options, generations=2)
            assert [result["score"].shape for _, result in populations] == [(100, expected)] * 2
    seen, old = [], sys.argv
    try:
        with patched(train=lambda *args: seen.append(args[-5:])):
            for options in ([], ["--ziel", "siege", "--ausblick", "--runden", "1000"]):
                sys.argv = ["x", *options]
                evo.main()
    finally:
        sys.argv = old
    assert seen == [("punkte", False, 300, False, 0.015), ("siege", True, 1000, False, 0.015)]


def test_match_fitness():
    """--ziel partie: Punkte der Gegner minus eigene, aus allen drei Sitzen nachgerechnet."""
    r = 90
    rounds = make_table_rounds(r, np.random.default_rng(21))
    genomes, pool = wide_bots(4, 22), wide_bots(2, 23)
    opponents = np.random.default_rng(24).integers(0, 2, (r, 2))
    got = fit.fitness(fit.evaluate_against(genomes, pool, opponents, rounds), ziel="partie")
    stalemates = 0
    for b in range(4):
        total = 0
        for i in range(r):
            seats = np.zeros((1, 3), int)
            seats[0, [i % 3, (i + 1) % 3, (i + 2) % 3]] = [b, 4 + opponents[i, 0], 4 + opponents[i, 1]]
            one = type(rounds)(rounds.decks[i:i + 1], rounds.open_slots[i:i + 1])
            table = fit.play_table(np.concatenate([genomes, pool]), seats, one)
            points = table["score"][0].tolist()
            own = points.pop(i % 3)
            stalemates += table["finisher"][0] == -1
            total += sum(points) / 2 - own - 20 * (table["finisher"][0] == -1)
        assert np.isclose(got[b], 100 + total / r), (b, got[b], 100 + total / r)
    assert stalemates > 0


def test_children_of_the_average():
    """--mitteln: Alle Kinder stammen vom Durchschnitt der 20 besten, --sigma stellt die Stärke ein."""
    with tempfile.TemporaryDirectory() as folder:
        _, populations, others = run_main(folder, "m", "--ausblick", "--ziel", "partie",
                                          "--mitteln", "--sigma", "0.03")
    for (old, result), (new, _) in zip(populations, populations[1:]):
        fitness = 100 + (result["rival_score"] - result["score"] - 20 * result["stalemate"]).mean(1)
        middle = old[np.argsort(-fitness, kind="stable")[:20]].mean(axis=0)
        assert np.allclose(new[0], middle, atol=1e-5)
        assert any((np.abs(g - new[0]) < 1e-7).all(1).any() for g, _ in others), "Mitte nicht validiert"
        step = new[1:] - new[0]
        assert 0.028 < step[:, :77 * 32].std() < 0.031, step[:, :77 * 32].std()
        assert 0.095 < step[:, NEW].std() < 0.105, step[:, NEW].std()
        assert (new[:, 77 * 32:78 * 32] == 0).all()


def test_start_bot_is_the_strong_rival():
    """--ziel siege: Der Startbot ist in JEDER Generation im Pool und in JEDER Validierung Gegner."""
    path = OLD_BOTS[1]              # hat Gewichte der 78. Eingabe, die beim Training wegfallen
    solo, start = fit.load_table_bot(OLD_BOTS[0]), fit.load_table_bot(path)
    for ziel, rule_bots in (("siege", 0.0), ("siege", 0.3), ("punkte", 0.3)):
        rng, calls = np.random.default_rng(15), []

        def fake(genomes, pool, opponents, rounds):
            calls.append((kind_of(rounds), pool.copy(), opponents.copy()))
            table = np.repeat(rng.permutation(len(genomes))[:, None] / 100, len(opponents), 1)
            return {"score": table, "raw": table, "won": table, "turns": table,
                    "finished": table > 0, "stalemate": table < 0}
        with (tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()),
              patched(evaluate_against=fake, CHECK_EVERY=2, FREEZE_EVERY=3)):
            evo.train(9, 1, Path(folder) / "x", start=path, rule_bots=rule_bots, ziel=ziel)
        pools = [pool for kind, pool, _ in calls if kind == "training"]
        checks = [(pool, opponents) for kind, pool, opponents in calls if kind == "validation"]
        assert len(pools) == 9 and len(checks) == 5
        assert all((pool == solo).all(1).any() for pool in pools), "Solo-Bot fehlt im Pool"
        if ziel == "siege":
            missing = [g for g, pool in enumerate(pools) if not (pool == start).all(1).any()]
            assert not missing, f"Startbot fehlt im Pool in Generation {missing}"
        rival = start if ziel == "siege" else solo
        wrong = [2 * k for k, (pool, opponents) in enumerate(checks)
                 if not (pool[opponents[opponents >= 0]] == rival).all()]
        assert not wrong, f"{ziel}: falscher Gegner in der Validierung in Generation {wrong}"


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
