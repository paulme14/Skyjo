"""Prüft das Spaltennetz (Stufe 6) und sein Training. Start: python neustart/test_spalten.py"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

import spalten_evolution as evo
import spalten_net as sn
import test_siege
import tisch_evolution
import tisch_fitness as fit
from bots import rule_bot
from test_gegner import kind_of
from test_siege import TRAINED, random_tables, simple, table_inputs, wide_bots
from test_tisch import patched, recorded, small
from tisch_engine import TableRounds, make_table_rounds

BEFORE = "a9c5d80"              # letzter Stand vor dem Spaltennetz
OLD_BOTS = [TRAINED / f"{n}.npz" for n in ("bester_bot", "tisch_bot", "tisch_bot_lang", "tisch_bot_sieg")]
RULE = -1


def column_bots(n, seed):
    """Zufällige Gewichte überall, auch im Bias."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.4, (n, 992)).astype(np.float32)


def column_choice(genome):
    """Der einfache Weg: column_scores, dann der erste erlaubte Zug höchstens 0,001 unter dem besten."""
    def choose(X, legal):
        s = sn.column_scores(genome, X)
        return np.array([next(a for a in np.flatnonzero(ok) if row[a] >= row[ok].max() - np.float32(1e-3))
                         for row, ok in zip(s, legal)])
    return choose


# ---------------------------------------------------------------- einfacher Weg

def test_split_and_scores_naive():
    """Eingaben und Score einzeln mit Schleifen nachgerechnet."""
    rng = np.random.default_rng(1)
    assert (sn.INPUTS, sn.COLUMN_GENOME) == (29, 992) and sn.random_columns(3, rng).shape == (3, 992)
    X = rng.normal(0, 1, (4, 5, 102)).astype(np.float32)
    parts = sn.split_columns(X)
    assert parts.shape == (4, 5, 4, 29)
    genomes = column_bots(4, 2)
    for g in range(4):
        w = [float(v) for v in genomes[g]]
        got = sn.column_scores(genomes[g], X)
        assert got.shape == (4, 5)
        for i in range(4):
            for j in range(5):
                x, total = X[i, j].tolist(), 0.0
                for c in range(4):
                    inputs = x[19 * c:19 * c + 19] + [x[80 + 2 * c], x[81 + 2 * c]]
                    inputs += [x[76], x[78], x[79], x[88], x[89]]
                    inputs += x[90 + 3 * c:93 + 3 * c]
                    assert parts[i, j, c].tolist() == inputs
                    for k in range(32):
                        h = sum(v * w[32 * n + k] for n, v in enumerate(inputs)) + w[928 + k]
                        total += max(h, 0) * w[960 + k]
                assert abs(got[i, j] - total) < 1e-4 * (1 + abs(total)), (got[i, j], total)
    assert sn.column_scores(genomes[0], X[0, 0]).shape == ()


def test_first_best():
    s = np.array([[5, 4.9995, 5, 1], [1, 4.998, 5, 5], [9, 2, 2.0005, 1], [-3, -1, -1.0005, 0]])
    legal = np.array([[0, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 0]], bool)
    assert sn.TIE == 1e-3
    assert sn.first_best(s, legal).tolist() == [1, 2, 1, 1]


# ---------------------------------------------------------------- Vorspieler

def before_by_hand(values, visible, slot, new, other_values, other_visible):
    """Zwölf Zahlen mit Schleifen. new: Karte, "?" beim Aufdecken, None beim Ziehen."""
    out = []
    for c in range(4):
        cards = [new if s == slot else int(values[s]) if visible[s] == 1 else None for s in (c, c + 4, c + 8)]
        cards = sorted((x for x in cards if x is not None and x != "?"), reverse=True)
        if len(cards) == 3 and len(set(cards)) == 1:
            cards = []                                              # Dreier, wird entfernt
        there = [sum(1 for v, s in zip(other_values, other_visible) if s == 1 and v == x) for x in cards]
        out += there + [0] * (3 - len(there))
    return out


def test_before_by_hand():
    """Vorspieler ist der Sitz davor, seine verdeckten und entfernten Karten zählen nicht."""
    n = 1500
    games, card, _ = random_tables(n, 31)
    X, legal_x, Y, legal_y = table_inputs(games, card)
    seen = np.zeros(4, int)
    for g in range(n):
        me = games.player[g]
        other = (games.values[g, me - 1], games.visible[g, me - 1])
        for Z, legal in ((X, legal_x), (Y, legal_y)):
            for a in np.flatnonzero(legal[g]):
                slot, new = (a, int(card[g])) if a < 12 else (-1, None) if len(legal[g]) == 13 else (a - 12, "?")
                want = before_by_hand(games.values[g, me], games.visible[g, me], slot, new, *other)
                assert Z[g, a, 90:].tolist() == want, (g, a, Z[g, a, 90:], want)
                for i in range(3):
                    seen[i] += any(want[i::3])
                seen[3] += max(want) > 1
    assert seen.min() > 1000, seen
    # Paul hat 8 und 3 offen, der Vorspieler eine 8 (Sitz 0 kommt nach Sitz 2)
    games = test_siege.set_table([(((np.array([8, 9, 9, 9, 3] + [9] * 7), np.array([1, 0, 0, 0, 1] + [0] * 7)),
                                    (np.full(12, 3), np.ones(12, int)),
                                    (np.array([8] + [3] * 11), np.array([1] + [0] * 11))), 0, -1)])
    assert table_inputs(games, np.array([5]))[0][0, 12, 90:].tolist() == [1, 0, 0] + [0] * 9


# ---------------------------------------------------------------- schneller Weg

def fast_scores(net, who, games, card):
    rows = np.arange(len(who))
    args = (games.values[rows, games.player], games.visible[rows, games.player], card,
            games.pressure(), games.rivals(), games.before())
    return net.draw_scores(who, *args), net.play_scores(who, *args)


def test_fast_against_simple():
    n = 6000
    games, card, rng = random_tables(n, 3)
    # Ganz offen ohne Beender gibt es am Zug nicht: Dieser Spieler hätte schon beendet.
    left = (games.visible[np.arange(n), games.player] == 0).sum(1)
    games.finisher[(left == 0) & (games.finisher < 0)] = (games.player[(left == 0) & (games.finisher < 0)] + 1) % 3
    genomes = np.concatenate([column_bots(6, 4), sn.random_columns(3, rng)])
    who = rng.integers(0, 9, n)
    visible = games.visible[np.arange(n), games.player]
    one, last = (visible == 0).sum(1) == 1, games.finisher >= 0
    X, legal_x, Y, legal_y = table_inputs(games, card)
    counts = dict.fromkeys(("Züge", "eine verdeckt", "davon beendet", "letzte Runde", "Dreier", "entfernt"), 0)
    for Z, legal, got in zip((X, Y), (legal_x, legal_y), fast_scores(sn.ColumnNet(genomes), who, games, card)):
        slow = np.stack([sn.column_scores(genomes[w], z) for w, z in zip(who, Z)])
        assert got.shape == legal.shape
        error = np.where(legal, abs(got - slow) / (1 + abs(slow)), 0)
        g, a = np.unravel_index(error.argmax(), error.shape)
        assert error.max() < 1e-4, (error.max(), g, a, visible[g], card[g])
        triple = np.rint(Z[..., [16, 35, 54, 73]].sum(-1) * 3) > (visible == 2).sum(1)[:, None]
        for key, mask in (("Züge", legal), ("eine verdeckt", legal & one[:, None]),
                          ("davon beendet", legal & (Z[..., 88] == 1)), ("letzte Runde", legal & last[:, None]),
                          ("Dreier", legal & triple), ("entfernt", legal & (visible == 2).any(1)[:, None])):
            counts[key] += int(mask.sum())
    assert min(counts.values()) > 1000, counts
    print("  geprüft:", counts)


def test_order_is_irrelevant():
    """Spalten tauschen und Karten in jeder Spalte mischen: gleiche Scores am mitgewanderten Slot."""
    n = 1500
    games, card, rng = random_tables(n, 5)
    genomes, who = column_bots(6, 6), rng.integers(0, 6, n)
    net, rows = sn.ColumnNet(genomes), np.arange(n)
    tables, before = table_inputs(games, card), fast_scores(net, who, games, card)
    columns = rng.permuted(np.tile(np.arange(4), (n, 1)), axis=1)
    order = rng.permuted(np.tile(np.arange(3), (n, 4, 1)), axis=2)          # je Spalte eine eigene
    source = (order * 4 + columns[:, :, None]).transpose(0, 2, 1).reshape(n, 12)    # neuer Slot -> alter
    assert (np.sort(source, 1) == np.arange(12)).all() and (source != np.arange(12)).any(1).mean() > 0.9
    for array in (games.values, games.visible):
        array[rows, games.player] = np.take_along_axis(array[rows, games.player], source, 1)
    moved, after = table_inputs(games, card), fast_scores(net, who, games, card)
    for k, extra in ((0, np.full((n, 1), 12)), (1, source + 12)):
        new = np.concatenate([source, extra], 1)
        legal = moved[2 * k + 1]
        assert (legal == np.take_along_axis(tables[2 * k + 1], new, 1)).all()
        simple_old, simple_new = (np.stack([sn.column_scores(genomes[w], x) for w, x in zip(who, T[2 * k])])
                                  for T in (tables, moved))
        for a, b in ((before[k], after[k]), (simple_old, simple_new)):
            a = np.take_along_axis(a, new, 1)
            assert (abs(a - b) / (1 + abs(a)))[legal].max() < 1e-4


def test_hidden_values_never_matter():
    n = 2000
    games, card, rng = random_tables(n, 7)
    net, who = sn.ColumnNet(column_bots(6, 8)), rng.integers(0, 6, n)
    before, legal = fast_scores(net, who, games, card), table_inputs(games, card)[1::2]
    secret = games.visible != 1
    games.values[secret] = rng.integers(-2, 13, secret.sum())
    for a, b, ok in zip(before, fast_scores(net, who, games, card), legal):
        assert (a[ok] == b[ok]).all()


# ---------------------------------------------------------------- am Tisch

def test_mixed_tables():
    """Alte Netze, Spaltennetze und Regelbots an einem Tisch: Zug für Zug wie der einfache Weg."""
    old = np.stack([fit.load_table_bot(p) for p in OLD_BOTS])
    groups = [old, column_bots(5, 9), wide_bots(2, 10), sn.random_columns(2, np.random.default_rng(11))]
    players = [*map(simple, groups[0]), *map(column_choice, groups[1]),
               *map(simple, groups[2]), *map(column_choice, groups[3])]
    trios = [(4, 5, 6), (0, 4, RULE), (RULE, 9, 3), (7, 10, 12), (8, 11, 11), (2, RULE, 12),
             (RULE, 5, RULE), (1, 2, 3), (10, 9, 8)]
    n, t = 60, len(trios)
    rounds = make_table_rounds(n, np.random.default_rng(12))
    many = TableRounds(np.tile(rounds.decks, (t, 1)), np.tile(rounds.open_slots, (t, 1, 1)))
    fast, moves = recorded(lambda: fit.play_table(groups, np.repeat(trios, n, axis=0), many))
    different = []
    for k, trio in enumerate(trios):
        slow, slow_moves = recorded(lambda: fit.play_table_simple(
            [rule_bot if i == RULE else players[i] for i in trio], rounds))
        part = slice(n * k, n * k + n)
        different += [(trio, r, next(p for p in zip(a, b) if p[0] != p[1]))
                      for r, (a, b) in enumerate(zip(moves[part], slow_moves)) if a != b]
        different += [(trio, key) for key in ("score", "raw", "turns", "finisher")
                      if (fast[key][part] != slow[key]).any()]
    assert not different, f"{len(different)} Abweichungen auf {n * t} Tischen, z.B. {different[:3]}"


def test_evaluate_against_groups():
    """pool als Liste: durchnummeriert über alle Gruppen, Kandidaten zählen nicht mit."""
    r = 90
    rounds = make_table_rounds(r, np.random.default_rng(13))
    old, columns = wide_bots(2, 14), column_bots(3, 15)
    opponents = np.random.default_rng(16).integers(-1, 5, (r, 2))
    for genomes in (column_bots(3, 17), wide_bots(3, 18)):
        result = fit.evaluate_against(genomes, [old, columns], opponents, rounds)
        for b in range(3):
            seats, i = np.zeros((r, 3), int), np.arange(r)
            seats[i, i % 3] = b
            for k in (0, 1):
                seats[i, (i + 1 + k) % 3] = np.where(opponents[:, k] < 0, RULE, opponents[:, k] + 3)
            table = fit.play_table([genomes, old, columns], seats, rounds)
            points = table["score"]
            assert (result["score"][b] == points[i, i % 3]).all()
            assert np.allclose(result["rival_score"][b], (points.sum(1) - points[i, i % 3]) / 2)
            assert (result["finished"][b] == (table["finisher"] == i % 3)).all()


def test_old_bots_play_as_before():
    script = test_siege.PLAY.replace("(3, 2625 if OLD else 2945)", "(4, 2945)").replace(
        "integers(-1, 3, (1500, 3))", "integers(-1, 4, (1500, 3))").replace("[:, None] % 3", "[:, None] % 4")
    assert script.count("4") >= 4
    saved, test_siege.BEFORE = test_siege.BEFORE, BEFORE
    try:
        folder, old, new = test_siege.in_both_versions(script, *map(str, OLD_BOTS))
    finally:
        test_siege.BEFORE = saved
    with folder:
        a, b = (json.loads((x / "spiel.json").read_text()) for x in (old, new))
    assert len(a[0]) > 20 and a == b


def test_load_column_bot():
    genome = column_bots(1, 19)[0]
    old = np.concatenate([genome[:832], genome[928:]])              # Bot ohne Vorspieler
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "x.npz", genome=genome)
        assert (fit.load_table_bot(Path(folder) / "x.npz") == genome).all()
        np.savez(Path(folder) / "x.npz", genome=old)
        loaded = fit.load_table_bot(Path(folder) / "x.npz")
    assert loaded.shape == (992,) and not loaded[832:928].any()
    assert (loaded[:832] == old[:832]).all() and (loaded[928:] == old[832:]).all()


# ---------------------------------------------------------------- Training

@contextlib.contextmanager
def training(**names):
    """Ersetzt Namen in spalten_evolution, ohne Ausgabe."""
    old = {k: getattr(evo, k) for k in names}
    for k, v in names.items():
        setattr(evo, k, v)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        for k, v in old.items():
            setattr(evo, k, v)


def test_same_seed_same_result():
    def run(folder, name, seed, **options):
        best = evo.train(3, seed, Path(folder) / name, rounds=30, **options)
        with np.load(Path(folder) / f"{name}.npz") as file:
            assert (file["genome"] == best).all() and best.shape == (992,)
        with open(Path(folder) / f"{name}.csv") as file:
            return best, [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(file)]
    with (tempfile.TemporaryDirectory() as folder, training(CHECK_EVERY=1),
          patched(TABLE_VALIDATION_ROUNDS=small(tisch_evolution.TABLE_VALIDATION_ROUNDS))):
        one, four = run(folder, "a", 1), run(folder, "b", 1, workers=4)
        other = run(folder, "c", 2)
        again = run(folder, "d", 5, start=Path(folder) / "a.npz")       # Start von einem Spaltennetz
    assert (one[0] == four[0]).all() and one[1] == four[1] and len(one[1]) == 3
    assert one[1] != other[1] and len(again[1]) == 3


def test_middle_pool_and_validation():
    """Mit ausgedachten Punkten: Mitte, Kinder, Gegnerpool, Validierung und gespeicherter Bot."""
    strong = [fit.load_table_bot(TRAINED / f"{n}.npz") for n in ("tisch_bot_sieg", "tisch_bot_lang")]
    rng = np.random.default_rng(20)
    start = column_bots(1, 21)[0]
    runs, checks = [], []

    def fake(genomes, pool, opponents, rounds):
        groups = fit.as_groups(pool)
        n, kind = len(genomes), kind_of(rounds)
        assert kind != "test", "Testrunden im Training"
        score, rival = rng.permutation(n) * 1.0, rng.permutation(n) * 1.0 + 0.37 * np.arange(n) / n
        (runs if kind == "training" else checks).append(
            (genomes.copy(), rival - score, [g.copy() for g in groups], opponents.copy()))
        result = {"score": score, "rival_score": rival, "raw": score, "won": score * 0, "turns": score,
                  "finished": score > 0, "stalemate": np.zeros(n, bool)}
        return {k: np.repeat(v[:, None], len(opponents), 1) for k, v in result.items()}
    with (tempfile.TemporaryDirectory() as folder,
          training(evaluate_against=fake, CHECK_EVERY=1, FREEZE_EVERY=2), patched(evaluate_against=fake)):
        np.savez(Path(folder) / "start.npz", genome=start)
        best = evo.train(25, 3, Path(folder) / "x", start=Path(folder) / "start.npz", rounds=200, rule_bots=0.3)
        with np.load(Path(folder) / "x.npz") as file:
            assert (file["genome"] == best).all()
    assert len(runs) == len(checks) == 25
    middle, elite, frozen = start, start[None], []
    shares = []
    for generation, ((genomes, points, pool, opponents), check) in enumerate(zip(runs, checks)):
        assert genomes.shape == (100, 992)
        assert np.allclose(genomes[0], middle, atol=1e-6), f"Generation {generation}: Mitte fehlt"
        noise = genomes[1:] - middle
        sigma = 0.1 * max(0.15, 0.99 ** generation)
        assert abs(noise.std() / sigma - 1) < 0.02 and (noise != 0).mean() > 0.99
        everyone = [bot for group in pool for bot in group]
        for bot in strong:                                          # in jeder Generation
            assert any(np.array_equal(bot, other) for other in everyone), generation
        own = [bot for bot in everyone if len(bot) == 992]
        expected = [*elite, *frozen[-10:]]
        assert len(own) == len(expected) and len(everyone) == len(own) + 2
        assert all(min(abs(bot - e).max() for bot in own) < 1e-6 for e in expected), generation
        assert opponents.shape == (200, 2) and opponents.max() < len(everyone) and opponents.min() == RULE
        shares.append((opponents == RULE).mean())
        order = np.argsort(-points, kind="stable")
        elite, middle = genomes[order[:5]], genomes[order[:20]].astype(float).mean(0)
        if (generation + 1) % 2 == 0:
            frozen.append(middle)
        # Validiert werden neue Mitte und Elite, immer gegen denselben Bot
        candidates, _, rivals, seats = check
        assert len(candidates) == 6 and np.allclose(candidates[0], middle, atol=1e-6)
        assert (candidates[1:] == elite).all()
        assert len(rivals) == 1 and rivals[0].shape == (1, 2945) and (rivals[0][0] == strong[0]).all()
        assert (seats == checks[0][3]).all()
    assert abs(np.mean(shares) - 0.3) < 0.02 and len({o[3].tobytes() for o in runs}) == 25
    top = max(range(25), key=lambda g: checks[g][1].max())
    assert (best == checks[top][0][checks[top][1].argmax()]).all()


def training_rounds(seed):
    """Kartenstapel und erste Bots von acht Generationen, ohne zu spielen."""
    seen, firsts = [], []

    def fake(genomes, pool, opponents, rounds):
        if len(genomes) == 100:
            seen.extend(d.tobytes() for d in rounds.decks)
            firsts.append(genomes[0].copy())
        zero = np.zeros((len(genomes), len(opponents)))
        return dict.fromkeys(("score", "rival_score", "raw", "won", "turns"), zero) | {
            "finished": zero > 0, "stalemate": zero > 0}
    with tempfile.TemporaryDirectory() as folder, training(evaluate_against=fake), patched(evaluate_against=fake):
        evo.train(8, seed, Path(folder) / "x", rounds=100)
    fixed = {d.tobytes() for x in (fit.TABLE_TEST_ROUNDS, tisch_evolution.TABLE_VALIDATION_ROUNDS)
             for d in x.decks}
    return seen, firsts, len(set(seen) & fixed)


def test_new_rounds_every_generation():
    """Jede Generation neue Runden, nie Validierungs- oder Testrunden; ohne --start ist der Start zufällig."""
    runs = [training_rounds(seed) for seed in range(6)]
    assert len({d for run in runs for d in run[0]}) == 6 * 800
    assert [run[2] for run in runs] == [0] * 6
    assert (runs[0][1][0] != runs[1][1][0]).any()


def test_special_seeds_do_not_overlap():
    """Auch mit den Seeds der Validierungs- und Testrunden darf nichts davon ins Training."""
    overlap = {seed: training_rounds(seed)[2] for seed in (778, 20_261_230)}
    assert not any(overlap.values()), f"feste Runden unter 800 Trainingsrunden, je Seed: {overlap}"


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
