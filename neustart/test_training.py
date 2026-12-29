"""Prüft Netz, Fitness und Evolution. Start: python neustart/test_training.py"""
import contextlib
import csv
import io
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

import evolution
import fitness as fit
import net
from encoding import encode_draw, encode_play
from engine import Rounds, make_rounds
from test_encoding import random_boards, ref_draw, ref_play
from test_engine import RefGame


def loop_score(genome, x):
    """Netzscore einer Zeile, Rechnung mit normalen Schleifen."""
    genome = [float(w) for w in genome]
    w1, b1, w2, b2 = genome[:2464], genome[2464:2496], genome[2496:2528], genome[2528]
    total = b2
    for k in range(32):
        h = b1[k] + sum(float(x[i]) * w1[i * 32 + k] for i in range(77) if x[i])
        total += max(h, 0.0) * w2[k]
    return total


def bots(n, seed):
    """Zufällige Bots mit Bias: ein Drittel klein, ein Drittel normal, eins groß."""
    rng = np.random.default_rng(seed)
    scale = np.array([0.05, 0.2, 1.0])[np.arange(n) % 3][:, None]
    return (rng.normal(0, 1, (n, 2529)) * scale).astype(np.float32)


def argmax_choose(genome):
    """Der einfache Weg: scores auf der ganzen Eingabe, Maske, argmax."""
    def choose(X, legal):
        s = net.scores(genome[None], X.reshape(1, -1, 77)).reshape(legal.shape)
        best = np.where(legal, s, -np.inf).argmax(1)
        # Bitgleiche Zeilen sind für das Netz derselbe Zug, können aber verschieden
        # gerundet werden. Dann zählt die erste erlaubte davon, ohne Zahlen-Toleranz.
        twins = (X == X[np.arange(len(X)), best][:, None]).all(2) & legal
        return twins.argmax(1)
    return choose


def test_scores_against_loops():
    rng = np.random.default_rng(1)
    genomes = bots(6, 1)
    X = np.where(rng.random((6, 30, 77)) < 0.3, rng.normal(0, 1, (6, 30, 77)), 0).astype(np.float32)
    result = net.scores(genomes, X)
    assert result.shape == (6, 30) and genomes.shape[1] == 77 * 32 + 32 + 32 + 1
    expected = np.array([[loop_score(g, x) for x in rows] for g, rows in zip(genomes, X)])
    assert np.allclose(result, expected, rtol=1e-4, atol=1e-4), abs(result - expected).max()
    assert net.random_genomes(3, rng).shape == (3, 2529)


def test_scores_by_hand():
    """Ein Netz mit wenigen Gewichten: 2 * max(0, 3x - 1) - 4 * max(0, -x) + 0,5."""
    genome = np.zeros((1, 2529), np.float32)
    genome[0, 10 * 32 + 0], genome[0, 10 * 32 + 1] = 3, -1      # Eingabe 10 -> Neuron 0, 1
    genome[0, 2464], genome[0, 2496], genome[0, 2497], genome[0, 2528] = -1, 2, -4, 0.5
    X = np.zeros((1, 3, 77), np.float32)
    X[0, :, 10] = 1, 0, -1
    assert net.scores(genome, X)[0].tolist() == [4.5, 0.5, -3.5]


def test_fast_net_scores():
    """Schneller Weg: gleiche Netzscores für jeden erlaubten Zug, auch bei Dreiern."""
    rng = np.random.default_rng(2)
    genomes, n = bots(9, 2), 3000
    values, visible = random_boards(rng, n)
    card = np.where(rng.random(n) < 0.6, values[np.arange(n), rng.integers(0, 4, n)],
                    rng.integers(-2, 13, n))
    who = rng.integers(0, 9, n)
    fast = net.FastNet(genomes)
    for encode, quick in ((encode_draw, fast.draw_scores), (encode_play, fast.play_scores)):
        X, legal = encode(values, visible, card)
        a = np.concatenate([net.scores(genomes[w][None], x[None]) for w, x in zip(who, X)])
        b = quick(who, values, visible, card)
        assert b.shape == legal.shape
        error = np.where(legal, abs(a - b) / (1 + abs(a)), 0)
        assert error.max() < 1e-4, (encode.__name__, error.max())


class Recorder(fit.SoloGames):
    """Echte Engine, die alle Züge mitschreibt."""
    last = None

    def __init__(self, rounds):
        super().__init__(rounds)
        self.moves = [[] for _ in self.done]
        Recorder.last = self

    def draw(self, choice):
        for g in np.flatnonzero(~self.done):
            self.moves[g].append(("draw", int(choice[g])))
        return super().draw(choice)

    def play(self, choice):
        for g in np.flatnonzero(self.need_play):
            self.moves[g].append(("play", int(choice[g])))
        super().play(choice)


def recorded(action):
    original, fit.SoloGames = fit.SoloGames, Recorder
    try:
        return action(), Recorder.last.moves
    finally:
        fit.SoloGames = original


def compare_ways():
    """Alle Bots auf beiden Wegen: Abweichungen in den Zügen und in den Ergebnissen."""
    rounds = make_rounds(150, np.random.default_rng(3))
    genomes = np.concatenate([bots(15, 3), net.random_genomes(15, np.random.default_rng(4))])
    result, moves = recorded(lambda: fit.evaluate(genomes, rounds))
    assert all(result[k].shape == (30, 150) for k in ("score", "revealed", "turns"))
    other_moves, other_results = [], []
    for b, genome in enumerate(genomes):
        simple, simple_moves = recorded(lambda: fit.play_games(argmax_choose(genome), rounds))
        for r in range(150):
            pairs = zip(moves[b * 150 + r], simple_moves[r])
            other_moves += [(b, r, x, y) for x, y in pairs if x != y][:1]
        for key in ("score", "revealed", "turns"):
            other_results += [(b, int(r), key) for r in np.flatnonzero(result[key][b] != simple[key])]
    return other_moves, other_results


def test_evaluate_same_results_as_simple_way():
    """evaluate: gleiche Punkte, Züge-Zahl und Aufdeckung wie encode_* + scores + argmax."""
    _, different = compare_ways()
    assert not different, f"{len(different)} Abweichungen, z.B. (Bot, Runde) {different[:5]}"


def test_evaluate_same_moves_as_simple_way():
    """Strenger: auch jeder einzelne Zug ist gleich, auch bei Gleichstand der Netzscores."""
    different, _ = compare_ways()
    assert not different, (f"{len(different)} von 4500 Spielen mit anderem Zug, "
                           f"z.B. (Bot, Runde, schnell, einfach) {different[:3]}")


def test_record_can_be_replayed():
    """Der Verlauf aus record=True ergibt in der Referenz-Engine dasselbe Spiel."""
    rounds = make_rounds(30, np.random.default_rng(10))
    choose = argmax_choose(bots(2, 10)[1])
    result = fit.play_games(choose, rounds, record=True)
    plain = fit.play_games(choose, rounds)
    assert "history" not in plain and all((plain[k] == result[k]).all() for k in plain)
    refs = [RefGame(d, o) for d, o in zip(rounds.decks, rounds.open_slots)]
    for step in result["history"]:
        for i, g in enumerate(step["games"]):
            ref, draw = refs[g], step["phase"] == "draw"
            label = (step["phase"], int(g), ref.turns)
            assert draw == (ref.held is None) and step["turn"][i] == ref.turns, label
            assert step["card"][i] == (ref.discard if draw else ref.held), label
            assert step["visible"][i].tolist() == ref.visible, label
            assert all(step["values"][i][s] == ref.values[s]
                       for s in range(12) if ref.visible[s] != 2), label
            (ref.draw if draw else ref.play)(int(step["choice"][i]))
    assert all(r.done for r in refs)
    for key, values in (("score", [r.score() for r in refs]), ("turns", [r.turns for r in refs]),
                        ("revealed", [r.revealed() for r in refs])):
        assert result[key].tolist() == values, key


def test_evaluate_against_reference():
    """Ganz ohne den geprüften Code: eigene Engine, eigenes Encoding, eigene Netzrechnung."""
    rounds = make_rounds(12, np.random.default_rng(5))
    genomes = bots(6, 5)
    result = fit.evaluate(genomes, rounds)
    for b, genome in enumerate(genomes):
        def best(rows):
            s = [-np.inf if x is None else loop_score(genome, x) for x in rows]
            top = max(s)            # gleichwertige Slots einer Spalte: der erste zählt
            return next(i for i, v in enumerate(s) if v >= top - 1e-9 * (1 + abs(top)))
        for r in range(12):
            game = RefGame(rounds.decks[r], rounds.open_slots[r])
            while not game.done:
                if game.draw(best(ref_draw(game.values, game.visible, game.discard)[0])):
                    game.play(best(ref_play(game.values, game.visible, game.held)[0]))
            got = tuple(result[k][b, r] for k in ("score", "revealed", "turns"))
            assert got == (game.score(), game.revealed(), game.turns), (b, r, got)


def test_evaluate_independent_of_neighbours():
    """Ein Bot bekommt allein dieselben Punkte wie in der Population, auch zweimal."""
    rounds = make_rounds(60, np.random.default_rng(6))
    genomes = bots(12, 6)
    keep = genomes.copy(), rounds.decks.copy(), rounds.open_slots.copy()
    full, again = fit.evaluate(genomes, rounds), fit.evaluate(genomes, rounds)
    few = Rounds(rounds.decks[20:30], rounds.open_slots[20:30])
    for key in full:
        assert (full[key] == again[key]).all()
        for b in range(12):
            assert (fit.evaluate(genomes[b:b + 1], rounds)[key][0] == full[key][b]).all(), (key, b)
        assert (fit.evaluate(genomes, few)[key] == full[key][:, 20:30]).all()
    assert all((a == b).all() for a, b in zip(keep, (genomes, *rounds)))


def hand_fitness(result):
    """100 - Mittel aus Punkten, dazu 20 Strafpunkte je Runde mit verdeckten Karten."""
    return np.array([100 - sum(int(s) + (0 if r else 20) for s, r in zip(*rows)) / len(rows[0])
                     for rows in zip(result["score"], result["revealed"])])


def test_fitness_by_hand():
    score = np.array([[19, 20, -5, 10], [30, 50, 0, 100], [-6, -6, -8, -4], [-6, -6, -8, -4]])
    revealed = np.array([[True, True, True, False], [True, True, False, True],
                         [True] * 4, [False] * 4])
    result = {"score": score, "revealed": revealed, "turns": np.full((4, 4), 25)}
    # 100 - (44 + 20)/4, 100 - (180 + 20)/4, 100 + 24/4 (über 100 ist erlaubt), 106 - 20
    assert np.allclose(fit.fitness(result), [84, 50, 106, 86])
    # Bot 0: 19 und -5 zählen; 20 ist nicht unter 20, die 10 ist nicht aufgedeckt
    assert np.allclose(fit.goal_rate(result), [0.5, 0, 1, 0])


def test_penalty_in_played_rounds():
    """Echte Runden mit 0, 1, 5 oder 10 verdeckten Karten am Ende: Strafe einmal oder gar nicht."""
    high = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] + [12] * 138      # Summe 66
    low = [-2, -1, 0, -2, -1, -2, -1, 0, 0, 0, -2, -1] + [1] * 138  # Summe -12, keine Dreier
    # Slot 0 wird durch die Ablage ersetzt: 66 - 0 + 12 = 78 und -12 + 2 + 1 = -9
    for deck, points in ((high, 78), (low, -9)):
        for hidden, penalty in ((0, 0), (1, 20), (5, 20), (10, 20)):
            rounds = Rounds(np.array([deck], np.int8), np.array([[0, 5]]))
            to_open = [s for s in range(12) if s not in (0, 5)][hidden:]
            turn = []

            def choose(X, legal):
                if legal.shape[1] == 24:
                    return np.array([12 + to_open.pop()])       # abwerfen und aufdecken
                turn.append(1)      # erster Zug: Ablage auf Slot 0, danach aufdecken
                return np.array([12 if len(turn) > 1 and to_open else 0])
            result = fit.play_games(choose, rounds)
            label = (points, hidden)
            assert result["score"].tolist() == [points], label          # ohne Strafe
            assert result["revealed"].tolist() == [hidden == 0], label
            assert result["turns"].tolist() == [11 if hidden == 0 else 25], label
            assert fit.fitness(result) == 100 - points - penalty, label
            assert fit.goal_rate(result) == (points == -9 and hidden == 0), label


def test_fitness_has_no_other_bonus():
    rounds = make_rounds(40, np.random.default_rng(7))
    result = fit.evaluate(bots(6, 7), rounds)
    assert 0 < result["revealed"].mean() < 1
    assert np.allclose(fit.fitness(result), hand_fitness(result))
    goal = [sum(bool(r) and s < 20 for s, r in zip(*rows)) / 40
            for rows in zip(result["score"], result["revealed"])]
    assert np.allclose(fit.goal_rate(result), goal)


def test_bots():
    """Beide Bots spielen nur erlaubte Züge; der Regelbot ist deutlich besser."""
    from bots import random_bot, rule_bot
    rounds = make_rounds(500, np.random.default_rng(8))
    points = [fit.play_games(bot, rounds)["score"].mean() for bot in (random_bot, rule_bot)]
    assert points[1] < points[0] - 10, points
    print(f"  Zufallsbot {points[0]:.1f} Punkte, Regelbot {points[1]:.1f}")


def test_next_generation():
    rng = np.random.default_rng(9)
    genomes = net.random_genomes(100, rng)
    points = rng.permutation(100).astype(float)
    keep = genomes.copy()
    new = evolution.next_generation(genomes, points, 0.05, rng)
    order = sorted(range(100), key=lambda i: -points[i])
    assert new.shape == (100, 2529) and (genomes == keep).all()
    assert (new[:5] == keep[order[:5]]).all(), "Elite verändert"
    used = set()
    for child in new[5:]:
        noise = child - keep
        parent = int((noise ** 2).sum(1).argmin())
        used.add(parent)
        assert parent in order[:20], "Elternteil nicht unter den besten 20"
        assert (noise[parent] != 0).mean() > 0.99 and 0.045 < noise[parent].std() < 0.055
    assert len(used) >= 15, f"nur {len(used)} verschiedene Eltern"


def watched_train(folder, name, seed, generations=3, workers=1):
    """Trainiert und merkt sich Populationen, Punkte und Runden jeder Generation."""
    populations, seen = [], []
    original = evolution.evaluate_parallel

    def watch(pool, genomes, rounds):
        result = original(pool, genomes, rounds)
        populations.append((genomes.copy(), hand_fitness(result)))
        seen.append(rounds)
        return result
    evolution.evaluate_parallel = watch
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            best = evolution.train(generations, seed, Path(folder) / name, workers)
    finally:
        evolution.evaluate_parallel = original
    with open(Path(folder) / f"{name}.csv") as file:
        log = [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(file)]
    return best, np.load(Path(folder) / f"{name}.npz")["genome"], log, populations, seen


def test_training_run():
    with tempfile.TemporaryDirectory() as folder:
        best, saved, log, populations, seen = watched_train(folder, "a", 1)
        best2, _, log2, populations2, _ = watched_train(folder, "b", 1, workers=4)
        best3, _, _, populations3, _ = watched_train(folder, "c", 2)
    assert (best == saved).all() and len(log) == 3
    # Gleicher Seed, gleiches Ergebnis, egal wie viele Prozesse
    assert (best == best2).all() and log == log2
    assert all((a[0] == b[0]).all() for a, b in zip(populations, populations2))
    assert (best != best3).any() and (populations[0][0] != populations3[0][0]).any()
    # Die besten 5 stehen unverändert in der nächsten Generation
    for (old, points), (new, _) in zip(populations, populations[1:]):
        for index in np.argsort(-points)[:5]:
            assert (new == old[index]).all(1).any(), "Elite verändert"
    # 100 Runden pro Generation, jedes Mal neue
    assert all(r.decks.shape == (100, 150) for r in seen)
    assert len({d.tobytes() for r in seen for d in r.decks}) == 300


def test_best_by_validation_is_saved():
    """Vorgegebene Validierungspunkte: Der beste Bot steht mitten im Lauf auf Platz 3."""
    validation = [[50, 40, 30, 20, 10], [10, 20, 80, 30, 40], [60, 70, 10, 10, 10]]
    elites = []

    def fake(genomes, rounds):
        n = len(genomes)
        if rounds is evolution.VALIDATION_ROUNDS:
            elites.append(genomes.copy())
            points = 100 - np.array(validation[len(elites) - 1])
        elif rounds is fit.TEST_ROUNDS:         # Testpunkte steigen, dürfen nichts bewirken
            points = np.full(n, -10 * len(elites))
        else:                                   # Trainingspunkte, jede Generation andere
            points = (np.arange(n) * 37 + len(elites) * 11) % 100
        return {"score": points[:, None], "revealed": np.ones((n, 1), bool)}
    original = evolution.evaluate, evolution.CHECK_EVERY
    evolution.evaluate, evolution.CHECK_EVERY = fake, 1
    try:
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                best = evolution.train(3, 1, Path(folder) / "x")
            with np.load(Path(folder) / "x.npz") as file:
                saved = {k: file[k] for k in file.files}
    finally:
        evolution.evaluate, evolution.CHECK_EVERY = original
    assert len(elites) == 3
    assert (saved["genome"] == elites[1][2]).all() and (best == elites[1][2]).all()
    assert saved["generation"] == 1 and saved["validation_fitness"] == 80


def test_selection_uses_penalty():
    """Elite, Eltern und bester Bot richten sich nach Punkten samt Strafe, nicht nach Punkten."""
    # Training: Bot i hat raw[i] Punkte, bei gerader Punktzahl bleibt etwas verdeckt (+20)
    raw = np.random.default_rng(12).permutation(100)
    order = sorted(range(100), key=lambda i: raw[i] + (20 if raw[i] % 2 == 0 else 0))
    assert [int(raw[i]) for i in order[:5]] == [1, 3, 5, 7, 9]      # ohne Strafe wäre es 0 bis 4
    # Validierung: erst schlägt 20 aufgedeckt die 10 verdeckt, dann reicht 5 verdeckt nicht
    validation = [([10, 20, 60, 60, 60], [False, True, True, True, True]),
                  ([5, 50, 60, 60, 60], [False, True, True, True, True])]
    populations, elites = [], []

    def fake(genomes, rounds):
        if rounds is evolution.VALIDATION_ROUNDS:
            elites.append(genomes.copy())
            score, revealed = map(np.array, validation[len(elites) - 1])
        elif rounds is fit.TEST_ROUNDS:
            score, revealed = np.zeros(len(genomes)), np.ones(len(genomes), bool)
        else:
            populations.append(genomes.copy())
            score, revealed = raw, raw % 2 == 1
        return {"score": score[:, None], "revealed": revealed[:, None]}
    original = evolution.evaluate, evolution.CHECK_EVERY
    evolution.evaluate, evolution.CHECK_EVERY = fake, 1
    try:
        with (tempfile.TemporaryDirectory() as folder,
              contextlib.redirect_stdout(io.StringIO())):
            best = evolution.train(2, 1, Path(folder) / "x")
            with np.load(Path(folder) / "x.npz") as file:
                saved, points = file["genome"], float(file["validation_fitness"])
    finally:
        evolution.evaluate, evolution.CHECK_EVERY = original
    first, second = populations
    assert (elites[0] == first[order[:5]]).all() and (second[:5] == first[order[:5]]).all()
    parents = {int(((child - first) ** 2).sum(1).argmin()) for child in second[5:]}
    assert parents <= set(order[:20]) and len(parents) >= 15, sorted(raw[list(parents)])
    assert (best == elites[0][1]).all() and (saved == best).all() and points == 80


def test_rounds_do_not_overlap():
    """Auch dann nicht, wenn jemand mit dem Seed der Test- oder Validierungsrunden trainiert."""
    def keys(rounds):
        # Board und erste Karten genügen, um ein Spiel wiederzuerkennen
        return {d[:88].astype(np.int8).tobytes() for d in rounds.decks}
    test, validation = keys(fit.TEST_ROUNDS), keys(evolution.VALIDATION_ROUNDS)
    assert len(test) == len(validation) == 1000 and not test & validation
    original = evolution.evaluate_parallel
    for seed in (0, 1, 2, 777, 20_261_229):
        training = set()

        def watch(pool, genomes, rounds):       # nur Runden sammeln, nicht spielen
            training.update(keys(rounds))
            return {"score": np.arange(len(genomes))[:, None],
                    "revealed": np.ones((len(genomes), 1), bool)}
        evolution.evaluate_parallel = watch
        try:
            with (tempfile.TemporaryDirectory() as folder,
                  contextlib.redirect_stdout(io.StringIO())):
                evolution.train(60, seed, Path(folder) / "x")
        finally:
            evolution.evaluate_parallel = original
        assert len(training) == 6000
        assert not training & test and not training & validation, seed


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
