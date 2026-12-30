"""Prüft den Dreiertisch: Regeln, Verdopplung, Zugzwang-Eingaben, Bewertung, Evolution.
Start: python neustart/test_tisch.py"""
import contextlib
import csv
import io
import random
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
from test_encoding import random_boards, ref_draw, ref_place, ref_play
from test_engine import FULL_DECK, raises
from test_training import bots
from tisch_engine import TableGames, TableRounds, make_table_rounds

SOLO = Path(__file__).resolve().parent / "bots_trainiert" / "bester_bot.npz"


# ---------------------------------------------------------------- Referenz

class RefTable:
    """EINE Runde mit drei Spielern, nur nach SCHNITTSTELLEN.md geschrieben."""

    def __init__(self, deck, open_slots):
        self.deck = [int(c) for c in deck]
        self.values = [self.deck[12 * s:12 * s + 12] for s in range(3)]
        self.visible = [[1 if i in [int(o) for o in open_slots[s]] else 0 for i in range(12)]
                        for s in range(3)]
        self.discard = self.deck[36]
        self.pos = 37
        self.player = 0
        self.turns = [0, 0, 0]
        self.finisher = None
        self.last_turns = []        # Sitze, die noch genau einen Zug haben
        self.held = None
        self.done = False
        self.end_triples = 0        # Dreier, die erst beim Aufdecken am Ende entstehen
        self.move_triples = 0

    def legal(self):
        seen = self.visible[self.player]
        swap = [s for s in range(12) if seen[s] != 2]
        return swap + ([12] if self.held is None else [12 + s for s in range(12) if seen[s] == 0])

    def draw(self, choice):
        assert not self.done and self.held is None and choice in self.legal()
        if choice == 12:
            self.held = self.deck[self.pos]
            self.pos += 1
            return True
        self._swap(choice, self.discard)
        return False

    def play(self, choice):
        assert not self.done and self.held is not None and choice in self.legal()
        card, self.held = self.held, None
        if choice < 12:
            self._swap(choice, card)
        else:
            self.discard = card
            self.visible[self.player][choice - 12] = 1
            self._end_turn()

    def _swap(self, slot, card):
        board = self.values[self.player]
        self.discard = board[slot]
        board[slot] = card
        self.visible[self.player][slot] = 1
        self._end_turn()

    def _clear(self, seat):
        """Dreier eines Boards entfernen, gibt deren Werte zurück."""
        gone = []
        values, seen = self.values[seat], self.visible[seat]
        for col in range(4):
            a, b, c = col, col + 4, col + 8
            if seen[a] == seen[b] == seen[c] == 1 and values[a] == values[b] == values[c]:
                seen[a] = seen[b] = seen[c] = 2
                gone.append(values[a])
        return gone

    def _end_turn(self):
        me = self.player
        for value in self._clear(me):
            self.discard = value
            self.move_triples += 1
        self.turns[me] += 1
        if self.finisher is not None:
            self.last_turns.remove(me)
        elif 0 not in self.visible[me]:
            self.finisher = me
            self.last_turns = [(me + 1) % 3, (me + 2) % 3]
        if self.finisher is None:
            self.done = self.turns == [25, 25, 25]
        else:
            self.done = not self.last_turns
        if self.done:
            for seat in range(3):
                self.visible[seat] = [1 if s == 0 else s for s in self.visible[seat]]
                self.end_triples += len(self._clear(seat))
        else:
            self.player = (me + 1) % 3

    def pressure(self):
        others = [self.visible[s].count(0) for s in range(3) if s != self.player]
        return [min(others) / 12, 0.0 if self.finisher is None else 1.0]

    def table_inputs(self, choice):
        """Eingaben 78 bis 80 für einen Zug: schnellster Gegner, letzte Runde, Rückstand."""
        me = self.player
        seen = list(self.visible[me])
        if choice < 12:
            card = self.discard if self.held is None else self.held
            _, seen = ref_place(self.values[me], seen, choice, card)
        elif self.held is not None:
            seen[choice - 12] = 1           # wird aufgedeckt, zählt nicht mehr als verdeckt
        fastest = min(self.visible[s].count(0) for s in range(3) if s != me)
        return [*self.pressure(), max(0, seen.count(0) - fastest) / 12]

    def all_table_inputs(self, choice):
        """Eingaben 78 bis 90: dazu Paare und Beenden, nachgerechnet in test_siege.py."""
        from test_siege import ref_outlook          # erst hier, die Dateien brauchen einander
        me, drawing = self.player, self.held is None
        others = [(self.values[s], self.visible[s]) for s in range(3) if s != me]
        return [*self.table_inputs(choice),
                *ref_outlook(self.values[me], self.visible[me], self.discard if drawing else self.held,
                             choice, drawing, others, self.finisher)]

    def raw(self):
        return [sum(v for v, s in zip(self.values[p], self.visible[p]) if s != 2) for p in range(3)]

    def score(self):
        points = self.raw()
        f = self.finisher
        if f is not None and points[f] > 0:
            if min(points[p] for p in range(3) if p != f) <= points[f]:
                points[f] *= 2
        return points


def refs_for(rounds):
    return [RefTable(d, o) for d, o in zip(rounds.decks, rounds.open_slots)]


def same(ref, games, g):
    label = f"Tisch {g}, Züge {ref.turns}"
    assert games.visible[g].tolist() == ref.visible, (label, games.visible[g], ref.visible)
    for p in range(3):
        for s in range(12):
            if ref.visible[p][s] != 2:
                assert games.values[g, p, s] == ref.values[p][s], (label, "Sitz", p, "Slot", s)
    assert games.discard[g] == ref.discard, (label, "Ablage", games.discard[g], ref.discard)
    assert games.deck_pos[g] == ref.pos, (label, "Stapel", games.deck_pos[g], ref.pos)
    assert games.turns[g].tolist() == ref.turns, (label, "Züge", games.turns[g])
    assert games.finisher[g] == (-1 if ref.finisher is None else ref.finisher), (label, "Beender")
    assert bool(games.done[g]) == ref.done, (label, "fertig")
    if not ref.done:
        assert games.player[g] == ref.player, (label, "am Zug", games.player[g], ref.player)


def pick(ref, style, rnd):
    """Spielweisen: zufall, dreier, zu (öffnet nie), spaet (fertig mit Zug 25), schnell."""
    legal, me = ref.legal(), ref.player
    seen, values = ref.visible[me], ref.values[me]
    card = ref.discard if ref.held is None else ref.held
    opened = [s for s in legal if s < 12 and seen[s] == 1]
    closed = [s for s in legal if s < 12 and seen[s] == 0]
    if style == "dreier":
        for s in legal:
            mates = [t for t in (s % 4, s % 4 + 4, s % 4 + 8) if t != s]
            if s < 12 and not (seen[s] == 1 and values[s] == card) and all(
                    seen[t] == 1 and values[t] == card for t in mates):
                return s
    if style == "spaet":
        style = "schnell" if len(closed) >= 25 - ref.turns[me] else "zu"
    if style == "zu" and opened:
        return rnd.choice(opened)
    if style == "schnell" and closed:
        return rnd.choice(closed)
    return rnd.choice(legal)


TABLES = [("zufall",) * 3, ("dreier", "dreier", "schnell"), ("zu",) * 3, ("schnell", "zu", "dreier"),
          ("zu", "zu", "spaet"), ("spaet",) * 3, ("zu", "spaet", "zufall"), ("zufall", "zu", "schnell")]


def snapshot(games):
    return [np.array(a, copy=True) for a in (games.values, games.visible, games.discard, games.deck_pos,
                                             games.turns, games.finisher, games.done)]


def play_lockstep(rounds, seed):
    rnd = random.Random(seed)
    games, refs = TableGames(rounds), refs_for(rounds)
    n = len(refs)
    for g in range(n):
        same(refs[g], games, g)

    def check_pressure(active):
        p = games.pressure()
        assert p.shape == (n, 2)
        for g in active:
            assert np.allclose(p[g], refs[g].pressure()), (g, p[g], refs[g].pressure())

    while not all(r.done for r in refs):
        before, was_done = snapshot(games), [r.done for r in refs]
        active = [g for g in range(n) if not refs[g].done]
        check_pressure(active)
        choice = np.array([rnd.randrange(13) if r.done else pick(r, TABLES[g % 8][r.player], rnd)
                           for g, r in enumerate(refs)])
        need = np.asarray(games.draw(choice)).astype(bool)
        expected = [not r.done and r.draw(int(c)) for r, c in zip(refs, choice)]
        assert need.tolist() == expected
        if need.any():
            check_pressure(np.flatnonzero(need))
            choice = np.array([pick(r, TABLES[g % 8][r.player], rnd) if need[g] else rnd.randrange(24)
                               for g, r in enumerate(refs)])
            games.play(choice)
            for g in np.flatnonzero(need):
                refs[g].play(int(choice[g]))
        for g in range(n):
            same(refs[g], games, g)
        for a, b in zip(before, snapshot(games)):
            assert (a[was_done] == b[was_done]).all(), "fertiger Tisch wurde verändert"
    assert np.all(games.done)
    assert games.raw_scores().tolist() == [r.raw() for r in refs]
    assert games.scores().tolist() == [r.score() for r in refs]
    return refs


# ---------------------------------------------------------------- Engine

def test_table_rounds():
    rounds = make_table_rounds(2000, np.random.default_rng(1))
    assert rounds.decks.shape == (2000, 150) and rounds.open_slots.shape == (2000, 3, 2)
    assert all(sorted(d.tolist()) == FULL_DECK for d in rounds.decks)
    slots = rounds.open_slots
    assert (slots[..., 0] != slots[..., 1]).all() and slots.min() >= 0 and slots.max() <= 11
    for seat in range(3):           # erwartet 333, Streuung etwa 17
        counts = np.bincount(slots[:, seat].ravel(), minlength=12)
        assert (abs(counts - 2000 / 6) < 100).all(), counts
    assert (slots[:, 0] != slots[:, 1]).any() and (slots[:, 1] != slots[:, 2]).any()
    again = make_table_rounds(2000, np.random.default_rng(1))
    assert all((a == b).all() for a, b in zip(rounds, again))


def test_lockstep():
    counts = dict.fromkeys(("Dreier", "Dreier am Ende", "Stillstand", "Verdopplung", "26. Zug"), 0)
    finishers = set()
    for seed in range(3):
        rounds = make_table_rounds(400, np.random.default_rng(50 + seed))
        for g in range(0, 400, 3):          # verdeckte Dreier einbauen, sonst wären sie selten
            seat, col = g % 9 // 3, g % 4
            rounds.decks[g, 12 * seat + np.array([col, col + 4, col + 8])] = g % 13 - 2
        decks, slots = rounds.decks.copy(), rounds.open_slots.copy()
        for r in play_lockstep(rounds, seed):
            counts["Dreier"] += r.move_triples
            counts["Dreier am Ende"] += r.end_triples
            counts["Stillstand"] += r.finisher is None
            counts["Verdopplung"] += r.score() != r.raw()
            counts["26. Zug"] += max(r.turns) == 26
            finishers.add(r.finisher)
            if r.finisher is not None:      # genau je ein Zug nach dem Beender
                f = r.finisher
                assert [r.turns[p] - r.turns[f] for p in range(3)] == [int(p < f) for p in range(3)]
        assert (rounds.decks == decks).all() and (rounds.open_slots == slots).all()
    assert min(counts.values()) > 20 and finishers == {None, 0, 1, 2}, counts
    print("  1200 Tische:", counts)


def story(front, open_slots):
    return TableGames(TableRounds(np.array([front + [12] * (150 - len(front))]), np.array([open_slots])))


PLAIN = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]      # Summe 66, keine Dreier


def test_discard_after_triples():
    """Nach einem Dreier liegt eine Karte des Dreiers oben, sonst die alte bzw. abgeworfene."""
    seat0 = [5, 1, 2, 3, 5, 9, 6, 7, 12, 0, 10, 11]
    seat1 = [7, 1, 2, 3, 7, 5, 6, 8, 7, 9, 10, 11]
    games = story(seat0 + seat1 + PLAIN + [5, 3, 4], [[0, 4], [0, 4], [0, 1]])
    games.draw(np.array([8]))                       # die 5 auf die 12: Dreier 5
    assert games.discard[0] == 5 and games.player[0] == 1 and games.deck_pos[0] == 37
    assert games.visible[0, 0, [0, 4, 8]].tolist() == [2, 2, 2]
    games.draw(np.array([12]))                      # 3 ziehen, abwerfen, Slot 8 zeigt den Dreier 7
    games.play(np.array([12 + 8]))
    assert games.discard[0] == 7 and games.player[0] == 2 and games.deck_pos[0] == 38
    games.draw(np.array([12]))                      # 4 ziehen, auf die 9 legen: 9 liegt oben
    games.play(np.array([9]))
    assert games.discard[0] == 9 and games.player[0] == 0
    assert games.turns[0].tolist() == [1, 1, 1] and games.finisher[0] == -1


def test_end_by_hand():
    """Sitz 1 beendet; Sitz 2 und 0 haben je einen Zug, dann wird alles aufgedeckt."""
    hidden_triple = [4, 1, 2, 3, 4, 5, 6, 7, 4, 9, 10, 11]
    games = story(hidden_triple + PLAIN + PLAIN + [12], [[1, 2], [0, 1], [0, 1]])
    for turn in range(10):
        games.draw(np.array([1]))                       # Sitz 0 legt immer auf Slot 1
        games.draw(np.array([12]))
        games.play(np.array([12 + 2 + turn]))           # Sitz 1 deckt auf
        if turn < 9:
            assert games.finisher[0] == -1 and games.pressure()[0, 1] == 0
            games.draw(np.array([0]))                   # Sitz 2 legt immer auf Slot 0
    assert games.finisher[0] == 1 and not games.done[0] and games.player[0] == 2
    assert games.pressure()[0].tolist() == [0, 1]
    games.draw(np.array([0]))
    assert not games.done[0] and games.player[0] == 0 and games.pressure()[0].tolist() == [0, 1]
    assert (games.visible[0, 0] == 0).sum() == 10
    games.draw(np.array([1]))
    assert games.done[0] and games.turns[0].tolist() == [11, 10, 10]
    assert games.visible[0, 0].tolist() == [2, 1, 1, 1] * 3     # der verdeckte Dreier 4 zählt nicht
    assert (games.visible[0, 1:] == 1).all()
    raw = games.raw_scores()[0]
    # Sitz 0: 2+3+5+6+7+9+10+11 = 53 plus Slot 1; Sitz 1 unverändert 66
    assert raw[0] == 53 + games.values[0, 0, 1] and raw[1] == 66
    assert games.scores()[0].tolist() == [raw[0], 132, raw[2]]


def test_doubling_by_hand():
    cases = [   # Punkte ohne Verdopplung, Beender, erwartet
        ([10, 20, 30], 0, [10, 20, 30]),            # allein niedrigster
        ([10, 20, 30], 1, [10, 40, 30]),            # nicht niedrigster
        ([10, 20, 30], 2, [10, 20, 60]),
        ([10, 10, 30], 0, [20, 10, 30]),            # Gleichstand, nur der Beender verdoppelt
        ([10, 10, 30], 1, [10, 20, 30]),
        ([10, 10, 30], 2, [10, 10, 60]),
        ([7, 7, 7], 2, [7, 7, 14]),
        ([-3, 5, 9], 0, [-3, 5, 9]),
        ([-3, -5, 9], 0, [-3, -5, 9]),              # negativ wird nie verdoppelt
        ([-3, -3, 9], 1, [-3, -3, 9]),
        ([0, -1, 9], 0, [0, -1, 9]),                # 0 bleibt 0
        ([0, 0, 9], 0, [0, 0, 9]),
        ([1, 0, 9], 0, [2, 0, 9]),
        ([30, 20, 10], -1, [30, 20, 10]),           # Stillstand: niemand
    ]
    games = TableGames(make_table_rounds(len(cases), np.random.default_rng(2)))
    games.values[:] = 0
    for g, (raw, finisher, expected) in enumerate(cases):
        for seat, points in enumerate(raw):         # auf drei Karten verteilt, eine entfernte dazu
            games.values[g, seat, :3] = [points // 3, points // 3, points - 2 * (points // 3)]
            games.values[g, seat, 3] = 12
        ref = RefTable(range(150), [[0, 1]] * 3)
        ref.finisher, ref.raw = None if finisher < 0 else finisher, lambda raw=raw: list(raw)
        assert ref.score() == expected, "Referenz falsch"
        games.finisher[g] = finisher
    games.visible[:] = 1
    games.visible[:, :, 3] = 2
    games.done[:] = True
    assert games.raw_scores().tolist() == [c[0] for c in cases]
    for (raw, finisher, expected), got in zip(cases, games.scores().tolist()):
        assert got == expected, (raw, finisher, got, expected)


def test_illegal_and_independent():
    def game(drawn):
        games = story([5, 1, 2, 3, 5, 9, 6, 7, 12, 0, 10, 11] + PLAIN * 2 + [5], [[0, 4], [0, 1], [0, 1]])
        for slot in (8, 0, 0):                      # Sitz 0 hat danach Spalte 0 entfernt
            games.draw(np.array([slot]))
        if drawn:
            games.draw(np.array([12]))
        return games
    assert not raises(lambda: game(False).draw(np.array([1])))
    assert not raises(lambda: game(True).play(np.array([12 + 1])))
    missed = [c for c in (0, 4, 8, -1, 13) if not raises(lambda: game(False).draw(np.array([c])))]
    missed += [c for c in (0, 12, 24, -1) if not raises(lambda: game(True).play(np.array([c])))]
    assert not missed, missed
    # Ein Tisch allein verläuft wie zwischen anderen, ein neues Objekt beginnt von vorn
    rounds = make_table_rounds(30, np.random.default_rng(3))
    together = TableGames(rounds)
    slot = rounds.open_slots[:, :, 0]
    for t in range(6):
        together.draw(slot[:, t % 3])
    for g in range(30):
        alone = TableGames(TableRounds(rounds.decks[g:g + 1], rounds.open_slots[g:g + 1]))
        for t in range(6):
            alone.draw(slot[g:g + 1, t % 3])
        assert all((a[g] == b[0]).all() for a, b in zip(snapshot(together), snapshot(alone)))


# ---------------------------------------------------------------- Zugzwang-Eingaben und Netz

def test_pressure_by_hand():
    games = TableGames(make_table_rounds(4, np.random.default_rng(4)))
    assert np.allclose(games.pressure(), [10 / 12, 0])
    hidden = [[2, 7, 5], [2, 7, 5], [2, 7, 5], [6, 0, 12]]
    for g in range(4):
        for p in range(3):
            games.visible[g, p] = [0] * hidden[g][p] + [1 + g % 2] * (12 - hidden[g][p])
    games.player[:] = [0, 1, 2, 0]
    games.finisher[:] = [-1, -1, -1, 1]
    # Sitz 0 sieht 7 und 5, Sitz 1 sieht 2 und 5, Sitz 2 sieht 2 und 7; am Ende 0 und Schluss
    expected = np.array([[5 / 12, 0], [2 / 12, 0], [2 / 12, 0], [0, 1]])
    assert np.allclose(games.pressure(), expected), games.pressure()
    rng = np.random.default_rng(5)
    games.values[:] = rng.integers(-2, 13, games.values.shape)      # Karten sind egal
    assert np.allclose(games.pressure(), expected)


def table_bots(n, seed):
    """Tisch-Netze mit spürbaren Druck-Gewichten, die Hälfte Varianten des Solo-Bots."""
    rng = np.random.default_rng(seed)
    genomes = net.add_pressure(bots(n, seed))
    solo = fit.load_table_bot(SOLO)
    genomes[::2] = solo + rng.normal(0, 0.05, genomes[::2].shape).astype(np.float32)
    genomes[:, 77 * 32:90 * 32] += rng.normal(0, 0.5, (n, 416)).astype(np.float32)
    return genomes


def first_twin(X, legal, best):
    """Erste erlaubte Zeile, die bitgleich mit der gewählten ist."""
    return ((X == X[np.arange(len(X)), best][:, None]).all(2) & legal).argmax(1)


def chooser(genome, inputs=90):
    def choose(X, legal):
        X = X[:, :, :inputs]
        s = net.scores(genome[None], X.reshape(1, -1, inputs)).reshape(legal.shape)
        return first_twin(X, legal, np.where(legal, s, -np.inf).argmax(1))
    return choose


def check_inputs(choosers, rounds):
    """Spielt mit play_table_simple und rechnet jede Zeile jeder Entscheidung mit der
    Referenz nach. Gibt zurück, was dabei vorkam."""
    seen = []

    def watch(choose):
        def inner(X, legal):
            choice = choose(X, legal)
            seen.append((X.copy(), legal.copy(), np.array(choice)))
            return choice
        return inner
    result = fit.play_table_simple([watch(c) for c in choosers], rounds, record=True)
    refs = refs_for(rounds)
    counts = dict.fromkeys(("Zeilen", "Dreier", "entfernt", "Rückstand", "letzte Runde"), 0)
    assert len(seen) == len(result["history"])
    for (X, legal, choice), step in zip(seen, result["history"]):
        draw = step["phase"] == "draw"
        assert X.shape[2] == 102
        for i, g in enumerate(step["games"]):
            ref = refs[g]
            me = ref.player
            assert step["player"] == me and draw == (ref.held is None)
            card = ref.discard if draw else ref.held
            rows, ok = (ref_draw if draw else ref_play)(ref.values[me], ref.visible[me], card)
            assert legal[i].tolist() == ok
            for a, row in enumerate(rows):
                if row is not None:
                    extra = ref.all_table_inputs(a)
                    assert np.allclose(X[i, a, :90], np.append(row, extra), atol=1e-6), (g, a, X[i, a, 77:], extra)
                    counts["Zeilen"] += 1
                    counts["Dreier"] += row[[16, 35, 54, 73]].sum() > ref.visible[me].count(2) / 3 + 0.5
                    counts["entfernt"] += 2 in ref.visible[me]
                    counts["Rückstand"] += extra[2] > 0
                    counts["letzte Runde"] += extra[1]
            assert step["choice"][i] == choice[i]
            (ref.draw if draw else ref.play)(int(choice[i]))
    assert all(r.done for r in refs)
    assert result["score"].tolist() == [r.score() for r in refs]
    return counts


def test_inputs_against_reference():
    """Alle 90 Eingaben jeder Entscheidung folgen allein aus offenen Karten, gezeigter Karte
    und der Zahl verdeckter Karten. Der Verlauf lässt sich in der Referenz nachspielen."""
    rng = np.random.default_rng(7)
    choosers = [chooser(table_bots(1, 6)[0]), lambda X, l: random_bot(X[:, :, :77], l, rng),
                lambda X, l: rule_bot(X[:, :, :77], l)]
    check_inputs(choosers, make_table_rounds(40, np.random.default_rng(6)))
    assert "history" not in fit.play_table_simple(choosers, make_table_rounds(2, rng))


class Recorder(TableGames):
    """Echte Engine, die alle Züge mitschreibt."""
    last = None

    def __init__(self, rounds):
        super().__init__(rounds)
        self.moves = [[] for _ in self.done]
        Recorder.last = self

    def draw(self, choice):
        for g in np.flatnonzero(~self.done):
            self.moves[g].append(int(choice[g]))
        return super().draw(choice)

    def play(self, choice):
        for g in np.flatnonzero(self.need_play):
            self.moves[g].append(100 + int(choice[g]))
        super().play(choice)


def recorded(action):
    original, fit.TableGames = fit.TableGames, Recorder
    try:
        return action(), Recorder.last.moves
    finally:
        fit.TableGames = original


def test_secret_cards_change_nothing():
    """Schneller Weg: andere verdeckte Karten und andere offene Karten der Gegner, gleicher Zug."""
    rounds = make_table_rounds(400, np.random.default_rng(8))
    rng = np.random.default_rng(9)
    decks = rounds.decks.copy()
    for g in range(400):
        keep = set(rounds.open_slots[g, 0].tolist()) | {36, 37}     # Sitz 0 offen, Ablage, nächste
        other = [i for i in range(150) if i not in keep]
        decks[g, other] = rng.permutation(decks[g, other])
    genomes = table_bots(8, 9)
    seats = np.arange(400)[:, None] % 8 * np.ones(3, int)
    _, a = recorded(lambda: fit.play_table(genomes, seats, rounds))
    _, b = recorded(lambda: fit.play_table(genomes, seats, TableRounds(decks, rounds.open_slots)))
    first = [tuple(m[:2]) if m[0] == 12 else (m[0],) for m in a]    # der erste Zug von Sitz 0
    assert first == [tuple(m[:2]) if m[0] == 12 else (m[0],) for m in b]
    assert a != b and len(set(first)) > 5


def test_fast_equals_simple():
    """play_table = play_table_simple, Zug für Zug, mit gemischten Netzen an einem Tisch."""
    rounds = make_table_rounds(100, np.random.default_rng(10))
    genomes = table_bots(12, 10)
    trios = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (0, 2, 4), (6, 6, 8), (10, 0, 10)]
    seats = np.repeat(trios, 100, axis=0)
    many = TableRounds(np.tile(rounds.decks, (7, 1)), np.tile(rounds.open_slots, (7, 1, 1)))
    fast, moves = recorded(lambda: fit.play_table(genomes, seats, many))
    different = []
    for t, trio in enumerate(trios):
        simple, slow = recorded(lambda: fit.play_table_simple([chooser(genomes[i]) for i in trio], rounds))
        part = slice(100 * t, 100 * t + 100)
        different += [(trio, r, next((x, y) for x, y in zip(a, b) if x != y))
                      for r, (a, b) in enumerate(zip(moves[part], slow)) if a != b]
        for key in ("score", "raw", "turns", "finisher"):
            different += [(trio, int(r), key) for r in np.argwhere(fast[key][part] != simple[key])[:, 0]]
    assert not different, f"{len(different)} Abweichungen von 700 Tischen, z.B. {different[:3]}"


def test_net_games_against_reference():
    """Netzspiele ganz ohne den geprüften Code: eigene Engine, Eingaben und Netzrechnung."""
    rounds = make_table_rounds(40, np.random.default_rng(11))
    genomes = table_bots(9, 11)
    seats = np.random.default_rng(12).integers(0, 9, (40, 3))
    result = fit.play_table(genomes, seats, rounds)
    wide = genomes.astype(np.float64)
    ends = set()
    for g, ref in enumerate(refs_for(rounds)):
        while not ref.done:
            me = ref.player
            w = wide[seats[g, me]]
            draw = ref.held is None
            rows, _ = (ref_draw if draw else ref_play)(ref.values[me], ref.visible[me],
                                                       ref.discard if draw else ref.held)
            s = np.full(len(rows), -np.inf)
            for i, row in enumerate(rows):
                if row is not None:
                    h = np.append(row, ref.all_table_inputs(i)) @ w[:2880].reshape(90, 32) + w[2880:2912]
                    s[i] = np.maximum(h, 0) @ w[2912:2944] + w[2944]
            best = int(np.flatnonzero(s >= s.max() - 1e-9 * (1 + abs(s.max())))[0])
            (ref.draw if draw else ref.play)(best)
        ends.add(ref.finisher is None)
        got = [result[k][g].tolist() for k in ("score", "raw", "turns", "finisher")]
        assert got == [ref.score(), ref.raw(), ref.turns,
                       -1 if ref.finisher is None else ref.finisher], (g, got)
    assert ends == {True, False}


def test_add_pressure_plays_like_solo():
    rng = np.random.default_rng(13)
    solo = np.concatenate([bots(8, 13), np.load(SOLO)["genome"][None]])
    table = net.add_pressure(solo)
    assert solo.shape == (9, 2529) and table.shape == (9, 2945) == (9, net.GENOME_DIM_TISCH)
    assert (table[:, :2464] == solo[:, :2464]).all() and (table[:, 2464:2880] == 0).all()
    assert (table[:, 2880:] == solo[:, 2464:]).all()
    # Schneller Weg: bitgleiche Scores bei beliebigem Druck
    values, visible = random_boards(rng, 2000)
    card, who = rng.integers(-2, 13, 2000), rng.integers(0, 9, 2000)
    pressure = np.stack([rng.integers(0, 13, 2000) / 12, rng.integers(0, 2, 2000)], 1).astype(np.float32)
    rivals = rng.integers(-20, 90, 2000).astype(np.float32)
    a, b = net.FastNet(solo), net.FastNet(table)
    assert (a.draw_scores(who, values, visible, card) ==
            b.draw_scores(who, values, visible, card, pressure, rivals)).all()
    assert (a.play_scores(who, values, visible, card) ==
            b.play_scores(who, values, visible, card, pressure, rivals)).all()
    for encode in (encode_draw, encode_play):       # einfacher Weg
        X, legal = encode(values, visible, card)
        others = rng.integers(0, 13, (*X.shape[:2], 11)).astype(np.float32) / 12
        X90 = np.concatenate([X, np.repeat(pressure[:, None], X.shape[1], 1), others], 2)
        for w in range(9):
            mine = who == w
            assert (chooser(solo[w], 77)(X[mine], legal[mine])
                    == chooser(table[w])(X90[mine], legal[mine])).all()
    # Ganze Tische: Netz mit 77 Eingaben gegen das erweiterte Netz
    rounds = make_table_rounds(100, rng)
    for w in (0, 1, 2, 8):
        slow, m1 = recorded(lambda: fit.play_table_simple([chooser(solo[w], 77)] * 3, rounds))
        fast, m2 = recorded(lambda: fit.play_table(table, np.full((100, 3), w), rounds))
        assert m1 == m2 and (slow["score"] == fast["score"]).all(), w
    assert (fit.load_table_bot(SOLO) == table[8]).all()


# ---------------------------------------------------------------- Bewertung

def test_evaluate_against_seats():
    """Kandidat auf Sitz r % 3, Gegner reihum danach; jeder Kandidat unabhängig von den anderen."""
    r = 60
    rounds = make_table_rounds(r, np.random.default_rng(14))
    genomes, pool = table_bots(6, 14), table_bots(4, 15)
    genomes[5] = genomes[1]
    opponents = np.random.default_rng(16).integers(0, 4, (r, 2))
    result = fit.evaluate_against(genomes, pool, opponents, rounds)
    names = ("score", "raw", "won", "finished", "stalemate", "turns")
    assert all(result[k].shape == (6, r) for k in names)
    everyone = np.concatenate([genomes, pool])
    for b in range(6):
        seats = np.zeros((r, 3), int)
        for i in range(r):
            seats[i, i % 3] = b
            seats[i, (i + 1) % 3] = 6 + opponents[i, 0]
            seats[i, (i + 2) % 3] = 6 + opponents[i, 1]
        table = fit.play_table(everyone, seats, rounds)
        for i in range(r):
            me, points = i % 3, table["score"][i].tolist()
            low = min(points)
            expected = {"score": points[me], "raw": table["raw"][i, me], "turns": table["turns"][i, me],
                        "won": 1 / points.count(low) if points[me] == low else 0,
                        "finished": table["finisher"][i] == me, "stalemate": table["finisher"][i] == -1}
            for k in names:
                assert np.isclose(float(result[k][b, i]), float(expected[k])), (b, i, k)
    alone = fit.evaluate_against(genomes[1:2], pool, opponents, rounds)
    for k in names:
        assert (result[k][1] == result[k][5]).all() and (alone[k][0] == result[k][1]).all(), k


def test_evaluate_against_by_hand():
    """Vorgegebene Tischergebnisse: 1 Kandidat, 6 Runden, Sitze 0 1 2 0 1 2."""
    table = {
        "score": np.array([[5, 9, 9], [8, 4, 4], [3, 3, 3], [7, 2, 30], [40, 50, 60], [9, 9, -2]]),
        "raw": np.array([[5, 9, 9], [4, 4, 4], [3, 3, 3], [7, 2, 15], [40, 50, 60], [9, 9, -2]]),
        "turns": np.array([[10, 9, 9], [8, 7, 7], [9, 9, 8], [12, 12, 11], [25, 25, 25], [9, 8, 8]]),
        "finisher": np.array([0, 0, 1, 2, -1, 0])}
    original, fit.play_table = fit.play_table, lambda genomes, seats, rounds: dict(table)
    try:
        result = fit.evaluate_against(np.zeros((1, 2945), np.float32), np.zeros((1, 2945), np.float32),
                                      np.zeros((6, 2), int), make_table_rounds(6, np.random.default_rng(1)))
    finally:
        fit.play_table = original
    assert result["score"].tolist() == [[5, 4, 3, 7, 50, -2]]
    assert result["raw"].tolist() == [[5, 4, 3, 7, 50, -2]]
    assert result["turns"].tolist() == [[10, 7, 8, 12, 25, 8]]
    assert np.allclose(result["won"], [[1, 1 / 2, 1 / 3, 0, 0, 1]])
    assert result["finished"].tolist() == [[True, False, False, False, False, False]]
    assert result["stalemate"].tolist() == [[False, False, False, False, True, False]]
    # (5 + 4 + 3 + 7 + 50 - 2 + 20) / 6 = 14,5
    assert np.allclose(fit.fitness(result), [85.5])


def test_fitness_by_hand():
    result = {"score": np.array([[10, 20], [10, 20], [-4, -6], [-4, -6]]),
              "stalemate": np.array([[False, False], [True, False], [False, False], [True, True]])}
    assert np.allclose(fit.fitness(result), [85, 75, 105, 85])


# ---------------------------------------------------------------- Evolution

@contextlib.contextmanager
def patched(**names):
    """Ersetzt Namen in tisch_evolution für die Dauer des Blocks."""
    old = {k: getattr(evo, k) for k in names}
    for k, v in names.items():
        setattr(evo, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(evo, k, v)


def train(folder, name, generations, seed, workers=1):
    with contextlib.redirect_stdout(io.StringIO()):
        best = evo.train(generations, seed, Path(folder) / name, workers=workers)
    with np.load(Path(folder) / f"{name}.npz") as file:
        saved = {k: file[k] for k in file.files}
    with open(Path(folder) / f"{name}.csv") as file:
        log = [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(file)]
    assert (saved["genome"] == best).all() and len(log) == generations
    return best, saved, log


def small(rounds):
    return TableRounds(rounds.decks[:100], rounds.open_slots[:100])


def test_training_run():
    """Echter Lauf mit gekürzten Prüfrunden: gleicher Seed gleich, Elite unverändert."""
    populations, original = [], evo.evaluate_parallel

    def watch(pool, genomes, *args, **kw):
        result = original(pool, genomes, *args, **kw)
        if len(genomes) == evo.POPULATION:
            populations.append((genomes.copy(), fit.fitness(result), args[-1]))
        return result
    with (tempfile.TemporaryDirectory() as folder,
          patched(evaluate_parallel=watch, TABLE_VALIDATION_ROUNDS=small(evo.TABLE_VALIDATION_ROUNDS),
                  TABLE_TEST_ROUNDS=small(evo.TABLE_TEST_ROUNDS))):
        one = train(folder, "a", 3, 1)
        four = train(folder, "b", 3, 1, workers=4)
        other = train(folder, "c", 2, 2)
    a, b, c = populations[:3], populations[3:6], populations[6:]
    assert (one[0] == four[0]).all() and one[2] == four[2]
    assert all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
    assert (a[1][0] != c[1][0]).any() and one[2] != other[2]
    solo = fit.load_table_bot(SOLO)
    start = a[0][0]
    assert start.shape == (100, 2945) and (start == solo).all(1).sum() == 1     # eine Kopie, 99 mutiert
    # Alles außer der 78. Eingabe und dem Ausblick, beide ungenutzt
    trained = np.r_[0:77 * 32, 78 * 32:80 * 32, 90 * 32:2945]
    assert (np.delete(start, trained, axis=1) == 0).all()
    assert ((start != solo)[:, trained].mean(1) > 0.99).sum() == 99             # auch die Druck-Gewichte
    assert ((start != solo)[:, 78 * 32:80 * 32].mean(1) > 0.9).sum() == 99
    for (old, points, _), (new, _, _) in zip(a, a[1:]):
        assert (new[:5] == old[np.argsort(-points, kind="stable")[:5]]).all(), "Elite verändert"
    assert len({d.tobytes() for x in a for d in x[2].decks})  == 900             # immer neue Runden


def test_selection_and_pool():
    """Mit vorgegebenen Punkten: Auswahl, Gegnerpool und dass Testrunden nichts bewirken."""
    solo = fit.load_table_bot(SOLO)

    def run(test_points):
        rng = np.random.default_rng(17)
        validation, training = [], []

        def fake(genomes, pool, opponents, rounds):
            n = len(genomes)
            stalemate = np.zeros(n, bool)
            if rounds is evo.TABLE_VALIDATION_ROUNDS:
                assert (pool[opponents.ravel()] == solo).all()      # feste Gegner: zwei Solo-Bots
                k = len(validation)
                validation.append(genomes.copy())
                score = np.full(n, 60.0)
                # Generation 0 und später: ohne Strafe wäre jeweils Platz 0 besser
                if k == 1:
                    score[[0, 2]], stalemate[0] = [10, 20], True    # 30 mit Strafe gegen 20: Platz 2
                if k == 2:
                    score[0], stalemate[0] = 5, True                # 25 mit Strafe, reicht nicht
            elif rounds is evo.TABLE_TEST_ROUNDS:
                score = np.full(n, test_points)
            else:
                raw = rng.permutation(n)
                stalemate = raw % 2 == 0                            # ohne Strafe wären 0 bis 4 die besten
                score = raw.astype(float)
                training.append((genomes.copy(), score + 20 * stalemate, pool.copy(), opponents.copy()))
            result = {"score": score, "raw": score, "won": score * 0, "turns": score * 0,
                      "finished": ~stalemate, "stalemate": stalemate}
            return {k: np.repeat(v[:, None], len(opponents), 1) for k, v in result.items()}
        with (tempfile.TemporaryDirectory() as folder,
              patched(evaluate_against=fake, CHECK_EVERY=1, FREEZE_EVERY=2)):
            return *train(folder, "x", 25, 3)[:2], validation, training

    best, saved, validation, training = run(0.0)
    assert (best == validation[1][2]).all()
    assert saved["generation"] == 1 and saved["validation_fitness"] == 80
    best2, _, _, training2 = run(500.0)                             # ganz andere Testpunkte
    assert (best == best2).all() and all((a[0] == b[0]).all() for a, b in zip(training, training2))

    frozen, elite = [], solo[None]
    for generation, (genomes, points, pool, opponents) in enumerate(training):
        expected = [solo, *frozen[-10:], *elite]
        assert {p.tobytes() for p in pool} == {np.asarray(e).tobytes() for e in expected}, generation
        assert opponents.shape == (300, 2) and opponents.min() >= 0 and opponents.max() < len(pool)
        order = np.argsort(points, kind="stable")
        elite = genomes[order[:5]]
        if generation + 1 < len(training):
            new = training[generation + 1][0]
            assert (new[:5] == elite).all()
            if generation < 3:
                parents = {int(((child - genomes) ** 2).sum(1).argmin()) for child in new[5:]}
                assert parents <= set(order[:20].tolist()) and len(parents) >= 15
        if (generation + 1) % 2 == 0:
            frozen.append(elite[0])
    assert len(frozen) == 12


def test_rounds_do_not_overlap():
    def keys(rounds):
        return {d[:114].astype(np.int8).tobytes() for d in rounds.decks}
    test, validation = keys(fit.TABLE_TEST_ROUNDS), keys(evo.TABLE_VALIDATION_ROUNDS)
    assert len(test) == len(validation) == 1000 and not test & validation
    for seed in (0, 1, 778, 20_261_230):
        training = set()

        def fake(genomes, pool, opponents, rounds):
            if rounds is not evo.TABLE_TEST_ROUNDS and rounds is not evo.TABLE_VALIDATION_ROUNDS:
                training.update(keys(rounds))
            zero = np.zeros((len(genomes), len(opponents)))
            return dict.fromkeys(("score", "raw", "won", "turns", "finished", "stalemate"), zero)
        with tempfile.TemporaryDirectory() as folder, patched(evaluate_against=fake):
            train(folder, "x", 40, seed)
        assert len(training) == 12000 and not training & (test | validation), seed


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
