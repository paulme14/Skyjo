"""Prüft engine.py gegen eine einfache Referenz-Engine für ein einzelnes Spiel.
Start: python neustart/test_engine.py"""
import random
import sys
import traceback

import numpy as np

from engine import Rounds, SoloGames, make_rounds

FULL_DECK = sorted([-2] * 5 + [-1] * 10 + [0] * 15 + [v for v in range(1, 13) for _ in range(10)])


class RefGame:
    """Ein Spiel, nur nach PLAN.md und SCHNITTSTELLEN.md geschrieben."""

    def __init__(self, deck, open_slots):
        self.deck = [int(c) for c in deck]
        self.values = self.deck[:12]
        self.visible = [0] * 12
        for slot in open_slots:
            self.visible[int(slot)] = 1
        self.discard = self.deck[12]
        self.pos = 13
        self.turns = 0
        self.done = False
        self.held = None
        self.triples = 0

    def _take(self):
        self.pos += 1
        return self.deck[self.pos - 1]

    def legal_draw(self):
        return [s for s in range(12) if self.visible[s] != 2] + [12]

    def legal_play(self):
        return ([s for s in range(12) if self.visible[s] != 2]
                + [12 + s for s in range(12) if self.visible[s] == 0])

    def draw(self, choice):
        """Gibt True zurück, wenn noch gelegt werden muss."""
        assert choice in self.legal_draw() and not self.done
        if choice == 12:
            self.held = self._take()
            return True
        self._swap(choice, self.discard)
        return False

    def play(self, choice):
        assert choice in self.legal_play() and self.held is not None
        card, self.held = self.held, None
        if choice < 12:
            self._swap(choice, card)
        else:
            self.discard = card
            self.visible[choice - 12] = 1
            self._end_turn()

    def _swap(self, slot, card):
        self.discard = self.values[slot]
        self.values[slot] = card
        self.visible[slot] = 1
        self._end_turn()

    def _end_turn(self):
        for col in range(4):
            trio = [col, col + 4, col + 8]
            if all(self.visible[s] == 1 for s in trio):
                if self.values[trio[0]] == self.values[trio[1]] == self.values[trio[2]]:
                    self.triples += 1
                    for s in trio:
                        self.visible[s] = 2
        self.turns += 1
        self.done = self.revealed() or self.turns >= 25
        if not self.done:
            first = self._take()
            second = self._take()
            self.discard = max(first, second)

    def revealed(self):
        return 0 not in self.visible

    def score(self):
        return sum(v for v, s in zip(self.values, self.visible) if s != 2)


def same(ref, games, g):
    """Vergleicht Spiel g nach einem fertigen Zug mit der Referenz."""
    label = f"Spiel {g}, Zug {ref.turns}"
    assert games.visible[g].tolist() == ref.visible, (label, games.visible[g], ref.visible)
    for s in range(12):             # der Wert entfernter Karten ist nicht festgelegt
        if ref.visible[s] != 2:
            assert games.values[g, s] == ref.values[s], (label, "Slot", s)
    assert games.deck_pos[g] == ref.pos, (label, "Stapel", games.deck_pos[g], ref.pos)
    assert games.discard[g] == ref.discard, (label, "Ablage", games.discard[g], ref.discard)
    assert games.turns[g] == ref.turns, (label, "Züge", games.turns[g], ref.turns)
    assert bool(games.done[g]) == ref.done, (label, "fertig")


def pick(ref, legal, card, style, rnd):
    """0: rein zufällig, 1: sucht Dreier, 2: deckt nie auf (läuft in die 25 Züge)."""
    if style == 1 and card is not None and rnd.random() < 0.9:
        def partners(slot):
            return sum(ref.visible[s] == 1 and ref.values[s] == card
                       for s in (slot % 4, slot % 4 + 4, slot % 4 + 8) if s != slot)
        options = [s for s in legal if s < 12
                   and not (ref.visible[s] == 1 and ref.values[s] == card)]
        best = max(options, key=partners, default=None)
        if best is not None and partners(best) > 0:
            return best
    if style == 2:
        opened = [s for s in legal if s < 12 and ref.visible[s] == 1]
        if opened:
            return rnd.choice(opened)
    return rnd.choice(legal)


def snapshot(games):
    return [np.array(a, copy=True) for a in (games.values, games.visible, games.deck_pos,
                                             games.discard, games.turns, games.done)]


def play_lockstep(rounds, seed):
    """Spielt alle Runden gleichzeitig, vergleicht nach jedem Zug. Gibt Referenzen zurück."""
    rnd = random.Random(seed)
    n = len(rounds.decks)
    games = SoloGames(rounds)
    refs = [RefGame(d, o) for d, o in zip(rounds.decks, rounds.open_slots)]
    for g in range(n):
        same(refs[g], games, g)
    for _ in range(25):
        if all(r.done for r in refs):
            break
        before, was_done = snapshot(games), [r.done for r in refs]
        choice = np.array([rnd.randrange(13) if r.done      # fertige Spiele: egal was
                           else pick(r, r.legal_draw(), r.discard, g % 3, rnd)
                           for g, r in enumerate(refs)])
        need = np.asarray(games.draw(choice)).astype(bool)
        expected = [not r.done and r.draw(int(c)) for r, c in zip(refs, choice)]
        assert need.shape == (n,) and need.tolist() == expected
        if need.any():
            choice = np.array([pick(r, r.legal_play(), r.held, g % 3, rnd) if need[g]
                               else rnd.randrange(24) for g, r in enumerate(refs)])
            games.play(choice)
            for g in np.flatnonzero(need):
                refs[g].play(int(choice[g]))
        for g in range(n):
            same(refs[g], games, g)
        for a, b in zip(before, snapshot(games)):
            assert (a[was_done] == b[was_done]).all(), "fertiges Spiel wurde verändert"
    assert all(r.done for r in refs) and np.all(games.done)
    assert np.asarray(games.scores()).tolist() == [r.score() for r in refs]
    assert np.asarray(games.all_revealed()).astype(bool).tolist() == [r.revealed() for r in refs]
    return refs


def fixed(cards, open_slots):
    """Runde mit vorgegebenem Anfang des Stapels, Rest Einsen."""
    return Rounds(np.array([cards + [1] * (150 - len(cards))]), np.array([open_slots]))


def raises(action):
    try:
        action()
    except Exception:
        return True
    return False


def test_rounds():
    rounds = make_rounds(3000, np.random.default_rng(1))
    assert rounds.decks.shape == (3000, 150) and rounds.open_slots.shape == (3000, 2)
    for deck in rounds.decks:
        assert sorted(deck.tolist()) == FULL_DECK
    first, second = rounds.open_slots.T
    assert (first != second).all() and rounds.open_slots.min() >= 0 and rounds.open_slots.max() <= 11
    # Jeder Slot ist etwa gleich oft offen (erwartet 500, Streuung etwa 20)
    counts = np.bincount(rounds.open_slots.ravel(), minlength=12)
    assert (abs(counts - 500) < 120).all(), counts
    # Gemischt: Mittel an jeder Stelle nahe am Kartenmittel (Streuung etwa 0,07)
    assert (abs(rounds.decks.mean(0) - np.mean(FULL_DECK)) < 0.45).all()
    again = make_rounds(3000, np.random.default_rng(1))
    assert (again.decks == rounds.decks).all() and (again.open_slots == rounds.open_slots).all()
    other = make_rounds(3000, np.random.default_rng(2))
    assert (other.decks != rounds.decks).any(1).all()


def test_start():
    rounds = make_rounds(200, np.random.default_rng(3))
    games = SoloGames(rounds)
    for g in range(200):
        assert games.values[g].tolist() == rounds.decks[g, :12].tolist()
        assert sorted(np.flatnonzero(games.visible[g] == 1)) == sorted(rounds.open_slots[g])
        assert (games.visible[g] == 0).sum() == 10
    assert (games.discard == rounds.decks[:, 12]).all() and (games.deck_pos == 13).all()
    assert (games.turns == 0).all() and not np.any(games.done)
    # Punkte zählen alle Karten, auch die zehn verdeckten
    assert (games.scores() == rounds.decks[:, :12].sum(1)).all()
    assert not np.any(games.all_revealed())


def test_story_by_hand():
    """Ein Spiel mit bekannten Karten, Zug für Zug nachgerechnet."""
    board = [5, 1, 2, 3,
             5, 7, 8, 9,
             12, 0, -2, 4]
    games = SoloGames(fixed(board + [5, 3, 11, 6, 2, 10], [0, 4]))
    assert games.scores()[0] == 54
    # Zug 1: Ablage 5 auf Slot 8 ergibt den Dreier; danach 3 und 11 gezogen, 11 liegt oben
    assert not games.draw(np.array([8]))[0]
    assert games.visible[0].tolist() == [2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]
    assert games.discard[0] == 11 and games.deck_pos[0] == 15 and games.turns[0] == 1
    assert games.scores()[0] == 54 - 22             # 5 + 5 + 12 zählen nicht mehr
    # Zug 2: 6 ziehen, abwerfen, Slot 10 (-2) aufdecken; dann 2 und 10, 10 liegt oben
    assert games.draw(np.array([12]))[0]
    games.play(np.array([12 + 10]))
    assert games.values[0, 10] == -2 and games.visible[0, 10] == 1
    assert games.discard[0] == 10 and games.deck_pos[0] == 18 and games.turns[0] == 2
    assert games.scores()[0] == 32 and not games.done[0] and not games.all_revealed()[0]


def test_reveal_triple_and_early_end():
    """Aufdecken kann den Dreier vollenden; Ende, sobald nichts mehr verdeckt ist."""
    games = SoloGames(fixed([4, 1, 2, 3, 4, 5, 6, 7, 4, 8, 9, 10, 0], [0, 4]))
    games.draw(np.array([12]))
    games.play(np.array([12 + 8]))
    assert games.visible[0, [0, 4, 8]].tolist() == [2, 2, 2] and not games.done[0]
    for slot in (1, 2, 3, 5, 6, 7, 9, 10, 11):
        assert not games.done[0]
        games.draw(np.array([12]))
        games.play(np.array([12 + slot]))
    assert games.done[0] and games.turns[0] == 10 and games.all_revealed()[0]
    assert games.scores()[0] == 1 + 2 + 3 + 5 + 6 + 7 + 8 + 9 + 10
    # Zehn Züge: je eine Karte, dazu neunmal zwei für den Mitspieler
    assert games.deck_pos[0] == 13 + 10 + 18


def test_turn_limit():
    """25 Tauschzüge auf denselben Slot: Ende trotz verdeckter Karten, die mitzählen."""
    rounds = make_rounds(50, np.random.default_rng(4))
    games = SoloGames(rounds)
    slot = rounds.open_slots[:, 0]
    for turn in range(25):
        assert not np.any(games.done) and (games.turns == turn).all()
        games.draw(slot)
    assert np.all(games.done) and (games.turns == 25).all() and not np.any(games.all_revealed())
    assert (games.scores() == games.values.sum(1)).all()
    assert (games.deck_pos <= 88).all()


def test_lockstep():
    for seed in range(4):
        refs = play_lockstep(make_rounds(750, np.random.default_rng(100 + seed)), seed)
    limit = sum(not r.revealed() for r in refs)
    triples = sum(r.triples for r in refs)
    early = sum(r.turns < 25 for r in refs)
    assert min(limit, triples, early) > 50, (limit, triples, early)
    print(f"  3000 Spiele; im letzten Block {triples} Dreier, {early} vor Zug 25 fertig, "
          f"{limit} mit verdeckten Karten beendet")


def test_no_state_leaks():
    """Nach fertigen Spielen beginnt alles von vorn, auch mit denselben Runden."""
    rounds = make_rounds(150, np.random.default_rng(5))
    decks, slots = rounds.decks.copy(), rounds.open_slots.copy()
    first = play_lockstep(rounds, 9)
    assert (rounds.decks == decks).all() and (rounds.open_slots == slots).all(), \
        "Engine verändert die übergebenen Runden"
    fresh = SoloGames(rounds)
    assert not np.any(fresh.done) and (fresh.turns == 0).all() and (fresh.deck_pos == 13).all()
    second = play_lockstep(rounds, 9)
    assert [vars(a) for a in first] == [vars(b) for b in second]
    # Zwei Objekte nebeneinander beeinflussen sich nicht
    a, b = SoloGames(rounds), SoloGames(rounds)
    before = snapshot(b)
    a.draw(np.full(150, 12))
    a.play(np.array([12 + int(np.flatnonzero(a.visible[g] == 0)[0]) for g in range(150)]))
    assert all((x == y).all() for x, y in zip(before, snapshot(b)))


def test_games_are_independent():
    """Ein Spiel verläuft allein genauso wie zwischen anderen."""
    rounds = make_rounds(40, np.random.default_rng(6))
    slot = rounds.open_slots[:, 1]
    together = SoloGames(rounds)
    for _ in range(5):
        together.draw(slot)
    for g in range(40):
        alone = SoloGames(Rounds(rounds.decks[g:g + 1], rounds.open_slots[g:g + 1]))
        for _ in range(5):
            alone.draw(slot[g:g + 1])
        assert all((a[g] == b[0]).all() for a, b in zip(snapshot(together), snapshot(alone)))


def test_illegal_moves():
    # Spalte 0 wird im ersten Zug entfernt, danach sind Slot 1 offen und 2 verdeckt
    def game(drawn):
        games = SoloGames(fixed([5, 1, 2, 3, 5, 7, 8, 9, 5, 0, -2, 4, 5], [0, 4]))
        games.draw(np.array([8]))
        games.draw(np.array([1]))
        if drawn:
            assert games.draw(np.array([12]))[0]
        return games
    assert not raises(lambda: game(False).draw(np.array([1])))
    assert not raises(lambda: game(True).play(np.array([1])))
    assert not raises(lambda: game(True).play(np.array([12 + 2])))
    missed = [f"draw({c})" for c in (0, 4, 8, -1, 13)
              if not raises(lambda: game(False).draw(np.array([c])))]
    missed += [f"play({c})" for c in (0, 8, 12 + 1, 12 + 0, 12 + 8, -1, 24)
               if not raises(lambda: game(True).play(np.array([c])))]
    # Ein einziger verbotener Zug unter lauter erlaubten muss ebenfalls auffallen
    rounds = make_rounds(20, np.random.default_rng(7))
    games = SoloGames(rounds)
    games.draw(np.full(20, 12))
    choice = np.array([12 + int(np.flatnonzero(games.visible[g] == 0)[0]) for g in range(20)])
    choice[13] = 12 + rounds.open_slots[13, 0]
    if not raises(lambda: games.play(choice)):
        missed.append("ein verbotener Zug unter 20")
    # Zweimal ziehen, ohne die gezogene Karte zu spielen
    if not raises(lambda: game(True).draw(np.array([12]))):
        missed.append("draw(12) mit Karte auf der Hand")
    assert not missed, "ohne Fehler durchgelassen: " + ", ".join(missed)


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
