"""Prüft das Encoding gegen die Engine. Start: python neustart/test_encoding.py"""
import copy
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "One_Hot_Two_hidden"))
from skyjo_engine_for_one_hot import SkyjoGame  # noqa: E402

from encoding import (DRAW_DECK, HIDDEN, REMOVED, REVEALING,  # noqa: E402
                      encode_board, encode_draw, encode_play)


def own(game, p):
    return game.grid[p][None].copy(), game.visible[p][None].copy()


def test_example():
    """Paar 5 in Spalte 0, dazu eine verdeckte Karte. Handkarte 5 vom Deck."""
    values = np.array([[5, 1, 2, 3, 5, 7, 7, 7, 9, 7, 7, 7]])
    visible = np.array([[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    before = encode_board(values, visible)[0, 0]
    assert before[5 + 2] == 2 and before[HIDDEN] == 1 and before.sum() == 3
    boards, _, legal = encode_play(values, visible, [5], [1])
    assert boards[0, 8, 0, REMOVED] == 3                    # Dreier verschwindet
    reveal = boards[0, 12 + 8, 0]
    assert reveal[5 + 2] == 2 and reveal[REVEALING] == 1 and reveal[HIDDEN] == 0
    assert legal[0, 12 + 8] and not legal[0, 12 + 0]        # offene Karte nicht aufdeckbar


def test_symmetry_and_secrecy():
    rng = np.random.default_rng(1)
    values = rng.integers(-2, 13, (500, 12))
    visible = rng.integers(0, 2, (500, 12))
    base = encode_board(values, visible)
    # Karten innerhalb der Spalten vertauschen ändert nichts
    rows = np.array([8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7])
    assert (encode_board(values[:, rows], visible[:, rows]) == base).all()
    # Verdeckte Werte ändern nichts, in keiner Phase
    other = np.where(visible == 0, rng.integers(-2, 13, (500, 12)), values)
    card = rng.integers(-2, 13, 500)
    for a, b in ((encode_draw(values, visible, card), encode_draw(other, visible, card)),
                 (encode_play(values, visible, card, np.ones(500)),
                  encode_play(other, visible, card, np.ones(500)))):
        assert all((x == y).all() for x, y in zip(a, b))


def test_against_engine(n_games=100, max_turns=300):
    """Jede erlaubte Aktion wird auf einer Kopie der Engine wirklich ausgeführt."""
    random.seed(7)
    checked = triples = finished = 0
    for _ in range(n_games):
        game = SkyjoGame()          # neue Instanz, da reset() nicht alles zurücksetzt
        game.reset()
        for _ in range(max_turns):
            p = game.current_player
            values, visible = own(game, p)
            draw_boards, unknown, draw_legal = encode_draw(values, visible, [game.discard_pile[-1]])
            assert unknown[0].tolist() == [0] * 12 + [1] and draw_legal[0, DRAW_DECK]
            assert (draw_boards[0, DRAW_DECK] == encode_board(values, visible)[0]).all()
            draw = random.randrange(2)
            game.step(draw)
            boards, _, legal = encode_play(values, visible, [game.held_card], [draw == 1])
            assert (legal[0] == (game.get_legal_mask()[2:] == 1)).all()
            if draw == 0:           # Phase 1 sieht dieselben Ergebnisse wie Phase 2
                assert (draw_boards[0, :12] == boards[0, :12]).all()
                assert (draw_legal[0, :12] == legal[0, :12]).all()
            options = np.flatnonzero(legal[0])
            for a in options:
                sim = copy.deepcopy(game)
                sim._check_round_end = lambda: False    # sonst deckt das Rundenende alles auf
                sim.step(a)
                real = encode_board(*own(sim, p))[0]
                expected = boards[0, a].copy()
                if a >= 12:         # aufgedeckte Karte nachtragen
                    col, value = a % 4, game.grid[p, a - 12]
                    expected[col, REVEALING] -= 1
                    expected[col, value + 2] += 1
                    if expected[col, value + 2] == 3:
                        expected[col] = 0
                        expected[col, REMOVED] = 3
                assert (real == expected).all(), (a, real, expected)
                triples += (real[:, REMOVED].sum() > (visible == 2).sum())
                checked += 1
            _, done = game.step(random.choice(options))
            if done:
                finished += 1
                break
    assert triples > 0 and finished > 0
    print(f"  {checked} Aktionen geprüft, davon {triples} mit Dreier, "
          f"{finished}/{n_games} Spiele beendet")


if __name__ == "__main__":
    for test in (test_example, test_symmetry_and_secrecy, test_against_engine):
        test()
        print(f"OK {test.__name__}")
