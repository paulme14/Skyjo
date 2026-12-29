"""Runden am Dreiertisch durchspielen und bewerten.

Fitness = 100 - Mittel aus eigenen Punkten und Strafpunkten. 20 Strafpunkte gibt
es für alle drei, wenn nach 25 Zügen niemand beendet hat ("Stillstand").
"""
import numpy as np

from encoding import encode_draw, encode_play, legal_draw, legal_play
from fitness import play_to_end
from net import GENOME_DIM, FastNet, add_pressure, best_legal
from tisch_engine import NOBODY, PLAYERS, TableGames, TableRounds, make_table_rounds

STALEMATE_PENALTY = 20
# Feste Testrunden, nur zum Messen. Nie für Training oder Auswahl benutzen!
TABLE_TEST_ROUNDS = make_table_rounds(1000, np.random.default_rng(20_261_230))


def load_table_bot(path):
    """Lädt ein Genom (2593,). Ein Solo-Bot bekommt die neuen Gewichte mit 0 dazu."""
    genome = np.load(path)["genome"]
    return add_pressure(genome[None])[0] if len(genome) == GENOME_DIM else genome


def _result(games):
    return {"score": games.scores(), "raw": games.raw_scores(), "turns": games.turns,
            "finisher": games.finisher}


def play_table(genomes, seats, rounds):
    """Spielt G Runden, auf Sitz s von Runde g spielt `genomes[seats[g, s]]`.

    Rückgabe: dict mit `score`, `raw`, `turns`, je (G, 3), und `finisher` (G,).
    """
    net = FastNet(genomes)
    seats = np.asarray(seats)

    def decide(net_scores, legal_moves, games, active, card):
        board = games.board(active)
        values, visible = games.values[board], games.visible[board]
        option_scores = net_scores(seats[board], values, visible, card,
                                   games.pressure()[active])
        return best_legal(option_scores, legal_moves(visible))

    games = TableGames(rounds)
    play_to_end(games,
                lambda g, a: decide(net.draw_scores, legal_draw, g, a, g.discard[a]),
                lambda g, a: decide(net.play_scores, legal_play, g, a, g.drawn[a]))
    return _result(games)


def play_table_simple(choosers, rounds, record=False):
    """Wie `play_table`, aber mit drei Funktionen `choose(X, legal)`, eine je Sitz.

    X hat 79 Eingaben: die 77 vom Solospiel und die zwei Zahlen aus `pressure()`.
    Mit `record=True` zusätzlich `history`, eine Liste aller Entscheidungen.
    """
    history = []

    def decide(phase, encode, games, active, card):
        choice = np.zeros(len(active), dtype=np.int64)
        for seat, choose in enumerate(choosers):
            mine = np.flatnonzero(games.player[active] == seat)
            if not len(mine):
                continue
            g = active[mine]
            values, visible = games.values[g, seat], games.visible[g, seat]
            pressure = games.pressure()[g]
            X, legal = encode(values, visible, card[mine])
            extra = np.repeat(pressure[:, None], X.shape[1], axis=1)
            choice[mine] = choose(np.concatenate([X, extra], axis=2), legal)
            if record:
                history.append({"phase": phase, "games": g, "player": seat,
                                "turn": games.turns[g, seat], "values": values,
                                "visible": visible, "card": card[mine], "pressure": pressure,
                                "choice": choice[mine]})
        return choice

    games = TableGames(rounds)
    play_to_end(games,
                lambda g, a: decide("draw", encode_draw, g, a, g.discard[a]),
                lambda g, a: decide("play", encode_play, g, a, g.drawn[a]))
    result = _result(games)
    if record:
        result["history"] = history
    return result


def evaluate_against(genomes, pool, opponents, rounds):
    """Jeder Kandidat spielt dieselben R Runden gegen dieselben Gegner.

    pool (P, 2593): mögliche Gegner, opponents (R, 2): Index im Pool.
    In Runde r sitzt der Kandidat auf Sitz r % 3, `opponents[r, 0]` direkt nach ihm,
    `opponents[r, 1]` danach. Rückgabe für den Kandidaten, je (B, R): `score`, `raw`,
    `won` (Gleichstand anteilig), `finished`, `stalemate`, `turns`.
    """
    b, r = len(genomes), len(rounds.decks)
    table, own_seat = np.arange(r), np.arange(r) % PLAYERS
    seats = np.zeros((b, r, PLAYERS), dtype=np.int64)
    seats[:, table, own_seat] = np.arange(b)[:, None]
    for i in range(PLAYERS - 1):
        seats[:, table, (own_seat + 1 + i) % PLAYERS] = b + np.asarray(opponents)[:, i]
    all_rounds = TableRounds(np.tile(rounds.decks, (b, 1)), np.tile(rounds.open_slots, (b, 1, 1)))
    result = play_table(np.concatenate([genomes, pool]), seats.reshape(-1, PLAYERS), all_rounds)

    lowest = result["score"] == result["score"].min(axis=1, keepdims=True)
    result["won"] = lowest / lowest.sum(axis=1, keepdims=True)
    own = {name: result[name].reshape(b, r, PLAYERS)[:, table, own_seat]
           for name in ("score", "raw", "won", "turns")}
    finisher = result["finisher"].reshape(b, r)
    return own | {"finished": finisher == own_seat, "stalemate": finisher == NOBODY}


def fitness(result):
    """100 - mittlere Punkte samt Strafpunkten über die letzte Achse (die Runden)."""
    return 100 - (result["score"] + STALEMATE_PENALTY * result["stalemate"]).mean(axis=-1)
