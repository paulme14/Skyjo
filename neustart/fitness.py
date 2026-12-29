"""Spiele durchspielen und bewerten.

Fitness = 100 - Mittel aus Spielpunkten und Strafpunkten, nach oben nicht begrenzt.
Strafpunkte gibt es einmal pro Runde, wenn am Ende noch etwas verdeckt ist.
"""
import numpy as np

from encoding import encode_draw, encode_play, legal_draw, legal_play
from engine import Rounds, SoloGames, make_rounds
from net import FastNet, best_legal

GOAL_SCORE = 20
HIDDEN_PENALTY = 20     # Strafpunkte pro Runde, egal wie viele Karten verdeckt sind
# Feste Testrunden, nur zum Messen. Nie für Training oder Auswahl benutzen!
TEST_ROUNDS = make_rounds(1000, np.random.default_rng(20_261_229))


def play_to_end(games, choose_draw, choose_play):
    """Spielt alle Spiele zu Ende. Die Funktionen bekommen (games, laufende Spiele)."""
    choice = np.zeros(len(games.done), dtype=np.int64)
    while not games.done.all():
        active = np.flatnonzero(~games.done)
        choice[active] = choose_draw(games, active)
        active = np.flatnonzero(games.draw(choice))
        if len(active):
            choice[active] = choose_play(games, active)
            games.play(choice)


def _run(rounds, choose_draw, choose_play):
    """Spielt alle Runden solo zu Ende und liest das Ergebnis ab."""
    games = SoloGames(rounds)
    play_to_end(games, choose_draw, choose_play)
    return {"score": games.scores(), "revealed": games.all_revealed(), "turns": games.turns}


def play_games(choose, rounds, record=False):
    """Spielt alle Runden mit `choose(X, legal) -> Index je Spiel`.

    `choose` bekommt nur die noch laufenden Spiele. Rückgabe: dict mit `score`,
    `revealed`, `turns`, je (G,). Mit `record=True` zusätzlich `history`: eine
    Liste aller Entscheidungen zum Nachlesen eines Spiels.
    """
    history = []

    def decide(phase, encode, games, active, card):
        values, visible = games.values[active], games.visible[active]
        choice = np.asarray(choose(*encode(values, visible, card)))
        if record:
            history.append({"phase": phase, "games": active, "turn": games.turns[active],
                            "values": values, "visible": visible, "card": card,
                            "choice": choice.copy()})
        return choice

    result = _run(rounds,
                  lambda g, a: decide("draw", encode_draw, g, a, g.discard[a]),
                  lambda g, a: decide("play", encode_play, g, a, g.drawn[a]))
    if record:
        result["history"] = history
    return result


def evaluate(genomes, rounds):
    """Jeder Bot spielt dieselben Runden. dict mit `score`, `revealed`, `turns`, je (B, R)."""
    b, r = len(genomes), len(rounds.decks)
    net = FastNet(genomes)
    bots = np.repeat(np.arange(b), r)
    all_rounds = Rounds(np.tile(rounds.decks, (b, 1)), np.tile(rounds.open_slots, (b, 1)))

    def choose_draw(games, a):
        visible = games.visible[a]
        return best_legal(net.draw_scores(bots[a], games.values[a], visible, games.discard[a]),
                          legal_draw(visible))

    def choose_play(games, a):
        visible = games.visible[a]
        return best_legal(net.play_scores(bots[a], games.values[a], visible, games.drawn[a]),
                          legal_play(visible))

    result = _run(all_rounds, choose_draw, choose_play)
    return {name: x.reshape(b, r) for name, x in result.items()}


def fitness(result):
    """100 - mittlere Punkte samt Strafpunkten über die letzte Achse (die Runden)."""
    return 100 - (result["score"] + HIDDEN_PENALTY * ~result["revealed"]).mean(axis=-1)


def goal_rate(result):
    """Anteil der Runden, die komplett aufgedeckt sind und unter 20 Punkten liegen."""
    return (result["revealed"] & (result["score"] < GOAL_SCORE)).mean(axis=-1)
