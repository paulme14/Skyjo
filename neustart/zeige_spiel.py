"""Zeigt eine Testrunde eines gespeicherten Bots Zug für Zug.

    python neustart/zeige_spiel.py --runde 5

Verdeckte Karten erscheinen als ?, entfernte als -.
"""
import argparse
from pathlib import Path

import numpy as np

from encoding import DRAW_DECK, NUM_COLS, NUM_SLOTS
from engine import MAX_TURNS, Rounds, SoloGames
from fitness import GOAL_SCORE, TEST_ROUNDS, goal_rate, play_games
from net import best_legal, scores

STANDARD_BOT = Path(__file__).parent / "bots_trainiert" / "bester_bot.npz"


def board_text(values, visible):
    """Das Board als drei Zeilen mit je vier Karten."""
    cards = [{0: "?", 1: str(v), 2: "-"}[int(s)] for v, s in zip(values, visible)]
    return "\n".join("    " + " ".join(f"{c:>3}" for c in cards[i:i + NUM_COLS])
                     for i in range(0, NUM_SLOTS, NUM_COLS))


def place(slot):
    return f"Reihe {slot // NUM_COLS + 1}, Spalte {slot % NUM_COLS + 1}"


def swap_text(card, slot, values, visible):
    """Beschreibt einen Tausch. Die alte Karte wird dabei sichtbar."""
    old = "verdeckte Karte, es war eine" if visible[slot] == 0 else "offene"
    return f"legt die {card} auf {place(slot)} (ersetzt {old} {values[slot]})"


def move_text(phase, card, choice, values, visible, who="Bot"):
    """Beschreibt eine Entscheidung in einem Satz."""
    if choice == DRAW_DECK and phase == "draw":
        return f"Ablage ist {card}, {who} zieht lieber vom Stapel."
    if choice < NUM_SLOTS:
        start = "nimmt die Ablage und" if phase == "draw" else f"zieht eine {card} und"
        return f"{who} {start} {swap_text(card, choice, values, visible)}."
    slot = choice - NUM_SLOTS
    return f"{who} zieht eine {card}, wirft sie ab und deckt {place(slot)} auf: {values[slot]}."


def net_bot(genome):
    """Macht aus einem Genom eine Funktion `choose(X, legal)`."""
    def choose(X, legal):
        return best_legal(scores(genome[None], X.reshape(1, -1, X.shape[-1])).reshape(legal.shape),
                          legal)
    return choose


def show(genome, number):
    """Spielt Testrunde `number` und druckt sie."""
    rounds = Rounds(*(part[number:number + 1] for part in TEST_ROUNDS))
    result = play_games(net_bot(genome), rounds, record=True)
    games = SoloGames(rounds)       # dieselben Züge noch einmal, um die Boards zu zeigen
    print(f"Testrunde {number}\n\nStart")
    print(board_text(games.values[0], games.visible[0]))
    for step in result["history"]:
        choice = step["choice"]
        if step["phase"] == "draw":
            print(f"\nZug {step['turn'][0] + 1} von höchstens {MAX_TURNS}")
        print("  " + move_text(step["phase"], step["card"][0], choice[0],
                               step["values"][0], step["visible"][0]))
        removed = (games.visible == 2).sum()
        turn_open = games.draw(choice)[0] if step["phase"] == "draw" else games.play(choice)
        if (games.visible == 2).sum() > removed:
            print("  Drei gleiche: Die Spalte wird entfernt.")
        if not turn_open:
            print(board_text(games.values[0], games.visible[0]))

    hidden = np.flatnonzero(games.visible[0] == 0)
    print(f"\nEnde nach {result['turns'][0]} Zügen")
    if len(hidden):
        cards = ", ".join(str(v) for v in games.values[0, hidden])
        print(f"Noch verdeckt (zählen mit): {cards}")
    print(f"Endpunkte: {result['score'][0]}")
    print(f"Ziel erreicht (alles aufgedeckt und unter {GOAL_SCORE} Punkten): "
          f"{'ja' if goal_rate(result) else 'nein'}")


def read_arguments(description):
    """Liest --bot und --runde von der Kommandozeile."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--bot", default=STANDARD_BOT, help="gespeicherter Bot (.npz)")
    parser.add_argument("--runde", type=int, default=0, help="Testrunde 0 bis 999")
    args = parser.parse_args()
    if not 0 <= args.runde < len(TEST_ROUNDS.decks):
        parser.error("--runde muss zwischen 0 und 999 liegen")
    return args


def main():
    args = read_arguments("Zeigt eine Testrunde Zug für Zug.")
    show(np.load(args.bot)["genome"], args.runde)


if __name__ == "__main__":
    main()
