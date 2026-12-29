"""Zeigt eine Testrunde am Dreiertisch Zug für Zug, drei Mal derselbe Bot.

    python neustart/zeige_tisch.py --runde 5

Verdeckte Karten erscheinen als ?, entfernte als -.
"""
from tisch_engine import NOBODY, PLAYERS, TableGames, TableRounds
from tisch_fitness import TABLE_TEST_ROUNDS, load_table_bot, play_table_simple
from zeige_spiel import board_text, move_text, net_bot, read_arguments


def table_text(games):
    """Die drei Boards nebeneinander."""
    boards = [board_text(v, s).splitlines() for v, s in zip(games.values[0], games.visible[0])]
    title = "".join(f"    {f'Sitz {seat}':<15}" for seat in range(PLAYERS))
    return "\n".join([title] + ["".join(lines) for lines in zip(*boards)])


def show(genome, number):
    """Spielt Testrunde `number` und druckt sie."""
    rounds = TableRounds(*(part[number:number + 1] for part in TABLE_TEST_ROUNDS))
    result = play_table_simple([net_bot(genome)] * PLAYERS, rounds, record=True)
    games = TableGames(rounds)      # dieselben Züge noch einmal, um die Boards zu zeigen
    print(f"Testrunde {number} am Dreiertisch\n\nStart")
    print(table_text(games))
    for step in result["history"]:
        seat, choice = step["player"], step["choice"]
        if step["phase"] == "draw":
            last = ", letzte Runde" if games.finisher[0] != NOBODY else ""
            print(f"\nSitz {seat}, Zug {step['turn'][0] + 1}{last}")
        print("  " + move_text(step["phase"], step["card"][0], choice[0], step["values"][0],
                               step["visible"][0], who=f"Sitz {seat}"))
        removed, finisher = (games.visible == 2).sum(), games.finisher[0]
        turn_open = games.draw(choice)[0] if step["phase"] == "draw" else games.play(choice)
        if games.done[0]:
            print("  Die Runde ist vorbei, alle Karten werden aufgedeckt.")
        if (games.visible == 2).sum() > removed:
            print("  Drei gleiche: Die Spalte wird entfernt.")
        if games.finisher[0] != finisher:
            print(f"  Sitz {seat} hat alles aufgedeckt und beendet. Die anderen haben noch einen Zug.")
        if not turn_open:
            print(table_text(games))

    score, raw, finisher = result["score"][0], result["raw"][0], result["finisher"][0]
    print("\nEnde: " + ("Stillstand, niemand hat beendet." if finisher == NOBODY
                        else f"Sitz {finisher} hat beendet."))
    for seat in range(PLAYERS):
        doubled = f" (verdoppelt, vorher {raw[seat]})" if score[seat] != raw[seat] else ""
        winner = "  <- wenigste Punkte" if score[seat] == score.min() else ""
        print(f"Sitz {seat}: {score[seat]} Punkte{doubled}{winner}")


def main():
    args = read_arguments("Zeigt eine Testrunde am Dreiertisch Zug für Zug.")
    show(load_table_bot(args.bot), args.runde)


if __name__ == "__main__":
    main()
