"""Verifikation der vektorisierten Engine gegen das Original (SkyjoGame).

Methode: Lockstep-Aequivalenz. Ein VecSkyjo mit n=1 wird auf den exakten
Anfangszustand eines frisch resetteten Original-Spiels gesetzt. Dann werden
beide Engines mit identischen (zufaellig gewaehlten, legalen) Aktionen
gefahren und nach jedem Zug saemtliche Zustaende verglichen: Boards,
Sichtbarkeit, Ablagestapel, Legal-Masken, Rundenende-Logik, Scores.

Zusaetzlich ein Batch-Smoke: 500 Spiele mit Zufallsaktionen rein vektorisiert,
Plausibilitaetschecks auf Completion und Score-Verteilung.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "One_Hot_Two_hidden"))

from engine import VecSkyjo, NUM_PLAYERS, STOCK
from skyjo_engine_for_one_hot import SkyjoGame

MAX_TURNS = 30 * NUM_PLAYERS


def copy_ref_into_vec(ref: SkyjoGame, vec: VecSkyjo):
    """Uebertraegt den Zustand eines frisch resetteten Originalspiels in vec[0].

    Das Original zieht mit deck.pop() vom LISTENENDE — die Verbrauchsreihenfolge
    ist also die umgekehrte Liste. VecSkyjo verbraucht deck[ptr] aufsteigend.
    """
    vec.grid[0] = ref.grid
    vec.visible[0] = ref.visible
    rest = np.array(ref.deck[::-1], dtype=np.int16)
    vec.deck[0, :] = 0
    vec.deck[0, :rest.size] = rest
    vec.deck_ptr[0] = 0
    vec.disc[0, :] = 0
    pile = np.array(ref.discard_pile, dtype=np.int16)
    vec.disc[0, :pile.size] = pile
    vec.disc_ptr[0] = pile.size
    vec.cur[0] = ref.current_player
    vec.held[0] = 0
    vec.source[0] = 0
    vec.round_fin[0] = ref.round_finished
    vec.finisher[0] = ref.finisher_id
    vec.turns_left[0] = ref.turns_left if ref.turns_left > 0 else 0
    vec.done[0] = False
    vec.turns[0] = 0


def compare(ref: SkyjoGame, vec: VecSkyjo, game_no: int, turn: int, where: str):
    ok = True
    if not np.array_equal(vec.grid[0], ref.grid):
        print(f"MISMATCH grid (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    if not np.array_equal(vec.visible[0], ref.visible.astype(vec.visible.dtype)):
        print(f"MISMATCH visible (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    pile = np.array(ref.discard_pile, dtype=np.int16)
    if vec.disc_ptr[0] != pile.size or not np.array_equal(vec.disc[0, :pile.size], pile):
        print(f"MISMATCH discard (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    if int(vec.cur[0]) != ref.current_player:
        print(f"MISMATCH current_player (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    if bool(vec.round_fin[0]) != ref.round_finished:
        print(f"MISMATCH round_finished (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    if int(vec.finisher[0]) != ref.finisher_id:
        print(f"MISMATCH finisher (Spiel {game_no}, Zug {turn}, {where})"); ok = False
    return ok


def lockstep_games(n_games=300, seed=7):
    rng = np.random.default_rng(seed)
    fails = 0
    completions = 0
    for g in range(n_games):
        ref = SkyjoGame()
        ref.reset()
        vec = VecSkyjo(1)
        copy_ref_into_vec(ref, vec)

        done = False
        turn = 0
        while not done and turn < MAX_TURNS:
            # Phase 1: ziehen
            a1 = int(rng.integers(0, 2))
            ref.step(a1)
            vec.step_draw(np.array([a1]))
            if int(vec.held[0]) != ref.held_card:
                print(f"MISMATCH held (Spiel {g}, Zug {turn})"); fails += 1; break
            # Legal-Masken vergleichen (Original: 26er-Vektor, Offsets 2-25)
            m_ref = ref.get_legal_mask()[2:]
            m_vec = vec.legal_play_mask()[0]
            if not np.array_equal(m_ref.astype(np.int8), m_vec):
                print(f"MISMATCH legal mask (Spiel {g}, Zug {turn})"); fails += 1; break
            # Phase 2: zufaellige legale Aktion in beiden Engines
            legal = np.where(m_vec == 1)[0]
            a2 = int(rng.choice(legal))
            _, done = ref.step(a2)
            vec.step_play(np.array([a2]))
            if not compare(ref, vec, g, turn, "nach Play"):
                fails += 1
                break
            if bool(vec.done[0]) != done:
                print(f"MISMATCH done (Spiel {g}, Zug {turn})"); fails += 1; break
            turn += 1
        else:
            if done:
                completions += 1
                s_ref = np.array(ref.get_score(), dtype=np.float64)
                s_vec = vec.scores()[0]
                if not np.allclose(s_ref, s_vec):
                    print(f"MISMATCH scores (Spiel {g}): ref={s_ref}, vec={s_vec}")
                    fails += 1
            continue
    print(f"Lockstep: {n_games} Spiele, {completions} natuerlich beendet, {fails} Fehler")
    return fails


def batch_smoke(n_games=500, seed=11):
    rng = np.random.default_rng(seed)
    eng = VecSkyjo(n_games, rng)
    eng.reset()
    acts = np.zeros(n_games, dtype=np.int64)
    while True:
        act = ~eng.done & (eng.turns < MAX_TURNS)
        idx = np.where(act)[0]
        if idx.size == 0:
            break
        acts[idx] = rng.integers(0, 2, size=idx.size)
        eng.step_draw(acts, act)
        mask = eng.legal_play_mask(act)
        r = rng.random((n_games, 24)) * mask
        acts[idx] = np.argmax(r[idx], axis=1)
        eng.step_play(acts, act)
    forced = (~eng.done).sum()
    eng.force_finish()
    s = eng.scores()
    print(f"Batch-Smoke: {n_games} Spiele, {n_games - forced} beendet ({forced} forced), "
          f"Score-Mittel {s.mean():.1f}, Min {s.min():.0f}, Max {s.max():.0f}")
    assert s.min() >= -60 and s.max() <= 300, "Scores ausserhalb plausibler Grenzen"
    return 0


if __name__ == "__main__":
    f1 = lockstep_games()
    f2 = batch_smoke()
    if f1 == 0 and f2 == 0:
        print("VERIFIKATION OK — Engines verhalten sich identisch.")
    else:
        print("VERIFIKATION FEHLGESCHLAGEN")
        sys.exit(1)
