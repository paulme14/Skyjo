"""fable_5 Training: Evolution Strategies (NES-Stil) mit deterministischer Policy.

Der zentrale Unterschied zum One-Hot-Ansatz: Exploration findet im PARAMETERRAUM
statt, nicht im Aktionsraum. Jedes gespielte Spiel ist rein greedy (argmax).

Warum: Im One-Hot-Projekt zeigte sich, dass epsilon-greedy Training das
entscheidende Signal maskiert — solange epsilon > 0, beenden Zufallszuege die
Spiele und Staller/Completer bekommen dieselbe Fitness; faehrt man epsilon auf 0,
kollabiert das Training (zweifach empirisch belegt). ES loest das strukturell:
Kandidaten sind Parameter-Perturbationen theta + sigma*eps, jeder Kandidat spielt
deterministisch, die Fitness misst also EXAKT das spaeter deployte Verhalten.
Staller werden ab Generation 0 direkt bestraft (Timeout -> Forced Completion ->
Score-Malus), Completer direkt belohnt. Kein Phasen-Curriculum, kein Refresh,
kein Epsilon-Schedule noetig — eine einzige Fitness von Anfang bis Ende.

Aufbau pro Generation:
  1. k antithetische Paare ziehen: theta + sigma*eps_i und theta - sigma*eps_i
  2. Jeder Kandidat spielt m Spiele auf einem zufaelligen Sitz gegen zwei Kopien
     der aktuellen Center-Policy (Self-Play-Anker; Gegner verbessern sich mit)
  3. Fitness je Spiel: mittlerer Gegner-Score - eigener Score - Strafe bei Timeout
  4. Rank-Shaping (zentrierte Raenge), Gradientenschaetzer, Adam-Update auf theta

Alle Spiele einer Generation laufen gleichzeitig in der vektorisierten Engine.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import VecSkyjo, NUM_PLAYERS
from policy import (PARAM_DIM, init_params, stack_views, forward_multi,
                    encode, greedy_draw, greedy_play)

# --------------------------------------------------------------- Hyperparameter
K_PAIRS = 48                 # antithetische Paare -> 96 Kandidaten pro Generation
GAMES_PER_CANDIDATE = 6      # Spiele je Kandidat -> 576 Spiele pro Generation
SIGMA = 0.05                 # Staerke der Parameter-Perturbation
LR = 0.03                    # Adam-Lernrate
WEIGHT_DECAY = 0.001         # leichte L2-Regularisierung des Centers
MAX_TURNS_PER_PLAYER = 30    # Turn-Limit wie im One-Hot-Projekt
# ITER 3: brachialer Completion-Druck raus (FORCED_PENALTY / FULL_BOARD_BONUS = 0), der
# in iter2 den Score kostete und den Margin oszillieren liess. ABER ein MODERATER
# OWN_CARDS_BONUS bleibt: reine opp-own-Fitness gibt kein Kaltstart-Signal, weil bei Timeout
# die verdeckten Karten ZUFAELLIG aufgedeckt werden und den Board-Score dominieren — die
# Entscheidungen des Netzes zaehlen nur, wenn es genug eigene Karten kontrolliert. Der Bonus
# ist klein genug (~1.5), dass das Netz bevorzugt NIEDRIGE Karten aufdeckt (hohe lieber
# wegtauschen), statt um jeden Preis zu beenden.
FORCED_PENALTY = 0.0
OWN_CARDS_BONUS = 1.5
FULL_BOARD_BONUS = 0.0

# ITER 2: Gegner-Pool gegen Self-Play-Overfitting. Kandidaten spielen nicht mehr nur
# gegen das aktuelle Center, sondern gegen eine Mischung aus Center, frueheren
# Snapshots und frischen Zufallsnetzen -> erzwingt robustes Spiel statt Kollusion.
POOL_HISTORY = 4             # Anzahl behaltener Center-Snapshots
POOL_RANDOM = 2              # frische Zufallsgegner pro Generation
SNAPSHOT_EVERY = 12          # alle N Gens aktuelles Center in die History aufnehmen

EVAL_EVERY = 10              # alle N Gens Evaluation (Self-Play + vs. Zufall) + Checkpoint
EVAL_GAMES = 300

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
CKPT_LATEST = os.path.join(CKPT_DIR, "center_latest.npz")
CKPT_BEST = os.path.join(CKPT_DIR, "center_best.npz")
TRACKING = os.path.join(CKPT_DIR, "tracking.npz")


# ------------------------------------------------------------------- Rollouts
def rollout(P_all, seat_rows, focus_seat, rng):
    """Spielt N Spiele parallel, jeder Sitz mit einer beliebigen P_all-Zeile.

    seat_rows: (N, 3) P_all-Zeile je Sitz und Spiel. focus_seat: (N,) Sitz, fuer
    den own_cards gemessen wird. Rueckgabe: scores (N,3), forced (N,),
    own_cards (N,) — own_cards VOR dem Zwangsaufdecken (sonst immer 12).
    """
    N = seat_rows.shape[0]
    views = stack_views(P_all)
    eng = VecSkyjo(N, rng)
    eng.reset()
    cap = MAX_TURNS_PER_PLAYER * NUM_PLAYERS
    acts = np.zeros(N, dtype=np.int64)
    while True:
        act = ~eng.done & (eng.turns < cap)
        idx = np.where(act)[0]
        if idx.size == 0:
            break
        cidx = seat_rows[idx, eng.cur[idx]]
        X = encode(eng, idx, 1)
        acts[idx] = greedy_draw(forward_multi(views, cidx, X))
        eng.step_draw(acts, act)
        X = encode(eng, idx, 2)
        logits = forward_multi(views, cidx, X)
        mask = eng.legal_play_mask(act)[idx]
        acts[idx] = greedy_play(logits, mask)
        eng.step_play(acts, act)
    forced = ~eng.done
    own_cards = eng.cards_opened()[np.arange(N), focus_seat]
    eng.force_finish()
    return eng.scores(), forced, own_cards


def evaluate(theta, n_games, rng):
    """Zwei Evaluationen der Center-Policy, rein greedy:
    self   — alle drei Sitze dieselbe Policy
    random — Fokus-Policy (Sitz 0) gegen zwei frische Zufallsnetze
    Rueckgabe: (self_compl, self_score, rnd_compl, rnd_margin) wobei margin =
    Gegner-Score - eigener Score (hoeher = besser).
    """
    # Self-Play
    seat_rows = np.zeros((n_games, 3), dtype=np.int64)
    s, f, _ = rollout(theta[None, :], seat_rows, np.zeros(n_games, np.int64), rng)
    self_compl = 1.0 - f.mean()
    self_score = s.mean()
    # vs. Zufall
    P = np.vstack([theta[None, :], init_params(rng)[None, :], init_params(rng)[None, :]])
    seat_rows = np.zeros((n_games, 3), dtype=np.int64)
    seat_rows[:, 1] = 1
    seat_rows[:, 2] = 2
    s, f, _ = rollout(P, seat_rows, np.zeros(n_games, np.int64), rng)
    rnd_compl = 1.0 - f.mean()
    rnd_margin = s[:, 1:].mean(axis=1).mean() - s[:, 0].mean()
    return self_compl, self_score, rnd_compl, rnd_margin


def centered_ranks(x: np.ndarray) -> np.ndarray:
    """Rank-Shaping: Fitness -> zentrierte Raenge in [-0.5, 0.5]."""
    ranks = np.empty_like(x, dtype=np.float64)
    ranks[np.argsort(x)] = np.arange(x.size)
    return ranks / (x.size - 1) - 0.5


# ------------------------------------------------------------------- Training
def train(generations=100, resume=True, seed=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)

    gen_start = 0
    best_score = -np.inf
    if resume and os.path.exists(CKPT_LATEST):
        data = np.load(CKPT_LATEST)
        theta = data["theta"]
        gen_start = int(data["gen"]) + 1
        best_score = float(data["best_score"])
        print(f"Resume ab Generation {gen_start} (best_eval={best_score:.1f})")
    else:
        theta = init_params(rng)
        print(f"Frischer Start: {PARAM_DIM} Parameter")

    # Adam-Zustand
    m_adam = np.zeros(PARAM_DIM)
    v_adam = np.zeros(PARAM_DIM)
    t_adam = 0

    # ITER 2: Gegner-History (Center-Snapshots), anfangs mit Zufallsnetzen geseedet,
    # damit schon fruehe Generationen Gegner-Diversitaet sehen.
    history = [init_params(rng) for _ in range(POOL_HISTORY)]

    n_cand = 2 * K_PAIRS
    track = {"fit_mean": [], "fit_max": [], "completion": [],
             "own_score": [], "own_cards": [], "rnd_completion": [], "rnd_margin": []}

    for gen in range(gen_start, gen_start + generations):
        t0 = time.time()
        # Antithetische Perturbationen
        eps = rng.standard_normal((K_PAIRS, PARAM_DIM))
        E = np.vstack([eps, -eps])                       # (n_cand, dim)

        # Gegner-Pool dieser Generation: aktuelles Center + History + frische Zufallsnetze
        opponents = [theta] + history + [init_params(rng) for _ in range(POOL_RANDOM)]
        n_opp = len(opponents)
        # P_all = [Kandidaten ..., Gegner ...]
        P_all = np.vstack([theta[None, :] + SIGMA * E, np.array(opponents)])
        opp_rows = np.arange(n_cand, n_cand + n_opp)

        # Sitzbelegung je Spiel: Kandidat auf focus_seat, andere zwei Sitze aus dem Pool
        cand_of_game = np.repeat(np.arange(n_cand), GAMES_PER_CANDIDATE)
        N = cand_of_game.size
        focus_seat = rng.integers(0, NUM_PLAYERS, size=N)
        seat_rows = rng.choice(opp_rows, size=(N, NUM_PLAYERS))
        seat_rows[np.arange(N), focus_seat] = cand_of_game
        scores, forced, own_cards = rollout(P_all, seat_rows, focus_seat, rng)

        # Fitness je Spiel aus Kandidatensicht, dann Mittel je Kandidat.
        # ITER 3: reine Score-Differenz (opp - own). Die Zusatzterme sind auf 0 gesetzt
        # (siehe Hyperparameter) und bleiben nur der Nachvollziehbarkeit halber im Ausdruck.
        own = scores[np.arange(N), focus_seat]
        opp = (scores.sum(axis=1) - own) / (NUM_PLAYERS - 1)
        fit_game = (opp - own
                    - FORCED_PENALTY * forced
                    + OWN_CARDS_BONUS * own_cards
                    + FULL_BOARD_BONUS * (own_cards >= 12))
        fit = fit_game.reshape(n_cand, GAMES_PER_CANDIDATE).mean(axis=1)

        # NES-Update: Rank-Shaping -> Gradientenschaetzer -> Adam (Aufstieg)
        util = centered_ranks(fit)
        grad = E.T @ util / (n_cand * SIGMA) - WEIGHT_DECAY * theta
        t_adam += 1
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * grad ** 2
        m_hat = m_adam / (1 - 0.9 ** t_adam)
        v_hat = v_adam / (1 - 0.999 ** t_adam)
        theta = theta + LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # ITER 2: aktuelles Center periodisch in die Gegner-History aufnehmen
        if (gen + 1) % SNAPSHOT_EVERY == 0:
            history.append(theta.copy())
            history = history[-POOL_HISTORY:]

        completion = 1.0 - forced.mean()
        track["fit_mean"].append(fit.mean())
        track["fit_max"].append(fit.max())
        track["completion"].append(completion)
        track["own_score"].append(own[~forced].mean() if (~forced).any() else float("nan"))
        track["own_cards"].append(own_cards.mean())
        print(f"Gen {gen}: fit {fit.mean():7.1f} (max {fit.max():7.1f}), "
              f"completion {100*completion:5.1f}%, own cards {own_cards.mean():4.1f}/12, "
              f"{time.time()-t0:4.1f}s", flush=True)

        # Periodische Evaluation (Self-Play + vs. Zufall) + Checkpoints.
        # Best-Modell nach vs-Zufall-Margin (echtes Ziel: Gegner schlagen + generalisieren).
        if (gen + 1) % EVAL_EVERY == 0 or gen == gen_start + generations - 1:
            self_compl, self_score, rnd_compl, rnd_margin = evaluate(theta, EVAL_GAMES, rng)
            track["rnd_completion"].append(rnd_compl)
            track["rnd_margin"].append(rnd_margin)
            ev_scalar = rnd_margin + 0.1 * rnd_compl * 100
            print(f"  EVAL Gen {gen}: self {100*self_compl:4.0f}% | "
                  f"vs-random completion {100*rnd_compl:4.0f}%, margin {rnd_margin:+6.1f}",
                  flush=True)
            if ev_scalar > best_score:
                best_score = ev_scalar
                np.savez(CKPT_BEST, theta=theta, gen=gen, best_score=best_score,
                         self_completion=self_compl, rnd_completion=rnd_compl, rnd_margin=rnd_margin)
                print(f"  Neues bestes Modell gespeichert (margin {rnd_margin:+.1f})", flush=True)
            np.savez(CKPT_LATEST, theta=theta, gen=gen, best_score=best_score)
            _save_tracking(track, gen_start)
        else:
            track["rnd_completion"].append(np.nan)
            track["rnd_margin"].append(np.nan)

    _save_tracking(track, gen_start)
    print("Training abgeschlossen.")
    return theta


def _save_tracking(track, gen_start):
    old = {}
    if os.path.exists(TRACKING):
        with np.load(TRACKING) as d:
            old = {k: d[k] for k in d.files}
    merged = {}
    for k, vals in track.items():
        prev = old.get(k, np.zeros(0))
        merged[k] = np.concatenate([prev[:gen_start], np.asarray(vals)])
    np.savez(TRACKING, **merged)


if __name__ == "__main__":
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    train(generations=gens)
