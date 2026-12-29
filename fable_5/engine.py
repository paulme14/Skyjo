"""Vektorisierte Skyjo-Engine: spielt N Spiele gleichzeitig, pure NumPy.

Regeln identisch zu One_Hot_Two_hidden/skyjo_engine_for_one_hot.py (SkyjoGame),
aber alle Operationen laufen batched ueber die Spiel-Dimension. Damit koennen
Hunderte Spiele pro Generation in einem einzigen Zug-Loop gespielt werden —
der Geschwindigkeits-Grundstein des fable_5-Ansatzes.

Karten: -2 x5, -1 x10, 0 x15, 1..12 je x10 (150 Karten).
Board: 12 Slots pro Spieler, 4 Spalten x 3 Reihen (Spalte c = Slots c, c+4, c+8).
Sichtbarkeit: 0 = verdeckt, 1 = offen, 2 = entfernt (Spalten-Drilling).

Zugablauf pro Spieler: Phase 1 (ziehen: 0 = Ablage, 1 = Deck),
Phase 2 (ausspielen: 0-11 = Handkarte in Slot tauschen, 12-23 = Handkarte
abwerfen + verdeckten Slot aufdecken; nur nach Deck-Zug erlaubt).

Rundenende: deckt ein Spieler seine letzte Karte auf, bekommen die anderen
noch je einen Zug, dann werden alle Restkarten aufgedeckt und gewertet.
Der Finisher verdoppelt seinen Score, wenn er nicht den niedrigsten hat.
"""
import numpy as np

NUM_PLAYERS = 3
NUM_SLOTS = 12
DECK_SIZE = 150
DEAL = NUM_PLAYERS * NUM_SLOTS          # 36 Karten ausgeteilt
STOCK = DECK_SIZE - DEAL                # 114 im Nachziehstapel (inkl. erster Ablagekarte)
DISCARD_CAP = 220                       # Obergrenze Ablagestapel (mit Reserve)


def _full_deck():
    return np.array([-2] * 5 + [-1] * 10 + [0] * 15
                    + [v for v in range(1, 13) for _ in range(10)], dtype=np.int16)


class VecSkyjo:
    """N unabhaengige Skyjo-Spiele in parallelen NumPy-Arrays."""

    def __init__(self, n_games: int, rng: np.random.Generator | None = None):
        self.n = n_games
        self.rng = rng if rng is not None else np.random.default_rng()
        self._alloc()

    def _alloc(self):
        n = self.n
        self.grid = np.zeros((n, NUM_PLAYERS, NUM_SLOTS), dtype=np.int16)
        self.visible = np.zeros((n, NUM_PLAYERS, NUM_SLOTS), dtype=np.int8)
        self.deck = np.zeros((n, STOCK), dtype=np.int16)
        self.deck_ptr = np.zeros(n, dtype=np.int32)
        self.disc = np.zeros((n, DISCARD_CAP), dtype=np.int16)
        self.disc_ptr = np.zeros(n, dtype=np.int32)
        self.cur = np.zeros(n, dtype=np.int8)
        self.held = np.zeros(n, dtype=np.int16)
        self.source = np.zeros(n, dtype=np.int8)     # 0 = Ablage, 1 = Deck
        self.round_fin = np.zeros(n, dtype=bool)
        self.turns_left = np.zeros(n, dtype=np.int8)
        self.done = np.zeros(n, dtype=bool)
        self.finisher = np.full(n, -1, dtype=np.int8)
        self.turns = np.zeros(n, dtype=np.int16)     # vollstaendige Spielerzuege

    def reset(self, random_start_player: bool = True):
        n = self.n
        base = _full_deck()
        # Jedes Spiel bekommt eine eigene Permutation des 150er-Decks
        perm = np.argsort(self.rng.random((n, DECK_SIZE)), axis=1)
        shuffled = base[perm]                                    # (n, 150)
        self.grid = shuffled[:, :DEAL].reshape(n, NUM_PLAYERS, NUM_SLOTS).astype(np.int16)
        self.deck = shuffled[:, DEAL:].astype(np.int16)          # Verbrauch via deck_ptr
        self.visible[:] = 0
        # Zwei zufaellige Karten pro Spieler aufdecken
        slot_order = np.argsort(self.rng.random((n, NUM_PLAYERS, NUM_SLOTS)), axis=2)
        gi = np.arange(n)[:, None]
        pi = np.arange(NUM_PLAYERS)[None, :]
        self.visible[gi, pi, slot_order[:, :, 0]] = 1
        self.visible[gi, pi, slot_order[:, :, 1]] = 1
        # Erste Deckkarte auf die Ablage
        self.disc[:] = 0
        self.disc[:, 0] = self.deck[:, 0]
        self.disc_ptr[:] = 1
        self.deck_ptr[:] = 1
        if random_start_player:
            self.cur = self.rng.integers(0, NUM_PLAYERS, size=n, dtype=np.int8)
        else:
            self.cur[:] = 0
        self.held[:] = 0
        self.source[:] = 0
        self.round_fin[:] = False
        self.turns_left[:] = 0
        self.done[:] = False
        self.finisher[:] = -1
        self.turns[:] = 0

    # ------------------------------------------------------------------ Zuege

    def active(self) -> np.ndarray:
        return ~self.done

    def step_draw(self, actions: np.ndarray, active: np.ndarray | None = None):
        """Phase 1: 0 = oberste Ablagekarte nehmen, 1 = vom Deck ziehen."""
        act = self.active() if active is None else active
        take_disc = act & (actions == 0)
        take_deck = act & (actions == 1)
        gi = np.where(take_disc)[0]
        if gi.size:
            assert (self.disc_ptr[gi] > 0).all(), "Ablage leer beim Ziehen"
            self.held[gi] = self.disc[gi, self.disc_ptr[gi] - 1]
            self.disc_ptr[gi] -= 1
            self.source[gi] = 0
        gi = np.where(take_deck)[0]
        if gi.size:
            assert (self.deck_ptr[gi] < STOCK).all(), "Deck leer — Turn-Limit zu hoch"
            self.held[gi] = self.deck[gi, self.deck_ptr[gi]]
            self.deck_ptr[gi] += 1
            self.source[gi] = 1

    def legal_play_mask(self, active: np.ndarray | None = None) -> np.ndarray:
        """(n, 24)-Maske fuer Phase 2. 0-11 tauschen, 12-23 abwerfen/aufdecken."""
        act = self.active() if active is None else active
        vis_p = self.visible[np.arange(self.n), self.cur]        # (n, 12)
        mask = np.zeros((self.n, 24), dtype=np.int8)
        mask[:, :12] = vis_p != 2                                # tauschen: Slot nicht entfernt
        mask[:, 12:] = (vis_p == 0) & (self.source == 1)[:, None]  # aufdecken: verdeckt + Deck-Zug
        mask[~act] = 0
        return mask

    def step_play(self, actions: np.ndarray, active: np.ndarray | None = None):
        """Phase 2: Aktion 0-23 ausfuehren, Spalten pruefen, Rundenende, Spielerwechsel."""
        act = self.active() if active is None else active
        idx = np.where(act)[0]
        if idx.size == 0:
            return
        p = self.cur[idx].astype(np.int64)
        a = actions[idx]
        prev_round_fin = self.round_fin[idx].copy()

        # Tauschen: alte Karte auf Ablage, Handkarte in Slot, Slot offen
        rep = a < 12
        ri, rp, slot = idx[rep], p[rep], a[rep]
        if ri.size:
            old = self.grid[ri, rp, slot]
            self.disc[ri, self.disc_ptr[ri]] = old
            self.disc_ptr[ri] += 1
            self.grid[ri, rp, slot] = self.held[ri]
            self.visible[ri, rp, slot] = 1
        # Abwerfen + aufdecken: Handkarte auf Ablage, verdeckten Slot oeffnen
        rev = ~rep
        vi, vp, vslot = idx[rev], p[rev], a[rev] - 12
        if vi.size:
            self.disc[vi, self.disc_ptr[vi]] = self.held[vi]
            self.disc_ptr[vi] += 1
            self.visible[vi, vp, vslot] = 1

        # Spaltendrilling: 3 gleiche offene Karten -> entfernen, Karten auf Ablage
        for c in range(4):
            cols = np.array([c, c + 4, c + 8])
            v3 = self.visible[idx[:, None], p[:, None], cols[None, :]]
            g3 = self.grid[idx[:, None], p[:, None], cols[None, :]]
            trig = (v3 == 1).all(axis=1) & (g3[:, 0] == g3[:, 1]) & (g3[:, 1] == g3[:, 2])
            if trig.any():
                tg, tp = idx[trig], p[trig]
                self.visible[tg[:, None], tp[:, None], cols[None, :]] = 2
                for cc in cols:  # Reihenfolge wie Original: c, c+4, c+8
                    self.disc[tg, self.disc_ptr[tg]] = self.grid[tg, tp, cc]
                    self.disc_ptr[tg] += 1
                assert (self.disc_ptr[tg] < DISCARD_CAP).all()

        # Rundenende (Logik identisch zum Original _check_round_end):
        # noch nicht letzte Runde -> pruefen ob aktueller Spieler fertig ist;
        # sonst -> Restzuege dekrementieren, bei 0 alles aufdecken und beenden.
        board_done = (self.visible[idx, p] != 0).all(axis=1)
        newly = board_done & ~prev_round_fin
        ni = idx[newly]
        if ni.size:
            self.round_fin[ni] = True
            self.finisher[ni] = p[newly]
            self.turns_left[ni] = NUM_PLAYERS - 1
        di = idx[prev_round_fin]
        if di.size:
            self.turns_left[di] -= 1
            fin = di[self.turns_left[di] <= 0]
            if fin.size:
                vis = self.visible[fin]
                vis[vis == 0] = 1
                self.visible[fin] = vis
                self.done[fin] = True

        # Naechster Spieler (nur in weiterlaufenden Spielen), Zugzaehler
        cont = idx[~self.done[idx]]
        self.cur[cont] = (self.cur[cont] + 1) % NUM_PLAYERS
        self.turns[idx] += 1

    # ------------------------------------------------------------- Abschluss

    def force_finish(self, which: np.ndarray | None = None):
        """Forced Completion bei Turn-Limit: alle verdeckten Karten aufdecken."""
        w = ~self.done if which is None else which
        gi = np.where(w)[0]
        if gi.size:
            vis = self.visible[gi]
            vis[vis == 0] = 1
            self.visible[gi] = vis

    def scores(self) -> np.ndarray:
        """(n, 3) Scores. Finisher-Verdopplung wie im Original (auch bei negativen Werten)."""
        s = np.where(self.visible != 2, self.grid, 0).sum(axis=2).astype(np.float64)
        has_fin = self.finisher >= 0
        gi = np.where(has_fin)[0]
        if gi.size:
            f = self.finisher[gi].astype(np.int64)
            fin_score = s[gi, f]
            doubled = fin_score > s[gi].min(axis=1)
            s[gi[doubled], f[doubled]] = fin_score[doubled] * 2
        return s

    def cards_opened(self) -> np.ndarray:
        """(n, 3) Anzahl nicht-verdeckter Karten pro Spieler (offen oder entfernt)."""
        return (self.visible >= 1).sum(axis=2)
