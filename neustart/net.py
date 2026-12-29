"""Das Netz: 77 Eingaben -> 32 Neuronen (ReLU) -> 1 Netzscore.

Am Dreiertisch sind es 79 Eingaben (2593 Gewichte): Dazu kommen zwei Zahlen zum
Zugzwang (`pressure`). Ein Solo-Bot wird mit `add_pressure` zum Tisch-Bot.

Eine Population ist ein Array `genomes (B, 2529)`, eine Zeile pro Bot. So ist
eine Mutation einfach "Zufallszahlen addieren".

Es gibt zwei Rechenwege mit demselben Ergebnis:
- `scores`: der normale Weg, Eingabematrix mal Gewichte. Zum Lesen und für PyTorch.
- `FastNet`: der schnelle Weg für das Training. Er nutzt aus, dass ein Zug nur
  eine Spalte des Boards ändert, und baut die Eingabematrix gar nicht erst auf.
"""
import numpy as np

from encoding import (COL_DIM, HIDDEN, INPUT_DIM, NUM_COLS, NUM_SLOTS, REMOVED, REVEALING,
                      SLOT_COL, SUM, UNKNOWN_CARD, card_kind)

HIDDEN_DIM = 32
GENOME_DIM = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM + 1       # 2529
PRESSURE_DIM = 2
GENOME_DIM_TISCH = GENOME_DIM + PRESSURE_DIM * HIDDEN_DIM               # 2593


def random_genomes(n, rng):
    """n zufällige Bots. Gewichte so skaliert, wie es bei ReLU üblich ist, Bias 0."""
    W1 = rng.normal(0, np.sqrt(2 / INPUT_DIM), (n, INPUT_DIM * HIDDEN_DIM))
    W2 = rng.normal(0, np.sqrt(2 / HIDDEN_DIM), (n, HIDDEN_DIM))
    return np.concatenate([W1, np.zeros((n, HIDDEN_DIM)), W2, np.zeros((n, 1))],
                          axis=1).astype(np.float32)


def add_pressure(genomes):
    """Solo-Bots (B, 2529) -> Tisch-Bots (B, 2593). Neue Gewichte 0, spielt wie vorher."""
    if genomes.shape[1] != GENOME_DIM:
        raise ValueError(f"Erwartet (B, {GENOME_DIM}), nicht {genomes.shape}")
    split = INPUT_DIM * HIDDEN_DIM
    zeros = np.zeros((len(genomes), PRESSURE_DIM * HIDDEN_DIM), dtype=genomes.dtype)
    return np.concatenate([genomes[:, :split], zeros, genomes[:, split:]], axis=1)


def unpack(genomes):
    """Genome -> W1 (B, 77 oder 79, 32), b1 (B, 32), W2 (B, 32), b2 (B,)."""
    end = genomes.shape[1]
    W1, b1, W2, b2 = np.split(genomes, [end - 2 * HIDDEN_DIM - 1, end - HIDDEN_DIM - 1, end - 1],
                              axis=1)
    return W1.reshape(len(genomes), -1, HIDDEN_DIM), b1, W2, b2[:, 0]


def scores(genomes, X):
    """Netzscores (B, n) für Eingaben X (B, n, 77 oder 79)."""
    W1, b1, W2, b2 = unpack(genomes)
    H = np.maximum(X @ W1 + b1[:, None], 0)
    return (H @ W2[:, :, None])[..., 0] + b2[:, None]


def best_legal(option_scores, legal):
    """Index des erlaubten Zuges mit dem höchsten Netzscore."""
    return np.where(legal, option_scores, -np.inf).argmax(axis=-1)


class FastNet:
    """Netzscores aller Züge, ohne die Eingabematrix zu bauen.

    X @ W1 ist eine Summe über die 12 Karten: Jede Karte trägt je nach Spalte und
    Art einen festen Vektor mit 32 Zahlen bei. Diese Vektoren stehen in `table`.
    Ein Zug tauscht nur einen davon aus: Board - alte Karte + neue Karte.
    """

    def __init__(self, genomes):
        W1, self.b1, self.W2, self.b2 = unpack(genomes)
        columns = W1[:, :UNKNOWN_CARD].reshape(-1, NUM_COLS, COL_DIM, HIDDEN_DIM)
        table = columns[:, :, :SUM].copy()              # (B, 4, 18, 32)
        table[:, :, :REVEALING] /= 3
        card_values = np.arange(-2, 13, dtype=np.float32)[:, None]
        table[:, :, :HIDDEN] += columns[:, :, SUM, None] * card_values / 36
        self.table = table.reshape(-1, HIDDEN_DIM)
        self.unknown_card = W1[:, UNKNOWN_CARD]
        self.pressure_weights = W1[:, INPUT_DIM:]       # (B, 0 oder 2, 32)

    def _cards(self, bots, kind):
        """Beitrag je Slot (G, 12, 32), wenn dort eine Karte der Art `kind` liegt."""
        return self.table[(bots[:, None] * NUM_COLS + SLOT_COL) * SUM + kind]

    def _swap(self, bots, values, visible, card, pressure):
        """Board jetzt (G, 32) und nach dem Tausch in jeden Slot (G, 12, 32), vor ReLU."""
        kind = card_kind(values, visible)
        new_kind = np.asarray(card).astype(np.int64)[:, None] + 2
        old = self._cards(bots, kind)
        base = self.b1[bots] + old.sum(axis=1)
        if (pressure is not None) != (self.pressure_weights.shape[1] > 0):
            raise ValueError("Tisch-Bots brauchen `pressure`, Solo-Bots kennen es nicht.")
        if pressure is not None:        # für alle Züge gleich
            base += np.einsum("gp,gph->gh", pressure, self.pressure_weights[bots])
        # Klammer wichtig: Bei gleicher Karte kommt genau 0 heraus, gleiche Boards
        # bekommen so exakt denselben Score und Gleichstände werden sauber erkannt.
        after = base[:, None] + (self._cards(bots, new_kind) - old)
        # Dreier: Die beiden anderen Karten der Spalte haben schon denselben Wert.
        same = (kind == new_kind).reshape(-1, 3, NUM_COLS)
        others = (same.sum(axis=1, keepdims=True) - same).reshape(-1, NUM_SLOTS)
        g, slot = np.nonzero(others == 2)
        col = slot % NUM_COLS
        column = old[g, col] + old[g, col + 4] + old[g, col + 8]
        removed = self.table[(bots[g] * NUM_COLS + col) * SUM + REMOVED]
        after[g, slot] = base[g] - column + 3 * removed
        return base, after

    def _output(self, bots, H):
        np.maximum(H, 0, out=H)
        return np.einsum("gok,gk->go", H, self.W2[bots]) + self.b2[bots, None]

    def draw_scores(self, bots, values, visible, discard_card, pressure=None):
        """Wie `scores` auf encode_draw. bots (G,): welcher Bot spielt welches Spiel.

        pressure (G, 2): nur für Tisch-Bots, die 78. und 79. Eingabe.
        """
        base, swaps = self._swap(bots, values, visible, discard_card, pressure)
        deck = base + self.unknown_card[bots]
        return self._output(bots, np.concatenate([swaps, deck[:, None]], axis=1))

    def play_scores(self, bots, values, visible, drawn_card, pressure=None):
        """Wie `scores` auf encode_play."""
        base, swaps = self._swap(bots, values, visible, drawn_card, pressure)
        reveals = base[:, None] + (self._cards(bots, REVEALING) - self._cards(bots, HIDDEN))
        return self._output(bots, np.concatenate([swaps, reveals], axis=1))
