"""Das Netz: 77 Eingaben -> 32 Neuronen (ReLU) -> 1 Netzscore.

Am Dreiertisch sind es 90 Eingaben (2945 Gewichte). Dazu kommen drei Zahlen zum
Zugzwang: 78 der schnellste Gegner, 79 die letzte Runde, 80 der eigene Rückstand.
Ein Bot nutzt entweder 78 oder 80, die Gewichte der anderen Eingabe sind 0.
Die letzten zehn sind der Ausblick (`outlook`): Paare und der Vorsprung beim Beenden.
Ein Solo-Bot wird mit `add_pressure` zum Tisch-Bot.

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
FASTEST, LAST_ROUND, BACKLOG = 77, 78, 79        # Index der drei Eingaben am Tisch
OUTLOOK = 80                                     # ab hier die zehn Eingaben des Ausblicks
FINISH = OUTLOOK + 2 * NUM_COLS                  # 88 beendet die Runde, 89 Vorsprung dabei
TABLE_INPUTS = FINISH + 2                        # 90
UNKNOWN_POINTS = 5      # so viel zählt eine unbekannte Karte beim Vergleich mit den Gegnern
GENOME_DIM_TISCH = GENOME_DIM + (TABLE_INPUTS - INPUT_DIM) * HIDDEN_DIM     # 2945


def random_genomes(n, rng):
    """n zufällige Bots. Gewichte so skaliert, wie es bei ReLU üblich ist, Bias 0."""
    W1 = rng.normal(0, np.sqrt(2 / INPUT_DIM), (n, INPUT_DIM * HIDDEN_DIM))
    W2 = rng.normal(0, np.sqrt(2 / HIDDEN_DIM), (n, HIDDEN_DIM))
    return np.concatenate([W1, np.zeros((n, HIDDEN_DIM)), W2, np.zeros((n, 1))],
                          axis=1).astype(np.float32)


def add_pressure(genomes):
    """Füllt Bots mit weniger Eingaben auf (B, 2945) auf. Neue Gewichte 0, spielt wie vorher.

    Das gilt für Solo-Bots (77 Eingaben) und ältere Tisch-Bots (79 oder 80 Eingaben).
    """
    missing = GENOME_DIM_TISCH - genomes.shape[1]
    if missing not in [(TABLE_INPUTS - n) * HIDDEN_DIM for n in (77, 79, 80, TABLE_INPUTS)]:
        raise ValueError(f"Kein Solo- oder Tisch-Bot: {genomes.shape}")
    split = genomes.shape[1] - 2 * HIDDEN_DIM - 1       # Ende der Eingabegewichte
    zeros = np.zeros((len(genomes), missing), dtype=genomes.dtype)
    return np.concatenate([genomes[:, :split], zeros, genomes[:, split:]], axis=1)


def backlog(visible, pressure, options):
    """Rückstand (G, options) nach jedem Zug, die 80. Eingabe.

    max(0, eigene verdeckte Karten nach dem Zug - die des schnellsten Gegners) / 12.
    options: 13 (Entscheidung 1) oder 24 (Entscheidung 2). Eine Karte weniger ist
    verdeckt, wenn der Zug einen verdeckten Slot belegt oder aufdeckt. Dreier ändern
    nichts, sie bestehen nur aus offenen Karten.
    """
    hidden = visible == 0
    opens = np.zeros((len(visible), options), dtype=np.int64)
    opens[:, :NUM_SLOTS] = hidden
    if options == 2 * NUM_SLOTS:
        opens[:, NUM_SLOTS:] = hidden
    own = hidden.sum(axis=1)[:, None] - opens
    fastest = np.rint(pressure[:, :1] * NUM_SLOTS).astype(np.int64)
    return (np.maximum(own - fastest, 0) / NUM_SLOTS).astype(np.float32)


def _pair(a, b, c):
    """Art der Karte, die unter drei Karten genau zweimal offen liegt, sonst -1."""
    twice = np.where((a == b) | (a == c), a, np.where(b == c, b, -1))
    return np.where((twice < HIDDEN) & ~((a == b) & (b == c)), twice, -1)


def outlook(values, visible, card, pressure, rivals, options):
    """Ausblick (G, options, 10) nach jedem Zug, die letzten zehn Eingaben am Tisch.

    0-7: je Spalte 1 und Wert / 12, wenn genau zwei offene Karten gleich sind.
    8:   1, wenn der Zug die Runde beendet.
    9:   nur dann der Vorsprung / 36, also `rivals` (geschätzte Punkte des besseren
         Gegners) minus die eigenen Punkte. Eine gerade aufgedeckte Karte zählt 5.
    """
    g = len(visible)
    kind = card_kind(values, visible)
    new = np.asarray(card).astype(np.int64)[:, None]
    column = kind.reshape(g, 3, NUM_COLS)
    a, b = np.roll(column, -1, axis=1).reshape(g, -1), np.roll(column, -2, axis=1).reshape(g, -1)
    pairs = np.repeat(_pair(*column.transpose(1, 0, 2))[:, None], options, axis=1)
    slots = np.arange(NUM_SLOTS)
    pairs[:, slots, SLOT_COL] = _pair(new + 2, a, b)
    result = np.zeros((g, options, TABLE_INPUTS - OUTLOOK), dtype=np.float32)

    is_open, hidden = visible == 1, visible == 0
    points = np.where(is_open, values, 0)
    total = points.sum(axis=1, keepdims=True)
    own = np.zeros((g, options), dtype=np.int64)
    triple = (a == new + 2) & (b == new + 2)
    own[:, slots] = total - points + new - 3 * new * triple
    ends = np.zeros((g, options), dtype=bool)
    ends[:, slots] = hidden.sum(axis=1, keepdims=True) == hidden        # nur die letzte Karte
    if options == 2 * NUM_SLOTS:
        pairs[:, NUM_SLOTS + slots, SLOT_COL] = _pair(np.full_like(a, REVEALING), a, b)
        own[:, NUM_SLOTS:] = total + UNKNOWN_POINTS
        ends[:, NUM_SLOTS:] = ends[:, slots]
    ends &= pressure[:, 1:] == 0
    result[..., 0:8:2] = pairs >= 0
    result[..., 1:8:2] = np.where(pairs >= 0, pairs - 2, 0) / 12
    result[..., 8] = ends
    result[..., 9] = np.where(ends, np.asarray(rivals)[:, None] - own, 0) / 36
    return result


def unpack(genomes):
    """Genome -> W1 (B, 77 oder 90, 32), b1 (B, 32), W2 (B, 32), b2 (B,)."""
    end = genomes.shape[1]
    W1, b1, W2, b2 = np.split(genomes, [end - 2 * HIDDEN_DIM - 1, end - HIDDEN_DIM - 1, end - 1],
                              axis=1)
    return W1.reshape(len(genomes), -1, HIDDEN_DIM), b1, W2, b2[:, 0]


def scores(genomes, X):
    """Netzscores (B, n) für Eingaben X (B, n, 77 oder 90). Weitere Spalten zählen nicht."""
    W1, b1, W2, b2 = unpack(genomes)
    H = np.maximum(X[..., :W1.shape[1]] @ W1 + b1[:, None], 0)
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
        self.pressure_weights = W1[:, INPUT_DIM:BACKLOG]        # (B, 0 oder 2, 32)
        self.backlog_weights = W1[:, BACKLOG:OUTLOOK]           # (B, 0 oder 1, 32)
        self.outlook_weights = W1[:, OUTLOOK:]                  # (B, 0 oder 10, 32)
        self.uses_backlog = self.backlog_weights.any()
        self.uses_outlook = self.outlook_weights.any()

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

    def _output(self, bots, H, values, visible, card, pressure, rivals):
        if self.uses_backlog:       # anders als `pressure` je Zug verschieden
            H += backlog(visible, pressure, H.shape[1])[:, :, None] * self.backlog_weights[bots]
        if self.uses_outlook:
            H += outlook(values, visible, card, pressure, rivals, H.shape[1]) @ self.outlook_weights[bots]
        np.maximum(H, 0, out=H)
        return np.einsum("gok,gk->go", H, self.W2[bots]) + self.b2[bots, None]

    def draw_scores(self, bots, values, visible, discard_card, pressure=None, rivals=None):
        """Wie `scores` auf encode_draw. bots (G,): welcher Bot spielt welches Spiel.

        pressure (G, 2): nur für Tisch-Bots, die 78. und 79. Eingabe. Die 80. (Rückstand)
        wird daraus und aus `visible` für jeden Zug berechnet.
        rivals (G,): nur für Bots mit Ausblick, siehe `outlook`.
        """
        base, swaps = self._swap(bots, values, visible, discard_card, pressure)
        deck = base + self.unknown_card[bots]
        return self._output(bots, np.concatenate([swaps, deck[:, None]], axis=1),
                            values, visible, discard_card, pressure, rivals)

    def play_scores(self, bots, values, visible, drawn_card, pressure=None, rivals=None):
        """Wie `scores` auf encode_play."""
        base, swaps = self._swap(bots, values, visible, drawn_card, pressure)
        reveals = base[:, None] + (self._cards(bots, REVEALING) - self._cards(bots, HIDDEN))
        return self._output(bots, np.concatenate([swaps, reveals], axis=1), values, visible,
                            drawn_card, pressure, rivals)
