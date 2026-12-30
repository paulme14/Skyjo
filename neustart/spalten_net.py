"""Das Spaltennetz: ein kleines Netz bewertet eine Spalte, für alle vier dieselben Gewichte.

Die vier Spalten sind gleichwertig, also braucht der Bot nur einmal zu lernen, was eine
Spalte wert ist. Der Netzscore eines Zuges ist die Summe der vier Spaltenwerte:

    29 Eingaben -> 32 Neuronen (ReLU) -> 1 Zahl, viermal, dann addieren

Eingaben je Spalte (21), auf dem Board NACH dem Zug, Skalierung wie in encoding.py:
     0-14  wie oft liegt der Wert -2..12 offen      (÷ 3)
       15  verdeckte Karten                         (÷ 3)
       16  entfernte Karten                         (÷ 3)
       17  Karte wird gerade aufgedeckt             (0 oder 1)
       18  Summe der offenen Karten                 (÷ 36)
    19-20  genau zwei gleiche offene Karten: 1 und ihr Wert ÷ 12
Dazu fünf Zahlen zum ganzen Tisch, für alle vier Spalten gleich:
       21  "unbekannte Karte", 1 beim Ziehen vom Stapel
       22  letzte Runde läuft
       23  Rückstand auf den schnellsten Gegner     (`backlog` in net.py)
    24-25  der Zug beendet die Runde: 1 und der Vorsprung (`outlook` in net.py)

Und drei Zahlen je Spalte zum Spieler direkt vor mir, meinem Vorspieler:
    26-28  wie oft liegt meine höchste, zweithöchste, niedrigste offene Karte dieser
           Spalte bei ihm offen (Anzahl, 0 ohne Karte). Er wirft hohe Karten meist noch
           ab, dann kann ich sie nehmen. Sortiert, weil das Netz nur weiß, welche Werte in
           der Spalte liegen, nicht in welcher Zeile.

Ein Genom hat 29 * 32 + 32 + 32 = 992 Gewichte statt 2945. Bots mit 896 Gewichten kannten
den Vorspieler noch nicht, `add_before` füllt sie mit 0 auf.
Mit 64 statt 32 Neuronen sind es 1984 Gewichte. Die Größe steckt in der Länge des Genoms.

`column_scores` ist der einfache Rechenweg zum Lesen, `ColumnNet` der schnelle.
"""
import numpy as np

from encoding import (COL_DIM, HIDDEN, NUM_COLS, NUM_SLOTS, REMOVED, REVEALING, SLOT_COL, SUM,
                      UNKNOWN_CARD, card_kind)
from net import (BACKLOG, FINISH, HIDDEN_DIM, LAST_ROUND, OUTLOOK, TABLE_INPUTS, UNKNOWN_POINTS,
                 _pair)

COLUMN_INPUTS = COL_DIM + 2                                     # 21
BEFORE = COLUMN_INPUTS + 5                                      # 26, ab hier der Vorspieler
INPUTS = BEFORE + 3                                             # 29
COLUMN_GENOME = INPUTS * HIDDEN_DIM + 2 * HIDDEN_DIM            # 992
NEURONS = {(INPUTS + 2) * n: n for n in (32, 64)}                # Länge des Genoms -> Neuronen
OLD_GENOME = COLUMN_GENOME - 3 * HIDDEN_DIM                     # 896
# Gleichwertige Züge in verschiedenen Spalten unterscheiden sich nur durch Rundung.
# Wer höchstens so weit unter dem Besten liegt, gilt als gleich gut, der erste gewinnt.
TIE = 1e-3


def random_columns(n, rng, neurons=HIDDEN_DIM):
    """n zufällige Spaltennetze, Bias 0."""
    W1 = rng.normal(0, np.sqrt(2 / INPUTS), (n, INPUTS * neurons))
    W2 = rng.normal(0, np.sqrt(2 / neurons), (n, neurons))
    return np.concatenate([W1, np.zeros((n, neurons)), W2], axis=1).astype(np.float32)


def grow(genome, neurons, rng=None):
    """Mehr Neuronen, gleiches Spiel: Die neuen haben Ausgabegewicht 0.

    Mit `rng` bekommen sie zufällige Eingabegewichte, damit ein Training sie nutzen kann.
    """
    W1, b1, W2 = unpack(genome[None])
    more = neurons - len(b1[0])
    new = np.zeros((INPUTS, more)) if rng is None else rng.normal(0, np.sqrt(2 / INPUTS), (INPUTS, more))
    W1 = np.concatenate([W1[0], new], axis=1)
    return np.concatenate([W1.ravel(), b1[0], np.zeros(more), W2[0], np.zeros(more)]).astype(np.float32)


def add_before(genome):
    """Spaltennetz (896,) -> (992,). Die neuen Gewichte sind 0, der Bot spielt wie vorher."""
    return np.insert(genome, BEFORE * HIDDEN_DIM, np.zeros(3 * HIDDEN_DIM, genome.dtype))


def before_counts(kinds, before):
    """Die drei Zahlen zum Vorspieler (G, ..., 3) für Spalten aus Kartenarten (G, ..., 3).

    before (G, 15): wie oft liegt der Wert -2..12 beim Vorspieler offen.
    Verdeckte, entfernte und gerade aufgedeckte Karten zählen nicht.
    """
    ordered = -np.sort(-np.where(kinds < HIDDEN, kinds, -1), axis=-1)       # höchste zuerst
    padded = np.concatenate([before, np.zeros((len(before), 1), before.dtype)], axis=1)
    game = np.arange(len(before)).reshape(-1, *[1] * (kinds.ndim - 1))
    return padded[game, ordered].astype(np.float32)                         # -1 trifft die 0 am Ende


def before_inputs(values, visible, card, before, options):
    """Zahlen zum Vorspieler (G, options, 12) nach jedem Zug, je Spalte drei."""
    kind = card_kind(values, visible)
    after = np.repeat(kind[:, None], options, axis=1)                       # (G, options, 12)
    slots = np.arange(NUM_SLOTS)
    after[:, slots, slots] = np.asarray(card).astype(np.int64)[:, None] + 2
    if options == 2 * NUM_SLOTS:
        after[:, NUM_SLOTS + slots, slots] = REVEALING
    columns = after.reshape(len(kind), options, 3, NUM_COLS).swapaxes(2, 3)
    triple = (columns == columns[..., :1]).all(axis=-1)                     # wird entfernt
    counts = before_counts(np.where(triple[..., None], REMOVED, columns), before)
    return counts.reshape(len(kind), options, -1)


def unpack(genomes):
    """Genome (B, 992) -> W1 (B, 29, 32), b1 (B, 32), W2 (B, 32)."""
    n = NEURONS[genomes.shape[1]]
    W1, b1, W2 = np.split(genomes, [INPUTS * n, (INPUTS + 1) * n], axis=1)
    return W1.reshape(len(genomes), INPUTS, n), b1, W2


def split_columns(X):
    """Eingaben am Tisch (..., 102) -> dieselben Zahlen je Spalte (..., 4, 29)."""
    columns = X[..., :UNKNOWN_CARD].reshape(*X.shape[:-1], NUM_COLS, COL_DIM)
    pairs = X[..., OUTLOOK:FINISH].reshape(*X.shape[:-1], NUM_COLS, 2)
    shared = X[..., [UNKNOWN_CARD, LAST_ROUND, BACKLOG, FINISH, FINISH + 1]]
    before = X[..., TABLE_INPUTS:].reshape(*X.shape[:-1], NUM_COLS, 3)
    return np.concatenate([columns, pairs, np.repeat(shared[..., None, :], NUM_COLS, axis=-2),
                           before], axis=-1)


def column_scores(genome, X):
    """Netzscores (...) eines Bots (992,) für Eingaben X (..., 102)."""
    W1, b1, W2 = (part[0] for part in unpack(genome[None]))
    return (np.maximum(split_columns(X) @ W1 + b1, 0) @ W2).sum(axis=-1)


def first_best(scores, legal):
    """Erster erlaubter Zug, der höchstens TIE unter dem besten liegt."""
    scores = np.where(legal, scores, -np.inf)
    return (scores >= scores.max(axis=-1, keepdims=True) - TIE).argmax(axis=-1)


class ColumnNet:
    """Netzscores aller Züge. Ein Zug ändert nur eine Spalte, der Rest wird wiederverwendet.

    Die Zahlen zum ganzen Tisch hängen nur davon ab, was der Zug tut:
    er deckt nichts Neues auf (`still`), er tauscht gegen eine verdeckte Karte (`cover`),
    oder er deckt eine auf (`reveal`). Für jeden Fall reicht ein Satz Spaltenwerte.
    """

    def __init__(self, genomes):
        W1, self.b1, self.W2 = unpack(genomes)
        cards = W1[:, :SUM].copy()                      # Beitrag jeder Kartenart (B, 18, 32)
        cards[:, :REVEALING] /= 3
        card_values = np.arange(-2, 13, dtype=np.float32)[:, None]
        cards[:, :HIDDEN] += W1[:, SUM, None] * card_values / 36
        self.cards = cards
        pairs = np.zeros((len(genomes), HIDDEN + 1, W1.shape[2]), dtype=np.float32)
        pairs[:, :HIDDEN] = W1[:, SUM + 1, None] + W1[:, SUM + 2, None] * card_values / 12
        self.pairs = pairs                              # Index -1: kein Paar, Beitrag 0
        self.shared = W1[:, COLUMN_INPUTS:BEFORE]       # (B, 5, 32)
        self.before = W1[:, BEFORE:]                    # (B, 3, 32)

    def _before(self, bots, before, *cards):
        """Beitrag (G, n, 32) des Vorspielers für n Spalten aus drei Kartenarten, je (G, n)."""
        return before_counts(np.stack(cards, axis=-1), before) @ self.before[bots]

    def _prepare(self, bots, values, visible, card, pressure, rivals, before):
        kind = card_kind(values, visible)
        new = np.asarray(card).astype(np.int64)[:, None]
        who = bots[:, None]
        old = self.cards[who, kind]                                     # (G, 12, 32)
        column = kind.reshape(-1, 3, NUM_COLS)
        others = [np.roll(column, -i, axis=1).reshape(-1, NUM_SLOTS) for i in (1, 2)]
        plain = old.reshape(-1, 3, NUM_COLS, old.shape[2]).sum(axis=1)    # Spalten ohne Paar
        now = plain + self.pairs[who, _pair(*column.transpose(1, 0, 2))]
        now += self._before(bots, before, *column.transpose(1, 0, 2))
        # Tausch. Die Klammer ergibt bei gleicher Karte genau 0, siehe FastNet.
        swap = plain[:, SLOT_COL] + (self.cards[who, new + 2] - old)
        swap += self.pairs[who, _pair(new + 2, *others)]
        swap += self._before(bots, before, np.broadcast_to(new + 2, kind.shape), *others)
        triple = (others[0] == new + 2) & (others[1] == new + 2)
        g, slot = np.nonzero(triple)
        swap[g, slot] = 3 * self.cards[bots[g], REMOVED]

        hidden = visible == 0
        left = hidden.sum(axis=1)
        fastest = np.rint(pressure[:, 0] * NUM_SLOTS)
        ends = (left == 1) & (pressure[:, 1] == 0)
        points = np.where(visible == 1, values, 0)
        total = points.sum(axis=1)
        after = total + new[:, 0] - 3 * new[:, 0] * (triple & hidden).any(axis=1)

        def bias(opened, own=None, unknown=0.0):
            """b1 plus die fünf Zahlen zum Tisch, (G, 32)."""
            x = np.zeros((len(bots), 5), dtype=np.float32)
            x[:, 0] = unknown
            x[:, 1] = pressure[:, 1]
            x[:, 2] = np.maximum(left - opened - fastest, 0) / NUM_SLOTS
            if own is not None:
                x[:, 3] = ends
                x[:, 4] = np.where(ends, rivals - own, 0) / 36
            return self.b1[bots] + (x[:, None] @ self.shared[bots])[:, 0]

        return dict(now=now, swap=swap, plain=plain, old=old, others=others, hidden=hidden,
                    total=total, still=bias(0), cover=bias(1, after), bias=bias)

    def _value(self, bots, column, bias):
        """Spaltenwert (G, n) für Spalten (G, n, 32) vor dem Bias."""
        return (np.maximum(column + bias, 0) @ self.W2[bots][:, :, None])[..., 0]

    def _changed(self, bots, p, column, bias):
        """Board-Score, wenn Slot s die Spalte von s durch `column[:, s]` ersetzt."""
        now = self._value(bots, p["now"], bias[:, None])
        rest = now.sum(axis=1, keepdims=True) - now
        return rest[:, SLOT_COL] + self._value(bots, column, bias[:, None])

    def _swaps(self, bots, p):
        return np.where(p["hidden"], self._changed(bots, p, p["swap"], p["cover"]),
                        self._changed(bots, p, p["swap"], p["still"]))

    def draw_scores(self, bots, values, visible, discard_card, pressure, rivals, before):
        """(G, 13): Ablage auf Slot 0-11 oder vom Stapel ziehen."""
        p = self._prepare(bots, values, visible, discard_card, pressure, rivals, before)
        deck = self._value(bots, p["now"], p["bias"](0, unknown=1.0)[:, None]).sum(axis=1)
        return np.concatenate([self._swaps(bots, p), deck[:, None]], axis=1)

    def play_scores(self, bots, values, visible, drawn_card, pressure, rivals, before):
        """(G, 24): gezogene Karte auf Slot 0-11 oder abwerfen und Slot aufdecken."""
        p = self._prepare(bots, values, visible, drawn_card, pressure, rivals, before)
        who = bots[:, None]
        reveal = p["plain"][:, SLOT_COL] + (self.cards[who, REVEALING] - p["old"])
        unknown = np.full_like(p["others"][0], REVEALING)
        reveal += self.pairs[who, _pair(unknown, *p["others"])]
        reveal += self._before(bots, before, unknown, *p["others"])
        bias = p["bias"](1, p["total"] + UNKNOWN_POINTS)
        return np.concatenate([self._swaps(bots, p), self._changed(bots, p, reveal, bias)], axis=1)
