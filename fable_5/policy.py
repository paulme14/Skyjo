"""Policy fuer fable_5: kompaktes State-Encoding + kleines MLP, pure NumPy.

Anders als der One-Hot-Ansatz (644 Inputs, ~85k Parameter) nutzt fable_5 ein
kompaktes Encoding mit 115 Features und ~10k Parametern. Kleinere Netze heisst:
schnellere Forward-Passes, weniger Drift, und Evolution Strategies skalieren
besser bei niedriger Parameterzahl.

Die Policy ist IMMER deterministisch (argmax ueber legale Aktionen). Exploration
passiert ausschliesslich im Parameterraum (siehe train_es.py) — die zentrale
Lektion aus dem One-Hot-Projekt: Aktionsraum-Exploration (epsilon-greedy)
maskiert das Verhalten, das man eigentlich selektieren will.

Encoding (115 Features, aus Sicht des Spielers am Zug):
  0- 35  eigenes Board:   12x Wert/12 (0 wenn verdeckt), 12x verdeckt-Flag, 12x entfernt-Flag
 36- 71  Gegner 1 (naechster Spieler): gleiche 36 Features
 72-107  Gegner 2: gleiche 36 Features
   108   oberste Ablagekarte / 12
   109   Handkarte / 12 (0 in Phase 1)
   110   Handkarte vorhanden (Phase 2)
   111   Handkarte vom Deck (1) / Ablage (0)
   112   letzte Runde laeuft
   113   Phase (0 = ziehen, 1 = ausspielen)
   114   Anzahl eigene verdeckte Karten / 12

Ausgabe: 26 Logits — 0-1 fuer Phase 1 (Ablage/Deck), 2-25 fuer Phase 2 (24 Aktionen).
"""
import numpy as np

INPUT_DIM = 115
H1 = 64
H2 = 32
OUT = 26

_S_W1 = INPUT_DIM * H1
_S_B1 = _S_W1 + H1
_S_W2 = _S_B1 + H1 * H2
_S_B2 = _S_W2 + H2
_S_W3 = _S_B2 + H2 * OUT
PARAM_DIM = _S_W3 + OUT               # 10362


def init_params(rng: np.random.Generator, scale: float = 0.3) -> np.ndarray:
    """Kaiming-artige Initialisierung, als flacher Parametervektor."""
    theta = np.zeros(PARAM_DIM, dtype=np.float64)
    theta[:_S_W1] = rng.standard_normal(_S_W1) * scale / np.sqrt(INPUT_DIM)
    theta[_S_B1:_S_W2] = rng.standard_normal(H1 * H2) * scale / np.sqrt(H1)
    theta[_S_B2:_S_W3] = rng.standard_normal(H2 * OUT) * scale / np.sqrt(H2)
    return theta


def stack_views(P: np.ndarray):
    """Zerlegt eine (C, PARAM_DIM)-Parametermatrix in Layer-Tensoren (Views/Reshapes)."""
    W1 = P[:, :_S_W1].reshape(-1, INPUT_DIM, H1)
    b1 = P[:, _S_W1:_S_B1]
    W2 = P[:, _S_B1:_S_W2].reshape(-1, H1, H2)
    b2 = P[:, _S_W2:_S_B2]
    W3 = P[:, _S_B2:_S_W3].reshape(-1, H2, OUT)
    b3 = P[:, _S_W3:]
    return W1, b1, W2, b2, W3, b3


def forward_multi(views, cidx: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Forward-Pass, bei dem jede Zeile ihre eigene Parameterzeile nutzt.

    views: Ergebnis von stack_views((C, PARAM_DIM)); cidx: (R,) Parameterzeile je Input;
    X: (R, INPUT_DIM). Rueckgabe: (R, 26) Logits.
    """
    W1, b1, W2, b2, W3, b3 = views
    h = np.tanh(np.einsum('ri,rih->rh', X, W1[cidx], optimize=True) + b1[cidx])
    h = np.tanh(np.einsum('rh,rhk->rk', h, W2[cidx], optimize=True) + b2[cidx])
    return np.einsum('rk,rko->ro', h, W3[cidx], optimize=True) + b3[cidx]


def forward_single(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Normaler batched Forward-Pass mit einem Parametervektor."""
    W1, b1, W2, b2, W3, b3 = stack_views(theta[None, :])
    h = np.tanh(X @ W1[0] + b1[0])
    h = np.tanh(h @ W2[0] + b2[0])
    return h @ W3[0] + b3[0]


def encode(eng, idx: np.ndarray, phase: int) -> np.ndarray:
    """Encodiert die Spiele `idx` aus Sicht des jeweiligen Spielers am Zug."""
    A = idx.size
    X = np.zeros((A, INPUT_DIM), dtype=np.float64)
    p0 = eng.cur[idx].astype(np.int64)
    for k in range(3):
        pl = (p0 + k) % 3
        vis = eng.visible[idx, pl]
        grid = eng.grid[idx, pl]
        base = k * 36
        X[:, base:base + 12] = np.where(vis == 1, grid, 0) / 12.0
        X[:, base + 12:base + 24] = vis == 0
        X[:, base + 24:base + 36] = vis == 2
    top = np.where(eng.disc_ptr[idx] > 0,
                   eng.disc[idx, np.maximum(eng.disc_ptr[idx] - 1, 0)], 0)
    X[:, 108] = top / 12.0
    if phase == 2:
        X[:, 109] = eng.held[idx] / 12.0
        X[:, 110] = 1.0
        X[:, 111] = eng.source[idx]
    X[:, 112] = eng.round_fin[idx]
    X[:, 113] = phase - 1
    X[:, 114] = (eng.visible[idx, p0] == 0).sum(axis=1) / 12.0
    return X


def greedy_draw(logits: np.ndarray) -> np.ndarray:
    """Phase-1-Aktion: argmax ueber die ersten beiden Logits (beide immer legal)."""
    return np.argmax(logits[:, :2], axis=1)


def greedy_play(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Phase-2-Aktion: argmax ueber die 24 Spiel-Logits, illegale ausmaskiert."""
    ml = np.where(mask == 1, logits[:, 2:26], -1e30)
    return np.argmax(ml, axis=1)
