"""Übersetzt spiel.c und spielt damit viele Runden. Braucht gcc oder clang."""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from netz import ART, einheitlich

SOURCE = Path(__file__).parent / "spiel.c"
WIDE = ["-mprefer-vector-width=512"] if platform.machine() in ("x86_64", "AMD64") else []
CARDS = np.repeat(np.arange(-2, 13), [5, 10, 15] + [10] * 12).astype(np.int8)
REGELBOT = -1           # steht in `seats` statt der Nummer eines Netzes
FAUSTREGEL = -2         # spielt nach den Regeln aus faustregeln.py
KERNE = os.cpu_count()
_library = None


class Runden(NamedTuple):
    decks: np.ndarray           # (n, 150) gemischte Stapel
    open_slots: np.ndarray      # (n, 3, 2) zwei offene Plätze je Sitz


def neue_runden(n, rng):
    decks = rng.permuted(np.tile(CARDS, (n, 1)), axis=1)
    return Runden(decks, rng.permuted(np.tile(np.arange(12), (n, 3, 1)), axis=2)[..., :2])


def library():
    global _library
    if _library is None:
        compiler = shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("Es fehlt ein C-Compiler (gcc oder clang).")
        name = hashlib.sha256(SOURCE.read_bytes() + str(WIDE).encode()).hexdigest()[:16]
        folder = Path(tempfile.gettempdir()) / f"skyjo_backprop_{os.getuid() if hasattr(os, 'getuid') else 0}"
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / f"{name}.so"
        if not path.exists():
            part = folder / f"{name}.{os.getpid()}"
            subprocess.run([compiler, "-O3", "-march=native", "-ffast-math", *WIDE, "-shared", "-fPIC",
                            str(SOURCE), "-o", str(part)], check=True)
            part.replace(path)
        _library = ctypes.CDLL(str(path))
    return _library


def spiele(groups, seats, rounds):
    """Auf Sitz s von Runde g spielt das Netz `seats[g, s]`, gezählt über alle `groups` hinweg.

    groups: Liste von Arrays (B, D), jede Art aus `netz.ART`. Rückgabe: score (mit Verdopplung), raw und
    turns je (G, 3), finisher (G,), dort -1 bei Stillstand nach 25 Zügen.
    """
    art = np.concatenate([np.full(len(g), ART[g.shape[1]], dtype=np.int32) for g in groups])
    genomes = np.ascontiguousarray(np.concatenate([einheitlich(g) for g in groups]), dtype=np.float32)
    seats = np.ascontiguousarray(seats, dtype=np.int32)
    decks = np.ascontiguousarray(rounds.decks, dtype=np.int8)
    start = np.ascontiguousarray(rounds.open_slots, dtype=np.int8)
    g = len(decks)
    if seats.shape != (g, 3) or decks.shape != (g, 150) or start.shape != (g, 3, 2):
        raise ValueError("Falsche Form.")
    if seats.min() < FAUSTREGEL or seats.max() >= len(genomes) or start.min() < 0 or start.max() > 11:
        raise ValueError("Unbekannter Bot oder Platz.")
    score, raw, turns = (np.zeros((g, 3), dtype=np.int32) for _ in range(3))
    finisher = np.zeros(g, dtype=np.int32)
    p = [a.ctypes.data_as(ctypes.c_void_p) for a in (genomes, art, seats, decks, start, score, raw, turns, finisher)]
    if library().spielen(len(genomes), p[0], p[1], g, *p[2:]):
        raise MemoryError("Zu wenig Speicher.")
    return {"score": score.astype(np.int64), "raw": raw.astype(np.int64),
            "turns": turns.astype(np.int64), "finisher": finisher.astype(np.int64)}


SPALTEN = ("runde", "spieler", "zug_nr", "phase", "verdeckt", "letzte", "zuege", "bot", "bester", "gewinn", "varianz",
           "score_abstand", "vorne", "vorne_varianz", "bot_endet", "bester_endet")


def luft(genome, rounds, jede, n1, n2, n3, seed):
    """Was der beste Zug statt dem des Bots bringt, siehe `luft` in spiel.c.

    Rückgabe: dict mit einem Array je Name in SPALTEN und die Zahl aller Entscheidungen."""
    genome_ = einheitlich(genome[None])[0]
    g = len(rounds.decks)
    decks = np.ascontiguousarray(rounds.decks, dtype=np.int8)
    start = np.ascontiguousarray(rounds.open_slots, dtype=np.int8)
    space = 200 * g // jede + 100
    rows, count = np.zeros((space, len(SPALTEN)), dtype=np.float32), np.zeros(1, dtype=np.int32)
    p = [a.ctypes.data_as(ctypes.c_void_p) for a in (genome_, decks, start, rows, count)]
    n = library().luft(p[0], ART[len(genome)], g, p[1], p[2], jede, n1, n2, n3, ctypes.c_uint64(seed), space, p[3], p[4])
    if n < 0:
        raise MemoryError("Zu wenig Speicher.")
    return dict(zip(SPALTEN, rows[:n].T)), int(count[0])


def gegenprobe(genome, rounds, ab, n1, n2, seed):
    """Echte Runden mit einem Spieler, der seine Züge durch Proben verbessert: Punkte (G, 3), Zahl der Abweichungen."""
    genome_ = einheitlich(genome[None])[0]
    g = len(rounds.decks)
    decks = np.ascontiguousarray(rounds.decks, dtype=np.int8)
    start = np.ascontiguousarray(rounds.open_slots, dtype=np.int8)
    score, count = np.zeros((g, 3), dtype=np.int32), np.zeros(1, dtype=np.int32)
    p = [a.ctypes.data_as(ctypes.c_void_p) for a in (genome_, decks, start, score, count)]
    if library().gegenprobe(p[0], ART[len(genome)], g, p[1], p[2], ab, n1, n2, ctypes.c_uint64(seed), p[3], p[4]):
        raise MemoryError("Zu wenig Speicher.")
    return score.astype(np.int64), int(count[0])


# --- Brücke zu PyTorch -------------------------------------------------------------------------

def _zeiger(*arrays):
    return [a.ctypes.data_as(ctypes.c_void_p) for a in arrays]


def _parallel(job, parts):
    library()
    with ThreadPoolExecutor(KERNE) as workers:
        return list(workers.map(job, range(parts)))


def mitschreiben(groups, seats, learns, rounds, neugier, jede, seed):
    """Spielt Runden und gibt Züge der Sitze mit `learns` zurück: Eingaben (N, 4, 58), Punktabstand am Ende (N,),
    Nummer der Runde (N,)."""
    art = np.concatenate([np.full(len(g), ART[g.shape[1]], dtype=np.int32) for g in groups])
    genomes = np.ascontiguousarray(np.concatenate([einheitlich(g) for g in groups]), dtype=np.float32)
    seats, learns = (np.ascontiguousarray(a, dtype=np.int32) for a in (seats, learns))
    cuts = np.linspace(0, len(seats), 4 * KERNE + 1).astype(int)

    def part(i):
        a, b = cuts[i], cuts[i + 1]
        space = int(learns[a:b].sum()) * 50 // jede + 100
        x, y, r = np.empty((space, 232), np.float32), np.empty(space, np.float32), np.empty(space, np.int32)
        decks, start = np.ascontiguousarray(rounds.decks[a:b], np.int8), np.ascontiguousarray(rounds.open_slots[a:b], np.int8)
        n = library().mitschreiben(len(genomes), *_zeiger(genomes, art), int(b - a), *_zeiger(seats[a:b], learns[a:b], decks, start),
                                   ctypes.c_float(neugier), jede, ctypes.c_uint64(seed * 1000 + i), space, *_zeiger(x, y, r))
        return x[:n], y[:n], r[:n] + a

    x, y, r = (np.concatenate(p) for p in zip(*_parallel(part, 4 * KERNE)))
    return x.reshape(-1, 4, 58), y, r


def vergleiche(genome, danach, rounds, ab, jede, frueh, n, neugier, seed):
    """Stellungen mit allen Zügen und deren mittlerem Punktabstand aus n Proben, als Array von Bytes (N, Größe)."""
    size = library().vergleich_groesse()
    g1, g2 = einheitlich(genome[None])[0], einheitlich(danach[None])[0]
    cuts = np.linspace(0, len(rounds.decks), 4 * KERNE + 1).astype(int)

    def part(i):
        a, b = cuts[i], cuts[i + 1]
        space = int(b - a) * 130 // jede + 100
        out = np.zeros((space, size), np.uint8)
        decks, start = np.ascontiguousarray(rounds.decks[a:b], np.int8), np.ascontiguousarray(rounds.open_slots[a:b], np.int8)
        m = library().vergleiche(*_zeiger(g1), ART[len(genome)], *_zeiger(g2), ART[len(danach)], int(b - a), *_zeiger(decks, start),
                                 ab, jede, frueh, n, ctypes.c_float(neugier), ctypes.c_uint64(seed * 1000 + i), space, *_zeiger(out))
        return out[:m].copy()

    return np.concatenate(_parallel(part, 4 * KERNE))


def auspacken(v, which):
    """Ausgewählte Vergleiche als Zeilen: Eingaben (Z, 4, 58), Anteil (Z,) und Zug (Z,) jeder Zeile,
    dann je Zug (M,) der gemessene Wert und die Nummer der Stellung."""
    which, space = np.ascontiguousarray(which, np.int64), len(which) * 75
    x, part, move = np.empty((space, 232), np.float32), np.empty(space, np.float32), np.empty(space, np.int64)
    value, position, count = np.empty(24 * len(which), np.float32), np.empty(24 * len(which), np.int64), np.zeros(1, np.int32)
    n = library().auspacken(*_zeiger(v, which), len(which), space, *_zeiger(x, part, move, value, position, count))
    if n < 0:
        raise MemoryError("Zu viele Zeilen.")
    m = int(count[0])
    return x[:n].reshape(-1, 4, 58), part[:n], move[:n], value[:m], position[:m]


def abstand(genome, rivals, n, seed):
    """Punktabstand des Bots allein gegen zwei Gegner (Genome oder REGELBOT) in n Runden: Mittel und doppelter Standardfehler."""
    nets = [genome[None], *[r[None] for r in rivals if not isinstance(r, int)]]
    number = [REGELBOT if isinstance(r, int) else 1 + sum(not isinstance(q, int) for q in rivals[:k]) for k, r in enumerate(rivals)]
    rounds, i = neue_runden(n, np.random.default_rng([seed, 47])), np.arange(n)
    seats = np.zeros((n, 3), dtype=int)
    for k in range(2):
        seats[i, (i + 1 + k) % 3] = number[k]
    cuts = np.linspace(0, n, KERNE + 1).astype(int)
    parts = _parallel(lambda c: spiele(nets, seats[cuts[c]:cuts[c + 1]], Runden(rounds.decks[cuts[c]:cuts[c + 1]],
                                                                             rounds.open_slots[cuts[c]:cuts[c + 1]])), KERNE)
    score, finisher = (np.concatenate([p[k] for p in parts]) for k in ("score", "finisher"))
    own = score[i, i % 3]
    margin = (score.sum(axis=1) - own) / 2 - own - 20 * (finisher < 0)
    return margin.mean(), 2 * margin.std() / n**.5
