"""`play_table` in C, etwa zehnmal so schnell. Für Spaltennetze, volle Netze und Regelbots, braucht gcc oder clang.

Freiwillig: Ohne Compiler läuft alles wie bisher mit NumPy. Die Regeln stehen maßgeblich in
tisch_engine.py, `test_schnell.py` vergleicht beide Wege Runde für Runde. Volle Netze (voll_net.py)
gibt es nur hier und in der App, `handy/test_handy.py` vergleicht die beiden.
"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from voll_net import NEURONS_ALL, VOLL, add_full

SOURCE = Path(__file__).parent / "schnell.c"
WIDE = ["-mprefer-vector-width=512"] if platform.machine() in ("x86_64", "AMD64") else []
_libraries = {}


def library(neurons):
    """Übersetzt schnell.c beim ersten Aufruf in den Ordner für temporäre Dateien."""
    if neurons not in _libraries:
        compiler = shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("Für den schnellen Weg fehlt ein C-Compiler (gcc oder clang).")
        name = hashlib.sha256(SOURCE.read_bytes() + str(WIDE).encode()).hexdigest()[:16] + f"_{neurons}"
        folder = Path(tempfile.gettempdir()) / f"skyjo_schnell_{os.getuid() if hasattr(os, 'getuid') else 0}"
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / f"{name}.so"
        if not path.exists():
            part = folder / f"{name}.{os.getpid()}"
            subprocess.run([compiler, "-O3", "-march=native", "-ffast-math", *WIDE, "-shared", "-fPIC", f"-DH={neurons}",
                            str(SOURCE), "-o", str(part)], check=True)
            part.replace(path)
        _libraries[neurons] = ctypes.CDLL(str(path))
    return _libraries[neurons]


def play_table(genomes, seats, rounds):
    """Wie `tisch_fitness.play_table`, `genomes` ist ein Array (B, 992 oder 1984)
    oder ein volles Netz (B, 1920 oder 3840) oder eine Liste davon, auch gemischt.
    Alle Netze müssen gleich viele Neuronen haben, siehe `grow`."""
    groups = genomes if isinstance(genomes, (list, tuple)) else [genomes]
    neurons = {NEURONS_ALL.get(group.shape[1]) for group in groups}
    if len(neurons) != 1 or None in neurons:
        raise ValueError("Erlaubt sind nur Spaltennetze und volle Netze mit gleich vielen Neuronen.")
    full = np.concatenate([np.full(len(group), group.shape[1] in VOLL, dtype=np.int32) for group in groups])
    genomes = np.ascontiguousarray(np.concatenate([group if group.shape[1] in VOLL else add_full(group)
                                                   for group in groups]), dtype=np.float32)
    seats = np.ascontiguousarray(seats, dtype=np.int32)
    decks = np.ascontiguousarray(rounds.decks, dtype=np.int8)
    start = np.ascontiguousarray(rounds.open_slots, dtype=np.int8)
    g = len(decks)
    if seats.shape != (g, 3) or decks.shape != (g, 150) or start.shape != (g, 3, 2):
        raise ValueError("Falsche Form, erlaubt sind nur Spaltennetze am Dreiertisch.")
    if seats.min() < -1 or seats.max() >= len(genomes) or start.min() < 0 or start.max() > 11:
        raise ValueError("Unbekannter Bot oder Slot.")
    score, raw, turns = (np.zeros((g, 3), dtype=np.int32) for _ in range(3))
    finisher = np.zeros(g, dtype=np.int32)
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (seats, decks, start, score, raw, turns, finisher)]
    if library(neurons.pop()).spielen(len(genomes), genomes.ctypes.data_as(ctypes.c_void_p),
                                     full.ctypes.data_as(ctypes.c_void_p), g, *pointers):
        raise MemoryError("Zu wenig Speicher.")
    return {"score": score.astype(np.int64), "raw": raw.astype(np.int64),
            "turns": turns.astype(np.int64), "finisher": finisher.astype(np.int64)}
