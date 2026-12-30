"""`play_table` in C, etwa zehnmal so schnell. Nur für Spaltennetze und Regelbots, braucht gcc oder clang.

Freiwillig: Ohne Compiler läuft alles wie bisher mit NumPy. Die Regeln stehen maßgeblich in
tisch_engine.py, `test_schnell.py` vergleicht beide Wege Runde für Runde.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from spalten_net import NEURONS

SOURCE = Path(__file__).parent / "schnell.c"
_libraries = {}


def library(neurons):
    """Übersetzt schnell.c beim ersten Aufruf in den Ordner für temporäre Dateien."""
    if neurons not in _libraries:
        compiler = shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("Für den schnellen Weg fehlt ein C-Compiler (gcc oder clang).")
        name = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16] + f"_{neurons}"
        folder = Path(tempfile.gettempdir()) / f"skyjo_schnell_{os.getuid() if hasattr(os, 'getuid') else 0}"
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / f"{name}.so"
        if not path.exists():
            part = folder / f"{name}.{os.getpid()}"
            subprocess.run([compiler, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", f"-DH={neurons}",
                            str(SOURCE), "-o", str(part)], check=True)
            part.replace(path)
        _libraries[neurons] = ctypes.CDLL(str(path))
    return _libraries[neurons]


def play_table(genomes, seats, rounds):
    """Wie `tisch_fitness.play_table`, `genomes` ist ein Array (B, 992 oder 1984)
    oder eine Liste davon. Alle Netze müssen gleich viele Neuronen haben, siehe `grow`."""
    groups = genomes if isinstance(genomes, (list, tuple)) else [genomes]
    genomes = np.ascontiguousarray(np.concatenate(groups), dtype=np.float32)
    seats = np.ascontiguousarray(seats, dtype=np.int32)
    decks = np.ascontiguousarray(rounds.decks, dtype=np.int8)
    start = np.ascontiguousarray(rounds.open_slots, dtype=np.int8)
    g = len(decks)
    if genomes.shape[1] not in NEURONS or seats.shape != (g, 3) or decks.shape != (g, 150) or start.shape != (g, 3, 2):
        raise ValueError("Falsche Form, erlaubt sind nur Spaltennetze am Dreiertisch.")
    if seats.min() < -1 or seats.max() >= len(genomes) or start.min() < 0 or start.max() > 11:
        raise ValueError("Unbekannter Bot oder Slot.")
    score, raw, turns = (np.zeros((g, 3), dtype=np.int32) for _ in range(3))
    finisher = np.zeros(g, dtype=np.int32)
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (seats, decks, start, score, raw, turns, finisher)]
    if library(NEURONS[genomes.shape[1]]).spielen(len(genomes), genomes.ctypes.data_as(ctypes.c_void_p), g, *pointers):
        raise MemoryError("Zu wenig Speicher.")
    return {"score": score.astype(np.int64), "raw": raw.astype(np.int64),
            "turns": turns.astype(np.int64), "finisher": finisher.astype(np.int64)}
