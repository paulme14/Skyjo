"""Prüft das Training im Kleinen. Start: python mehrstufig/tests/test_training.py"""
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import training  # noqa: E402
from netz import NEURONEN, UNBENUTZT, ZWEITE_STUFE  # noqa: E402

options = dict(rounds=60, population=20, growth=2.0)
training.VALIDIERUNG = training.neue_runden(600, np.random.default_rng(1))


class Stop(Exception):
    pass


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    whole = training.trainiere(25, 3, folder / "a", **options)
    real, calls = training.neue_runden, []

    def broken(n, rng):
        calls.append(n)
        if len(calls) == 18:
            raise Stop
        return real(n, rng)

    training.neue_runden = broken
    try:
        training.trainiere(25, 3, folder / "b", **options)
    except Stop:
        pass
    training.neue_runden = real
    again = training.trainiere(25, 3, folder / "b", kerne=3, **options)
    ends = [pickle.loads((folder / f"{n}.stand").read_bytes()) for n in "ab"]
    without = training.trainiere(12, 3, folder / "c", stufe2=False, **options)
    middle = pickle.loads((folder / "c.stand").read_bytes())["middle"]
assert len(calls) == 18 and (whole == again).all() and (ends[0]["middle"] == ends[1]["middle"]).all()
assert ends[0]["middle"][-32:].any() and not middle[-32:].any()                     # Korrektur lernt, oder eben nicht
assert (middle[:ZWEITE_STUFE.start] != training.RIVALE[0]).any()
assert not ends[0]["middle"][UNBENUTZT * NEURONEN:(UNBENUTZT + 1) * NEURONEN].any()
print("OK, Abbruch und Fortsetzen ergeben dasselbe, Kerne ändern nichts, Korrektur lässt sich abschalten")
