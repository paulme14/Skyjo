"""Prüft die Handyversion gegen tisch_engine.py, net.py und schnell.c.
Start: python neustart/handy/test_handy.py (braucht Node.js und gcc oder clang)

Dieselben Runden in Python und in JavaScript. Punkte, Züge und Beender müssen übereinstimmen.
Das Spaltennetz rechnet in Python mit NumPy, volle Netze (voll_net.py) rechnen in C.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import schnell  # noqa: E402
from tisch_engine import NOBODY, make_table_rounds  # noqa: E402
from tisch_fitness import load_table_bot, play_table  # noqa: E402
from voll_net import FULL_INPUTS, UNUSED, add_full, random_full  # noqa: E402

JS = """
const S = require('./spiel.js'), {bots, runden} = JSON.parse(require('fs').readFileSync(0));
const g = bots.map(S.ladeBot);
console.log(JSON.stringify(runden.map(([karten, offen, sitze]) => {
  const r = S.neueRunde(karten);
  offen.forEach((slots, p) => slots.forEach(s => { r.sicht[p][s] = S.OFFEN; }));
  r.phase = 'ziehen';
  while (r.phase !== 'ende' && (r.beender >= 0 || Math.min(...r.zuege) < 25)) S.ausfuehren(r, S.botZug(g[sitze[r.dran]], r));
  if (r.phase !== 'ende') return null;
  return [...S.punkte(r).summe, ...r.zuege, r.beender];
})));
"""


def compare(name, play, genomes, n, seed):
    """genomes: Liste von Arrays (B, D). Anteil der Runden, die in JavaScript anders laufen."""
    rng = np.random.default_rng(seed)
    bots = [g for group in genomes for g in group]
    rounds, seats = make_table_rounds(n, rng), rng.integers(len(bots), size=(n, 3))
    want = play(genomes, seats, rounds)
    data = json.dumps({"bots": [base64.b64encode(g.astype("<f4").tobytes()).decode() for g in bots],
                       "runden": [[d.tolist(), o.tolist(), s.tolist()]
                                  for d, o, s in zip(rounds.decks, rounds.open_slots, seats)]})
    out = subprocess.run(["node", "-e", JS], input=data, capture_output=True, text=True, cwd=HERE, check=True)
    different = []
    for i, got in enumerate(json.loads(out.stdout)):
        expected = [*want["score"][i].tolist(), *want["turns"][i].tolist(), int(want["finisher"][i])]
        if (got is None) != (expected[-1] == NOBODY) or (got and got != expected):
            different.append((i, got, expected))
    print(f"{name}: {n - len(different)} von {n} Runden gleich, Punkte im Schnitt {want['score'].mean():.2f}, "
          f"Stillstand {np.mean(want['finisher'] < 0):.0%}, Abweichungen {different[:3]}")
    # Einzelne Runden dürfen abweichen, wenn zwei Netzscores bis auf Rundung gleich sind.
    return len(different) <= max(1, n // 500)


rng = np.random.default_rng(5)
champion = load_table_bot(HERE.parent / "bots_trainiert" / "tisch_bot_meister.npz")[None]
noisy = np.repeat(add_full(champion), 6, axis=0)
noisy += rng.normal(0, 0.15, noisy.shape).astype(np.float32)
noisy[:, UNUSED * 64:(UNUSED + 1) * 64] = 0
loose = random_full(6, rng, 64)
loose[:, FULL_INPUTS * 64:(FULL_INPUTS + 1) * 64] = rng.normal(0, 0.3, (6, 64))
ok = [compare("Meister", play_table, [champion], 1500, 99),
      compare("Volle Netze und Meister", schnell.play_table, [noisy, champion], 200, 1),
      compare("Zufällige volle Netze", schnell.play_table, [loose], 80, 2)]
sys.exit(not all(ok))
