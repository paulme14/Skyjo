"""Prüft die Handyversion gegen tisch_engine.py und net.py.
Start: python neustart/handy/test_handy.py (braucht Node.js)

Drei Bots spielen dieselben Runden in Python und in JavaScript. Punkte, Züge
und Beender müssen übereinstimmen.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tisch_engine import NOBODY, make_table_rounds  # noqa: E402
from tisch_fitness import load_table_bot, play_table  # noqa: E402

N = 1500
JS = """
const S = require('./spiel.js'), BOT = require('./bot.js'), g = S.ladeBot(BOT);
const runden = JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(runden.map(([karten, offen]) => {
  const r = S.neueRunde(karten);
  offen.forEach((slots, p) => slots.forEach(s => { r.sicht[p][s] = S.OFFEN; }));
  r.phase = 'ziehen';
  while (r.phase !== 'ende' && (r.beender >= 0 || Math.min(...r.zuege) < 25)) S.ausfuehren(r, S.botZug(g, r));
  if (r.phase !== 'ende') return null;
  return [...S.punkte(r).summe, ...r.zuege, r.beender];
})));
"""

bot = load_table_bot(HERE.parent / "bots_trainiert" / "tisch_bot_meister.npz")
rounds = make_table_rounds(N, np.random.default_rng(99))
want = play_table(bot[None], np.zeros((N, 3), dtype=int), rounds)
data = json.dumps([[d.tolist(), o.tolist()] for d, o in zip(rounds.decks, rounds.open_slots)])
out = subprocess.run(["node", "-e", JS], input=data, capture_output=True, text=True, cwd=HERE, check=True)
different = []
for i, got in enumerate(json.loads(out.stdout)):
    expected = [*want["score"][i].tolist(), *want["turns"][i].tolist(), int(want["finisher"][i])]
    if (got is None) != (expected[-1] == NOBODY) or (got and got != expected):
        different.append((i, got, expected))
print(f"{N - len(different)} von {N} Runden gleich, Punkte im Schnitt {want['score'].mean():.2f}")
print("Abweichungen:", different[:5])
# Einzelne Runden dürfen abweichen, wenn zwei Netzscores bis auf Rundung gleich sind.
sys.exit(len(different) > N // 500)
