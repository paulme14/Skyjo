"""Prüft spiel.js der Handyversion gegen spiel.c: dieselben Runden, gleiche Punkte, Züge und Beender.
Start: python backprop/handy/test_handy.py (braucht Node.js und gcc oder clang)"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from netz import NEURONEN, UNBENUTZT, lade  # noqa: E402
from spiel import neue_runden, spiele  # noqa: E402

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


def vergleiche_js(name, groups, n, seed):
    rng = np.random.default_rng(seed)
    bots = [g for group in groups for g in group]
    rounds, seats = neue_runden(n, rng), rng.integers(len(bots), size=(n, 3))
    want = spiele(groups, seats, rounds)
    data = json.dumps({"bots": [base64.b64encode(g.astype("<f4").tobytes()).decode() for g in bots],
                       "runden": [[d.tolist(), o.tolist(), s.tolist()]
                                  for d, o, s in zip(rounds.decks, rounds.open_slots, seats)]})
    out = subprocess.run(["node", "-e", JS], input=data, capture_output=True, text=True, cwd=HERE, check=True)
    wrong = []
    for i, got in enumerate(json.loads(out.stdout)):
        expected = [*want["score"][i].tolist(), *want["turns"][i].tolist(), int(want["finisher"][i])]
        if (got is None) != (expected[-1] < 0) or (got and got != expected):
            wrong.append((i, got, expected))
    print(f"{name}: {n - len(wrong)} von {n} Runden gleich, Punkte im Schnitt {want['score'].mean():.2f}, Abweichungen {wrong[:3]}")
    return len(wrong) <= max(1, n // 300)           # Gleichstand bis auf Rundung darf einmal anders ausgehen


rng = np.random.default_rng(5)
app = (HERE / "bot.js").read_text().split("const BOT = '")[1].split("'")[0]
bot = np.frombuffer(base64.b64decode(app), "<f4")   # genau der Bot, der in der App spielt
noisy = bot + rng.normal(0, 0.1, (5, len(bot))).astype(np.float32)
noisy[:, UNBENUTZT * NEURONEN:(UNBENUTZT + 1) * NEURONEN] = 0
ok = [vergleiche_js("Bot der App", [bot[None]], 300, 1),
      vergleiche_js("Mutierte Kopien", [noisy], 200, 2),
      vergleiche_js("Mit dem Großmeister am Tisch", [bot[None], lade("tisch_bot_grossmeister")[None]], 200, 3)]
sys.exit(not all(ok))
