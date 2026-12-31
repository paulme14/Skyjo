"""Spielt Runden mit dem einfachen Rechenweg in tests/referenz.js (braucht Node.js)."""
import base64
import json
import subprocess
from pathlib import Path

JS = """
const S = require('./referenz.js'), {bots, runden} = JSON.parse(require('fs').readFileSync(0));
const g = bots.map(S.ladeBot), zahlen = [];
S.merke = z => { if (Math.random() < 0.05) zahlen.push(z.slice()); };
const spiele = runden.map(([karten, offen, sitze]) => {
  const r = S.neueRunde(karten);
  offen.forEach((slots, p) => slots.forEach(s => { r.sicht[p][s] = S.OFFEN; }));
  r.phase = 'ziehen';
  while (r.phase !== 'ende' && (r.beender >= 0 || Math.min(...r.zuege) < 25)) S.ausfuehren(r, S.botZug(g[sitze[r.dran]], r));
  return r.phase !== 'ende' ? null : [...S.punkte(r).summe, ...r.zuege, r.beender];
});
console.log(JSON.stringify({spiele, zahlen}));
"""


def spiele_js(bots, seats, rounds):
    """Je Runde [Punkte x3, Züge x3, Beender] oder None bei Stillstand, dazu eine Stichprobe der 8 Zahlen."""
    data = json.dumps({"bots": [base64.b64encode(g.astype("<f4").tobytes()).decode() for g in bots],
                       "runden": [[d.tolist(), o.tolist(), s.tolist()]
                                  for d, o, s in zip(rounds.decks, rounds.open_slots, seats)]})
    out = subprocess.run(["node", "-e", JS], input=data, capture_output=True, text=True, check=True,
                         cwd=Path(__file__).parent)
    out = json.loads(out.stdout)
    return out["spiele"], out["zahlen"]
