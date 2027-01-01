"""Prüft jeden Zug aufgezeichneter App-Runden: alle Züge oft zu Ende gespielt, gezählt wird der Punktabstand.

    python backprop/runden_pruefen.py RUNDEN.json [Proben=4000]

Ersetzt handy/analyse.js, rechnet in C und darum viel schneller. Braucht Node.js zum Nachspielen der Aufzeichnung.
Die Kosten sind der Rückstand auf den besten Zug. Eine Hälfte der Proben wählt ihn aus, die andere misst.
"""
import ctypes
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from netz import ART, einheitlich, lade
from spiel import KERNE, library

HERE = Path(__file__).resolve().parent
TISCH = np.dtype([("w", "i1", (3, 12)), ("s", "i1", (3, 12)), ("dran", "i4"), ("beender", "i4"), ("zuege", "i4", 3),
                  ("ablage", "i4"), ("pos", "i4"), ("unbekannt", "i4", 15)])
JS = """
const S = require('./spiel.js'), g = S.ladeBot(require('./bot.js')), aus = [];
for (const d of JSON.parse(require('fs').readFileSync(0))) d.zuege.forEach((z, i) => {
  const r = S.nachspielen(d, i), p = r.dran, alle = [], unb = Array(15).fill(10); unb[0] = 5; unb[2] = 15;
  r.werte.forEach((w, q) => w.forEach((v, s) => { if (r.sicht[q][s] === S.OFFEN) unb[v + 2]--; }));
  r.ablage.forEach(v => unb[v + 2]--); if (r.gezogen !== null) unb[r.gezogen + 2]--;
  const nr = a => a.art === 'ziehen' ? 12 : a.slot + (a.art === 'abwerfen' ? 12 : 0);
  for (const a of S.alleZuege(g, r)) alle.push([nr(a), a.score]);
  aus.push({ id: d.id, i, p, unb, werte: r.werte, sicht: r.sicht, beender: r.beender, zuege: r.zuege, ablage: S.oben(r),
             spielen: r.phase === 'ziehen' ? 0 : 1, karte: r.phase === 'ziehen' ? S.oben(r) : r.gezogen, alle,
             gespielt: nr(z), bot: nr(S.botZug(g, r)), notiz: (d.notizen || {})[i] || '' });
});
console.log(JSON.stringify(aus));
"""


def text(o, zug):
    if not o["spielen"] and zug == 12:
        return "ziehen"
    s, ort = zug % 12, f"Reihe {zug % 12 // 4 + 1} Spalte {zug % 4 + 1}"
    da = "verdeckt" if o["sicht"][o["p"]][s] == 0 else o["werte"][o["p"]][s]
    if zug >= 12:
        return f"{o['karte']} abwerfen, {ort} aufdecken"
    return f"{o['karte']} {'von Ablage ' if not o['spielen'] else ''}auf {ort} ({da})"


def brett(o, p):
    cell = [("??" if z == 0 else "--" if z == 2 else str(w)).rjust(3) for w, z in zip(o["werte"][p], o["sicht"][p])]
    return ["".join(cell[i:i + 4]) for i in (0, 4, 8)]


def messe(o, genom, art, n, seed=1):
    """Je Zug (gleichwertige nur einmal): Zugnummer, Netzscore, mittlerer Abstand und Werte aller Proben."""
    t = np.zeros(1, TISCH)
    t["w"], t["s"], t["dran"], t["beender"] = o["werte"], o["sicht"], o["p"], o["beender"]
    t["zuege"], t["ablage"], t["unbekannt"] = o["zuege"], o["ablage"], o["unb"]
    seen = {}
    for z, s in o["alle"]:
        seen.setdefault((round(s, 4), z >= 12), z)
    gleich = {z: seen[(round(s, 4), z >= 12)] for z, s in o["alle"]}
    zuege = np.array(list(seen.values()), np.int32)
    d = np.empty((n, len(zuege)), np.float32)
    zeiger = [a.ctypes.data_as(ctypes.c_void_p) for a in (genom, t, zuege, d)]
    library().bewerten(zeiger[0], art, zeiger[1], o["karte"], o["spielen"], zeiger[2], len(zuege), n, ctypes.c_uint64(seed), zeiger[3])
    return zuege, d, gleich


def main():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    runden = [r.get("data", r) for r in json.load(open(sys.argv[1]))]
    out = subprocess.run(["node", "-e", JS], input=json.dumps(runden), capture_output=True, text=True, check=True, cwd=HERE / "handy")
    lage, roh = json.loads(out.stdout), lade("tisch_bot_weltmeister")
    genom, art = einheitlich(roh[None])[0], ART[len(roh)]
    library()
    with ThreadPoolExecutor(KERNE) as workers:
        ergebnis = list(workers.map(lambda o: messe(o, genom, art, n * (10 if o["notiz"] else 1)), lage))
    summe = {}
    for o, (zuege, d, gleich) in zip(lage, ergebnis):
        half, k = len(d) // 2, {z: i for i, z in enumerate(zuege)}
        best = d[:half].mean(axis=0).argmax()
        mein, bot = k[gleich[o["gespielt"]]], k[gleich[o["bot"]]]
        diff = d[half:, [best]] - d[half:]
        kosten, fehler = diff.mean(axis=0), 2 * diff.std(axis=0) / half**.5
        a = summe.setdefault((o["id"], o["p"]), [0, 0, 0])
        a[0] += kosten[mein]; a[1] += kosten[bot]; a[2] += 1
        if not (o["notiz"] or kosten[mein] > max(0.5, 1.5 * fehler[mein])):
            continue
        boards = [brett(o, (o["p"] + q) % 3) for q in range(3)]
        print(f"\n[{o['id'][-4:]} Schritt {o['i']}] Spieler {o['p']} (dann Nachspieler, Vorspieler)" + (", letzte Runde" if o["beender"] >= 0 else ""))
        print("\n".join("    |  ".join(b[i] for b in boards) for i in range(3)))
        print(f"  gespielt {text(o, zuege[mein])}: Kosten {kosten[mein]:.2f} ± {fehler[mein]:.2f}   Bot {text(o, zuege[bot])}: {kosten[bot]:.2f}")
        for i in np.argsort(-d.mean(axis=0))[:6]:
            print(f"     {d[:, i].mean():+6.2f}  {text(o, zuege[i])}")
        if o["notiz"]:
            print("  Notiz:", o["notiz"])
    print("\nRunde, Spieler, Kosten gespielt, Kosten Weltmeister, Entscheidungen")
    for key, a in summe.items():
        print(key[0][-4:], key[1], *(f"{x:.2f}" for x in a[:2]), a[2])


if __name__ == "__main__":
    main()
