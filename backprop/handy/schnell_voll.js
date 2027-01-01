// Volles oder mehrstufiges Netz mit denselben Entscheidungen wie S.botZug, aber viel schneller.
// Gleicher Rechenweg wie `waehle_voll` in spiel.c. Nur für analyse.js, geprüft in test_analyse.js.
const S = require('./spiel.js');
const ZU = 15, WEG = 16;

module.exports = function schnellVoll(g) {
  const MEHR = g.length === S.MEHR, N = MEHR ? 64 : g.length / 60, BIAS = 58 * N, AUS = BIAS + N, fest = new Map();
  // Beitrag dreier Kartenarten ohne alles, was vom Tisch abhängt. Dreier zählen als entfernt.
  function spalte(a, b, d) {
    if (a === b && b === d && a < 15) a = b = d = WEG;
    const nr = (a * 18 + b) * 18 + d;
    let e = fest.get(nr);
    if (e) return e;
    const k = a === b || a === d ? a : b === d ? b : ZU, v = new Float64Array(N);
    for (let h = 0; h < N; h++) {
      for (const x of [a, b, d]) v[h] += g[x * N + h] / 3 + (x < 15 ? (x - 2) / 36 * g[18 * N + h] : 0);
      if (k < ZU) v[h] += g[19 * N + h] + (k - 2) / 12 * g[20 * N + h];
    }
    e = { v, karten: [a, b, d].filter(x => x < 15).sort((x, y) => y - x), frei: a !== WEG && [a, b, d].every(x => x > 2) ? 1 : 0 };
    fest.set(nr, e);
    return e;
  }

  return function zug(r) {
    const p = r.dran, nach = (p + 1) % 3, vor = (p + 2) % 3, code = [], unb = Array(15).fill(10), bei = [null, null];
    unb[0] = 5; unb[2] = 15;
    let zu = 0;
    for (let s = 0; s < 12; s++) { const v = r.sicht[p][s]; code.push(v === S.ZU ? (zu++, ZU) : v === S.WEG ? WEG : r.werte[p][s] + 2); }
    for (let q = 0; q < 3; q++) for (let s = 0; s < 12; s++) if (r.sicht[q][s] === S.OFFEN) unb[r.werte[q][s] + 2]--;
    for (const v of r.ablage) unb[v + 2]--;
    if (r.gezogen !== null) unb[r.gezogen + 2]--;
    const rest = unb.reduce((a, b) => a + b, 0);
    for (const [i, q] of [nach, vor].entries()) {
      bei[i] = new Int8Array(15);
      for (let s = 0; s < 12; s++) if (r.sicht[q][s] === S.OFFEN) bei[i][r.werte[q][s] + 2]++;
    }
    const dreierBei = new Int8Array(15);
    if (nach !== r.beender) for (let c = 0; c < 4; c++) for (const [a, b] of [[c, c + 4], [c, c + 8], [c + 4, c + 8]])
      if (r.sicht[nach][a] === S.OFFEN && r.sicht[nach][b] === S.OFFEN && r.werte[nach][a] === r.werte[nach][b]) dreierBei[r.werte[nach][a] + 2] = 1;
    const v1 = S.verdeckt(r, nach), v2 = S.verdeckt(r, vor), o1 = S.summeOffen(r, nach), o2 = S.summeOffen(r, vor);
    const schnellster = Math.min(v1, v2), rivale = Math.min(o1 + 5 * v1, o2 + 5 * v2), eigen = S.summeOffen(r, p);
    const letzte = r.beender >= 0, endet = zu === 1 && !letzte;

    const grund = new Float64Array(N), plus = (ziel, a, i) => { if (a) for (let h = 0, j = i * N; h < N; h++) ziel[h] += a * g[j + h]; };
    for (let h = 0; h < N; h++) grund[h] = g[BIAS + h];
    plus(grund, letzte ? 1 : 0, 22);
    unb.forEach((n, k) => plus(grund, 10 * (n / rest - (k === 0 ? 5 : k === 2 ? 15 : 10) / 150), 29 + k));
    [v1 / 12, o1 / 36, v2 / 12, o2 / 36].forEach((a, i) => plus(grund, a, 51 + i));
    const mitTisch = new Map();                     // Spalte samt Karten der Nachbarn und unbekannten Karten
    const ganz = e => {
      let v = mitTisch.get(e);
      if (!v) {
        v = e.v.slice();
        e.karten.forEach((k, i) => { plus(v, bei[1][k], 26 + i); plus(v, unb[k] / 5, 44 + i); plus(v, bei[0][k], 47 + i); });
        mitTisch.set(e, v);
      }
      return v;
    };
    // Eingaben, die nur vom Zug abhängen. ab: abgelegte Karte, ZU = unbekannt, -1 = keine.
    const bias = (zieht, offen, ende, vorsprung, ab) => {
      const b = grund.slice();
      plus(b, zieht, 21); plus(b, Math.max(0, offen - schnellster) / 12, 23);
      if (ende) { plus(b, 1, 24); plus(b, vorsprung / 36, 25); }
      if (ab === ZU) plus(b, 1, 57);
      else if (ab >= 0) { plus(b, dreierBei[ab], 55); plus(b, (ab - 2) / 12, 56); }
      return b;
    };
    const wert = (e, b, frei) => {
      const v = ganz(e), f = frei / 3;
      const y = new Float64Array(9);                // Spaltenwert und die 8 Zahlen für die zweite Stufe
      for (let h = 0; h < N; h++) {
        const x = v[h] + b[h] + f * g[50 * N + h];
        if (x <= 0) continue;
        y[0] += x * g[AUS + h];
        if (MEHR) for (let i = 0; i < 8; i++) y[i + 1] += x * g[60 * N + h * 8 + i];
      }
      return y;
    };
    const stufe2 = y => {
      if (!MEHR) return y[0];
      let summe = y[0];
      for (let j = 0, u = 68 * N; j < 32; j++) {
        let a = g[u + 256 + j];
        for (let i = 0; i < 8; i++) a += y[i + 1] * g[u + i * 32 + j];
        if (a > 0) summe += a * g[u + 288 + j];
      }
      return summe;
    };
    const jetzt = [0, 1, 2, 3].map(c => spalte(code[c], code[c + 4], code[c + 8]));
    const board = (c, e, b, merken) => {
      let alle = e.frei;
      const y = new Float64Array(9), dazu = z => { for (let i = 0; i < 9; i++) y[i] += z[i]; };
      for (let x = 0; x < 4; x++) if (x !== c) alle += jetzt[x].frei;
      for (let x = 0; x < 4; x++) if (x !== c) {
        const f = alle - jetzt[x].frei, nr = x * 4 + f;
        const z = merken && merken[nr] !== undefined ? merken[nr] : wert(jetzt[x], b, f);
        if (merken) merken[nr] = z;
        dazu(z);
      }
      dazu(wert(e, b, alle - e.frei));
      return stufe2(y);
    };
    const ziehen = r.phase === 'ziehen', karte = (ziehen ? S.oben(r) : r.gezogen) + 2, arten = [], slots = [], scores = [];
    const dazu = (art, s, y) => { arten.push(art); slots.push(s); scores.push(y); };
    const rest2 = s => [code[(s + 4) % 12], code[(s + 8) % 12]], schon = new Map();
    for (let s = 0; s < 12; s++) if (code[s] !== WEG) {
      const [a, b] = rest2(s), dreier = a === karte && b === karte, deckt = code[s] === ZU, nr = (s & 3) * 18 + code[s];
      if (!schon.has(nr)) {
        const eigene = eigen + karte - 2 - (deckt ? 0 : code[s] - 2) - (dreier ? 3 * (karte - 2) : 0);
        schon.set(nr, board(s & 3, spalte(karte, a, b), bias(0, zu - (deckt ? 1 : 0), deckt && endet, rivale - eigene, dreier ? karte : code[s])));
      }
      dazu(ziehen ? 'ablage' : 'legen', s, schon.get(nr));
    }
    if (ziehen) dazu('ziehen', -1, board(0, jetzt[0], bias(1, zu, false, 0, -1)));
    else if (zu) {
      const normal = bias(0, zu - 1, false, 0, karte), merken = [], auf = [];
      for (let s = 0; s < 12; s++) if (code[s] === ZU) {
        const c = s & 3, [a, b] = rest2(s);
        if (auf[c] === undefined) {
          let y = 0;
          for (let k = 0; k < 15; k++) if (unb[k]) {
            const dreier = a === k && b === k, e = spalte(k, a, b);
            y += unb[k] * (dreier || endet
              ? board(c, e, bias(0, zu - 1, endet, rivale - eigen - (dreier ? -2 : 1) * (k - 2), dreier ? k : karte)) : board(c, e, normal, merken));
          }
          auf[c] = y / rest;
        }
        dazu('abwerfen', s, auf[c]);
      }
    }
    const hoch = Math.max(...scores), i = scores.findIndex(y => y >= hoch - S.GLEICH);
    return { art: arten[i], slot: slots[i] };
  };
};
