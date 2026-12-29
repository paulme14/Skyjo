// Spielregeln und Bot, ohne Oberfläche. Die Regeln entsprechen tisch_engine.py,
// das Netz entspricht net.py und encoding.py. Geprüft mit test_handy.py.
const Spiel = (() => {
  const ZU = 0, OFFEN = 1, WEG = 2;                 // Zustand eines Slots
  const SPIELER = 3, SLOTS = 12, SPALTEN = 4;
  const NEURONEN = 32, EINGABEN = 80;

  const reihe = n => Array.from({ length: n }, (_, i) => i);
  const zufall = n => Math.floor(Math.random() * n);
  function mischen(a) {
    for (let i = a.length - 1; i > 0; i--) { const j = zufall(i + 1); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  function kartensatz() {
    const a = [];
    for (let w = -2; w <= 12; w++) for (let i = 0; i < (w === -2 ? 5 : w === 0 ? 15 : 10); i++) a.push(w);
    return a;
  }

  // Neue Runde. Die Startkarten werden danach mit aufdeckenAmStart geöffnet.
  function neueRunde(karten = mischen(kartensatz())) {
    return {
      stapel: karten.slice(37), ablage: [karten[36]],
      werte: reihe(SPIELER).map(p => karten.slice(p * SLOTS, (p + 1) * SLOTS)),
      sicht: reihe(SPIELER).map(() => Array(SLOTS).fill(ZU)),
      dran: 0, phase: 'start', gezogen: null, beender: -1, zuege: [0, 0, 0],
    };
  }

  const verdeckt = (r, p) => r.sicht[p].filter(s => s === ZU).length;
  const oben = r => r.ablage[r.ablage.length - 1];
  const summeOffen = (r, p) => r.werte[p].reduce((s, w, i) => s + (r.sicht[p][i] === OFFEN ? w : 0), 0);

  // Entfernt Spalten aus drei gleichen offenen Karten und gibt sie zurück.
  function dreier(r, p) {
    const weg = [];
    for (let c = 0; c < SPALTEN; c++) {
      const s = [c, c + 4, c + 8], w = r.werte[p];
      if (s.every(i => r.sicht[p][i] === OFFEN) && w[s[0]] === w[s[1]] && w[s[1]] === w[s[2]]) {
        s.forEach(i => { r.sicht[p][i] = WEG; });
        weg.push(c);
      }
    }
    return weg;
  }

  function legen(r, slot, karte) {
    const p = r.dran, alt = r.werte[p][slot];
    r.werte[p][slot] = karte;
    r.sicht[p][slot] = OFFEN;
    r.ablage.push(alt);
    return alt;
  }

  // Dreier, Beender, Rundenende, sonst ist der Nächste dran. Gibt entfernte Spalten zurück.
  function zugEnde(r) {
    const p = r.dran, weg = dreier(r, p);
    for (const c of weg) for (let i = 0; i < 3; i++) r.ablage.push(r.werte[p][c]);
    r.gezogen = null;
    r.zuege[p]++;
    if (r.beender < 0 && verdeckt(r, p) === 0) r.beender = p;
    const naechster = (p + 1) % SPIELER;
    if (naechster === r.beender) {
      r.phase = 'ende';
      for (let q = 0; q < SPIELER; q++) {
        r.sicht[q] = r.sicht[q].map(s => (s === ZU ? OFFEN : s));
        dreier(r, q);
      }
    } else { r.dran = naechster; r.phase = 'ziehen'; }
    return weg;
  }

  const kannTauschen = (r, slot) => r.sicht[r.dran][slot] !== WEG;
  const kannAufdecken = (r, slot) => r.sicht[r.dran][slot] === ZU;
  function pruefe(ok) { if (!ok) throw new Error('Verbotener Zug'); }

  function ablageNehmen(r, slot) {
    pruefe(r.phase === 'ziehen' && kannTauschen(r, slot));
    const alt = legen(r, slot, r.ablage.pop());
    return { alt, weg: zugEnde(r) };
  }
  function ziehen(r) {
    pruefe(r.phase === 'ziehen');
    if (!r.stapel.length) {                         // Stapel leer: Ablage neu mischen
      const top = r.ablage.pop();
      r.stapel = mischen(r.ablage);
      r.ablage = [top];
    }
    r.gezogen = r.stapel.shift();
    r.phase = 'legen';
    return r.gezogen;
  }
  function gezogeneLegen(r, slot) {
    pruefe(r.phase === 'legen' && kannTauschen(r, slot));
    const alt = legen(r, slot, r.gezogen);
    return { alt, weg: zugEnde(r) };
  }
  function abwerfen(r, slot) {
    pruefe(r.phase === 'legen' && kannAufdecken(r, slot));
    r.ablage.push(r.gezogen);
    r.sicht[r.dran][slot] = OFFEN;
    return { alt: r.werte[r.dran][slot], weg: zugEnde(r) };
  }

  // Der Beender zahlt doppelt, wenn er nicht allein die wenigsten Punkte hat.
  function punkte(r) {
    const roh = reihe(SPIELER).map(p => summeOffen(r, p)), min = Math.min(...roh), b = r.beender;
    const allein = roh[b] === min && roh.filter(x => x === min).length === 1;
    const verdoppelt = b >= 0 && !allein && roh[b] > 0;
    return { roh, verdoppelt, summe: roh.map((x, p) => (p === b && verdoppelt ? 2 * x : x)) };
  }

  // --- Bot -----------------------------------------------------------------
  // Genom: 80 x 32 Eingabegewichte, 32 Bias, 32 Ausgabegewichte, 1 Bias.
  function ladeBot(base64) {
    const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0));
    return new Float32Array(bytes.buffer);
  }
  function netzscore(g, x) {
    const b1 = EINGABEN * NEURONEN, w2 = b1 + NEURONEN;
    let summe = g[w2 + NEURONEN];
    for (let h = 0; h < NEURONEN; h++) {
      let a = g[b1 + h];
      for (let i = 0; i < EINGABEN; i++) if (x[i] !== 0) a += x[i] * g[i * NEURONEN + h];
      if (a > 0) summe += a * g[w2 + h];
    }
    return summe;
  }

  // Das eigene Board nach einem Zug als 80 Zahlen. Verdeckte Werte werden nie gelesen.
  // karte: kommt auf slot. karte = null und slot >= 0: slot wird aufgedeckt. slot = -1: nichts.
  function eingaben(r, slot, karte, unbekannt) {
    const p = r.dran, x = new Float32Array(EINGABEN);
    let zu = 0;
    for (let c = 0; c < SPALTEN; c++) {
      const z = Array(18).fill(0);                  // 15 Werte, verdeckt, entfernt, aufgedeckt
      for (const i of [c, c + 4, c + 8]) {
        if (i === slot) z[karte === null ? 17 : karte + 2]++;
        else if (r.sicht[p][i] === OFFEN) z[r.werte[p][i] + 2]++;
        else if (r.sicht[p][i] === ZU) { z[15]++; zu++; }
        else z[16]++;
      }
      if (z.slice(0, 15).includes(3)) { z.fill(0); z[16] = 3; }
      let summe = 0;
      for (let k = 0; k < 15; k++) summe += z[k] * (k - 2);
      for (let k = 0; k < 17; k++) x[c * 19 + k] = z[k] / 3;
      x[c * 19 + 17] = z[17];
      x[c * 19 + 18] = summe / 36;
    }
    const schnellster = Math.min(...reihe(SPIELER).filter(q => q !== p).map(q => verdeckt(r, q)));
    x[76] = unbekannt ? 1 : 0;
    x[77] = schnellster / 12;
    x[78] = r.beender >= 0 ? 1 : 0;
    x[79] = Math.max(0, zu - schnellster) / 12;
    return x;
  }

  // Bester Zug für den Spieler am Zug: {art: 'ablage'|'ziehen'|'legen'|'abwerfen', slot}
  function botZug(genom, r) {
    const zuege = [], legenArt = r.phase === 'ziehen' ? 'ablage' : 'legen';
    const karte = r.phase === 'ziehen' ? oben(r) : r.gezogen;
    for (let s = 0; s < SLOTS; s++)
      if (kannTauschen(r, s)) zuege.push({ art: legenArt, slot: s, x: eingaben(r, s, karte, false) });
    if (r.phase === 'ziehen') zuege.push({ art: 'ziehen', slot: -1, x: eingaben(r, -1, null, true) });
    else for (let s = 0; s < SLOTS; s++)
      if (kannAufdecken(r, s)) zuege.push({ art: 'abwerfen', slot: s, x: eingaben(r, s, null, false) });
    let best = null, wert = -Infinity;
    for (const z of zuege) { const w = netzscore(genom, z.x); if (w > wert) { wert = w; best = z; } }
    return { art: best.art, slot: best.slot };
  }
  function ausfuehren(r, z) {
    if (z.art === 'ablage') return ablageNehmen(r, z.slot);
    if (z.art === 'ziehen') return { gezogen: ziehen(r), weg: [] };
    return z.art === 'legen' ? gezogeneLegen(r, z.slot) : abwerfen(r, z.slot);
  }

  return { ZU, OFFEN, WEG, neueRunde, mischen, reihe, verdeckt, oben, summeOffen, ablageNehmen, ziehen,
           gezogeneLegen, abwerfen, punkte, ladeBot, botZug, ausfuehren, kannTauschen, kannAufdecken };
})();
if (typeof module !== 'undefined') module.exports = Spiel;
