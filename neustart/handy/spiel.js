// Spielregeln und Bot, ohne Oberfläche. Die Regeln entsprechen tisch_engine.py,
// das Netz entspricht net.py und encoding.py. Geprüft mit test_handy.py.
const Spiel = (() => {
  const ZU = 0, OFFEN = 1, WEG = 2;                 // Zustand eines Slots
  const SPIELER = 3, SLOTS = 12, SPALTEN = 4;
  const EINGABEN = 102;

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
  // Spaltennetz (spalten_net.py): dieselben Gewichte für alle vier Spalten.
  // Genom mit n Neuronen: 29 x n Eingabegewichte, n Bias, n Ausgabegewichte. n = 32 oder 64.
  const JE_SPALTE = 29, TISCH = [76, 78, 79, 88, 89], GLEICH = 1e-3;
  function ladeBot(base64) {
    const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0));
    return new Float32Array(bytes.buffer);
  }
  // Summe der vier Spaltenwerte. x sind die 102 Eingaben aus `eingaben`.
  function netzscore(g, x) {
    const NEURONEN = g.length / (JE_SPALTE + 2), b1 = JE_SPALTE * NEURONEN, w2 = b1 + NEURONEN;
    let summe = 0;
    for (let c = 0; c < SPALTEN; c++) {
      const sp = [...x.slice(c * 19, c * 19 + 19), x[80 + 2 * c], x[81 + 2 * c], ...TISCH.map(i => x[i]),
                  ...x.slice(90 + 3 * c, 93 + 3 * c)];
      for (let h = 0; h < NEURONEN; h++) {
        let a = g[b1 + h];
        for (let i = 0; i < JE_SPALTE; i++) if (sp[i] !== 0) a += sp[i] * g[i * NEURONEN + h];
        if (a > 0) summe += a * g[w2 + h];
      }
    }
    return summe;
  }

  // Das eigene Board nach einem Zug als 102 Zahlen. Verdeckte Werte werden nie gelesen.
  // karte: kommt auf slot. karte = null und slot >= 0: slot wird aufgedeckt. slot = -1: nichts.
  function eingaben(r, slot, karte, unbekannt) {
    const p = r.dran, x = new Float32Array(EINGABEN), vorspieler = (p + SPIELER - 1) % SPIELER;
    const dort = w => r.werte[vorspieler].filter((v, i) => v === w && r.sicht[vorspieler][i] === OFFEN).length;
    let zu = 0, eigene = 0;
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
      const paar = z.slice(0, 15).indexOf(2);
      if (paar >= 0) { x[80 + 2 * c] = 1; x[81 + 2 * c] = (paar - 2) / 12; }
      // Wie oft liegen meine Karten dieser Spalte beim Vorspieler offen? Höchste zuerst.
      let platz = 90 + 3 * c;
      for (let k = 14; k >= 0; k--) for (let i = 0; i < z[k]; i++) x[platz++] = dort(k - 2);
      eigene += summe + 5 * z[17];                  // eine unbekannte Karte zählt 5
    }
    const schnellster = Math.min(...reihe(SPIELER).filter(q => q !== p).map(q => verdeckt(r, q)));
    x[76] = unbekannt ? 1 : 0;
    x[77] = schnellster / 12;
    x[78] = r.beender >= 0 ? 1 : 0;
    x[79] = Math.max(0, zu - schnellster) / 12;
    if (slot >= 0 && zu === 0 && r.beender < 0) {   // der Zug beendet die Runde: wie groß ist der Vorsprung?
      const gegner = Math.min(...reihe(SPIELER).filter(q => q !== p).map(q => summeOffen(r, q) + 5 * verdeckt(r, q)));
      x[88] = 1; x[89] = (gegner - eigene) / 36;
    }
    return x;
  }

  // Alle erlaubten Züge des Spielers am Zug mit ihrem Netzscore:
  // {art: 'ablage'|'ziehen'|'legen'|'abwerfen', slot, score}
  function alleZuege(genom, r) {
    const zuege = [], legenArt = r.phase === 'ziehen' ? 'ablage' : 'legen';
    const karte = r.phase === 'ziehen' ? oben(r) : r.gezogen;
    const dazu = (art, slot, k, unbekannt) => zuege.push({ art, slot, score: netzscore(genom, eingaben(r, slot, k, unbekannt)) });
    for (let s = 0; s < SLOTS; s++) if (kannTauschen(r, s)) dazu(legenArt, s, karte, false);
    if (r.phase === 'ziehen') dazu('ziehen', -1, null, true);
    else for (let s = 0; s < SLOTS; s++) if (kannAufdecken(r, s)) dazu('abwerfen', s, null, false);
    return zuege;
  }
  function botZug(genom, r) {
    // Gleichwertige Züge unterscheiden sich nur durch Rundung, dann gilt der erste.
    const zuege = alleZuege(genom, r), hoch = Math.max(...zuege.map(z => z.score));
    const best = zuege.find(z => z.score >= hoch - GLEICH);
    return { art: best.art, slot: best.slot };
  }
  function ausfuehren(r, z) {
    if (z.art === 'ablage') return ablageNehmen(r, z.slot);
    if (z.art === 'ziehen') return { gezogen: ziehen(r), weg: [] };
    return z.art === 'legen' ? gezogeneLegen(r, z.slot) : abwerfen(r, z.slot);
  }

  // --- Aufzeichnung ----------------------------------------------------------
  // start: {werte, offen: Slots je Spieler, ablage, dran}, zuege: [{p, art, slot, karte, alt}]
  // karte ist beim Ziehen die gezogene, sonst die gelegte oder abgeworfene Karte.
  function aufzeichnungStarten(r) {
    return { start: { werte: r.werte.map(w => w.slice()), ablage: oben(r), dran: r.dran,
                      offen: r.sicht.map(v => reihe(SLOTS).filter(s => v[s] === OFFEN)) }, zuege: [] };
  }
  // Führt den Zug aus und hängt ihn an die Aufzeichnung an (log darf null sein).
  function spieleUndMerke(r, z, log) {
    const p = r.dran, karte = r.phase === 'ziehen' ? oben(r) : r.gezogen, e = ausfuehren(r, z);
    if (log) log.zuege.push(z.art === 'ziehen' ? { p, art: z.art, slot: -1, karte: e.gezogen }
                                               : { p, art: z.art, slot: z.slot, karte, alt: e.alt });
    return e;
  }
  // Stand der Runde nach den ersten n Schritten. Der Stapel enthält nur Platzhalter.
  function nachspielen(log, n) {
    const r = neueRunde(kartensatz()), a = log.start;
    r.werte = a.werte.map(w => w.slice());
    r.ablage = [a.ablage];
    r.sicht = a.offen.map(o => reihe(SLOTS).map(s => (o.includes(s) ? OFFEN : ZU)));
    r.dran = a.dran; r.phase = 'ziehen';
    for (const z of log.zuege.slice(0, n)) {
      ausfuehren(r, z);
      if (z.art === 'ziehen') r.gezogen = z.karte;
    }
    return r;
  }

  return { GLEICH, netzscore, eingaben, alleZuege, kartensatz, aufzeichnungStarten, spieleUndMerke, nachspielen, ZU, OFFEN, WEG, neueRunde, mischen, reihe, verdeckt, oben, summeOffen, ablageNehmen, ziehen,
           gezogeneLegen, abwerfen, punkte, ladeBot, botZug, ausfuehren, kannTauschen, kannAufdecken };
})();
if (typeof module !== 'undefined') module.exports = Spiel;
