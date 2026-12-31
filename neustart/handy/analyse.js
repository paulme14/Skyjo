// Sucht Schwachstellen in aufgezeichneten Runden.
// Start: node neustart/handy/analyse.js RUNDEN.json [Proben=400] [Spieler: 0,1,2]
//        node neustart/handy/analyse.js --selbst 20 [Proben]     (Bot gegen sich selbst)
// Mit BOT_JS=/pfad/bot.js spielt ein anderer Bot weiter.
//
// Für jede Entscheidung wird jeder mögliche Zug viele Male zu Ende gespielt. Dabei
// werden die Karten, die der Spieler nicht kennen kann, jedes Mal neu verteilt, und
// alle spielen wie der Bot weiter. Es zählen die eigenen Rundenpunkte. "Kosten" sind
// die Punkte, die der gespielte Zug im Schnitt schlechter ist als der beste Zug.
// Zwei Stichproben wählen den besten Zug aus, eine dritte, NEUE misst die Kosten, sonst
// sähe der Sieger durch Glück zu gut aus. Kosten können deshalb leicht negativ sein.
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const fs = require('fs'), path = require('path');
const S = require('./spiel.js'), g = S.ladeBot(require(process.env.BOT_JS || './bot.js'));
const voll = g.length % 60 === 0 ? require('./schnell_voll.js')(g) : null;       // volles Netz (voll_net.py)
const MAX_ZUEGE = 60, STILLSTAND = 20;

// --- Schneller Bot -----------------------------------------------------------
// Gleiche Entscheidungen wie S.botZug, aber jeder Spaltenwert wird nur einmal berechnet.
// selbsttest() vergleicht beide Wege.
const N = g.length / 31, VORSPIELER = 26 * N, BIAS = 29 * N, AUS = BIAS + N, ZU = 15, WEG = 16, AUF = 17;
const spalten = new Map(), spaltenwerte = new Map();
// Beitrag einer Spalte aus drei Kartenarten (0-14 Werte, ZU, WEG, AUF) zu den Neuronen.
function spalte(a, b, d) {
  const nr = (a * 18 + b) * 18 + d;
  let v = spalten.get(nr);
  if (v) return v;
  if (a === b && b === d && a < 15) v = spalte(WEG, WEG, WEG);
  else {
    const k = a === b || a === d ? a : b === d ? b : ZU;                // Paar
    v = new Float64Array(N);
    for (let h = 0; h < N; h++) {
      let summe = 0;
      for (const x of [a, b, d]) { v[h] += g[x * N + h] / (x === AUF ? 1 : 3); if (x < 15) summe += x - 2; }
      v[h] += summe / 36 * g[18 * N + h] + (k < ZU ? g[19 * N + h] + (k - 2) / 12 * g[20 * N + h] : 0);
    }
  }
  spalten.set(nr, v);
  return v;
}
// Wie oft die offenen Karten einer Spalte beim Vorspieler liegen, höchste zuerst, als Zahl n0 + 12 n1 + 144 n2.
const dort = new Int8Array(15);
function beimVorspieler(a, b, d) {
  if (a === b && b === d) return 0;                                     // Dreier oder nichts offen
  let nr = 0, platz = 1;
  for (const x of [a, b, d].filter(x => x < 15).sort((x, y) => y - x)) { nr += dort[x] * platz; platz *= 12; }
  return nr;
}
// Wert einer Spalte. tisch: unbekannte Karte, letzte Runde, Rückstand in Karten, Vorsprung oder null.
function wert(a, b, d, unbekannt, letzte, rueck, vorsprung) {
  const vor = beimVorspieler(a, b, d), vor0 = vor % 12, vor1 = Math.floor(vor / 12) % 12, vor2 = Math.floor(vor / 144);
  const nr = vorsprung === null ? ((((a * 18 + b) * 18 + d) * 13 + rueck) * 4 + unbekannt * 2 + letzte) * 1728 + vor : -1;
  let y = nr < 0 ? undefined : spaltenwerte.get(nr);
  if (y !== undefined) return y;
  const v = spalte(a, b, d);
  y = 0;
  for (let h = 0; h < N; h++) {
    const x = g[BIAS + h] + v[h] + unbekannt * g[21 * N + h] + letzte * g[22 * N + h] + rueck / 12 * g[23 * N + h]
      + vor0 * g[VORSPIELER + h] + vor1 * g[VORSPIELER + N + h] + vor2 * g[VORSPIELER + 2 * N + h]
      + (vorsprung === null ? 0 : g[24 * N + h] + vorsprung / 36 * g[25 * N + h]);
    if (x > 0) y += x * g[AUS + h];
  }
  if (nr >= 0) spaltenwerte.set(nr, y);
  return y;
}
const code = new Int8Array(12);
function schnellerZug(r) {
  if (voll) return voll(r);
  const p = r.dran, sicht = r.sicht[p], w = r.werte[p], arten = [], slots = [], scores = [];
  let zu = 0;
  for (let s = 0; s < 12; s++) { code[s] = sicht[s] === S.ZU ? (zu++, ZU) : sicht[s] === S.WEG ? WEG : w[s] + 2; }
  dort.fill(0);
  const vp = (p + 2) % 3;
  for (let s = 0; s < 12; s++) if (r.sicht[vp][s] === S.OFFEN) dort[r.werte[vp][s] + 2]++;
  let gegner = 12;
  for (let q = 0; q < 3; q++) if (q !== p) { let n = 0; for (const z of r.sicht[q]) if (z === S.ZU) n++; if (n < gegner) gegner = n; }
  const letzte = r.beender >= 0 ? 1 : 0;
  // Beendet ein Zug die Runde (nur bei einer verdeckten Karte), zählt der Vorsprung.
  const kannEnden = zu === 1 && !letzte, eigen = kannEnden ? S.summeOffen(r, p) : 0;
  let rivale = Infinity;
  if (kannEnden) for (let q = 0; q < 3; q++) if (q !== p) rivale = Math.min(rivale, S.summeOffen(r, q) + 5 * S.verdeckt(r, q));
  const board = (offen, unbekannt, vorsprung) => {
    const rueck = Math.max(0, offen - gegner);
    let y = 0;
    for (let c = 0; c < 4; c++) y += wert(code[c], code[c + 4], code[c + 8], unbekannt, letzte, rueck, vorsprung);
    return y;
  };
  const probiere = (s, k, art) => {
    const vorher = code[s];
    code[s] = k;
    let vorsprung = null;
    if (kannEnden && vorher === ZU) {
      const c = s & 3, dreier = k < 15 && code[c] === k && code[c + 4] === k && code[c + 8] === k;
      vorsprung = rivale - (k === AUF ? eigen + 5 : eigen + (k - 2) * (dreier ? -2 : 1));
    }
    arten.push(art); slots.push(s); scores.push(board(zu - (vorher === ZU ? 1 : 0), 0, vorsprung));
    code[s] = vorher;
  };
  const ziehen = r.phase === 'ziehen', karte = (ziehen ? S.oben(r) : r.gezogen) + 2;
  for (let s = 0; s < 12; s++) if (code[s] !== WEG) probiere(s, karte, ziehen ? 'ablage' : 'legen');
  if (ziehen) { arten.push('ziehen'); slots.push(-1); scores.push(board(zu, 1, null)); }
  else for (let s = 0; s < 12; s++) if (code[s] === ZU) probiere(s, AUF, 'abwerfen');
  const hoch = Math.max(...scores), i = scores.findIndex(y => y >= hoch - S.GLEICH);
  return { art: arten[i], slot: slots[i] };
}
function selbsttest(n) {
  let anders = 0, zuege = 0;
  for (const d of selbst(n)) d.zuege.forEach((z, i) => { zuege++; if (!gleich(schnellerZug(S.nachspielen(d, i)), z)) anders++; });
  return { zuege, anders };
}

// Karten, die niemand am Tisch gesehen hat (verdeckte Slots und Stapel).
function unbekannte(r) {
  const da = new Map();
  for (const w of S.kartensatz()) da.set(w, (da.get(w) || 0) + 1);
  const weg = w => da.set(w, da.get(w) - 1);
  r.ablage.forEach(weg);                                   // enthält auch entfernte Dreier
  r.sicht.forEach((v, p) => v.forEach((z, s) => { if (z === S.OFFEN) weg(r.werte[p][s]); }));
  if (r.gezogen !== null) weg(r.gezogen);
  const rest = [];
  // Nach neuem Mischen des Stapels bleibt die Rechnung gültig, weil die Ablage dann neu beginnt.
  for (const [w, n] of da) { if (n < 0) throw new Error(`Karte ${w} kommt zu oft vor`); for (let i = 0; i < n; i++) rest.push(w); }
  return rest;
}
function kopie(r, karten) {
  let i = 0;
  const werte = r.werte.map((w, p) => w.map((x, s) => (r.sicht[p][s] === S.ZU ? karten[i++] : x)));
  return { ...r, werte, sicht: r.sicht.map(v => v.slice()), ablage: r.ablage.slice(), zuege: r.zuege.slice(), stapel: karten.slice(i) };
}
function zuEnde(r, zug, p) {
  S.ausfuehren(r, zug);
  for (let i = 0; r.phase !== 'ende'; i++) {
    if (i > MAX_ZUEGE * 6) return S.summeOffen(r, p) + STILLSTAND;
    S.ausfuehren(r, schnellerZug(r));
  }
  return S.punkte(r).summe[p];
}
// Punkte je Zug und Probe. Alle Züge bekommen dieselben Kartenverteilungen.
function messen(r, zuege, proben) {
  const rest = unbekannte(r), p = r.dran, werte = zuege.map(() => []);
  for (let n = 0; n < proben; n++) {
    const karten = S.mischen(rest.slice());
    zuege.forEach((z, i) => werte[i].push(zuEnde(kopie(r, karten), z, p)));
  }
  return werte;
}
const mittel = a => a.reduce((x, y) => x + y, 0) / a.length;
const gleich = (a, b) => a.art === b.art && a.slot === b.slot;
const gleichGut = (a, b) => a.art === b.art && Math.abs(a.score - b.score) < 1e-5;

function pruefeZug(r, gespielt, proben) {
  // Züge mit demselben Netzscore führen zum gleichwertigen Board und werden nur einmal geprüft.
  const alle = [], bot = S.botZug(g, r);
  for (const z of S.alleZuege(g, r)) if (!alle.some(a => gleichGut(a, z))) alle.push(z);
  const vertreter = z => { const x = S.alleZuege(g, r).find(a => gleich(a, z)); return alle.find(a => gleichGut(a, x)); };
  const mein = vertreter(gespielt), seiner = vertreter(bot);
  const sieger = (zuege, n, wieviele) => {
    const m = messen(r, zuege, n).map(mittel);
    return zuege.map((z, i) => ({ z, punkte: m[i] })).sort((a, b) => a.punkte - b.punkte).slice(0, wieviele);
  };
  const vorn = sieger(alle, Math.max(40, proben >> 2), 3).map(x => x.z), tabelle = sieger(vorn, proben, 3);
  const bester = tabelle[0].z, wahl = [...new Set([bester, mein, seiner])], w = messen(r, wahl, proben);
  const abstand = z => {
    const d = w[wahl.indexOf(z)].map((x, i) => x - w[0][i]), k = mittel(d);
    return { kosten: k, fehler: Math.sqrt(mittel(d.map(x => (x - k) ** 2)) / d.length) };
  };
  return { bester, bot, mein: abstand(mein), botWert: abstand(seiner) };
}

const ort = s => `Reihe ${(s >> 2) + 1}, Spalte ${s % 4 + 1}`;
function zugText(r, z) {
  if (z.art === 'ziehen') return 'vom Stapel ziehen';
  const p = r.dran, da = r.sicht[p][z.slot] === S.ZU ? 'verdeckt' : r.werte[p][z.slot];
  if (z.art === 'abwerfen') return `${r.gezogen} abwerfen, ${ort(z.slot)} aufdecken`;
  return `${z.art === 'ablage' ? S.oben(r) + ' von der Ablage' : 'gezogene ' + r.gezogen} auf ${ort(z.slot)} (${da})`;
}
function brettText(r, p) {
  return [0, 4, 8].map(z => [0, 1, 2, 3].map(c => {
    const s = z + c, v = r.sicht[p][s];
    return (v === S.ZU ? '??' : v === S.WEG ? '--' : String(r.werte[p][s])).padStart(3);
  }).join('')).join('\n');
}

function selbst(n) {
  return S.reihe(n).map(i => {
    const r = S.neueRunde();
    for (let p = 0; p < 3; p++) S.mischen(S.reihe(12)).slice(0, 2).forEach(s => { r.sicht[p][s] = S.OFFEN; });
    const sum = [0, 1, 2].map(p => S.summeOffen(r, p));
    r.dran = sum.indexOf(Math.max(...sum)); r.phase = 'ziehen';
    const log = S.aufzeichnungStarten(r);
    while (r.phase !== 'ende' && log.zuege.length < 300) S.spieleUndMerke(r, S.botZug(g, r), log);
    return { id: 'selbst-' + i, ...log };
  });
}

function auswerten(runden, proben, spieler, teil = 0, teile = 1) {
  const zeilen = [];
  let nr = 0;
  for (const d of runden) {
    d.zuege.forEach((z, i) => {
      if (!spieler.includes(z.p) || nr++ % teile !== teil) return;
      const r = S.nachspielen(d, i), e = pruefeZug(r, z, proben), notiz = (d.notizen || {})[i];
      zeilen.push({ runde: d.id, schritt: i, p: z.p, tipp: !!z.tipp, art: z.art, kosten: e.mein.kosten, fehler: e.mein.fehler,
        botKosten: e.botWert.kosten, botFehler: e.botWert.fehler, wieBot: gleich(z, e.bot), notiz, verdeckt: S.verdeckt(r, z.p),
        gespielt: zugText(r, z), botZug: zugText(r, e.bot), bester: zugText(r, e.bester), besterArt: e.bester.art,
        brett: brettText(r, z.p), gegnerVerdeckt: [0, 1, 2].filter(q => q !== z.p).map(q => S.verdeckt(r, q)), beender: r.beender });
    });
  }
  return zeilen;
}
module.exports = { schnellerZug, selbsttest, unbekannte, pruefeZug, selbst, auswerten };

// Verteilt die Entscheidungen auf alle Prozessorkerne.
async function auswertenParallel(runden, proben, spieler) {
  const teile = require('os').cpus().length;
  const alle = await Promise.all(S.reihe(teile).map(teil => new Promise((ok, fehler) => {
    const w = new Worker(__filename, { workerData: { runden, proben, spieler, teil, teile } });
    w.on('message', ok); w.on('error', fehler);
  })));
  return alle.flat();
}

async function haupt() {
  const a = process.argv.slice(2), eigen = a[0] === '--selbst';
  if (eigen) a.shift();
  let runden = eigen ? selbst(+a[0]) : JSON.parse(fs.readFileSync(path.resolve(a[0])));
  if (!Array.isArray(runden)) runden = [runden];
  runden = runden.map(d => d.data || d);
  const proben = +(a[1] || 400), spieler = (a[2] || '0,1,2').split(',').map(Number);
  const zeilen = await auswertenParallel(runden, proben, spieler);
  if (process.env.JSON_AUS) fs.writeFileSync(process.env.JSON_AUS, JSON.stringify(zeilen));
  for (const p of spieler) {
    const x = zeilen.filter(z => z.p === p);
    if (x.length) console.log(`Spieler ${p}: ${x.length} Entscheidungen, Kosten je Runde ${(x.reduce((s, z) => s + z.kosten, 0) / runden.length).toFixed(2)}, wie der Bot ${x.filter(z => z.wieBot).length}`);
  }
  const wichtig = zeilen.filter(z => z.notiz !== undefined || (z.kosten > 0.5 && z.kosten > 3 * z.fehler)).sort((x, y) => y.kosten - x.kosten);
  console.log(`${wichtig.length} auffällige oder markierte Züge, teuerste zuerst:`);
  for (const z of wichtig.slice(0, 25))
    console.log(`\n[${z.runde} Schritt ${z.schritt}] Spieler ${z.p}${z.tipp ? ' (nach Tipp)' : ''}, Kosten ${z.kosten.toFixed(1)} ± ${(2 * z.fehler).toFixed(1)}, Gegner verdeckt ${z.gegnerVerdeckt}${z.beender >= 0 ? ', letzte Runde' : ''}` +
      `\n${z.brett}\n  gespielt: ${z.gespielt}\n  bester:   ${z.bester}\n  Bot:      ${z.botZug} (Kosten ${z.botKosten.toFixed(1)})${z.notiz ? '\n  Notiz: ' + z.notiz : ''}`);
}

if (!isMainThread) { const d = workerData; parentPort.postMessage(auswerten(d.runden, d.proben, d.spieler, d.teil, d.teile)); }
else if (require.main === module) haupt();
