// Prüft Aufzeichnung und Auswertung. Start: node neustart/handy/test_analyse.js
const assert = require('assert');
const S = require('./spiel.js'), g = S.ladeBot(require(process.env.BOT_JS || './bot.js')), A = require('./analyse.js');

// 1. Eine aufgezeichnete Runde lässt sich Schritt für Schritt genau nachspielen.
const TEIL = g.length % 60 === 0 ? 5 : 1;                               // volle Netze rechnen hier langsam
for (let n = 0; n < 300 / TEIL; n++) {
  const r = S.neueRunde(); if (n % 10 === 0) r.stapel.splice(20);       // auch Runden mit neu gemischtem Stapel
  for (let p = 0; p < 3; p++) for (const s of S.mischen(S.reihe(12)).slice(0, 2)) r.sicht[p][s] = S.OFFEN;
  r.dran = n % 3; r.phase = 'ziehen';
  const log = S.aufzeichnungStarten(r), bilder = [];
  const bild = () => JSON.stringify([r.werte, r.sicht, r.dran, r.phase, r.gezogen, r.beender, r.zuege, S.oben(r)]);
  while (r.phase !== 'ende' && log.zuege.length < 200) { bilder.push(bild()); S.spieleUndMerke(r, S.botZug(g, r), log); }
  bilder.push(bild());
  bilder.forEach((b, i) => {
    const x = S.nachspielen(JSON.parse(JSON.stringify(log)), i);
    assert.strictEqual(JSON.stringify([x.werte, x.sicht, x.dran, x.phase, x.gezogen, x.beender, x.zuege, S.oben(x)]), b);
  });
}
console.log('Nachspielen: alle Runden Schritt für Schritt gleich');

// 2. Der schnelle Bot wählt immer einen Zug mit dem höchsten Netzscore.
let schlechter = 0, zahl = 0;
for (const d of A.selbst(200 / TEIL)) d.zuege.forEach((z, i) => {
  const r = S.nachspielen(d, i), z2 = A.schnellerZug(r), alle = S.alleZuege(g, r);
  const wert = alle.find(a => a.art === z2.art && a.slot === z2.slot).score;
  zahl++; if (Math.max(...alle.map(a => a.score)) - wert > S.GLEICH + 1e-6) schlechter++;
});
assert.strictEqual(schlechter, 0);
console.log(`Schneller Bot: ${zahl} Züge, alle mit höchstem Netzscore`);

// 3. Unbekannte und bekannte Karten ergeben zusammen den Kartensatz, verdeckte Werte sind egal.
for (const d of A.selbst(50 / TEIL)) d.zuege.forEach((z, i) => {
  const r = S.nachspielen(d, i), zu = [0, 1, 2].reduce((n, p) => n + S.verdeckt(r, p), 0);
  assert.strictEqual(A.unbekannte(r).length, zu + r.stapel.length);
});
console.log('Unbekannte Karten: Anzahl stimmt immer');

// 4. Ein klar schlechter Zug wird gefunden: 12 auf eine 0 legen, wenn es der letzte Zug der Runde ist.
{
  const r = S.neueRunde(), n = S.OFFEN;
  r.werte = [[0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]];
  r.sicht = r.werte.map(w => w.map(() => n)); r.sicht[0][11] = S.ZU;
  r.ablage = [12]; r.dran = 0; r.beender = 1; r.phase = 'ziehen';       // danach endet die Runde
  const e = A.pruefeZug(r, { art: 'ablage', slot: 0 }, 200);
  assert(e.mein.kosten > 11, 'Kosten ' + e.mein.kosten);                // 12 mehr, dazu der verschenkte Zug
  console.log('Schlechter Zug erkannt, Kosten', e.mein.kosten.toFixed(1));
}
