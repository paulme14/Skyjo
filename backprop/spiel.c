// Skyjo zu dritt in C: Regeln, Regelbot und Netze. Aufruf über spiel.py.
// Kopie von mehrstufig/spiel.c, dazu `luft`: Was verschenkt ein Bot mit seinen Zügen?
// Drei Arten von Netzen: 0 Spaltennetz (Meister), 1 volles Netz (Großmeister), 2 mehrstufig.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef H
#define H 64                            // Neuronen je Spalte
#endif
enum { ALT = 29, IN = 58, NEU = IN - ALT, ZAHLEN = 8, STUFE2 = 32,
       GENOM = (IN + 2) * H + H * ZAHLEN + ZAHLEN * STUFE2 + 2 * STUFE2, ZU = 15, WEG = 16, AUF = 17, ARTEN = 18, MENGEN = 1140 };
static const float TIE = 1e-3f;

typedef float V16 __attribute__((vector_size(64)));     // 16 Zahlen auf einmal

typedef struct {
    float spalte[MENGEN][H];            // Beitrag einer Spalte aus drei Kartenarten samt Paar
    float bias[H], w2[H], tisch[5][H], vor[3][H];
    int nutzt_vor, art;
    float mehr[NEU][H];                 // Gewichte der Eingaben 29 bis 57, nur volle und mehrstufige Netze
    V16 zahlen[H];                      // je Neuron: Gewichte zu den 8 Zahlen, an Stelle 8 zum Spaltenwert
    V16 stufe2[ZAHLEN][STUFE2 / 16], bias2[STUFE2 / 16], aus2[STUFE2 / 16];
} Netz;

static int menge[ARTEN][ARTEN][ARTEN];          // drei Kartenarten, Reihenfolge egal -> Nummer
static int karten[MENGEN][3];                   // Nummer -> Kartenarten, aufsteigend
static int frei_menge[MENGEN];                  // Spalte noch offen zum Sammeln, siehe netz.py
static int regel[ARTEN][ARTEN][ARTEN];          // Schätzung des Regelbots in doppelten Punkten
static int fertig = 0;

static void tabellen(void) {
    if (fertig) return;
    int n = 0, punkte[ARTEN];
    for (int k = 0; k < ZU; k++) punkte[k] = 2 * (k - 2);
    punkte[ZU] = 10; punkte[WEG] = 0; punkte[AUF] = 9;
    for (int a = 0; a < ARTEN; a++) for (int b = a; b < ARTEN; b++) for (int c = b; c < ARTEN; c++) {
        int triple = a == b && b == c && a < ZU, paar = (a == b || a == c) ? a : b == c ? b : WEG;
        int r = triple ? 0 : punkte[a] + punkte[b] + punkte[c] - (paar > 2 && paar < ZU ? punkte[paar] / 2 : 0);
        int p[6][3] = {{a,b,c},{a,c,b},{b,a,c},{b,c,a},{c,a,b},{c,b,a}};
        for (int i = 0; i < 6; i++) { menge[p[i][0]][p[i][1]][p[i][2]] = n; regel[p[i][0]][p[i][1]][p[i][2]] = r; }
        frei_menge[n] = !triple && a > 2 && c != WEG;                   // keine Karte bis 0, nicht entfernt
        karten[n][0] = a; karten[n][1] = b; karten[n][2] = c;
        n++;
    }
    fertig = 1;
}

static void netz_bauen(Netz *z, const float *g, int art) {
    float karte[ARTEN][H];
#define W(i, h) g[(i) * H + (h)]
    for (int k = 0; k < ARTEN; k++) for (int h = 0; h < H; h++)
        karte[k][h] = k == AUF ? W(k, h) : W(k, h) / 3 + (k < ZU ? W(18, h) * (k - 2) / 36 : 0);
    for (int n = 0; n < MENGEN; n++) {
        const int *k = karten[n];
        int a = k[0], b = k[1], c = k[2];
        if (a == b && b == c && a < ZU) a = b = c = WEG;                // Dreier
        int paar = (a == b && b != c) ? a : (b == c && a != b) ? b : ZU;
        for (int h = 0; h < H; h++)
            z->spalte[n][h] = karte[a][h] + karte[b][h] + karte[c][h]
                            + (paar < ZU ? W(19, h) + W(20, h) * (paar - 2) / 12 : 0);
    }
    z->nutzt_vor = 0;
    z->art = art;
    const float *v = g + (IN + 2) * H, *u = v + H * ZAHLEN, *b2 = u + ZAHLEN * STUFE2, *a2 = b2 + STUFE2;
    for (int h = 0; h < H; h++) {
        z->zahlen[h] = (V16){0};
        for (int i = 0; i < ZAHLEN; i++) z->zahlen[h][i] = v[h * ZAHLEN + i];
        z->zahlen[h][ZAHLEN] = g[IN * H + H + h];
    }
    for (int i = 0; i < ZAHLEN; i++) for (int j = 0; j < STUFE2; j++) z->stufe2[i][j / 16][j % 16] = u[i * STUFE2 + j];
    for (int j = 0; j < STUFE2; j++) { z->bias2[j / 16][j % 16] = b2[j]; z->aus2[j / 16][j % 16] = a2[j]; }
    for (int i = 0; i < NEU; i++) for (int h = 0; h < H; h++) z->mehr[i][h] = W(ALT + i, h);
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < 5; i++) z->tisch[i][h] = W(21 + i, h);
        for (int i = 0; i < 3; i++) { z->vor[i][h] = W(26 + i, h); z->nutzt_vor |= W(26 + i, h) != 0; }
        z->bias[h] = g[IN * H + h];
        z->w2[h] = g[IN * H + H + h];
    }
}

static inline float wert(const Netz *z, int nr, const float *bias, const int *dort) {
    const float *s = z->spalte[nr];
    float y = 0;
    if (z->nutzt_vor) {
        const int *k = karten[nr];
        if (!(k[0] == k[1] && k[1] == k[2])) {
            float n[3] = {0, 0, 0};
            int platz = 0, summe = 0;
            for (int i = 2; i >= 0; i--) if (k[i] < ZU) { summe += dort[k[i]]; n[platz++] = dort[k[i]]; }
            if (summe) {
                for (int h = 0; h < H; h++) {
                    float x = s[h] + bias[h] + n[0] * z->vor[0][h] + n[1] * z->vor[1][h] + n[2] * z->vor[2][h];
                    y += (x > 0 ? x : 0) * z->w2[h];
                }
                return y;
            }
        }
    }
    for (int h = 0; h < H; h++) { float x = s[h] + bias[h]; y += (x > 0 ? x : 0) * z->w2[h]; }
    return y;
}

static void tisch_bias(const Netz *z, float *b, float unbekannt, float letzte, int rueck, int endet, float vorsprung) {
    float r = rueck > 0 ? rueck / 12.0f : 0, v = endet ? vorsprung / 36 : 0, e = endet;
    for (int h = 0; h < H; h++)
        b[h] = z->bias[h] + unbekannt * z->tisch[0][h] + letzte * z->tisch[1][h] + r * z->tisch[2][h]
             + e * z->tisch[3][h] + v * z->tisch[4][h];
}

typedef struct { int8_t w[3][12], s[3][12]; int dran, beender, zuege[3], ablage, pos, unbekannt[ZU]; } Tisch;

static int verdeckt(const Tisch *t, int p) { int n = 0; for (int i = 0; i < 12; i++) n += t->s[p][i] == 0; return n; }
static int offen(const Tisch *t, int p) { int n = 0; for (int i = 0; i < 12; i++) if (t->s[p][i] == 1) n += t->w[p][i]; return n; }

static int waehle_voll(const Tisch *t, const Netz *z, int karte, int spielen, float *alle_scores);

// Zug mit der höchsten Zahl. spielen = 0: 0-11 Ablage, 12 ziehen. spielen = 1: 0-11 legen, 12-23 aufdecken.
static int waehle(const Tisch *t, const Netz *z, int karte, int spielen) {
    if (z && z->art) return waehle_voll(t, z, karte, spielen, NULL);
    const int p = t->dran, q1 = (p + 1) % 3, q2 = (p + 2) % 3, neu = karte + 2;
    int art[12], spalte[4], zu = 0;
    for (int i = 0; i < 12; i++) {
        art[i] = t->s[p][i] == 1 ? t->w[p][i] + 2 : t->s[p][i] == 0 ? ZU : WEG;
        zu += art[i] == ZU;
    }
    if (!z) {                                                           // Regelbot
        int jetzt = 0, best = 1 << 30, zug = -1, col[4];
        for (int c = 0; c < 4; c++) jetzt += col[c] = regel[art[c]][art[c + 4]][art[c + 8]];
        for (int i = 0; i < (spielen ? 24 : 12); i++) {
            int s = i % 12, k = i < 12 ? neu : AUF;
            if (i < 12 ? art[s] == WEG : art[s] != ZU) continue;
            int y = jetzt - col[s & 3] + regel[k][art[(s + 4) % 12]][art[(s + 8) % 12]];
            if (y < best) { best = y; zug = i; }
        }
        if (!spielen && jetzt - 4 < best) zug = 12;
        return zug;
    }
    int dort[ZU] = {0};
    for (int i = 0; i < 12; i++) if (t->s[q2][i] == 1) dort[t->w[q2][i] + 2]++;
    const int v1 = verdeckt(t, q1), v2 = verdeckt(t, q2), schnell = v1 < v2 ? v1 : v2;
    const int letzte = t->beender >= 0, endet = zu == 1 && !letzte;
    int rivale = 0, eigen = 0;
    if (endet) {
        int a = offen(t, q1) + 5 * v1, b = offen(t, q2) + 5 * v2;
        rivale = a < b ? a : b;
        eigen = offen(t, p);
    }
    for (int c = 0; c < 4; c++) spalte[c] = menge[art[c]][art[c + 4]][art[c + 8]];
    float score[24], hoch = -1e30f;
    // Die drei Fälle: offene Karte tauschen, auf verdeckte legen, aufdecken
    float b[H], jetzt[4], summe;
    int da[24] = {0};
    for (int fall = 0; fall < 2 + spielen; fall++) {
        int gibt = 0;
        for (int s = 0; s < 12; s++) gibt |= fall == 0 ? art[s] < ZU : art[s] == ZU;
        if (!gibt) continue;
        int own = eigen + 5;
        if (fall == 1) {
            own = eigen + karte;
            if (endet) for (int s = 0; s < 12; s++)
                if (art[s] == ZU && art[(s + 4) % 12] == neu && art[(s + 8) % 12] == neu) own -= 3 * karte;
        }
        tisch_bias(z, b, 0, letzte, zu - (fall > 0) - schnell, fall > 0 && endet, rivale - own);
        summe = 0;
        for (int c = 0; c < 4; c++) summe += jetzt[c] = wert(z, spalte[c], b, dort);
        for (int s = 0; s < 12; s++) {
            if (fall == 0 ? art[s] >= ZU : art[s] != ZU) continue;
            int i = fall == 2 ? s + 12 : s;
            score[i] = summe - jetzt[s & 3]
                     + wert(z, menge[fall == 2 ? AUF : neu][art[(s + 4) % 12]][art[(s + 8) % 12]], b, dort);
            da[i] = 1;
        }
    }
    if (!spielen) {
        tisch_bias(z, b, 1, letzte, zu - schnell, 0, 0);
        summe = 0;
        for (int c = 0; c < 4; c++) summe += wert(z, spalte[c], b, dort);
        score[12] = summe; da[12] = 1;
    }
    for (int i = 0; i < 24; i++) if (da[i] && score[i] > hoch) hoch = score[i];
    for (int i = 0; i < 24; i++) if (da[i] && score[i] >= hoch - TIE) return i;
    return -1;
}

// Was ein volles Netz vor dem Zug über den Tisch weiß, für alle Züge gleich.
typedef struct {
    const Netz *z;
    float base[H], je_karte[3][ZU];     // wie oft liegt die Karte beim Vorspieler, ist unbekannt (÷ 5), beim Nachspieler
    float beitrag[3][ZU][H];            // daraus der Beitrag einer Karte als höchste, zweithöchste, niedrigste
    int da[3][ZU];                      // schon berechnet?
} Lage;

static const float NULLEN[H];

static const float *beitrag(Lage *l, int platz, int k) {
    float *x = l->beitrag[platz][k];
    if (!l->da[platz][k]) {
        const float a = l->je_karte[0][k], b = l->je_karte[1][k], c = l->je_karte[2][k];
        const float *u = l->z->vor[platz], *v = l->z->mehr[15 + platz], *w = l->z->mehr[18 + platz];
        for (int h = 0; h < H; h++) x[h] = a * u[h] + b * v[h] + c * w[h];
        l->da[platz][k] = 1;
    }
    return x;
}

// Beitrag einer Spalte, der nicht vom Zug abhängt.
static void spalte_voll(Lage *l, int nr, float *x) {
    const int *k = karten[nr];
    const float *s = l->z->spalte[nr], *n[3] = {NULLEN, NULLEN, NULLEN};
    int platz = 0;
    if (!(k[0] == k[1] && k[1] == k[2]))
        for (int i = 2; i >= 0; i--) if (k[i] < ZU) { n[platz] = beitrag(l, platz, k[i]); platz++; }
    const float *n0 = n[0], *n1 = n[1], *n2 = n[2];
    for (int h = 0; h < H; h++) x[h] = s[h] + n0[h] + n1[h] + n2[h];
}

// Neuronen einer Spalte zu n addieren. frei: wie viele andere Spalten noch offen zum Sammeln sind.
static inline void dazu(const Netz *z, const float *x, const float *bias, int frei, float *n) {
    const float *f = z->mehr[21], anteil = frei / 3.0f;
    for (int h = 0; h < H; h++) { float a = x[h] + bias[h] + anteil * f[h]; n[h] += a > 0 ? a : 0; }
}

// Netzscore aus den über die Spalten addierten Neuronen: Summe der Spaltenwerte plus Korrektur der zweiten Stufe.
static inline float ausgabe(const Netz *z, const float *n) {
    float y = 0;
    if (z->art < 2) {
        for (int h = 0; h < H; h++) y += n[h] * z->w2[h];
        return y;
    }
    V16 a = {0}, b = {0}, c = {0}, d = {0};                             // vier Teilsummen, damit nichts aufeinander wartet
    const V16 *v = z->zahlen;
    for (int h = 0; h < H; h += 4) { a += v[h] * n[h]; b += v[h + 1] * n[h + 1]; c += v[h + 2] * n[h + 2]; d += v[h + 3] * n[h + 3]; }
    float zahlen[16] __attribute__((aligned(64)));
    *(V16 *)zahlen = (a + b) + (c + d);
    float s[STUFE2] __attribute__((aligned(64)));
    const float *u = (const float *)z->stufe2, *b2 = (const float *)z->bias2, *a2 = (const float *)z->aus2;
    const float z0 = zahlen[0], z1 = zahlen[1], z2 = zahlen[2], z3 = zahlen[3], z4 = zahlen[4], z5 = zahlen[5], z6 = zahlen[6], z7 = zahlen[7];
    for (int j = 0; j < STUFE2; j++)
        s[j] = b2[j] + z0 * u[j] + z1 * u[STUFE2 + j] + z2 * u[2 * STUFE2 + j] + z3 * u[3 * STUFE2 + j]
             + z4 * u[4 * STUFE2 + j] + z5 * u[5 * STUFE2 + j] + z6 * u[6 * STUFE2 + j] + z7 * u[7 * STUFE2 + j];
    for (int j = 0; j < STUFE2; j++) y += (s[j] > 0 ? s[j] : 0) * a2[j];
    return y + zahlen[ZAHLEN];
}

// Netzscore: alle vier Spalten auf einmal, Spalte c ist durch x mit der Nummer nr ersetzt.
static inline float board_voll(const Netz *z, float jetzt[4][H], const int *spalte, int c, const float *x, int nr, const float *bias) {
    const float *s[4] = {jetzt[0], jetzt[1], jetzt[2], jetzt[3]}, *f = z->mehr[21];
    int m[4], alle = 0;
    s[c] = x;
    for (int i = 0; i < 4; i++) alle += m[i] = frei_menge[i == c ? nr : spalte[i]];
    const float *s0 = s[0], *s1 = s[1], *s2 = s[2], *s3 = s[3];
    const float f0 = (alle - m[0]) / 3.0f, f1 = (alle - m[1]) / 3.0f, f2 = (alle - m[2]) / 3.0f, f3 = (alle - m[3]) / 3.0f;
    float n[H];
    for (int h = 0; h < H; h++) {
        const float a = s0[h] + bias[h] + f0 * f[h], b = s1[h] + bias[h] + f1 * f[h];
        const float d = s2[h] + bias[h] + f2 * f[h], e = s3[h] + bias[h] + f3 * f[h];
        n[h] = (a > 0 ? a : 0) + (b > 0 ? b : 0) + (d > 0 ? d : 0) + (e > 0 ? e : 0);
    }
    return ausgabe(z, n);
}

// Zahlen zum Zug: Ziehen vom Stapel, Rückstand, Beenden samt Vorsprung, abgelegte Karte (ZU: unbekannt, -1: keine).
static void zug_bias(const Lage *l, float *b, int zieht, int rueck, int endet, int vorsprung, int ab, const int *dreier_bei) {
    const Netz *z = l->z;
    const float r = rueck > 0 ? rueck / 12.0f : 0, e = endet, v = endet ? vorsprung / 36.0f : 0;
    const float d = ab >= 0 && ab < ZU ? dreier_bei[ab] : 0, w = ab >= 0 && ab < ZU ? (ab - 2) / 12.0f : 0, u = ab == ZU;
    for (int h = 0; h < H; h++)
        b[h] = l->base[h] + zieht * z->tisch[0][h] + r * z->tisch[2][h] + e * z->tisch[3][h] + v * z->tisch[4][h]
             + d * z->mehr[26][h] + w * z->mehr[27][h] + u * z->mehr[28][h];
}

// Wie `waehle`, aber für volle und mehrstufige Netze. Aufdecken ist der Mittelwert über alle Karten, die noch kommen können.
// alle_scores (24) oder NULL: Netzscore jedes Zuges, verbotene Züge -1e30.
static int waehle_voll(const Tisch *t, const Netz *z, int karte, int spielen, float *alle_scores) {
    const int p = t->dran, q1 = (p + 1) % 3, q2 = (p + 2) % 3, neu = karte + 2, letzte = t->beender >= 0;
    int art[12], spalte[4], zu = 0, dort[2][ZU] = {{0}}, dreier_bei[ZU] = {0}, rest = 0, frei = 0;
    for (int i = 0; i < 12; i++) {
        art[i] = t->s[p][i] == 1 ? t->w[p][i] + 2 : t->s[p][i] == 0 ? ZU : WEG;
        zu += art[i] == ZU;
        if (t->s[q1][i] == 1) dort[0][t->w[q1][i] + 2]++;
        if (t->s[q2][i] == 1) dort[1][t->w[q2][i] + 2]++;
    }
    if (q1 != t->beender) for (int c = 0; c < 4; c++) for (int i = 0; i < 3; i++) {
        const int a = c + 4 * i, b = c + 4 * ((i + 1) % 3);
        if (t->s[q1][a] == 1 && t->s[q1][b] == 1 && t->w[q1][a] == t->w[q1][b]) dreier_bei[t->w[q1][a] + 2] = 1;
    }
    for (int k = 0; k < ZU; k++) rest += t->unbekannt[k];
    for (int c = 0; c < 4; c++) { spalte[c] = menge[art[c]][art[c + 4]][art[c + 8]]; frei += frei_menge[spalte[c]]; }
    const int v1 = verdeckt(t, q1), v2 = verdeckt(t, q2), o1 = offen(t, q1), o2 = offen(t, q2), eigen = offen(t, p);
    const int schnell = v1 < v2 ? v1 : v2, r1 = o1 + 5 * v1, r2 = o2 + 5 * v2, rivale = r1 < r2 ? r1 : r2;
    const int endet = zu == 1 && !letzte;

    Lage l;
    l.z = z;
    memset(l.da, 0, sizeof l.da);
    for (int k = 0; k < ZU; k++) {
        l.je_karte[0][k] = dort[1][k];
        l.je_karte[1][k] = t->unbekannt[k] / 5.0f;
        l.je_karte[2][k] = dort[0][k];
    }
    float a[20];                                                        // Eingaben 29-43 und 51-54, letzte Runde
    const float *g[20];
    for (int k = 0; k < ZU; k++) {
        a[k] = rest ? 10 * ((float)t->unbekannt[k] / rest - (k == 0 ? 5 : k == 2 ? 15 : 10) / 150.0f) : 0;
        g[k] = z->mehr[k];
    }
    a[15] = v1 / 12.0f; a[16] = o1 / 36.0f; a[17] = v2 / 12.0f; a[18] = o2 / 36.0f; a[19] = letzte;
    for (int i = 0; i < 4; i++) g[15 + i] = z->mehr[22 + i];
    g[19] = z->tisch[1];
    for (int h = 0; h < H; h++) l.base[h] = z->bias[h];
    for (int i = 0; i < 20; i += 5) {                                   // je fünf auf einmal, das ist schneller
        const float *g0 = g[i], *g1 = g[i + 1], *g2 = g[i + 2], *g3 = g[i + 3], *g4 = g[i + 4];
        const float a0 = a[i], a1 = a[i + 1], a2 = a[i + 2], a3 = a[i + 3], a4 = a[i + 4];
        for (int h = 0; h < H; h++) l.base[h] += a0 * g0[h] + a1 * g1[h] + a2 * g2[h] + a3 * g3[h] + a4 * g4[h];
    }

    float score[24], hoch = -1e30f, b[H];
    int da[24] = {0};
    float jetzt[4][H], x_neu[H];
    for (int c = 0; c < 4; c++) spalte_voll(&l, spalte[c], jetzt[c]);
    for (int s = 0; s < 12; s++) {                                      // karte auf Slot s
        if (art[s] == WEG) continue;
        const int c = s & 3, a1 = art[(s + 4) % 12], a2 = art[(s + 8) % 12], deckt = art[s] == ZU, voll = a1 == neu && a2 == neu;
        int gleich = -1;
        for (int x = c; x < s; x += 4) if (art[x] == art[s]) gleich = x;
        da[s] = 1;
        if (gleich >= 0) { score[s] = score[gleich]; continue; }
        const int own = eigen + karte - (deckt ? 0 : art[s] - 2) - (voll ? 3 * karte : 0);
        zug_bias(&l, b, 0, zu - deckt - schnell, deckt && endet, rivale - own, voll ? neu : art[s], dreier_bei);
        const int nr = menge[neu][a1][a2];
        spalte_voll(&l, nr, x_neu);
        score[s] = board_voll(z, jetzt, spalte, c, x_neu, nr, b);
    }
    if (!spielen) {
        zug_bias(&l, b, 1, zu - schnell, 0, 0, -1, dreier_bei);
        score[12] = board_voll(z, jetzt, spalte, 0, jetzt[0], spalte[0], b);
        da[12] = 1;
    } else {
        float rest_neuronen[4][4][H];                                          // Spalten, die sich nicht ändern
        int fertig_wert[4][4] = {{0}};
        float fest[H];
        zug_bias(&l, fest, 0, zu - 1 - schnell, 0, 0, neu, dreier_bei);
        for (int s = 0; s < 12; s++) {                                  // Slot s aufdecken, karte abwerfen
            if (art[s] != ZU) continue;
            const int c = s & 3, a1 = art[(s + 4) % 12], a2 = art[(s + 8) % 12];
            int gleich = -1;
            for (int x = c; x < s; x += 4) if (art[x] == ZU) gleich = x;
            da[s + 12] = 1;
            if (gleich >= 0) { score[s + 12] = score[gleich + 12]; continue; }
            float summe = 0;
            for (int k = 0; k < ZU; k++) {
                if (!t->unbekannt[k]) continue;
                const int voll = a1 == k && a2 == k, nr = menge[k][a1][a2];
                float y;
                spalte_voll(&l, nr, x_neu);
                if (voll || endet) {
                    zug_bias(&l, b, 0, zu - 1 - schnell, endet, rivale - eigen - (voll ? -2 : 1) * (k - 2), voll ? k : neu, dreier_bei);
                    y = board_voll(z, jetzt, spalte, c, x_neu, nr, b);
                } else {
                    const int alle = frei - frei_menge[spalte[c]] + frei_menge[nr];
                    float summe_n[H] = {0};
                    dazu(z, x_neu, fest, alle - frei_menge[nr], summe_n);
                    for (int x = 0; x < 4; x++) if (x != c) {
                        const int f = alle - frei_menge[spalte[x]];
                        if (!fertig_wert[x][f]) {
                            fertig_wert[x][f] = 1;
                            memset(rest_neuronen[x][f], 0, sizeof rest_neuronen[x][f]);
                            dazu(z, jetzt[x], fest, f, rest_neuronen[x][f]);
                        }
                        for (int h = 0; h < H; h++) summe_n[h] += rest_neuronen[x][f][h];
                    }
                    y = ausgabe(z, summe_n);
                }
                summe += t->unbekannt[k] * y;
            }
            score[s + 12] = summe / rest;
        }
    }
    if (alle_scores) for (int i = 0; i < 24; i++) alle_scores[i] = da[i] ? score[i] : -1e30f;
    for (int i = 0; i < 24; i++) if (da[i] && score[i] > hoch) hoch = score[i];
    for (int i = 0; i < 24; i++) if (da[i] && score[i] >= hoch - TIE) return i;
    return -1;
}

static int dreier(Tisch *t, int p) {                                    // Wert der entfernten Spalte oder -99
    int wert = -99;
    for (int c = 0; c < 4; c++)
        if (t->s[p][c] == 1 && t->s[p][c + 4] == 1 && t->s[p][c + 8] == 1
            && t->w[p][c] == t->w[p][c + 4] && t->w[p][c] == t->w[p][c + 8]) {
            t->s[p][c] = t->s[p][c + 4] = t->s[p][c + 8] = 2;
            wert = t->w[p][c];
        }
    return wert;
}

// Zug ausführen (0-11 karte legen, 12-23 aufdecken und karte abwerfen). Rückgabe 1, wenn die Runde vorbei ist.
static int ausfuehren(Tisch *t, int zug, int karte) {
    const int p = t->dran;
    if (t->s[p][zug % 12] == 0) t->unbekannt[t->w[p][zug % 12] + 2]--;                 // jetzt sieht sie jeder
    if (zug < 12) { t->ablage = t->w[p][zug]; t->w[p][zug] = karte; t->s[p][zug] = 1; }
    else { t->ablage = karte; t->s[p][zug - 12] = 1; }
    int weg = dreier(t, p);
    if (weg != -99) t->ablage = weg;
    t->zuege[p]++;
    if (t->beender < 0 && verdeckt(t, p) == 0) t->beender = p;
    const int naechster = (p + 1) % 3;
    if (naechster == t->beender || (t->beender < 0 && t->zuege[0] >= 25 && t->zuege[1] >= 25 && t->zuege[2] >= 25)) return 1;
    t->dran = naechster;
    return 0;
}

static int ziehen(Tisch *t, const int8_t *deck) { int karte = deck[t->pos++]; t->unbekannt[karte + 2]--; return karte; }

// Alles aufdecken und zählen: raw ohne, score mit Verdopplung.
static void abrechnen(Tisch *t, int *raw, int *score) {
    int min = 1 << 30, wie_oft = 0;
    for (int p = 0; p < 3; p++) {
        for (int i = 0; i < 12; i++) if (t->s[p][i] == 0) t->s[p][i] = 1;
        dreier(t, p);
        raw[p] = offen(t, p);
        if (raw[p] < min) min = raw[p];
    }
    for (int p = 0; p < 3; p++) wie_oft += raw[p] == min;
    for (int p = 0; p < 3; p++)
        score[p] = p == t->beender && !(raw[p] == min && wie_oft == 1) && raw[p] > 0 ? 2 * raw[p] : raw[p];
}

static void austeilen(Tisch *t, const int8_t *deck, const int8_t *offen_start) {
    memset(t, 0, sizeof *t);
    for (int p = 0; p < 3; p++) {
        for (int i = 0; i < 12; i++) t->w[p][i] = deck[12 * p + i];
        for (int i = 0; i < 2; i++) t->s[p][offen_start[2 * p + i]] = 1;
    }
    for (int k = 0; k < ZU; k++) t->unbekannt[k] = k == 0 ? 5 : k == 2 ? 15 : 10;
    for (int p = 0; p < 3; p++) for (int i = 0; i < 12; i++) if (t->s[p][i]) t->unbekannt[t->w[p][i] + 2]--;
    t->unbekannt[deck[36] + 2]--;
    t->ablage = deck[36]; t->pos = 37; t->beender = -1;
}

// --- Faustregeln für Menschen (faustregeln.py) ----------------------------------------------------

static int ohne_regel = 0;              // Bit gesetzt: diese Regel weglassen, zum Messen ihres Werts
void regel_weglassen(int bits) { ohne_regel = bits; }
// Endsumme zum Beenden, Vorsprung zum Beenden, Ersparnis beim Ersetzen mit hoher und mit niedriger Karte, Ablage bis, gezogen bis,
// Ersetzen ab so wenig Verdeckten, Ersparnis beim Warten, größte Karte zum Beenden, Paar am Ende bis
static int grenze[10] = {4, 11, 4, 4, 1, 2, 6, 3, 4, 4};
void grenze_setzen(int i, int wert) { grenze[i] = wert; }
#define REGEL(n) (!(ohne_regel >> (n) & 1))

// Spielt nur nach Regeln, die sich ein Mensch merken kann. Züge wie bei waehle.
static int faustregel(const Tisch *t, int k, int spielen) {
    const int p = t->dran, letzte = t->beender >= 0, zu = verdeckt(t, p), HID = 99, FORT = 98;
    int b[12], hoch = -1;
    for (int i = 0; i < 12; i++) b[i] = t->s[p][i] == 1 ? t->w[p][i] : t->s[p][i] == 0 ? HID : FORT;
#define ANDERE(i) const int u = b[((i) + 4) % 12], v = b[((i) + 8) % 12]
    // Höchste offene Karte, ein Paar mit verdeckter dritter Karte bleibt verschont, solange noch viel verdeckt ist.
    for (int i = 0; i < 12; i++) if (b[i] < FORT) {
        ANDERE(i);
        const int paar = (u == b[i] && v == HID) || (v == b[i] && u == HID);
        if (REGEL(0) && paar && zu >= 3 && !letzte) continue;
        if (hoch < 0 || b[i] > b[hoch]) hoch = i;
    }
    const int gewinn = hoch < 0 ? -99 : b[hoch] - k;
    int rivale = 1 << 20;
    for (int q = 0; q < 3; q++) if (q != p) { int a = offen(t, q) + 5 * verdeckt(t, q); if (a < rivale) rivale = a; }
    const int eigen = offen(t, p);

    // Dreier vollenden, außer mit Karten bis 0
    int dreier_platz = -1;
    for (int i = 0; i < 12; i++) { ANDERE(i); if (b[i] != FORT && u == k && v == k && b[i] != k) dreier_platz = i; }
    if (dreier_platz >= 0 && (k >= 1 || !REGEL(1))) {
        const int endet = zu == 1 && b[dreier_platz] == HID && !letzte, danach = eigen - 2 * k;
        if (!endet || danach <= grenze[0] || rivale - danach >= grenze[1]) return dreier_platz;
    }
    if (letzte) {                                                       // letzter Zug: größte Ersparnis, Verdecktes zählt 5
        int platz = -1, best = 0;
        for (int i = 0; i < 12; i++) if (b[i] != FORT && (b[i] == HID ? 5 : b[i]) - k > best) { best = (b[i] == HID ? 5 : b[i]) - k; platz = i; }
        if (!spielen) return platz >= 0 && k <= 4 && best >= 4 ? platz : 12;
        if (platz >= 0) return platz;
        for (int i = 0; i < 12; i++) if (b[i] == HID) return 12 + i;
        return hoch >= 0 ? hoch : 0;
    }
    if (zu == 1 && REGEL(2)) {                                          // eine verdeckte Karte: nur gut beenden
        int h = 0;
        while (b[h] != HID) h++;
        if (k <= grenze[8] && (eigen + k <= grenze[0] || rivale - (eigen + k) >= grenze[1]) && eigen + k < rivale) return h;
        if (!spielen) return k <= grenze[5] && gewinn >= grenze[7] ? hoch : 12;
        if (hoch >= 0 && gewinn > 0) return hoch;
        if (hoch < 0 || rivale - (eigen + 5) >= grenze[1]) return 12 + h;
        return hoch;                                                    // lieber ein paar Punkte mehr als jetzt beenden
    }
    // Paar sammeln: gleiche Karte offen, zwei Plätze verdeckt
    if (REGEL(3) && (zu >= 5 || (zu >= 2 && k >= 1 && k <= grenze[9]))) for (int i = 0; i < 12; i++) {
        ANDERE(i);
        if (b[i] == HID && ((u == k && v == HID) || (v == k && u == HID))) return i;
    }
    // Niedrige Karten: 0 und weniger immer, 1 von der Ablage, 2 nur gezogen
    if (k <= (spielen ? grenze[5] : grenze[4])) {
        if (zu <= grenze[6] && gewinn >= grenze[3]) return hoch;
        int best = -1, platz = -1;
        for (int i = 0; i < 12; i++) if (b[i] == HID) {
            ANDERE(i);
            const int offene = (u < FORT) + (v < FORT), niedrig = (u >= FORT || u <= 2) && (v >= FORT || v <= 2);
            int note = offene == 0 ? 50 : offene == 1 && niedrig && k <= 0 ? 60 : niedrig ? 30 : 10;
            if (!REGEL(4)) note = 1;
            if (note > best) { best = note; platz = i; }
        }
        if (platz >= 0 && REGEL(5)) return platz;
        if (gewinn > 0) return hoch;
        if (platz >= 0) return platz;
    }
    if (!spielen) return 12;
    if (zu <= grenze[6] && gewinn >= grenze[2]) return hoch;
    int best = -1, platz = -1;                                          // aufdecken: leere Spalte, dann unter hoher Karte
    for (int i = 0; i < 12; i++) if (b[i] == HID) {
        ANDERE(i);
        const int offene = (u < FORT) + (v < FORT);
        int note = offene == 0 ? 60 : offene == 1 ? 40 + (u < FORT ? u : v) : u == v ? 5 : 10;
        if (!REGEL(6)) note = 1;
        if (note > best) { best = note; platz = i; }
    }
    return platz >= 0 ? 12 + platz : hoch;
}

// genome (b, GENOM) und ihre art (b), was es bei einer Art nicht gibt, ist 0,
// seats (g, 3) mit -1 für den Regelbot und -2 für die Faustregeln, decks (g, 150), offen_start (g, 3, 2)
// Ergebnis: score, raw, turns (g, 3) und finisher (g). Rückgabe 0 oder -1 ohne Speicher.
int spielen(int b, const float *genome, const int32_t *art, int g, const int32_t *seats, const int8_t *decks, const int8_t *offen_start,
            int32_t *score, int32_t *raw, int32_t *turns, int32_t *finisher) {
    tabellen();
    Netz *netze = b ? aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64 * (size_t)b) : NULL;
    if (b && !netze) return -1;
    for (int i = 0; i < b; i++) netz_bauen(&netze[i], genome + (size_t)i * GENOM, art[i]);
    for (int n = 0; n < g; n++) {
        const int8_t *deck = decks + (size_t)n * 150;
        Tisch t;
        austeilen(&t, deck, offen_start + 6 * (size_t)n);
        for (;;) {
            const int sitz = seats[3 * n + t.dran];
            const Netz *z = sitz < 0 ? NULL : &netze[sitz];
            int karte = t.ablage, zug = sitz == -2 ? faustregel(&t, karte, 0) : waehle(&t, z, karte, 0);
            if (zug == 12) { karte = ziehen(&t, deck); zug = sitz == -2 ? faustregel(&t, karte, 1) : waehle(&t, z, karte, 1); }
            if (ausfuehren(&t, zug, karte)) break;
        }
        int roh[3], mit[3];
        abrechnen(&t, roh, mit);
        for (int p = 0; p < 3; p++) { raw[3 * n + p] = roh[p]; score[3 * n + p] = mit[p]; turns[3 * n + p] = t.zuege[p]; }
        finisher[n] = t.beender;
    }
    free(netze);
    return 0;
}

// --- Luft nach oben ----------------------------------------------------------------------------

static uint64_t zufall(uint64_t *x) { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; return *x * 0x2545F4914F6CDD1DULL; }

// Zug ausführen und mit dem Bot z zu Ende spielen. Rückgabe: Punktabstand von Spieler p samt Strafe bei Stillstand.
static float zu_ende(Tisch t, const Netz *z, const int8_t *deck, int zug, int karte, int spielen) {
    const int p = t.dran;
    if (!spielen && zug == 12) { karte = ziehen(&t, deck); zug = waehle(&t, z, karte, 1); }
    while (!ausfuehren(&t, zug, karte)) {
        karte = t.ablage;
        zug = waehle(&t, z, karte, 0);
        if (zug == 12) { karte = ziehen(&t, deck); zug = waehle(&t, z, karte, 1); }
    }
    int raw[3], score[3];
    abrechnen(&t, raw, score);
    return (score[(p + 1) % 3] + score[(p + 2) % 3]) / 2.0f - score[p] - (t.beender < 0 ? 20 : 0);
}

// Spielt alle `zuege` n-mal mit denselben neu verteilten unbekannten Karten, d (n, anzahl): Abstände.
static void proben(const Tisch *t, const Netz *z, int karte, int spielen, const int *zuege, int anzahl, int n, uint64_t *x, float *d) {
    int8_t rest[150], deck[150];
    int m = 0;
    for (int k = 0; k < ZU; k++) for (int i = 0; i < t->unbekannt[k]; i++) rest[m++] = k - 2;
    for (int j = 0; j < n; j++) {
        for (int i = m - 1; i > 0; i--) { int q = zufall(x) % (i + 1); int8_t h = rest[i]; rest[i] = rest[q]; rest[q] = h; }
        Tisch u = *t;
        int i = 0;
        for (int p = 0; p < 3; p++) for (int s = 0; s < 12; s++) if (u.s[p][s] == 0) u.w[p][s] = rest[i++];
        u.pos = 0;
        memcpy(deck, rest + i, m - i);
        for (int a = 0; a < anzahl; a++) d[j * anzahl + a] = zu_ende(u, z, deck, zuege[a], karte, spielen);
    }
}

static void beste(const float *d, int n, int *zuege, int *anzahl, int bleiben, double *mittel) {
    for (int a = 0; a < *anzahl; a++) { mittel[a] = 0; for (int j = 0; j < n; j++) mittel[a] += d[j * *anzahl + a] / n; }
    for (int a = 0; a < *anzahl; a++) for (int b = a + 1; b < *anzahl; b++) if (mittel[b] > mittel[a]) {
        double h = mittel[a]; mittel[a] = mittel[b]; mittel[b] = h;
        int q = zuege[a]; zuege[a] = zuege[b]; zuege[b] = q;
    }
    if (*anzahl > bleiben) *anzahl = bleiben;
}

// Der Bot spielt g Runden gegen zwei Kopien. Etwa jede `jede`-te Entscheidung wird untersucht:
// alle Züge n1-mal, die besten vier n2-mal, dann der Sieger gegen den Zug des Bots mit NEUEN Karten n3-mal.
// Nur die letzte Probe zählt, sonst sähe der Sieger durch Glück zu gut aus.
// zeilen (platz, 16): Runde, Spieler, Zugnummer, Entscheidung (0/1), eigene verdeckte Karten, letzte Runde,
// Zahl der Züge, Zug des Bots, bester Zug, Gewinn, Quadrat des Standardfehlers, Abstand der Netzscores,
// Vorsprung des Siegers in der zweiten Probe und Quadrat seines Standardfehlers, beendet der Zug des Bots / der beste die Runde.
// entscheidungen (1): wie viele es insgesamt gab. Rückgabe: Zahl der Zeilen.
int luft(const float *genome, int art, int g, const int8_t *decks, const int8_t *offen_start, int jede, int n1, int n2, int n3,
         uint64_t startwert, int platz, float *zeilen, int32_t *entscheidungen) {
    tabellen();
    Netz *z = aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64);
    const int gross = n1 > n2 ? n1 : n2;
    float *d = malloc(sizeof(float) * 24 * (gross > n3 ? gross : n3));
    if (!z || !d) { free(z); free(d); return -1; }
    netz_bauen(z, genome, art);
    uint64_t x = startwert * 2 + 1;
    for (int i = 0; i < 20; i++) zufall(&x);
    int zeile = 0;
    *entscheidungen = 0;
    for (int n = 0; n < g; n++) {
        const int8_t *deck = decks + (size_t)n * 150;
        Tisch t;
        austeilen(&t, deck, offen_start + 6 * (size_t)n);
        int spielen = 0, karte = t.ablage;
        for (;;) {
            float s[24];
            const int zug = waehle_voll(&t, z, karte, spielen, s);
            ++*entscheidungen;
            if ((zufall(&x) >> 20) % jede == 0 && zeile < platz) {
                int zuege[24], anzahl = 0;
                double mittel[24];
                for (int i = 0; i < 24; i++) {                          // gleichwertige Züge nur einmal
                    int neu = s[i] > -1e29f;
                    for (int a = 0; a < anzahl; a++) neu &= s[zuege[a]] != s[i];
                    if (neu) zuege[anzahl++] = i;
                }
                const int alle = anzahl;
                int bot = zug;
                for (int a = 0; a < anzahl; a++) if (s[zuege[a]] == s[zug]) bot = zuege[a];
                if (anzahl > 1) { proben(&t, z, karte, spielen, zuege, anzahl, n1, &x, d); beste(d, n1, zuege, &anzahl, 4, mittel); }
                int dabei = 0;
                for (int a = 0; a < anzahl; a++) dabei |= zuege[a] == bot;
                if (!dabei) zuege[anzahl++] = bot;
                int vorher[24], breite = anzahl;
                memcpy(vorher, zuege, sizeof vorher);
                if (anzahl > 1) { proben(&t, z, karte, spielen, zuege, anzahl, n2, &x, d); beste(d, n2, zuege, &anzahl, 1, mittel); }
                double gewinn = 0, quadrat = 0, vorne = 0, quadrat2 = 0;
                const int sieger = zuege[0];
                if (sieger != bot) {
                    int a = 0, b = 0;
                    while (vorher[a] != sieger) a++;
                    while (vorher[b] != bot) b++;
                    for (int j = 0; j < n2; j++) { double h = d[j * breite + a] - d[j * breite + b]; vorne += h / n2; quadrat2 += h * h / n2; }
                    int paar[2] = {sieger, bot};
                    proben(&t, z, karte, spielen, paar, 2, n3, &x, d);
                    for (int j = 0; j < n3; j++) { double h = d[2 * j] - d[2 * j + 1]; gewinn += h / n3; quadrat += h * h / n3; }
                }
                const double varianz = quadrat - gewinn * gewinn;
                float *o = zeilen + 16 * (size_t)zeile++;
                o[0] = n; o[1] = t.dran; o[2] = t.zuege[t.dran]; o[3] = spielen; o[4] = verdeckt(&t, t.dran); o[5] = t.beender >= 0;
                o[6] = alle; o[7] = bot; o[8] = sieger; o[9] = gewinn; o[11] = s[bot] - s[sieger];
                o[12] = vorne; o[13] = (quadrat2 - vorne * vorne) / n2;
                const int endet = verdeckt(&t, t.dran) == 1 && t.beender < 0;
                o[14] = endet && (spielen || bot < 12) && t.s[t.dran][bot % 12] == 0;
                o[15] = endet && (spielen || sieger < 12) && t.s[t.dran][sieger % 12] == 0;
                o[10] = varianz / n3;                                   // Quadrat des Standardfehlers
            }
            if (!spielen && zug == 12) { karte = ziehen(&t, deck); spielen = 1; continue; }
            if (ausfuehren(&t, zug, karte)) break;
            spielen = 0; karte = t.ablage;
        }
    }
    free(z); free(d);
    return zeile;
}

// Gegenprobe im echten Spiel: Auf Sitz n % 3 spielt der Bot, schaut aber bei höchstens `ab` eigenen verdeckten
// Karten durch Proben (n1, n2 wie in `luft`) nach einem besseren Zug und nimmt ihn, wenn er deutlich vorne liegt.
// Die anderen beiden spielen normal. score (g, 3), anders (1): wie oft er vom Bot abwich.
int gegenprobe(const float *genome, int art, int g, const int8_t *decks, const int8_t *offen_start, int ab, int n1, int n2,
               uint64_t startwert, int32_t *score, int32_t *anders) {
    tabellen();
    Netz *z = aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64);
    float *d = malloc(sizeof(float) * 24 * (n1 > n2 ? n1 : n2));
    if (!z || !d) { free(z); free(d); return -1; }
    netz_bauen(z, genome, art);
    uint64_t x = startwert * 2 + 1;
    for (int i = 0; i < 20; i++) zufall(&x);
    *anders = 0;
    for (int n = 0; n < g; n++) {
        const int8_t *deck = decks + (size_t)n * 150;
        Tisch t;
        austeilen(&t, deck, offen_start + 6 * (size_t)n);
        int spielen = 0, karte = t.ablage;
        for (;;) {
            float s[24];
            int zug = waehle_voll(&t, z, karte, spielen, s);
            if (t.dran == n % 3 && verdeckt(&t, t.dran) <= ab) {
                int zuege[24], vorher[24], anzahl = 0, dabei = 0;
                double mittel[24];
                for (int i = 0; i < 24; i++) {
                    int neu = s[i] > -1e29f && (i == zug || s[i] != s[zug]);
                    for (int a = 0; a < anzahl; a++) neu &= s[zuege[a]] != s[i];
                    if (neu) zuege[anzahl++] = i;
                }
                if (anzahl > 1) {
                    proben(&t, z, karte, spielen, zuege, anzahl, n1, &x, d);
                    beste(d, n1, zuege, &anzahl, 4, mittel);
                    for (int a = 0; a < anzahl; a++) dabei |= zuege[a] == zug;
                    if (!dabei) zuege[anzahl++] = zug;
                    memcpy(vorher, zuege, sizeof vorher);
                    const int breite = anzahl;
                    proben(&t, z, karte, spielen, zuege, anzahl, n2, &x, d);
                    beste(d, n2, zuege, &anzahl, 1, mittel);
                    if (zuege[0] != zug) {
                        int a = 0, b = 0;
                        while (vorher[a] != zuege[0]) a++;
                        while (vorher[b] != zug) b++;
                        double m = 0, q = 0;
                        for (int j = 0; j < n2; j++) { double h = d[j * breite + a] - d[j * breite + b]; m += h / n2; q += h * h / n2; }
                        if (m > 0 && m * m > 4 * (q - m * m) / n2) { zug = zuege[0]; ++*anders; }
                    }
                }
            }
            if (!spielen && zug == 12) { karte = ziehen(&t, deck); spielen = 1; continue; }
            if (ausfuehren(&t, zug, karte)) break;
            spielen = 0; karte = t.ablage;
        }
        int raw[3];
        abrechnen(&t, raw, score + 3 * (size_t)n);
        if (t.beender < 0) score[3 * (size_t)n + n % 3] += 20;
    }
    free(z); free(d);
    return 0;
}

// --- Brücke zu PyTorch -------------------------------------------------------------------------

// Die 4 x 58 Eingaben aus netz.py für das Board nach einem Zug, einfach gerechnet zum Lernen und Prüfen.
// spielen = 0: zug 0-11 Ablage nehmen, 12 ziehen. spielen = 1: 0-11 legen, 12-23 aufdecken, dort liegt der Wert k - 2.
static void eingaben(const Tisch *t, int karte, int spielen, int zug, int k, float x[4][58]) {
    const int p = t->dran, q1 = (p + 1) % 3, q2 = (p + 2) % 3, letzte = t->beender >= 0;
    const int zieht = !spielen && zug == 12, deckt_auf = spielen && zug >= 12, s = zieht ? -1 : zug % 12;
    int art[12], rest = 0, zu = 0, eigene = 0, ab = -1, frei[4], menge_c[4][3];
    for (int i = 0; i < ZU; i++) rest += t->unbekannt[i];
    for (int i = 0; i < 12; i++) art[i] = t->s[p][i] == 1 ? t->w[p][i] + 2 : t->s[p][i] == 0 ? ZU : WEG;
    if (s >= 0) {
        const int alt = art[s];
        ab = deckt_auf ? karte + 2 : alt;                               // ZU: unbekannt
        art[s] = deckt_auf ? k : karte + 2;
        const int c = s & 3;
        if (art[c] == art[c + 4] && art[c] == art[c + 8] && art[c] < ZU) { ab = art[c]; art[c] = art[c + 4] = art[c + 8] = WEG; }
    }
    for (int i = 0; i < 12; i++) { zu += art[i] == ZU; if (art[i] < ZU) eigene += art[i] - 2; }
    const int v1 = verdeckt(t, q1), v2 = verdeckt(t, q2), o1 = offen(t, q1), o2 = offen(t, q2), schnell = v1 < v2 ? v1 : v2;
    const int rivale = o1 + 5 * v1 < o2 + 5 * v2 ? o1 + 5 * v1 : o2 + 5 * v2, endet = s >= 0 && zu == 0 && !letzte;
    int dreier_nach = 0;
    if (ab >= 0 && ab < ZU && q1 != t->beender) for (int c = 0; c < 4; c++) {
        int n = 0;
        for (int i = c; i < 12; i += 4) n += t->s[q1][i] == 1 && t->w[q1][i] + 2 == ab;
        dreier_nach |= n == 2;
    }
    for (int c = 0; c < 4; c++) {
        int *m = menge_c[c];
        m[0] = art[c]; m[1] = art[c + 4]; m[2] = art[c + 8];
        frei[c] = m[0] != WEG;
        for (int i = 0; i < 3; i++) frei[c] &= m[i] > 2;
    }
    memset(x, 0, sizeof(float) * 4 * 58);
    for (int c = 0; c < 4; c++) {
        float *e = x[c];
        int offene[3], n = 0, summe = 0;
        for (int a = ZU - 1; a >= 0; a--) for (int i = 0; i < 3; i++) if (menge_c[c][i] == a) offene[n++] = a;   // höchste zuerst
        for (int i = 0; i < 3; i++) e[menge_c[c][i]] += 1 / 3.0f;
        for (int i = 0; i < n; i++) summe += offene[i] - 2;
        e[18] = summe / 36.0f;
        for (int i = 0; i + 1 < n; i++) if (offene[i] == offene[i + 1]) { e[19] = 1; e[20] = (offene[i] - 2) / 12.0f; }
        e[21] = zieht; e[22] = letzte;
        e[23] = zu > schnell ? (zu - schnell) / 12.0f : 0;
        if (endet) { e[24] = 1; e[25] = (rivale - eigene) / 36.0f; }
        for (int i = 0; i < ZU; i++) e[29 + i] = 10 * ((float)t->unbekannt[i] / rest - (i == 0 ? 5 : i == 2 ? 15 : 10) / 150.0f);
        for (int i = 0; i < n; i++) {
            for (int y = 0; y < 12; y++) {
                e[26 + i] += t->s[q2][y] == 1 && t->w[q2][y] + 2 == offene[i];
                e[47 + i] += t->s[q1][y] == 1 && t->w[q1][y] + 2 == offene[i];
            }
            e[44 + i] = t->unbekannt[offene[i]] / 5.0f;
        }
        for (int d = 0; d < 4; d++) if (d != c) e[50] += frei[d] / 3.0f;
        e[51] = v1 / 12.0f; e[52] = o1 / 36.0f; e[53] = v2 / 12.0f; e[54] = o2 / 36.0f;
        e[55] = dreier_nach; e[56] = ab >= 0 && ab < ZU ? (ab - 2) / 12.0f : 0; e[57] = ab == ZU;
    }
}

// Spielt g Runden und schreibt ausgewählte Züge der Sitze mit lernt[g, 3] = 1 mit.
// Mit Wahrscheinlichkeit `neugier` kommt statt des besten einer der besten drei Züge.
// jede: etwa jeder wievielte Zug. x (platz, 232): Eingaben, y (platz): Punktabstand am Ende samt Strafe bei Stillstand,
// runde (platz). Rückgabe: Zahl der Zeilen.
int mitschreiben(int b, const float *genome, const int32_t *art, int g, const int32_t *seats, const int32_t *lernt,
                 const int8_t *decks, const int8_t *offen_start, float neugier, int jede, uint64_t startwert, int platz,
                 float *x, float *y, int32_t *runde) {
    tabellen();
    Netz *netze = aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64 * (size_t)b);
    if (!netze) return -1;
    for (int i = 0; i < b; i++) netz_bauen(&netze[i], genome + (size_t)i * GENOM, art[i]);
    uint64_t z0 = startwert * 2 + 1;
    for (int i = 0; i < 20; i++) zufall(&z0);
    int zeile = 0;
    for (int n = 0; n < g; n++) {
        const int8_t *deck = decks + (size_t)n * 150;
        Tisch t;
        austeilen(&t, deck, offen_start + 6 * (size_t)n);
        const int anfang = zeile;
        int wer[400], spielen = 0, karte = t.ablage;
        for (;;) {
            const int p = t.dran, sitz = seats[3 * n + p];
            int zug;
            if (sitz < 0 || !netze[sitz].art) zug = waehle(&t, sitz < 0 ? NULL : &netze[sitz], karte, spielen);
            else {
                float s[24];
                zug = waehle_voll(&t, &netze[sitz], karte, spielen, s);
                if (lernt[3 * n + p] && (zufall(&z0) >> 40) / 16777216.0f < neugier)
                    for (int w = (zufall(&z0) >> 20) % 3; w > 0; w--) {  // nächstbesten, der nicht gleichwertig ist
                        int naechster = -1;
                        for (int i = 0; i < 24; i++) if (s[i] > -1e29f && s[i] < s[zug] && (naechster < 0 || s[i] > s[naechster])) naechster = i;
                        if (naechster >= 0) zug = naechster;
                    }
            }
            if (lernt[3 * n + p] && zeile < platz && zeile - anfang < 400 && (zufall(&z0) >> 20) % jede == 0) {
                const int k = spielen && zug >= 12 ? t.w[p][zug - 12] + 2 : 0;
                eingaben(&t, karte, spielen, zug, k, (float (*)[58])(x + 232 * (size_t)zeile));
                runde[zeile] = n;
                wer[zeile++ - anfang] = p;
            }
            if (!spielen && zug == 12) { karte = ziehen(&t, deck); spielen = 1; continue; }
            if (ausfuehren(&t, zug, karte)) break;
            spielen = 0; karte = t.ablage;
        }
        int raw[3], score[3];
        abrechnen(&t, raw, score);
        for (int i = anfang; i < zeile; i++) {
            const int p = wer[i - anfang];
            y[i] = (score[(p + 1) % 3] + score[(p + 2) % 3]) / 2.0f - score[p] - (t.beender < 0 ? 20 : 0);
        }
    }
    free(netze);
    return zeile;
}

// Zugvergleiche: eine Stellung mit allen verschiedenen Zügen und ihrem mittleren Punktabstand.
typedef struct { Tisch t; int32_t karte, spielen, anzahl, zug[24]; float wert[24], score[24]; } Vergleich;
int vergleich_groesse(void) { return sizeof(Vergleich); }

// Ein Netz spielt g Runden gegen zwei Kopien. Stellungen mit höchstens `ab` verdeckten Karten werden im Schnitt jedes
// `jede`-te Mal, die übrigen jedes `frueh`-te Mal untersucht: jeder Zug n-mal zu Ende gespielt, mit gleichen Karten,
// danach spielt das Netz `danach` weiter. Rückgabe: Zahl der Vergleiche in v (platz).
int vergleiche(const float *genom, int art, const float *danach, int art2, int g, const int8_t *decks, const int8_t *offen_start,
               int ab, int jede, int frueh, int n, float neugier, uint64_t startwert, int platz, Vergleich *v) {
    tabellen();
    Netz *z = aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64 * 2);
    float *d = malloc(sizeof(float) * 24 * n);
    if (!z || !d) { free(z); free(d); return -1; }
    netz_bauen(&z[0], genom, art);
    netz_bauen(&z[1], danach, art2);
    uint64_t x = startwert * 2 + 1;
    for (int i = 0; i < 20; i++) zufall(&x);
    int zeile = 0;
    for (int r = 0; r < g && zeile < platz; r++) {
        const int8_t *deck = decks + (size_t)r * 150;
        Tisch t;
        austeilen(&t, deck, offen_start + 6 * (size_t)r);
        int spielen = 0, karte = t.ablage;
        for (;;) {
            float s[24];
            int zug = waehle_voll(&t, &z[0], karte, spielen, s);
            const int teil = verdeckt(&t, t.dran) <= ab ? jede : frueh;
            if ((zufall(&x) >> 20) % teil == 0 && zeile < platz) {
                Vergleich *o = &v[zeile];
                memset(o, 0, sizeof *o);
                o->t = t; o->karte = karte; o->spielen = spielen;
                for (int i = 0; i < 24; i++) {
                    int neu = s[i] > -1e29f;
                    for (int a = 0; a < o->anzahl; a++) neu &= s[o->zug[a]] != s[i];
                    if (neu) { o->score[o->anzahl] = s[i]; o->zug[o->anzahl++] = i; }
                }
                if (o->anzahl > 1) {
                    proben(&t, &z[1], karte, spielen, o->zug, o->anzahl, n, &x, d);
                    for (int j = 0; j < n; j++) for (int a = 0; a < o->anzahl; a++) o->wert[a] += d[j * o->anzahl + a] / n;
                    zeile++;
                }
            }
            if ((zufall(&x) >> 40) / 16777216.0f < neugier) {
                int naechster = -1;
                for (int i = 0; i < 24; i++) if (s[i] > -1e29f && s[i] < s[zug] && (naechster < 0 || s[i] > s[naechster])) naechster = i;
                if (naechster >= 0) zug = naechster;
            }
            if (!spielen && zug == 12) { karte = ziehen(&t, deck); spielen = 1; continue; }
            if (ausfuehren(&t, zug, karte)) break;
            spielen = 0; karte = t.ablage;
        }
    }
    free(z); free(d);
    return zeile;
}

// Vergleiche in Eingaben übersetzen. Je Zug eine Zeile, beim Aufdecken eine je möglicher Karte.
// x (platz, 232), anteil (platz): Gewicht der Zeile im Netzscore ihres Zuges, zu (platz): laufende Nummer des Zuges,
// wert (züge), stellung (züge). Rückgabe: Zahl der Zeilen, zuege (1): Zahl der Züge.
int auspacken(const Vergleich *v, const int64_t *welche, int anzahl, int platz, float *x, float *anteil, int64_t *zu,
              float *wert, int64_t *stellung, int32_t *zuege) {
    int zeile = 0, m = 0;
    for (int i = 0; i < anzahl; i++) {
        const Vergleich *o = &v[welche[i]];
        int rest = 0;
        for (int k = 0; k < ZU; k++) rest += o->t.unbekannt[k];
        for (int a = 0; a < o->anzahl; a++, m++) {
            const int auf = o->spielen && o->zug[a] >= 12;
            wert[m] = o->wert[a]; stellung[m] = i;
            for (int k = 0; k < (auf ? ZU : 1); k++) {
                if (auf && !o->t.unbekannt[k]) continue;
                if (zeile >= platz) return -1;
                eingaben(&o->t, o->karte, o->spielen, o->zug[a], k, (float (*)[58])(x + 232 * (size_t)zeile));
                anteil[zeile] = auf ? (float)o->t.unbekannt[k] / rest : 1;
                zu[zeile++] = m;
            }
        }
    }
    *zuege = m;
    return zeile;
}

// Spielt in einer Stellung jeden der `anzahl` Züge n-mal mit gleichen Karten zu Ende. d (n, anzahl): Punktabstände.
int bewerten(const float *genom, int art, const Tisch *t, int karte, int spielen, const int32_t *zuege, int anzahl, int n,
             uint64_t startwert, float *d) {
    tabellen();
    Netz *z = aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64);
    if (!z) return -1;
    netz_bauen(z, genom, art);
    uint64_t x = startwert * 2 + 1;
    for (int i = 0; i < 20; i++) zufall(&x);
    proben(t, z, karte, spielen, zuege, anzahl, n, &x, d);
    free(z);
    return 0;
}
