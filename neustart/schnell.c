// Dreiertisch in C, nur für Spaltennetze (spalten_net.py) und den Regelbot (bots.py).
// Gleiche Regeln wie tisch_engine.py, gleiche Netzscores wie ColumnNet. Aufruf über schnell.py.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef H
#define H 32                            // Neuronen, schnell.py übersetzt mit -DH=...
#endif
enum { IN = 29, GENOM = (IN + 2) * H, ZU = 15, WEG = 16, AUF = 17, ARTEN = 18, MENGEN = 1140 };
static const float TIE = 1e-3f;

typedef struct {
    float spalte[MENGEN][H];            // Beitrag einer Spalte aus drei Kartenarten samt Paar
    float bias[H], w2[H], tisch[5][H], vor[3][H];
    int nutzt_vor;
} Netz;

static int menge[ARTEN][ARTEN][ARTEN];          // drei Kartenarten, Reihenfolge egal -> Nummer
static int karten[MENGEN][3];                   // Nummer -> Kartenarten, aufsteigend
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
        karten[n][0] = a; karten[n][1] = b; karten[n][2] = c;
        n++;
    }
    fertig = 1;
}

static void netz_bauen(Netz *z, const float *g) {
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

typedef struct { int8_t w[3][12], s[3][12]; int dran, beender, zuege[3], ablage, pos; } Tisch;

static int verdeckt(const Tisch *t, int p) { int n = 0; for (int i = 0; i < 12; i++) n += t->s[p][i] == 0; return n; }
static int offen(const Tisch *t, int p) { int n = 0; for (int i = 0; i < 12; i++) if (t->s[p][i] == 1) n += t->w[p][i]; return n; }

// Zug mit der höchsten Zahl. spielen = 0: 0-11 Ablage, 12 ziehen. spielen = 1: 0-11 legen, 12-23 aufdecken.
static int waehle(const Tisch *t, const Netz *z, int karte, int spielen) {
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

// genome (b, GENOM), seats (g, 3) mit -1 für den Regelbot, decks (g, 150), offen_start (g, 3, 2)
// Ergebnis: score, raw, turns (g, 3) und finisher (g). Rückgabe 0 oder -1 ohne Speicher.
int spielen(int b, const float *genome, int g, const int32_t *seats, const int8_t *decks, const int8_t *offen_start,
            int32_t *score, int32_t *raw, int32_t *turns, int32_t *finisher) {
    tabellen();
    Netz *netze = b ? aligned_alloc(64, (sizeof(Netz) + 63) / 64 * 64 * (size_t)b) : NULL;
    if (b && !netze) return -1;
    for (int i = 0; i < b; i++) netz_bauen(&netze[i], genome + (size_t)i * GENOM);
    for (int n = 0; n < g; n++) {
        const int8_t *deck = decks + (size_t)n * 150;
        Tisch t;
        memset(&t, 0, sizeof t);
        for (int p = 0; p < 3; p++) {
            for (int i = 0; i < 12; i++) t.w[p][i] = deck[12 * p + i];
            for (int i = 0; i < 2; i++) t.s[p][offen_start[6 * n + 2 * p + i]] = 1;
        }
        t.ablage = deck[36]; t.pos = 37; t.beender = -1;
        for (;;) {
            const int p = t.dran, sitz = seats[3 * n + p];
            const Netz *z = sitz < 0 ? NULL : &netze[sitz];
            int zug = waehle(&t, z, t.ablage, 0), karte = t.ablage;
            if (zug == 12) { karte = deck[t.pos++]; zug = waehle(&t, z, karte, 1); }
            if (zug < 12) { t.ablage = t.w[p][zug]; t.w[p][zug] = karte; t.s[p][zug] = 1; }
            else { t.ablage = karte; t.s[p][zug - 12] = 1; }
            int weg = dreier(&t, p);
            if (weg != -99) t.ablage = weg;
            t.zuege[p]++;
            if (t.beender < 0 && verdeckt(&t, p) == 0) t.beender = p;
            int naechster = (p + 1) % 3;
            if (naechster == t.beender || (t.beender < 0 && t.zuege[0] >= 25 && t.zuege[1] >= 25 && t.zuege[2] >= 25)) break;
            t.dran = naechster;
        }
        int punkte[3], min = 1 << 30, wie_oft = 0;
        for (int p = 0; p < 3; p++) {
            for (int i = 0; i < 12; i++) if (t.s[p][i] == 0) t.s[p][i] = 1;
            dreier(&t, p);
            punkte[p] = offen(&t, p);
            if (punkte[p] < min) min = punkte[p];
        }
        for (int p = 0; p < 3; p++) wie_oft += punkte[p] == min;
        for (int p = 0; p < 3; p++) {
            int allein = punkte[p] == min && wie_oft == 1;
            raw[3 * n + p] = punkte[p];
            score[3 * n + p] = p == t.beender && !allein && punkte[p] > 0 ? 2 * punkte[p] : punkte[p];
            turns[3 * n + p] = t.zuege[p];
        }
        finisher[n] = t.beender;
    }
    free(netze);
    return 0;
}
