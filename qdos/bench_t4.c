/* bench_t4.c - every assembly kernel of the engine against its C twin (kernels_c.c) on random data, including
   the cases a story does not reach (saturations, extreme shifts); then the cost of the t4 kernels in cycles
   (50 Hz counter, 149,760 cycles per frame). */
#include "qdos.h"
#include "../reference/engine.h"
void c_tab_t4(const int16_t *x, int16_t *tab, long groups);
void c_mv_t4_g16(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void c_mv_t4_g24(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void c_mv_t4_g24_add(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void c_tab7(const int16_t *x, int16_t *tab, long groups);
void c_classify(const uint8_t *m, const int16_t *sc, int16_t *logit, const int16_t *tab, const scale_t *k);
void c_embed_row(const uint8_t *r, const int32_t *t16, int32_t *x);
uint32_t c_or_abs(const int32_t *v, long n);
uint32_t c_norm_pass(const int32_t *x, const int16_t *g, int32_t *u, long s, uint32_t *S);
uint32_t c_abs_max(const int32_t *v, long n);
void c_quant_pass(const int32_t *v, int16_t *q, long n, long s, long r);
uint16_t c_abs_max16(const int16_t *v);
void c_quant16(const int16_t *v, int16_t *q4, long sh, long r);
void c_rotate(int16_t *a, const int16_t *cs);
void c_kv_store(const int16_t *a, int8_t *k, const scale_t *f);
void c_scores4(const int8_t *K, const int16_t *qi, int16_t *s, long n);
int16_t c_max_s4(const int16_t *s4, long n);
uint32_t c_soft_list(const int16_t *s4, uint16_t *list, long n, const soft_t *k);
void c_sum_v(const int8_t *V, const uint16_t *list, int32_t *num);
void c_scale_num(const int32_t *num, int32_t *o, long m, long sh);
uint32_t c_silu_pass(const int16_t *h1, const int16_t *h3, int32_t *u, const int16_t *sigm, const scale_t *f);
void c_add_scaled(int32_t *x, const int16_t *y, const scale_t *f);

static int16_t tabA[TAB_WORDS], tabC[TAB_WORDS];
static int16_t a16[192], b16[192], yA[256], yC[256];
static int32_t v32[192], uA[192], uC[192];
static uint8_t w[64 * EROW];
static long con, fil, total;
static void out(const char *s) { q_print(con, s); if (fil) q_print(fil, s); }
static void outn(long v) { q_number(con, v); if (fil) q_number(fil, v); }
static uint32_t lcg = 4321;
static uint32_t rnd(void) { lcg = lcg * 1103515245UL + 12345UL; return lcg >> 16; }
static int32_t rs(int bits) { return (int32_t)((rnd() << 16) | rnd()) >> (32 - bits); }     /* signed, bits wide */
static void fill8(int16_t *p, int n) { while (n--) *p++ = (int16_t)((int)(rnd() % 255) - 127); }
static void fill16(int16_t *p, int n, int bits) { while (n--) *p++ = (int16_t)rs(bits); }
static void fill32(int32_t *p, int n, int bits) { while (n--) *p++ = rs(bits); }
static void copy(void *d, const void *s, int n) { uint8_t *a = d; const uint8_t *b = s; while (n--) *a++ = *b++; }
static long diff(const void *a, const void *b, int n)
{
    const uint8_t *p = a, *q = b;
    long e = 0;
    while (n--) e += *p++ != *q++;
    return e;
}
static scale_t scale(int sh_min, int sh_max)
{
    scale_t f;
    f.m = (int16_t)(16384 + (rnd() & 16383));
    f.sh = (int16_t)(sh_min + rnd() % (uint32_t)(sh_max - sh_min + 1));
    f.rnd = 1L << (f.sh - 1);
    return f;
}
static void result(const char *name, long e) { out(name); out(" "); outn(e); out("\n"); total += e; }

#define T 40        /* random cases per kernel */
static void compare(void)
{
    long e;
    int i, k;
    for (e = 0, k = 0; k < 4; k++) {                                /* tables and products */
        int G = k & 1 ? 24 : 16;
        fill8(a16, 4 * G); a16[0] = 127; a16[1] = -127; a16[2] = a16[3] = k & 2 ? 127 : -127;
        tab_t4(a16, tabA, G); c_tab_t4(a16, tabC, G);
        int g, hi, lo;
        for (g = 0; g < G; g++) for (hi = 0; hi < 9; hi++) for (lo = 0; lo < 9; lo++)
            e += tabA[g * 128 + 10 * hi + lo] != tabC[g * 128 + 10 * hi + lo];
        for (i = 0; i < 64 * G; i++) w[i] = (uint8_t)(2 * (10 * (rnd() % 9) + rnd() % 9));
        if (G == 16) { mv_t4_g16(w, yA, tabA, 64); c_mv_t4_g16(w, yC, tabC, 64); }
        else { mv_t4_g24(w, yA, tabA, 64); c_mv_t4_g24(w, yC, tabC, 64); e += diff(yA, yC, 128);
               mv_t4_g24_add(w, yA, tabA, 64); c_mv_t4_g24_add(w, yC, tabC, 64); }
        e += diff(yA, yC, 128);
        if (G == 16) for (i = 0; i < 64; i++) {                     /* independent check: the product itself */
            int s = 0;
            for (g = 0; g < 16; g++) {
                int b = w[i * 16 + g] >> 1, l = b % 10, h = b / 10;
                s += (l % 3 - 1) * a16[4 * g] + (l / 3 - 1) * a16[4 * g + 1] + (h % 3 - 1) * a16[4 * g + 2] + (h / 3 - 1) * a16[4 * g + 3];
            }
            e += s != yA[i];
        }
    }
    result("t4 tables+products", e);
    for (e = 0, k = 0; k < 6; k++) {                                /* classifier; k = 5 saturates */
        fill8(a16, 63); if (k == 1) a16[0] = -128;
        tab7(a16, tabA, 9); c_tab7(a16, tabC, 9);
        for (i = 0; i < 16; i++) tabA[9 * 128 + i] = tabC[9 * 128 + i] = (int16_t)(8064 + (i < 8 ? i : i - 16) * a16[5]);
        e += diff(tabA, tabC, (9 * 128 + 16) * 2);
        for (i = 0; i < 64 * EROW; i++) w[i] = (uint8_t)(rnd() & (i % EROW == 36 ? 30 : 254));
        for (i = 0; i < 64; i++) b16[i] = (int16_t)(1 + (rnd() & 32766));
        b16[64] = 0;
        scale_t f = k == 5 ? scale(4, 6) : scale(12, 20);
        classify(w, b16, yA, tabA, &f); c_classify(w, b16, yC, tabC, &f);
        e += diff(yA, yC, 128);
    }
    result("classifier", e);
    for (e = 0, k = 0; k < T; k++) {
        fill32(v32, 16, 20);
        for (i = 0; i < EROW; i++) w[i] = (uint8_t)(rnd() & (i == 36 ? 30 : 254));
        embed_row(w, v32, uA); c_embed_row(w, v32, uC);
        e += diff(uA, uC, 256);
    }
    result("embed_row", e);
    for (e = 0, k = 0; k < T; k++) {                                /* norm: every shift that can occur */
        uint32_t SA, SC, mx;
        int bits = 8 + k % 20, s = 0;
        fill32(v32, 64, bits);
        fill16(b16, 64, 16);
        mx = c_or_abs(v32, 64); e += or_abs(v32, 64) != mx;
        e += abs_max(v32, 64) != c_abs_max(v32, 64);
        while (mx >= 16384) { mx >>= 1; s++; }
        while (mx < 8192) { mx <<= 1; s--; }
        e += norm_pass(v32, b16, uA, s, &SA) != c_norm_pass(v32, b16, uC, s, &SC);
        e += (SA != SC) + diff(uA, uC, 256);
        s = 0; mx = c_abs_max(v32, 64);
        while (mx >= 32768) { mx >>= 1; s++; }
        while (mx < 16384) { mx <<= 1; s--; }
        quant_pass(v32, yA, 64, s, 127UL * 32768 / mx); c_quant_pass(v32, yC, 64, s, 127UL * 32768 / mx);
        e += diff(yA, yC, 128);
    }
    result("norm+quantization", e);
    for (e = 0, k = 0; k < T; k++) {
        int16_t cs[16];
        scale_t f = scale(8, 24);
        fill16(a16, 16, 14); fill16(cs, 16, 16);
        for (i = 0; i < 16; i++) if (cs[i] == -32768) cs[i] = -32767;
        uint16_t mx = c_abs_max16(a16); int sh = 0;
        e += abs_max16(a16) != mx;
        while (mx < 16384) { mx = (uint16_t)(2 * mx); sh++; }
        for (i = 0; i < 64; i++) yA[i] = yC[i] = 0;
        quant16(a16, yA, sh, 127UL * 32768 / mx); c_quant16(a16, yC, sh, 127UL * 32768 / mx);
        e += diff(yA, yC, 122);
        kv_store(a16, (int8_t *)uA, &f); c_kv_store(a16, (int8_t *)uC, &f);
        e += diff(uA, uC, 16);
        copy(yA, a16, 32); copy(yC, a16, 32);
        rotate(yA, cs); c_rotate(yC, cs);
        e += diff(yA, yC, 32);
    }
    result("rotate+kv+q", e);
    for (e = 0, k = 0; k < 8; k++) {                                /* attention */
        static int16_t s4[64];
        static uint16_t la[34], lc[34], ea[18], eb[64];
        fill8(b16, 64);
        for (i = 0; i < 256; i++) w[i] = (uint8_t)rnd();
        scores4((int8_t *)w, b16, yA, 16); c_scores4((int8_t *)w, b16, yC, 16);
        e += diff(yA, yC, 128);
        fill16(s4, 64, 15);
        for (i = 0; i < 18; i++) ea[i] = (uint16_t)rnd();
        for (i = 0; i < 64; i++) eb[i] = (uint16_t)(rnd() | 32768);
        for (i = 0; i < 18; i++) ea[i] |= 1024;
        int16_t top = c_max_s4(s4, 16);
        e += max_s4(s4, 16) != top;
        scale_t f = scale(14, 18);
        soft_t q;
        q.expa = ea; q.expb = eb; q.m = f.m; q.sh = f.sh;
        q.zmax = ((int32_t)top * f.m + f.rnd) >> f.sh;
        for (i = top; i > -32768 && ((q.zmax - (((int32_t)(i - 1) * f.m + f.rnd) >> f.sh)) >> 2) < 384; i--) ;
        q.thr = (int16_t)i;
        e += soft_list(s4, la, 16, &q) != c_soft_list(s4, lc, 16, &q);
        e += diff(la, lc, 4);
        for (i = 0; lc[i]; i += 2) e += (la[i] != lc[i]) + (la[i + 1] != lc[i + 1]);
        e += la[i] != 0;
        sum_v((int8_t *)w, la, uA); c_sum_v((int8_t *)w, lc, uC);
        e += diff(uA, uC, 64);
    }
    result("attention", e);
    for (e = 0, k = 0; k < T; k++) {
        fill32(v32, 16, 10 + k % 20); v32[0] = 32767; v32[1] = 32768; v32[2] = -32768; v32[3] = -32769; v32[4] = 0; v32[5] = -1;
        long m = 16384 + (long)(rnd() & 16383), sh = 22 + (long)(rnd() % 9);
        scale_num(v32, uA, m, sh); c_scale_num(v32, uC, m, sh);
        e += diff(uA, uC, 64);
    }
    result("scale_num", e);
    for (e = 0, k = 0; k < 8; k++) {                                /* SiLU; small shifts saturate */
        static int16_t sg[130];
        scale_t f = scale(k < 3 ? 6 : 10, k < 3 ? 9 : 14);
        for (i = 0; i < 130; i++) sg[i] = (int16_t)(i * 254);
        fill16(a16, 192, 14); fill16(b16, 192, 14);
        e += silu_pass(a16, b16, uA, sg, &f) != c_silu_pass(a16, b16, uC, sg, &f);
        e += diff(uA, uC, 768);
    }
    result("SiLU", e);
    for (e = 0, k = 0; k < T; k++) {
        scale_t f = scale(1, 30);
        fill32(uA, 64, 20); copy(uC, uA, 256); fill16(a16, 64, 16);
        add_scaled(uA, a16, &f); c_add_scaled(uC, a16, &f);
        e += diff(uA, uC, 256);
    }
    result("add_scaled", e);
    out("total errors "); outn(total); out("\n");
}

static void speed(const char *name, long weights, int groups, void (*mv)(const uint8_t *, int16_t *, const int16_t *, long), long rows)
{
    int k;
    uint32_t t0 = tic;
    for (k = 0; k < 30; k++) mv(w, yA, tabA, rows);
    uint32_t t1 = tic;
    for (k = 0; k < 30; k++) tab_t4(a16, tabA, groups);
    uint32_t t2 = tic;
    out(name); outn((long)((t1 - t0) * 1497600UL / (uint32_t)(weights * 30))); out(" tenths of a cycle/weight, tables ");
    outn((long)((t2 - t1) * 149760UL / 30)); out(" cycles ("); outn(groups); out(" groups)\n");
}

int main(void)
{
    long e = q_open("con_448x160a32x16", QOPEN_OLD, &con);
    if (e) return (int)e;
    if (q_open("win1_bench_t4_txt", QOPEN_OVERWRITE, &fil)) fil = 0;
    tic_start();
    out("engine kernels, assembly against C: errors\n");
    compare();
    int i;
    for (i = 0; i < (int)sizeof w; i++) w[i] = (uint8_t)(2 * (10 * (rnd() % 9) + rnd() % 9));
    fill8(a16, 96);
    speed("128x64 ", 128L * 64, 16, mv_t4_g16, 128);
    speed("64x96 ", 64L * 96, 24, mv_t4_g24, 64);
    tic_stop();
    if (fil) q_close(fil);
    return 0;
}
