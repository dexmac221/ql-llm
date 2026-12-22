/* kernels_c.c - the kernels in C, with the same arithmetic (modular int16) as the QL's assembly ones.
   Tables: one 256-byte page (128 words) per group. t4: 9 rows of 10 entries (the tenth is unused), entry
   10 * hi + lo = sum_i (t_i * x_i + 128), lo = (t0 + 1) + 3 (t1 + 1), hi = (t2 + 1) + 3 (t3 + 1).
   Group 0 also carries -512 * groups, so the products come out exact. */
#include "engine.h"

void tab_t4(const int16_t *x, int16_t *tab, long groups)
{
    long g;
    int lo, hi;
    for (g = 0; g < groups; g++, x += 4) {
        int16_t *T = tab + g * 128;
        for (hi = 0; hi < 9; hi++)
            for (lo = 0; lo < 9; lo++)
                T[10 * hi + lo] = (int16_t)(512 - (g ? 0 : 512 * groups) + (lo % 3 - 1) * x[0] + (lo / 3 - 1) * x[1]
                                            + (hi % 3 - 1) * x[2] + (hi / 3 - 1) * x[3]);
    }
}

static void mv_t4(const uint8_t *w, int16_t *y, const int16_t *tab, long rows, int G, int add)
{
    long r;
    int g;
    for (r = 0; r < rows; r++) {
        uint16_t acc = 0;
        for (g = 0; g < G; g++) acc = (uint16_t)(acc + (uint16_t)tab[g * 128 + (*w++ >> 1)]);
        y[r] = add ? (int16_t)(uint16_t)(y[r] + acc) : (int16_t)acc;
    }
}

void mv_t4_g16(const uint8_t *w, int16_t *y, const int16_t *tab, long rows) { mv_t4(w, y, tab, rows, 16, 0); }
void mv_t4_g24(const uint8_t *w, int16_t *y, const int16_t *tab, long rows) { mv_t4(w, y, tab, rows, 24, 0); }
void mv_t4_g24_add(const uint8_t *w, int16_t *y, const int16_t *tab, long rows) { mv_t4(w, y, tab, rows, 24, 1); }

void tab7(const int16_t *x, int16_t *tab, long groups)
{
    long g;
    int mm, k;
    for (g = 0; g < groups; g++)
        for (mm = 0; mm < 128; mm++) {
            int s = 896;
            for (k = 0; k < 7; k++)
                if (mm & (1 << k)) s += x[7 * g + k];
            tab[g * 128 + mm] = (int16_t)s;
        }
}

static int16_t sat16(int32_t v) { return v > 32767L ? 32767 : (v < -32767L ? -32767 : (int16_t)v); }

/* s = -8 P3 + 4 P2 + 2 P1 + P0 + w63 x63, modulo 2^16 (|s| < 32768 for every activation seen) */
void classify(const uint8_t *m, const int16_t *sc, int16_t *logit, const int16_t *tab, const scale_t *k)
{
    int p, g;
    for (; *sc; sc++) {
        uint16_t s = 0;
        for (p = 0; p < 4; p++) {
            uint16_t a = 0;
            for (g = 0; g < 9; g++) a = (uint16_t)(a + (uint16_t)tab[g * 128 + (*m++ >> 1)]);
            s = (uint16_t)(p ? 2 * s + a : -a);
        }
        s = (uint16_t)(s + (uint16_t)tab[9 * 128 + (*m++ >> 1)]);
        int16_t tj = (int16_t)(((int32_t)*sc * k->m + 16384) >> 15);
        *logit++ = sat16(((int32_t)(int16_t)((int16_t)s >> 1) * tj + k->rnd) >> k->sh);
    }
}

void embed_row(const uint8_t *r, const int32_t *t16, int32_t *x)
{
    int g, k;
    for (g = 0; g < 9; g++)
        for (k = 1; k < 8; k++)
            *x++ = t16[((r[g] >> k) & 1) * 8 + ((r[g + 9] >> k) & 1) * 4 + ((r[g + 18] >> k) & 1) * 2 + ((r[g + 27] >> k) & 1)];
    *x = t16[r[36] >> 1];
}

static uint32_t abs32(int32_t v) { return v < 0 ? -(uint32_t)v : (uint32_t)v; }

uint32_t or_abs(const int32_t *v, long n)
{
    uint32_t o = 0;
    while (n--) o |= abs32(*v++);
    return o;
}

uint32_t abs_max(const int32_t *v, long n)
{
    uint32_t mx = 0;
    for (; n--; v++) if (abs32(*v) > mx) mx = abs32(*v);
    return mx;
}

static int16_t shifted(int32_t v, long s) { return (int16_t)(s >= 0 ? v >> s : v * (1L << -s)); }

uint32_t norm_pass(const int32_t *x, const int16_t *g, int32_t *u, long s, uint32_t *S)
{
    uint32_t mx = 0, sum = 0;
    int i;
    for (i = 0; i < D; i++) {
        int32_t xs = shifted(x[i], s);
        sum += (uint32_t)(xs * xs) >> 6;
        u[i] = g[i] * xs;
        if (abs32(u[i]) > mx) mx = abs32(u[i]);
    }
    *S = sum;
    return mx;
}

void quant_pass(const int32_t *v, int16_t *q, long n, long s, long r)
{
    while (n--) *q++ = (int16_t)(((int32_t)shifted(*v++, s) * (int32_t)r + 16384) >> 15);
}

uint16_t abs_max16(const int16_t *v)
{
    int i, mx = 0;
    for (i = 0; i < 16; i++) { int a = v[i] < 0 ? -v[i] : v[i]; if (a > mx) mx = a; }
    return (uint16_t)mx;
}

void quant16(const int16_t *v, int16_t *q4, long sh, long r)
{
    int i;
    for (i = 0; i < 16; i++) q4[4 * i] = (int16_t)(((int32_t)(v[i] * (1 << sh)) * (int32_t)r + 16384) >> 15);
}

void rotate(int16_t *a, const int16_t *cs)
{
    int i;
    for (i = 0; i < 8; i++, a += 2, cs += 2) {
        int32_t x0 = a[0], x1 = a[1];
        a[0] = (int16_t)((x0 * cs[0] - x1 * cs[1] + 16384) >> 15);
        a[1] = (int16_t)((x0 * cs[1] + x1 * cs[0] + 16384) >> 15);
    }
}

void kv_store(const int16_t *a, int8_t *k, const scale_t *f)
{
    int d;
    for (d = 0; d < 16; d++) {
        int32_t v = (a[d] * (int32_t)f->m + f->rnd) >> f->sh;
        k[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
}

void scores4(const int8_t *K, const int16_t *qi, int16_t *s, long n)
{
    int d, h;
    for (; n--; K += 16)
        for (h = 0; h < 4; h++) {
            int32_t a = 0;
            for (d = 0; d < 16; d++) a += (int32_t)qi[d * 4 + h] * K[d];
            *s++ = (int16_t)(a >> 3);
        }
}

int16_t max_s4(const int16_t *s4, long n)
{
    int16_t mx = -32768;
    for (; n--; s4 += 4) if (*s4 > mx) mx = *s4;
    return mx;
}

uint32_t soft_list(const int16_t *s4, uint16_t *list, long n, const soft_t *k)
{
    uint32_t sum = 0;
    long t;
    for (t = 0; t < n; t++, s4 += 4) {
        if (*s4 < k->thr) continue;
        int32_t z = ((int32_t)*s4 * k->m + (1L << (k->sh - 1))) >> k->sh;
        uint32_t e = (uint32_t)(k->zmax - z) >> 2;                   /* 1/64 nat, below the cutoff */
        uint16_t p = (uint16_t)(((uint32_t)k->expa[e >> 6] * k->expb[e & 63]) >> 16);
        sum += p;
        *list++ = p >> 1;                                            /* p >= 162: never 0 */
        *list++ = (uint16_t)(16 * t);
    }
    *list = 0;
    return sum;
}

void sum_v(const int8_t *V, const uint16_t *list, int32_t *num)
{
    int d;
    for (d = 0; d < 16; d++) num[d] = 0;
    for (; list[0]; list += 2)
        for (d = 0; d < 16; d++) num[d] += (int32_t)list[0] * V[list[1] + d];
}

/* v is halved k times until it fits in 16 bits, then v * m >> (sh - k), rounded */
void scale_num(const int32_t *num, int32_t *o, long m, long sh)
{
    int d;
    for (d = 0; d < 16; d++) {
        int32_t v = num[d];
        long s = sh;
        while (v > 32767L || v < -32768L) { v >>= 1; s--; }
        o[d] = (int32_t)(v * (int32_t)m + (1L << (s - 1))) >> s;
    }
}

uint32_t silu_pass(const int16_t *h1, const int16_t *h3, int32_t *u, const int16_t *sigm, const scale_t *f)
{
    uint32_t mx = 0;
    int i;
    for (i = 0; i < FF; i++) {
        int16_t a = sat16((h1[i] * (int32_t)f->m + f->rnd) >> f->sh);              /* Q10 */
        int hh = (a < -8192 ? -8192 : (a > 8191 ? 8191 : a)) + 8192;
        int j = hh >> 7, fr = hh & 127;
        int32_t sg = sigm[j] + (((sigm[j + 1] - sigm[j]) * fr) >> 7);
        int16_t silu = (int16_t)((a * sg + 16384) >> 15);
        u[i] = silu * (int32_t)h3[i];
        if (abs32(u[i]) > mx) mx = abs32(u[i]);
    }
    return mx;
}

void add_scaled(int32_t *x, const int16_t *y, const scale_t *f)
{
    int i;
    for (i = 0; i < D; i++) x[i] += (y[i] * (int32_t)f->m + f->rnd) >> f->sh;
}
