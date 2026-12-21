/* kernels_c.c - the kernels in C, with the same arithmetic (modular int16) as the QL's assembly ones.
   Tables: one 256-byte page (128 words) per group. t4: entry b (0..80) = sum_i (t_i * x_i + 128),
   t_i = base-3 digit i of b, minus 1. The product starts from -512 * groups, so it comes out exact. */
#include "engine.h"

void tab_t4(const int16_t *x, int16_t *tab, long groups)
{
    long g;
    int b, i;
    for (g = 0; g < groups; g++) {
        int16_t *T = tab + g * 128;
        for (b = 0; b < 81; b++) {
            int v = b;
            uint16_t s = 0;
            for (i = 0; i < 4; i++) {
                int t = v % 3 - 1;
                v /= 3;
                s = (uint16_t)(s + t * x[4 * g + i] + 128);
            }
            T[b] = (int16_t)s;
        }
    }
}

static void mv_t4(const uint8_t *w, int16_t *y, const int16_t *tab, long rows, int G, int add)
{
    long r;
    int g;
    for (r = 0; r < rows; r++) {
        uint16_t acc = (uint16_t)(-512 * G);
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
            uint16_t s = 0;
            for (k = 0; k < 7; k++)
                if (mm & (1 << k)) s = (uint16_t)(s + x[7 * g + k]);
            tab[g * 128 + mm] = (int16_t)s;
        }
}

void sums7_g10(const uint8_t *m, int16_t *y, const int16_t *tab, long rows)
{
    long r;
    int g;
    for (r = 0; r < rows; r++) {
        uint16_t acc = 0;
        for (g = 0; g < 10; g++) acc = (uint16_t)(acc + (uint16_t)tab[g * 128 + (*m++ >> 1)]);
        y[r] = (int16_t)acc;
    }
}

void scores4(const int8_t *K, const int16_t *qi, int32_t *s, long n)
{
    long t;
    int d, h;
    for (t = 0; t < n; t++, K += 16)
        for (h = 0; h < 4; h++) {
            int32_t a = 0;
            for (d = 0; d < 16; d++) a += (int32_t)qi[d * 4 + h] * K[d];
            *s++ = a;
        }
}

void sum_v(const int8_t *V, const uint16_t *pp, int32_t *num, long n)
{
    long t;
    int d;
    for (d = 0; d < 16; d++) num[d] = 0;
    for (t = 0; t < n; t++, V += 16) {
        int32_t p = pp[t] >> 1;
        if (p)
            for (d = 0; d < 16; d++) num[d] += p * V[d];
    }
}
