/* bench.c - test bench for the ternary kernel (gen_kernels.py -> kernels_gen.S).
   Two B3 shapes: 192 rows x 64 inputs (w1, w3) and 64 rows x 192 inputs (w2).
   Checks the result against a product in C and times it with the 50 Hz counter:
   cycles per weight = frames * 150,000 / weights (PAL QL: 7.5 MHz / 50 Hz). */
#include "qdos.h"

void matvec7_g10(const uint8_t *m, int16_t *y, const int16_t *tab, long rows);
void matvec7_g28(const uint8_t *m, int16_t *y, const int16_t *tab, long rows);
void tab7(const int16_t *x, int16_t *tab, long groups);
void tab7b(const uint16_t *xs, int16_t *tab, long groups);
void sums7_g10(const uint8_t *m, int16_t *y, const int16_t *tab, long rows);

#define MAXP 12288
static int8_t  weights[MAXP];       /* rows x inputs, values -1/0/+1 */
static uint8_t masks[192 * 10 * 2]; /* the larger of the two shapes (64 x 28 x 2 = 3584) */
static int16_t tables[28 * 128];
static int16_t x[28 * 7];
static int16_t y[192], yc[192];
static uint16_t xs[28 * 7];          /* x + 128, for tab7b */
static int16_t corr[192];            /* 128 * (n+ - n-) per row */

static long con, fil;
static void out(const char *s) { q_print(con, s); if (fil) q_print(fil, s); }
static void outn(long v) { q_number(con, v); if (fil) q_number(fil, v); }

static uint32_t lcg = 12345;
static uint32_t rnd(void) { lcg = lcg * 1103515245UL + 12345UL; return lcg >> 16; }

static void prepare(int rows, int inputs, int groups)
{
    int r, i, g, b;
    for (i = 0; i < rows * inputs; i++) {
        uint32_t c = rnd() % 3;
        weights[i] = (int8_t)(c == 0 ? 0 : (c == 1 ? 1 : -1));
    }
    for (i = 0; i < groups * 7; i++)
        x[i] = i < inputs ? (int16_t)((int)(rnd() % 255) - 127) : 0;
    uint8_t *m = masks;
    for (r = 0; r < rows; r++)
        for (g = 0; g < groups; g++) {
            uint8_t p = 0, n = 0;
            for (b = 0; b < 7; b++) {
                i = g * 7 + b;
                if (i >= inputs) break;
                int8_t w = weights[r * inputs + i];
                if (w > 0) p |= (uint8_t)(1 << b);
                if (w < 0) n |= (uint8_t)(1 << b);
            }
            *m++ = (uint8_t)(p << 1);
            *m++ = (uint8_t)(n << 1);
        }
    for (r = 0; r < rows; r++) {
        int16_t s = 0;
        for (i = 0; i < inputs; i++) {
            int8_t w = weights[r * inputs + i];
            if (w > 0) s += x[i]; else if (w < 0) s -= x[i];
        }
        yc[r] = s;
    }
    for (i = 0; i < groups * 7; i++) xs[i] = (uint16_t)(i < inputs ? x[i] + 128 : 0);
    for (r = 0; r < rows; r++) {
        int16_t c = 0;
        for (i = 0; i < inputs; i++) c += weights[r * inputs + i];
        corr[r] = (int16_t)(c * 128);
    }
}

static void test(const char *name, int rows, int inputs, int groups, int iters,
                 void (*mv)(const uint8_t *, int16_t *, const int16_t *, long))
{
    int i, k;
    prepare(rows, inputs, groups);
    tab7(x, tables, groups);
    mv(masks, y, tables, rows);
    int errors = 0;
    for (i = 0; i < rows; i++) if (y[i] != yc[i]) errors++;

    uint32_t t0 = tic;
    for (k = 0; k < iters; k++) mv(masks, y, tables, rows);
    uint32_t t1 = tic;
    for (k = 0; k < iters; k++) tab7(x, tables, groups);
    uint32_t t2 = tic;
    for (k = 0; k < iters; k++) tab7b(xs, tables, groups);
    uint32_t t3 = tic;
    mv(masks, y, tables, rows);
    int errors_b = 0;
    for (i = 0; i < rows; i++) if ((int16_t)(y[i] - corr[i]) != yc[i]) errors_b++;

    long weights_tot = (long)rows * inputs * iters;
    out(name); out(": errors "); outn(errors);
    out("\n  matvec "); outn((long)(t1 - t0)); out(" frames for "); outn(iters);
    out(" iters = "); outn((long)((t1 - t0) * 1500000UL / (uint32_t)weights_tot)); out(" tenths of a cycle/weight\n");
    out("  tables "); outn((long)(t2 - t1)); out(" frames = ");
    outn((long)((t2 - t1) * 150000UL / (uint32_t)iters)); out(" cycles per build ("); outn(groups);
    out(" groups)\n");
    out("  32-bit tables "); outn((long)(t3 - t2)); out(" frames = ");
    outn((long)((t3 - t2) * 150000UL / (uint32_t)iters)); out(" cycles, errors "); outn(errors_b); out("\n");
}

/* classifier: 512 rows x 64 inputs, int4 weights as 4 bit planes (2048 'rows' of masks only) */
static uint8_t planes[512 * 4 * 10];
static int16_t partials[512 * 4];
static void test_classifier(int iters)
{
    int r, i, g, b, k;
    prepare(1, 64, 10);                       /* only for x and the tables */
    tab7(x, tables, 10);
    uint8_t *m = planes;
    int errors = 0;
    for (r = 0; r < 512; r++) {
        int8_t w[64];
        for (i = 0; i < 64; i++) w[i] = (int8_t)((int)(rnd() % 16) - 8);
        for (b = 0; b < 4; b++)
            for (g = 0; g < 10; g++) {
                uint8_t mm = 0;
                for (k = 0; k < 7 && g * 7 + k < 64; k++)
                    if (((uint8_t)w[g * 7 + k] >> b) & 1) mm |= (uint8_t)(1 << k);
                *m++ = (uint8_t)(mm << 1);
            }
        int16_t expected = 0;
        for (i = 0; i < 64; i++) expected += (int16_t)(w[i] * x[i]);
        yc[r & 127] = expected;               /* check on the first 128 rows */
        if (r == 127) {
            sums7_g10(planes, partials, tables, 128 * 4);
            for (i = 0; i < 128; i++) {
                int16_t *p = &partials[i * 4];
                int16_t v = (int16_t)(p[0] + 2 * p[1] + 4 * p[2] - 8 * p[3]);
                if (v != yc[i]) errors++;
            }
        }
    }
    uint32_t t0 = tic;
    for (k = 0; k < iters; k++) sums7_g10(planes, partials, tables, 512 * 4);
    uint32_t t1 = tic;
    out("classifier 512x64 int4: errors "); outn(errors); out("\n  ");
    outn((long)(t1 - t0)); out(" frames for "); outn(iters); out(" iters = ");
    outn((long)((t1 - t0) * 150000UL / (uint32_t)iters)); out(" cycles per token (without combining the planes)\n");
}

int main(void)
{
    long e = q_open("con_448x120a32x16", QOPEN_OLD, &con);
    if (e) return (int)e;
    extern char __bss_end[];
    if ((uint32_t)__bss_end > *(volatile uint32_t *)0x28020UL) {   /* SV_RAMT: RESPR too small */
        q_print(con, "RESPR too small: need ");
        q_number(con, (long)((uint32_t)__bss_end - program_base)); q_print(con, " bytes\n");
        return -1;
    }
    if (q_open("win1_bench_txt", QOPEN_OVERWRITE, &fil)) fil = 0;
    tic_start();
    out("ternary kernel bench, candidate 1 (bit planes, groups of 7)\n");
    test("192x64 (w1,w3)", 192, 64, 10, 50, matvec7_g10);
    test("64x192 (w2)", 64, 192, 28, 50, matvec7_g28);
    test_classifier(10);
    tic_stop();
    if (fil) q_close(fil);
    return 0;
}
