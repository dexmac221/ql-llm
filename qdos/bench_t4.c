/* bench_t4.c - the 4-trit kernels in assembly against the C ones (kernels_c.c), on random data,
   and their cost in cycles (50 Hz counter, 150,000 cycles per frame). */
#include "qdos.h"
#include "../reference/engine.h"
void c_tab_t4(const int16_t *x, int16_t *tab, long groups);
void c_mv_t4_g16(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void c_mv_t4_g24(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void c_mv_t4_g24_add(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);

static int16_t x[96], tabA[TAB_WORDS], tabC[TAB_WORDS];
static uint8_t w[192 * 16];
static int16_t yA[192], yC[192];
static long con, fil;
static void out(const char *s) { q_print(con, s); if (fil) q_print(fil, s); }
static void outn(long v) { q_number(con, v); if (fil) q_number(fil, v); }
static uint32_t lcg = 4321;
static uint32_t rnd(void) { lcg = lcg * 1103515245UL + 12345UL; return lcg >> 16; }

static void prepare(int rows, int G)
{
    int i;
    for (i = 0; i < 4 * G; i++) x[i] = (int16_t)((int)(rnd() % 255) - 127);
    x[0] = 127; x[1] = -127;                       /* the extremes */
    for (i = 0; i < rows * G; i++) w[i] = (uint8_t)(2 * (rnd() % 81));
}

static int compare_tab(int G)
{
    int g, b, err = 0;
    for (g = 0; g < G; g++)
        for (b = 0; b < 81; b++)
            if (tabA[g * 128 + b] != tabC[g * 128 + b]) err++;
    return err;
}

static void test(const char *name, int rows, int G, int iters,
                 void (*mv)(const uint8_t *, int16_t *, const int16_t *, long),
                 void (*cmv)(const uint8_t *, int16_t *, const int16_t *, long), int add)
{
    int i, k, err;
    prepare(rows, G);
    tab_t4(x, tabA, G);
    c_tab_t4(x, tabC, G);
    err = compare_tab(G);
    for (i = 0; i < rows; i++) yA[i] = yC[i] = (int16_t)(i * 77 - 3000);
    mv(w, yA, tabA, rows);
    cmv(w, yC, tabC, rows);
    int errm = 0;
    for (i = 0; i < rows; i++) if (yA[i] != yC[i]) errm++;
    /* independent check: direct ternary product */
    int errd = 0;
    if (!add)
        for (i = 0; i < rows; i++) {
            int16_t s = 0;
            int g, t;
            for (g = 0; g < G; g++) {
                int b = w[i * G + g] >> 1;
                for (t = 0; t < 4; t++) { s += (int16_t)((b % 3 - 1) * x[4 * g + t]); b /= 3; }
            }
            if (s != yA[i]) errd++;
        }
    uint32_t t0 = tic;
    for (k = 0; k < iters; k++) mv(w, yA, tabA, rows);
    uint32_t t1 = tic;
    for (k = 0; k < iters; k++) tab_t4(x, tabA, G);
    uint32_t t2 = tic;
    long weights = (long)rows * 4 * G * iters;
    out(name); out(": errors tables "); outn(err); out(", product "); outn(errm); out(", direct "); outn(errd);
    out("\n  product "); outn((long)((t1 - t0) * 1500000UL / (uint32_t)weights)); out(" tenths of a cycle/weight");
    out(", tables "); outn((long)((t2 - t1) * 150000UL / (uint32_t)iters)); out(" cycles ("); outn(G); out(" groups)\n");
}

int main(void)
{
    long e = q_open("con_448x120a32x16", QOPEN_OLD, &con);
    if (e) return (int)e;
    if (q_open("win1_bench_t4_txt", QOPEN_OVERWRITE, &fil)) fil = 0;
    tic_start();
    out("t4 kernel bench (4 trits per byte)\n");
    test("192x64 g16", 192, 16, 30, mv_t4_g16, c_mv_t4_g16, 0);
    test("64x96 g24", 64, 24, 30, mv_t4_g24, c_mv_t4_g24, 0);
    test("64x96 g24 add", 64, 24, 30, mv_t4_g24_add, c_mv_t4_g24_add, 1);
    tic_stop();
    if (fil) q_close(fil);
    return 0;
}
