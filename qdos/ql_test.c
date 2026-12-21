/* ql_test.c - a single test to run on the real QL, with one command:
 *     a=RESPR(44000):LBYTES mdv3_ql_test_bin,a:CALL a,3   (reloc.py prints the minimum: 43064 for this build)
 * CALL a,k with k from 1 to 8 uses mdvk_ (the vDrive QL starts at mdv3_); without k it tries the devices in
 * order (first those that do not spin an empty microdrive).
 *
 * 1. QDOS version and RAM (system variables)
 * 2. 256,000 int16 additions in assembly (calibrate.S, 8 bytes over the bus per addition) -> frames
 *    (sQLux: 124 with bus contention, 64 without)
 * 3. reading test_dat (32,768 bytes) in 4 KB blocks and with FS.LOAD, in KB/s
 * 4. check of the bytes read
 * Everything goes to the screen and, at the end, identically to the file results_txt on the same device.
 */
#include "qdos.h"

long calibrate(const int16_t *v, long iters);   /* calibrate.S */

#define N_DAT   32768L
#define BLOCK   4096

/* the first 8 = mdv1_..mdv8_ (CALL a,k); the search without k follows `order` */
static const char *const devices[] = { "mdv1_", "mdv2_", "mdv3_", "mdv4_", "mdv5_", "mdv6_", "mdv7_", "mdv8_",
                                       "win1_", "sdc1_", "flp1_", "win2_", "ram1_" };
static const uint8_t order[] = { 8, 9, 10, 11, 12, 2, 3, 4, 5, 6, 7, 0, 1 };
#define N_DEV (int)(sizeof devices / sizeof devices[0])

static uint8_t data[N_DAT];
static uint8_t block[BLOCK];
static int16_t vec[256];
static char name[40];

static long con;
static char logbuf[2048];         /* copy of everything that goes to the screen */
static uint16_t n_log;

static void out(const char *s)
{
    q_print(con, s);
    while (*s && n_log < sizeof logbuf) logbuf[n_log++] = *s++;
}

static void outn(long v)
{
    char b[12];
    int i = 11;
    unsigned long u = v < 0 ? -(unsigned long)v : (unsigned long)v;
    b[i] = 0;
    do { b[--i] = (char)('0' + u % 10); u /= 10; } while (u);
    if (v < 0) b[--i] = '-';
    out(b + i);
}

static void make_name(const char *dev, const char *file)
{
    int i = 0, j = 0;
    while (dev[j]) name[i++] = dev[j++];
    j = 0;
    while (file[j]) name[i++] = file[j++];
    name[i] = 0;
}

static long ver_num;

/* MT.INF: d2 = QDOS version (4 characters), a0 = base of the system variables */
static void info(char ver[5], uint8_t **sv)
{
    register long d0 __asm__("d0") = 0;
    register long d1 __asm__("d1");
    register long d2 __asm__("d2");
    register uint8_t *a0 __asm__("a0");
    __asm__ volatile ("trap #1"
                      : "+d"(d0), "=d"(d1), "=d"(d2), "=a"(a0)
                      :
                      : "d3", "a1", "a2", "a3", "memory", "cc");
    ver_num = d2;
    ver[0] = (char)(d2 >> 24); ver[1] = (char)(d2 >> 16); ver[2] = (char)(d2 >> 8); ver[3] = (char)d2; ver[4] = 0;
    *sv = a0;
}

static uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static void speed(long bytes, long frames)       /* KB/s with one decimal */
{
    if (frames <= 0) { out("? KB/s"); return; }
    long tenths = (bytes * 500L / 1024L) / frames;
    outn(tenths / 10); out("."); outn(tenths % 10); out(" KB/s");
}

static int find_file(long *f)
{
    int i, d, first = 0, last = N_DEV - 1;
    if (param_d1 >= 1 && param_d1 <= 8) {
        d = (int)param_d1 - 1;
        make_name(devices[d], "test_dat");
        return q_open(name, QOPEN_SHARED, f) == 0 ? d : -1;
    }
    for (i = first; i <= last; i++) {
        d = order[i];
        make_name(devices[d], "test_dat");
        if (q_open(name, QOPEN_SHARED, f) == 0) return d;
    }
    return -1;
}

int main(void)
{
    if (q_open("con_448x200a32x16", QOPEN_OLD, &con)) return -1;
    tic_start();

    /* 1. system */
    char ver[5];
    uint8_t *sv;
    info(ver, &sv);
    extern char __bss_end[];
    if ((uint32_t)__bss_end > be32(sv + 0x20)) {         /* RESPR too small: we would run past the RAM */
        out("RESPR too small: need ");
        outn((long)((uint32_t)__bss_end - program_base)); out(" bytes\n");
        tic_stop();
        return -1;
    }
    out("QL-LLM ql_test\nQDOS "); out(ver); out(" ("); outn((long)ver_num); out(")");
    out("  RAMT "); outn((long)be32(sv + 0x20));
    out("  free "); outn((long)(be32(sv + 0x10) - be32(sv + 0x0C)));
    out(" B  (base "); outn((long)program_base); out(")\n");

    /* 2. compute */
    int i;
    for (i = 0; i < 256; i++) vec[i] = (int16_t)(i * 37 - 4000);
    uint32_t r0 = q_clock(), t0 = tic;
    int16_t s = (int16_t)calibrate(vec, 1000);   /* fixed assembly: 8 bytes over the bus per addition */
    uint32_t t1 = tic, r1 = q_clock();
    out("compute: sum "); outn(s); out(" in "); outn((long)(t1 - t0));
    out(" frames, "); outn((long)(r1 - r0)); out(" s RTC  [sQLux: 124]\n");

    /* 3. SD */
    long f;
    int d = find_file(&f);
    if (d < 0) {
        out("test_dat not found\n");
        tic_stop();
        return 0;
    }
    out("file "); out(name); out("\n");

    long got = 0, e;
    uint16_t n;
    t0 = tic; r0 = q_clock();
    do {
        n = 0;
        e = q_read(f, (char *)block, BLOCK, &n);
        got += n;
    } while (e == 0 && n == BLOCK);
    t1 = tic; r1 = q_clock();
    q_close(f);
    out("4K blocks: "); outn(got); out(" B in "); outn((long)(t1 - t0));
    out(" frames, "); outn((long)(r1 - r0)); out(" s = "); speed(got, (long)(t1 - t0)); out("\n");

    if (q_open(name, QOPEN_SHARED, &f) == 0) {
        t0 = tic; r0 = q_clock();
        e = q_load(f, data, N_DAT);
        t1 = tic; r1 = q_clock();
        q_close(f);
        out("FS.LOAD:   "); outn(N_DAT); out(" B in "); outn((long)(t1 - t0));
        out(" frames, "); outn((long)(r1 - r0)); out(" s = "); speed(N_DAT, (long)(t1 - t0));
        out("  err "); outn(e); out("\n");
    }

    /* 4. check: same generator as gen_test_data.py */
    uint32_t x = 12345;
    long wrong = 0;
    for (i = 0; i < N_DAT; i++) {
        x = x * 1103515245UL + 12345UL;
        if (data[i] != (uint8_t)(x >> 24)) wrong++;
    }
    out("wrong bytes: "); outn(wrong); out(" of "); outn(N_DAT); out("\n");

    /* 5. the log to a file */
    long fr;
    make_name(devices[d], "results_txt");
    if (q_open(name, QOPEN_OVERWRITE, &fr) == 0) {
        q_write(fr, logbuf, n_log);
        q_close(fr);
        q_print(con, "written ");
        q_print(con, name);
        q_print(con, "\n");
    }
    tic_stop();
    return 0;
}
