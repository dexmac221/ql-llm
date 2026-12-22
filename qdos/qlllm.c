/* qlllm.c - QL-LLM on a stock Sinclair QL: the story scrolls in the top 6 text rows of the screen, with captions,
   the attention cache (16 KB) and the kernel tables (6 KB) take up the rest of the screen memory.
   a=RESPR(n):LBYTES mdv4_qlllm_bin,a:CALL a,4   (n: printed by reloc.py; CALL a,N writes to mdvN_,
   CALL a,9 to win1_, CALL a,0 writes no files).
   Text POKEd at a+30, with its length at a+28, starts the story instead of "Once upon a time"; if it ends with '?'
   it is a question (reference/prompt.c). CALL can be repeated. */
#include "qdos.h"
#include "../reference/engine.h"

extern const uint8_t model_data[];
#define SCREEN          0x20000UL
#define TEXT_SCANLINES  70
#define DATA            (SCREEN + TEXT_SCANLINES * 128UL)
#define SCREEN_END      0x28000UL

static model_t m;
static long con, fil;
static uint32_t t0;
static int masked;                                      /* the 50 Hz interrupt is off while the model computes */
#define SV_MDRUN (*(volatile uint8_t *)0x280EEUL)       /* microdrive motor running (0 = none): QDOS stops it */
#define SV_MDSTA ((volatile uint32_t *)0x280F8UL)       /* per microdrive: 0 = no operation waiting (8 bytes) */

static int mdv_idle(void) { return !(SV_MDRUN | SV_MDSTA[0] | SV_MDSTA[1]); }

/* QDOS writes microdrive sectors from the interrupt, after the file is closed. If the model computed meanwhile, a
   write could fail, and the driver prints "bad or changed medium" on #0: over the kernel tables, with a wrong story
   as a result. So: nothing starts, and nothing goes back to SuperBASIC, before the microdrive is at rest. */
static void mdv_wait(void)
{
    uint32_t t = rtc();
    while (!mdv_idle() && rtc() - t < 60) ;
}
/* the story stays in RAM and goes to the file only after the clock stops: a microdrive file open during
   the run keeps the vDrive spinning, and the QDOS driver takes CPU time. Each piece is one word (where its
   length byte sits in the vocabulary; bit 15 = leading space dropped), kept in the free corner of the
   screen right of the bottom caption: scanlines 246-255, bytes 84-127, 22 words per scanline */
#define SLOT0      (SCREEN + 246 * 128UL + 84)
#define SLOT_ROW   22
#define DFRM0      (SCREEN + 252 * 128UL + 84)  /* seconds after each step: scanlines 252-255, 44 bytes each */
static int n_pieces;
/* set in main, not here: the program can be CALLed again, and only the bss is cleared */
static uint16_t *slot_w;
static uint8_t *sec_w;

static void emit(const uint8_t *p, int len)
{
    static int col;
    uint16_t off = (uint16_t)(p - 1 - m.vocab);
    if (masked) int_on();
    if (n_pieces + 1 == m.n_prompt) q_ink(con, 7);       /* the prompt is green, what the model writes is white */
    q_write(con, (const char *)p, (uint16_t)len);
    if (masked) int_off();
    if (m.vocab[off] != len) off = (uint16_t)((off - 1) | 0x8000);   /* at most SEQ = 128 pieces: they fit */
    *slot_w++ = off;
    n_pieces++;
    if (++col == SLOT_ROW) { col = 0; slot_w += (128 - 2 * SLOT_ROW) / 2; }
}

static void step(int pos, int token)
{
    static int col;
    (void)pos;
    (void)token;
    *sec_w++ = (uint8_t)(rtc() - t0);
    if (++col == 44) { col = 0; sec_w += 128 - 44; }
#ifndef PROFILE                                         /* the profile counts with tic */
    if (!masked && mdv_idle()) { int_off(); masked = 1; }
#endif
}

/* one-line caption: opened, printed and closed at once, so it holds no memory during the run */
static void caption(const char *name, const char *text)
{
    long c;
    if (q_open(name, QOPEN_OLD, &c)) return;
    q_ink(c, 4);
    q_clear(c);
    q_print(c, text);
    q_close(c);
}

/* CRC-32 (zlib's) of the story, shown on screen: the check does not depend on the microdrive */
static uint32_t crc;

static void crc_bytes(const uint8_t *p, int n)
{
    int k;
    while (n--) {
        crc ^= *p++;
        for (k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320UL & -(crc & 1));
    }
}

/* one pass over the story kept in the screen corner: CRC always, file if f != 0 */
static void story_pass(long f)
{
    const uint16_t *slot = (const uint16_t *)SLOT0;
    int i, col = 0;
    crc = 0xFFFFFFFFUL;
    for (i = 0; i < n_pieces; i++) {
        uint16_t w = *slot++;
        const uint8_t *p = m.vocab + (w & 0x7FFF);
        int len = *p++;
        if (w & 0x8000) { p++; len--; }
        crc_bytes(p, len);
        if (f) q_write(f, (const char *)p, (uint16_t)len);
        if (++col == SLOT_ROW) { col = 0; slot += (128 - 2 * SLOT_ROW) / 2; }
    }
    crc_bytes((const uint8_t *)"\n", 1);
    if (f) q_write(f, "\n", 1);
    crc = ~crc;
}

static void fixed(long c, long v, long d)         /* v / d with d = 10 or 100: "12.3", "1.23" */
{
    q_number(c, v / d);
    q_print(c, d == 100 && v % 100 < 10 ? ".0" : ".");
    q_number(c, v % d);
}

static void open_file(const char *name)
{
    static char fname[24];
    long k = param_d1;
    const char *d = k == 9 ? "win1_" : "mdv0_";
    char *f = fname;
    fil = 0;
    if (k < 1 || k > 9) return;
    while (*d) *f++ = *d++;
    if (k < 9) fname[3] = (char)('0' + k);
    while ((*f++ = *name++) != 0) ;
    q_delete(fname);                                    /* the file of an earlier run */
    if (q_open(fname, QOPEN_NEW, &fil)) fil = 0;
}

int main(void)
{
    extern char __bss_end[];
    long e = q_open("con_512x60a0x0", QOPEN_OLD, &con);
    if (e) return (int)e;
    if ((uint32_t)__bss_end > *(volatile uint32_t *)0x28020UL) {   /* SV_RAMT: RESPR too small */
        q_print(con, "need RESPR(");
        q_number(con, (long)((uint32_t)__bss_end - program_base));
        q_print(con, ")");
        return -1;
    }
    q_paper(con, 0);
    q_clear(con);
    {
        volatile uint32_t *p = (volatile uint32_t *)DATA;
        while ((uint32_t)p < SCREEN_END) *p++ = 0;
    }
    if (engine_open(&m, model_data, (int8_t *)DATA, (int16_t *)(DATA + KV_BYTES))) return -1;   /* bad model */
    int asked = *(const uint16_t *)typed;
    slot_w = (uint16_t *)SLOT0;
    sec_w = (uint8_t *)DFRM0;
    /* captions: one text row above the attention cache (scanlines 60-69), one in the free scanlines
       under the tables (246-255) */
    caption("scr_512x10a0x60",
            "v model's memory: attention cache (16 KB), key+value x 4 layers, 1 dash/token");
    caption("scr_336x10a0x246", "^ lookup tables (6 KB), rebuilt for every product");
    q_ink(con, 4);
    engine_ask(&m, typed + 2, asked);
    mdv_wait();
    tic_start();
    for (t0 = rtc(); rtc() == t0; ) ;                   /* start on a new second */
    t0++;
#ifndef STEPS
#define STEPS SEQ
#endif
    int n = engine_story(&m, STEPS, emit, step);
    if (masked) int_on();
    /* total in 1/50 s: whole seconds from the clock, the last fraction from the 50 Hz counter */
    uint32_t t1 = rtc(), f1 = tic;
    while (rtc() == t1) ;
    long tot = (long)((t1 + 1 - t0) * 50 - (tic - f1));
    tic_stop();
    q_ink(con, 4);
    q_print(con, "\n[");
    q_number(con, n);
    q_print(con, " steps in ");
    fixed(con, tot / 5, 10);
    q_print(con, " s = ");
    fixed(con, (tot * 2 + n / 2) / n, 100);
    q_print(con, " s/step] crc ");
    story_pass(0);
    q_number(con, (long)crc);                      /* signed decimal: as zlib.crc32 seen as int32 */
    /* the standard story and what the user asked go to different files: a question does not erase the benchmark */
    open_file(asked ? "asked_txt" : "story_txt");
    if (fil) {
        story_pass(fil);
        q_close(fil);
    }
    open_file(asked ? "asked_times" : "times_txt");
    if (fil) {
        int i;
        q_print(fil, "frames ");                 /* total, then the seconds elapsed after each step */
        q_number(fil, tot);
        q_print(fil, "\n");
        {
            const uint8_t *q = (const uint8_t *)DFRM0;
            int col = 0;
            for (i = 0; i < n; i++) {
                q_number(fil, *q++);
                if (++col == 44) { col = 0; q += 128 - 44; }
                q_print(fil, (i % 16) == 15 ? "\n" : " ");
            }
        }
        q_print(fil, "\n");
#ifdef PROFILE
        {
            static const char *names[NPROFILE] = {"embedding+RoPE", "norms+quant", "t4 tables", "t4 products",
                "RoPE+KV+q", "scores+softmax", "sum of V", "scales+SiLU", "classifier tables", "classifier",
                "logits", "sampling"};
            long s = 0;
            for (i = 0; i < NPROFILE; i++) s += (long)profile[i];
            q_print(fil, "profile (frames over all steps, total ");
            q_number(fil, s);
            q_print(fil, ")\n");
            for (i = 0; i < NPROFILE; i++) {
                q_print(fil, names[i]);
                q_print(fil, " ");
                q_number(fil, (long)profile[i]);
                q_print(fil, "\n");
            }
        }
#endif
        q_close(fil);
    }
    mdv_wait();
    q_close(con);                                       /* the text stays on the screen */
    return 0;
}
