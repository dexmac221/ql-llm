/* qlllm.c - QL-LLM on a stock Sinclair QL: the story scrolls in the top 7 text rows of the screen,
   the attention cache (16 KB) and the kernel tables (6 KB) take up the rest of the screen memory.
   a=RESPR(n):LBYTES mdv4_qlllm_bin,a:CALL a,4   (n: printed by reloc.py; CALL a,N writes to mdvN_,
   CALL a,9 to win1_, CALL a,0 writes no files) */
#include "qdos.h"
#include "../reference/engine.h"

extern const uint8_t model_data[];
#define SCREEN          0x20000UL
#define TEXT_SCANLINES  70
#define DATA            (SCREEN + TEXT_SCANLINES * 128UL)
#define SCREEN_END      0x28000UL

static model_t m;
static long con, fil;
static uint32_t frm[SEQ + 1];

static void emit(const uint8_t *p, int len)
{
    q_write(con, (const char *)p, (uint16_t)len);
    if (fil) q_write(fil, (const char *)p, (uint16_t)len);
}

static void step(int pos, int token)
{
    (void)token;
    frm[pos + 1] = tic;
}

static void tenths(long c, long v)               /* v in tenths -> "12.3" */
{
    q_number(c, v / 10);
    q_print(c, ".");
    q_number(c, v % 10);
}

static void hundredths(long c, long v)           /* v in hundredths -> "1.23" */
{
    q_number(c, v / 100);
    q_print(c, v % 100 < 10 ? ".0" : ".");
    q_number(c, v % 100);
}

static void open_file(const char *name)
{
    static char fname[24];
    static const char *const dev[] = {"mdv1_", "mdv2_", "mdv3_", "mdv4_", "mdv5_", "mdv6_", "mdv7_", "mdv8_", "win1_"};
    long k = param_d1;
    int i = 0, j = 0;
    fil = 0;
    if (k < 1 || k > 9) return;
    while (dev[k - 1][i]) fname[j++] = dev[k - 1][i++];
    i = 0;
    while (name[i]) fname[j++] = name[i++];
    fname[j] = 0;
    if (q_open(fname, QOPEN_OVERWRITE, &fil)) fil = 0;
}

int main(void)
{
    extern char __bss_end[];
    long e = q_open("con_512x70a0x0", QOPEN_OLD, &con);
    if (e) return (int)e;
    if ((uint32_t)__bss_end > *(volatile uint32_t *)0x28020UL) {   /* SV_RAMT: RESPR too small */
        q_print(con, "RESPR too small: need ");
        q_number(con, (long)((uint32_t)__bss_end - program_base));
        q_print(con, " bytes\n");
        return -1;
    }
    q_paper(con, 0);
    q_ink(con, 4);
    q_clear(con);
    {
        volatile uint32_t *p = (volatile uint32_t *)DATA;
        while ((uint32_t)p < SCREEN_END) *p++ = 0;
    }
    if (engine_open(&m, model_data, (int8_t *)DATA, (int16_t *)(DATA + KV_BYTES))) {
        q_print(con, "invalid model\n");
        return -1;
    }
    open_file("story_txt");
    q_ink(con, 7);
    tic_start();
    frm[0] = tic;
#ifndef STEPS
#define STEPS SEQ
#endif
    int n = engine_story(&m, STEPS, emit, step);
    tic_stop();
    if (fil) { q_write(fil, "\n", 1); q_close(fil); }

    /* timings: total, first and last step (attention grows with the position) */
    long tot = (long)(frm[n] - frm[0]);
    q_ink(con, 4);
    q_print(con, "\n[");
    q_number(con, n);
    q_print(con, " steps in ");
    tenths(con, tot / 5);
    q_print(con, " s = ");
    hundredths(con, (tot * 2 + n / 2) / n);
    q_print(con, " s/step]");
    open_file("times_txt");
    if (fil) {
        int i;
        q_print(fil, "steps ");
        q_number(fil, n);
        q_print(fil, " frames ");
        q_number(fil, tot);
        q_print(fil, "\n");
        for (i = 0; i < n; i++) {
            q_number(fil, (long)(frm[i + 1] - frm[i]));
            q_print(fil, (i % 16) == 15 ? "\n" : " ");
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
    return 0;
}
