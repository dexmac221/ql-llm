/* engine.h - the QL-LLM engine: the same C on the PC (reference) and on the QL (68008).
   Integers only. The kernels (matrix-vector products) are C on the PC (kernels_c.c) and assembly
   on the QL (qdos/kernels_gen.S): they must give the same bits. Model format: export_ql.py. */
#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>

#define D    64      /* model dimension */
#define NL   4       /* layers */
#define NH   4       /* heads */
#define HD   16      /* head dimension */
#define KVD  16      /* a single K/V head (MQA) */
#define FF   192     /* FFN hidden dimension */
#define NV   512     /* vocabulary */
#define SEQ  128     /* context */
#define G64  16      /* groups of 4 trits for a 64-wide input */
#define G96  24      /* groups of 4 trits for half of a 192-wide input */
#define G7C  10      /* groups of 7 for the classifier */
#define KV_BYTES  (NL * SEQ * 2 * KVD)     /* 16,384 */
#define TAB_WORDS (G96 * 128)              /* 24 pages of 256 bytes = 6,144 bytes */

typedef struct { int16_t m, e; } bf;        /* m * 2^e, m in [16384, 32767] (0 = zero) */

/* kernels */
void tab_t4(const int16_t *x, int16_t *tab, long groups);
void mv_t4_g16(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void mv_t4_g24(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void mv_t4_g24_add(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void tab7(const int16_t *x, int16_t *tab, long groups);
void sums7_g10(const uint8_t *m, int16_t *y, const int16_t *tab, long rows);
void scores4(const int8_t *K, const int16_t *qi, int32_t *s, long n);      /* s[t*4+h] = q_h . K[t] */
void sum_v(const int8_t *V, const uint16_t *pp, int32_t *num, long n);     /* num[d] = sum (pp>>1) V[t][d] */

typedef struct {
    const int16_t *g_att, *g_ffn;
    const bf *sc;                       /* wq wk wv wo w1 w2 w3, then S_k S_v */
    const uint8_t *wq, *wk, *wv, *wo, *w1, *w3, *w2a, *w2b;
} layer_t;

typedef struct {
    const uint16_t *prompt;
    int n_prompt;
    const uint32_t *phase_inc;
    const int16_t *sine;
    const uint16_t *expa, *expb;
    const int16_t *sigm;
    uint32_t seed;
    int16_t inv_temp, emb_exp;
    const int16_t *g_fin;
    const uint8_t *emb;
    const int16_t *emb_sc;
    const uint8_t *vocab;
    layer_t layer[NL];
    int8_t *kv;                         /* KV_BYTES: per layer K[SEQ][KVD] then V[SEQ][KVD] */
    int16_t *tab;                       /* TAB_WORDS */
} model_t;

int engine_open(model_t *m, const uint8_t *file, int8_t *kv, int16_t *tab);   /* 0 = ok */
void engine_step(model_t *m, int token, int pos, int16_t *logit);            /* logits Q8 */
int engine_sample(const model_t *m, int16_t *logit, uint32_t *state);        /* logits -> weights */
const uint8_t *engine_piece(const model_t *m, int token, int *len);
/* the story: prompt, then sampling, until BOS or SEQ positions. emit() receives the text,
   step() is called after every model step (pos = 0..). Returns the number of steps done. */
int engine_story(model_t *m, int max_steps, void (*emit)(const uint8_t *p, int len),
                 void (*step)(int pos, int token));

/* profile (-DPROFILE): 0 embedding+RoPE, 1 norms and quantization, 2 t4 tables, 3 t4 products,
   4 RoPE+KV+q, 5 scores+softmax, 6 sum of V, 7 scales and SiLU, 8 classifier tables,
   9 classifier, 10 logits, 11 sampling */
#define NPROFILE 12
extern uint32_t profile[NPROFILE];

#endif
