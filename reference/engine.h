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
#define NV   228     /* vocabulary kept: BOS, newline, 226 pieces (export_ql.py drops the never-sampled ones) */
#define BOS  0
#define SEQ  128     /* context */
#define G64  16      /* groups of 4 trits for a 64-wide input */
#define G96  24      /* groups of 4 trits for half of a 192-wide input */
#define G7C  9       /* groups of 7 for the classifier (input 63 has its own table) */
#define EROW 37      /* bytes per embedding row: planes 3,2,1,0 x 9 masks, then 2 * nibble of input 63 */
#define KV_BYTES  (NL * SEQ * 2 * KVD)     /* 16,384 */
#define TAB_WORDS (G96 * 128)              /* 24 pages of 256 bytes = 6,144 bytes */
#define MAXTYPED 60     /* characters the user can type */
#define MAXTEXT  100    /* with the scene around a question */
#define ASK_INV_TEMP 640                   /* 1 / temperature of the answers, Q8: T = 0.4 */

typedef struct { int16_t m, e; } bf;        /* m * 2^e, m in [16384, 32767] (0 = zero) */

typedef struct { int16_t m, sh; int32_t rnd; } scale_t;   /* v * m >> sh, rounded; sh in 1..30 */

/* kernels: C in kernels_c.c (PC), assembly in qdos/ (gen_kernels.py, kernels_hand.S): same bits */
void tab_t4(const int16_t *x, int16_t *tab, long groups);
void mv_t4_g16(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void mv_t4_g24(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void mv_t4_g24_add(const uint8_t *w, int16_t *y, const int16_t *tab, long rows);
void tab7(const int16_t *x, int16_t *tab, long groups);                    /* entries + 896 */
void classify(const uint8_t *m, const int16_t *sc, int16_t *logit, const int16_t *tab, const scale_t *k);
void embed_row(const uint8_t *r, const int32_t *t16, int32_t *x);          /* x[i] = t16[nibble i] */
uint32_t or_abs(const int32_t *v, long n);                                 /* OR of |v|: same top bit as the max */
uint32_t norm_pass(const int32_t *x, const int16_t *g, int32_t *u, long s, uint32_t *S);
uint32_t abs_max(const int32_t *v, long n);
void quant_pass(const int32_t *v, int16_t *q, long n, long s, long r);
uint16_t abs_max16(const int16_t *v);                                      /* 16 elements */
void quant16(const int16_t *v, int16_t *q4, long sh, long r);              /* 16 elements, output stride 4 */
void rotate(int16_t *a, const int16_t *cs);                                /* RoPE on one head, cs = cos,sin pairs */
void kv_store(const int16_t *a, int8_t *k, const scale_t *f);              /* 16 elements, clamped to 127 */
void scores4(const int8_t *K, const int16_t *qi, int16_t *s, long n);      /* s[t*4+h] = q_h . K[t] >> 3 */
typedef struct { const uint16_t *expa, *expb; int32_t zmax; int16_t m, sh, thr; } soft_t;
uint32_t soft_list(const int16_t *s4, uint16_t *list, long n, const soft_t *k);   /* (p>>1, 16 t) pairs, 0 at the end */
int16_t max_s4(const int16_t *s4, long n);
void sum_v(const int8_t *V, const uint16_t *list, int32_t *num);           /* num[d] = sum (p>>1) V[t][d] */
void scale_num(const int32_t *num, int32_t *o, long m, long sh);           /* 16 elements */
uint32_t silu_pass(const int16_t *h1, const int16_t *h3, int32_t *u, const int16_t *sigm, const scale_t *f);
void add_scaled(int32_t *x, const int16_t *y, const scale_t *f);           /* 64 elements */

typedef struct {
    const int16_t *g_att, *g_ffn;
    const bf *sc;                       /* wq wk wv wo w1 w2 w3, then S_k S_v */
    const uint8_t *wq, *wk, *wv, *wo, *w1, *w3, *w2a, *w2b;
} layer_t;

typedef struct {
    const uint16_t *prompt;
    int n_prompt;
    const uint32_t *phase_inc;
    uint32_t phase[HD / 2];
    const int16_t *sine;
    const uint16_t *expa, *expb;
    const int16_t *sigm;
    uint32_t seed;
    int16_t inv_temp, emb_exp;
    int16_t stop;                       /* the story ends after this token (-1: only at BOS) */
    const int16_t *g_fin;
    const uint8_t *emb;
    const int16_t *emb_sc;
    const uint8_t *vocab;
    layer_t layer[NL];
    int8_t *kv;                         /* KV_BYTES: per layer K[SEQ][KVD] then V[SEQ][KVD] */
    int16_t *tab;                       /* TAB_WORDS */
} model_t;

int engine_open(model_t *m, const uint8_t *file, int8_t *kv, int16_t *tab);   /* 0 = ok */
void engine_step(model_t *m, int token, int pos, int16_t *logit);            /* logits Q8; logit = 0: not needed */
int engine_sample(const model_t *m, int16_t *logit, uint32_t *state);        /* logits -> weights */
const uint8_t *engine_piece(const model_t *m, int token, int *len);
/* prompt.c: what the user typed (ASCII) becomes the prompt; len = 0 keeps the one in the model file */
void engine_ask(model_t *m, const uint8_t *typed, int len);
int engine_encode(const model_t *m, const uint8_t *s, int len, uint16_t *tok);   /* number of tokens, no BOS */
/* the story: prompt, then sampling, until BOS, the stop token or SEQ positions. emit() receives the text,
   step() is called after every model step (pos = 0..). Returns the number of steps done. */
int engine_story(model_t *m, int max_steps, void (*emit)(const uint8_t *p, int len),
                 void (*step)(int pos, int token));

/* profile (-DPROFILE): 0 embedding+RoPE, 1 norms and quantization, 2 t4 tables, 3 t4 products,
   4 RoPE+KV+q, 5 scores+softmax, 6 sum of V, 7 scales and SiLU, 8 classifier tables,
   9 classifier, 10 logits, 11 sampling */
#define NPROFILE 12
extern uint32_t profile[NPROFILE];

#endif
