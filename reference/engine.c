/* engine.c - one step of the B3 Transformer in integer arithmetic (see engine.h, export_ql.py).
   Rules for the 68008: multiplications only 16x16 -> 32 (muls.w), few divisions (one per vector),
   arithmetic right shifts (that is what gcc emits on both machines). */
#include "engine.h"

/* per-section profile (QL only, -DPROFILE): 50 Hz frames summed over all steps */
#ifdef PROFILE
extern volatile uint32_t tic;
uint32_t profile[NPROFILE];
#define P0() uint32_t _t = tic
#define PT(k) do { uint32_t _n = tic; profile[k] += _n - _t; _t = _n; } while (0)
#else
#define P0() do { } while (0)
#define PT(k) do { } while (0)
#endif

static int32_t *u_tmp, *o32;
static int16_t *partial;


/* 16 x 16 -> 32: one muls.w/mulu.w on the 68000 (otherwise gcc -Os calls __mulsi3, much slower) */
static inline int32_t muls16(int16_t a, int16_t b)
{
#ifdef __mc68000__
    int32_t r = a;
    __asm__("muls.w %1,%0" : "+d"(r) : "dmi"(b));
    return r;
#else
    return (int32_t)a * b;
#endif
}

static inline uint32_t mulu16(uint16_t a, uint16_t b)
{
#ifdef __mc68000__
    uint32_t r = a;
    __asm__("mulu.w %1,%0" : "+d"(r) : "dmi"(b));
    return r;
#else
    return (uint32_t)a * b;
#endif
}

/* ---------- reading the file ---------- */

static uint16_t u16(const uint8_t *p) { return *(const uint16_t *)p; }   /* native byte order: _be / _le */
static uint32_t u32(const uint8_t *p) { return *(const uint32_t *)p; }

int engine_open(model_t *m, const uint8_t *f, int8_t *kv, int16_t *tab)
{
    if (f[0] != 'Q' || f[1] != 'L' || f[2] != 'L' || f[3] != 'M') return -1;
    if (u16(f + 4) != 1 || u16(f + 6) != 11 + NL) return -2;
    const uint8_t *sec[11 + NL];
    int i;
    for (i = 0; i < 11 + NL; i++) sec[i] = f + u32(f + 8 + 4 * i);
    m->n_prompt = u16(sec[0]);
    m->prompt = (const uint16_t *)(sec[0] + 2);
    m->phase_inc = (const uint32_t *)sec[1];
    m->sine = (const int16_t *)sec[2];
    m->expa = (const uint16_t *)sec[3];
    m->expb = (const uint16_t *)sec[4];
    m->sigm = (const int16_t *)sec[5];
    m->seed = u32(sec[6]);
    m->inv_temp = (int16_t)u16(sec[6] + 4);
    m->emb_exp = (int16_t)u16(sec[6] + 6);
    m->g_fin = (const int16_t *)sec[7];
    m->emb = sec[8];
    m->emb_sc = (const int16_t *)sec[9];
    m->vocab = sec[10];
    for (i = 0; i < NL; i++) {
        const uint8_t *s = sec[11 + i];
        layer_t *t = &m->layer[i];
        t->g_att = (const int16_t *)s;
        t->g_ffn = (const int16_t *)(s + 128);
        t->sc = (const bf *)(s + 256);
        t->wq = s + 292;
        t->wk = s + 1316;
        t->wv = s + 1572;
        t->wo = s + 1828;
        t->w1 = s + 2852;
        t->w3 = s + 5924;
        t->w2a = s + 8996;
        t->w2b = s + 10532;
    }
    m->kv = kv;
    m->tab = tab;
    o32 = (int32_t *)(tab + 19 * 128);
    partial = tab + 20 * 128;
    u_tmp = (int32_t *)(tab + 21 * 128);
    return 0;
}

/* ---------- block floating point ---------- */

static bf bf_from(uint32_t v, int e)
{
    bf r;
    if (v == 0) { r.m = 0; r.e = 0; return r; }
    while (v >= 32768UL) { v = (v + 1) >> 1; e++; }
    while (v < 16384UL) { v <<= 1; e--; }
    r.m = (int16_t)v;
    r.e = (int16_t)e;
    return r;
}

static bf bf_mul(bf a, bf b)
{
    return bf_from((uint32_t)muls16(a.m, b.m), a.e + b.e);
}

static bf bf_div(bf a, bf b)            /* b != 0 */
{
    if (a.m == 0) return a;
    return bf_from(((uint32_t)a.m << 15) / (uint32_t)b.m, a.e - b.e - 15);
}

static bf bf_shift(bf a, int k)         /* a * 2^k */
{
    a.e = (int16_t)(a.e + k);
    return a;
}

static int32_t apply16(int16_t v, bf f)   /* v * f, rounded */
{
    int32_t p = muls16(v, f.m);
    int s = -f.e;
    if (s > 0) {
        if (s > 30) return 0;
        return (p + (1L << (s - 1))) >> s;
    }
    return p << (-s);
}

/* scale for the loops: v * m >> sh, rounded; sh in 1..30 (same result on x86 and 68000) */
typedef struct { int16_t m, sh; int32_t rnd; } scale_t;

static scale_t make_scale(bf f)
{
    scale_t s;
    int sh = -f.e;
    s.m = f.m;
    if (sh < 1) sh = 1;                 /* does not happen: all engine scales are < 2^14 */
    if (sh > 30) { s.m = 0; sh = 1; }
    s.sh = (int16_t)sh;
    s.rnd = 1L << (sh - 1);
    return s;
}
#define APPLY(v, s) ((muls16((int16_t)(v), (s).m) + (s).rnd) >> (s).sh)

static int32_t apply32(int32_t v, bf f)
{
    while (v > 32767L || v < -32768L) { v >>= 1; f.e++; }
    return apply16((int16_t)v, f);
}

static int16_t sat16(int32_t v)
{
    return v > 32767L ? 32767 : (v < -32767L ? -32767 : (int16_t)v);
}

static uint16_t isqrt(uint32_t n)
{
    uint32_t r = 0, b = 1UL << 30;
    while (b > n) b >>= 2;
    while (b) {
        if (n >= r + b) { n -= r + b; r = (r >> 1) + b; }
        else r >>= 1;
        b >>= 2;
    }
    return (uint16_t)r;
}

/* absmax: v -> q in [-127, 127]; returns the value of one unit of q, in units of v */
static bf quant8(const int32_t *v, int16_t *q, int n)
{
    uint32_t mx = 0, mm;
    int i, s = 0;
    for (i = 0; i < n; i++) {
        uint32_t a = (uint32_t)(v[i] < 0 ? -v[i] : v[i]);
        if (a > mx) mx = a;
    }
    if (mx == 0) {
        for (i = 0; i < n; i++) q[i] = 0;
        return bf_from(0, 0);
    }
    mm = mx;
    while (mm >= 32768UL) { mm >>= 1; s++; }
    while (mm < 16384UL) { mm <<= 1; s--; }
    int16_t r = (int16_t)((127UL * 32768UL + mm / 2) / mm);
    if (s >= 0)
        for (i = 0; i < n; i++) {
            int32_t t = (muls16((int16_t)(v[i] >> s), r) + 16384) >> 15;
            q[i] = (int16_t)(t > 127 ? 127 : (t < -127 ? -127 : t));
        }
    else
        for (i = 0; i < n; i++) {
            int32_t t = (muls16((int16_t)(v[i] << (-s)), r) + 16384) >> 15;
            q[i] = (int16_t)(t > 127 ? 127 : (t < -127 ? -127 : t));
        }
    return bf_div(bf_from(mx, 0), bf_from(127, 0));
}

/* Large work vectors live in pages of the table area (TAB_WORDS, 24 pages of 256 B) that are not
   in use at that moment. The t4 tables use pages 0..15 (64-wide input) or 0..23 (half of w2),
   tab7 pages 0..9.
     logit   pages 12..15  written by the classifier (tab7: 0..9), read by sampling before the next step
     S32     pages 0..7    attention (scores [t][h]): the wq/wk/wv tables are no longer needed, the wo
                           tables do not exist yet, the previous step's logits have already been sampled
     PP      pages 8..11   attention (weights [h][t])
     o32     page  19      attention, until quant8 copies it into xq
     partial page  20      classifier
     u_tmp   pages 21..23  rmsnorm_q8 and FFN: always copied into xq before the tables are built
   The PC reference uses the same layout: a clash would change the text (md5). */

/* RMSNorm + int8 quantization; returns the real value of one unit of q. eps ignored. */
static bf rmsnorm_q8(const int32_t *x, const int16_t *g, int16_t *q)
{
    uint32_t mx = 0, mm, S = 0;
    int i, s = 0;
    for (i = 0; i < D; i++) {
        uint32_t a = (uint32_t)(x[i] < 0 ? -x[i] : x[i]);
        if (a > mx) mx = a;
    }
    if (mx == 0) mx = 1;
    mm = mx;
    while (mm >= 16384UL) { mm >>= 1; s++; }
    while (mm < 8192UL) { mm <<= 1; s--; }
    for (i = 0; i < D; i++) {
        int16_t xs = (int16_t)(s >= 0 ? x[i] >> s : x[i] << (-s));
        S += (uint32_t)muls16(xs, xs) >> 6;
        u_tmp[i] = muls16(g[i], xs);
    }
    uint16_t rms = isqrt(S);
    if (rms == 0) rms = 1;
    bf su = quant8(u_tmp, q, D);
    return bf_shift(bf_div(su, bf_from(rms, 0)), -14);
}

/* ---------- RoPE ---------- */

static int16_t sine24(const model_t *m, uint32_t f)   /* f in turns, Q24 */
{
    f &= 0xFFFFFFUL;
    int quad = (int)(f >> 22);
    uint32_t r = f & 0x3FFFFFUL;
    if (quad & 1) r = 0x400000UL - r;
    int idx = (int)(r >> 16), fr = (int)((r >> 8) & 255);
    int32_t s = idx >= 64 ? m->sine[64]
              : m->sine[idx] + (muls16((int16_t)(m->sine[idx + 1] - m->sine[idx]), (int16_t)fr) >> 8);
    return (int16_t)((quad & 2) ? -s : s);
}

static int16_t rc[HD / 2], rs[HD / 2];

static void rope_rotate(int16_t *a)     /* pairs (2i, 2i+1) of one head */
{
    int i;
    for (i = 0; i < HD / 2; i++) {
        int16_t x0 = a[2 * i], x1 = a[2 * i + 1];
        a[2 * i]     = (int16_t)((muls16(x0, rc[i]) - muls16(x1, rs[i]) + 16384) >> 15);
        a[2 * i + 1] = (int16_t)((muls16(x0, rs[i]) + muls16(x1, rc[i]) + 16384) >> 15);
    }
}

/* ---------- one step ---------- */

/* attention weights dropped below exp(-ATTN_CUTOFF/64) relative to the maximum (1024 = 16 nats) */
#ifndef ATTN_CUTOFF
#define ATTN_CUTOFF 384                 /* 6 nats: same loss, 42% of the weights (measured on the PC) */
#endif

static int32_t x[D];                    /* residual stream, Q12 */
static int16_t xq[FF];                  /* quantized input of the kernels */
static int16_t aq[D], ak[KVD], av[KVD], ao[D], h1[FF], h3[FF];

void engine_step(model_t *m, int token, int pos, int16_t *logit)
{
    int i, l, h, t, d;
    int16_t *tab = m->tab;
    P0();

    /* int4 embedding from the bit planes */
    {
        const uint8_t *r = m->emb + (uint32_t)token * (4 * G7C);
        int16_t sc = m->emb_sc[token];
        int sh = -(m->emb_exp + 12);
        int g = 0, k = 0;
        for (i = 0; i < D; i++) {
            int u = 0, p;
            for (p = 0; p < 4; p++)
                u |= ((r[p * G7C + g] >> (k + 1)) & 1) << p;
            int16_t w = (int16_t)(u >= 8 ? u - 16 : u);
            int32_t v = muls16(w, sc);
            x[i] = sh > 0 ? (v + (1L << (sh - 1))) >> sh : v << (-sh);
            if (++k == 7) { k = 0; g++; }
        }
    }
    for (i = 0; i < HD / 2; i++) {
        uint32_t f = (uint32_t)pos * m->phase_inc[i];
        rs[i] = sine24(m, f);
        rc[i] = sine24(m, f + 0x400000UL);
    }
    PT(0);

    for (l = 0; l < NL; l++) {
        const layer_t *S = &m->layer[l];
        const bf *sc = S->sc;
        int8_t *K = m->kv + (uint32_t)l * (SEQ * 2 * KVD);
        int8_t *V = K + SEQ * KVD;

        /* attention */
        bf sx = rmsnorm_q8(x, S->g_att, xq);
        PT(1);
        tab_t4(xq, tab, G64);
        PT(2);
        mv_t4_g16(S->wq, aq, tab, D);
        mv_t4_g16(S->wk, ak, tab, KVD);
        mv_t4_g16(S->wv, av, tab, KVD);
        PT(3);
        rope_rotate(ak);
        for (h = 0; h < NH; h++) rope_rotate(aq + h * HD);
        scale_t fk = make_scale(bf_div(bf_mul(sc[1], sx), sc[7]));
        scale_t fv = make_scale(bf_div(bf_mul(sc[2], sx), sc[8]));
        for (d = 0; d < KVD; d++) {
            int32_t a = APPLY(ak[d], fk), b = APPLY(av[d], fv);
            K[pos * KVD + d] = (int8_t)(a > 127 ? 127 : (a < -127 ? -127 : a));
            V[pos * KVD + d] = (int8_t)(b > 127 ? 127 : (b < -127 ? -127 : b));
        }
        /* q per head -> int8, interleaved (qi[d*4 + h]) for scores4 */
        {
            int16_t qi[NH * HD], qh[HD];
            int32_t tmp[HD], num[HD];
            bf sqh[NH];
            int32_t *S32 = (int32_t *)tab;                  /* pages 0..7: [t][h] */
            uint16_t *PP = (uint16_t *)(tab + 8 * 128);     /* pages 8..11: [h][t] */
            for (h = 0; h < NH; h++) {
                for (d = 0; d < HD; d++) tmp[d] = aq[h * HD + d];
                sqh[h] = quant8(tmp, qh, HD);
                for (d = 0; d < HD; d++) qi[d * NH + h] = qh[d];
            }
            PT(4);
            scores4(K, qi, S32, pos + 1);
            PT(5);
            for (h = 0; h < NH; h++) {
                /* score Q8 = q.k * s_q * S_k / 4 * 256; |q.k| <= 258,064, q.k >> 3 fits in 16 bits */
                scale_t fs = make_scale(bf_shift(bf_mul(bf_mul(sqh[h], sc[0]), bf_mul(sx, sc[7])), 6 + 3));
                int32_t zmax = -2147483647L, *s = S32 + h;
                uint16_t *pph = PP + h * SEQ;
                for (t = 0; t <= pos; t++, s += NH) {
                    int32_t zz = APPLY(*s >> 3, fs);
                    *s = zz;
                    if (zz > zmax) zmax = zz;
                }
                uint32_t sum = 0;
                s = S32 + h;
                for (t = 0; t <= pos; t++, s += NH) {
                    uint32_t n = (uint32_t)(zmax - *s) >> 2;          /* 1/64 nat */
                    uint16_t p = n >= ATTN_CUTOFF ? 0 : (uint16_t)(mulu16(m->expa[n >> 6], m->expb[n & 63]) >> 16);
                    pph[t] = p;
                    sum += p;
                }
                PT(5);
                bf R = bf_div(bf_from(256, 0), bf_from(sum, 0));
                sum_v(V, pph, num, pos + 1);
                for (d = 0; d < HD; d++)
                    o32[h * HD + d] = apply32(num[d], R);      /* o_real = o32 * S_v / 128 */
                PT(6);
            }
        }
        bf so = bf_shift(bf_mul(quant8(o32, xq, D), sc[8]), -7);
        PT(1);
        tab_t4(xq, tab, G64);
        PT(2);
        mv_t4_g16(S->wo, ao, tab, D);
        PT(3);
        scale_t fo = make_scale(bf_shift(bf_mul(sc[3], so), 12));
        for (i = 0; i < D; i++) x[i] += APPLY(ao[i], fo);

        /* FFN */
        sx = rmsnorm_q8(x, S->g_ffn, xq);
        PT(1);
        tab_t4(xq, tab, G64);
        PT(2);
        mv_t4_g16(S->w1, h1, tab, FF);
        mv_t4_g16(S->w3, h3, tab, FF);
        PT(3);
        scale_t f1 = make_scale(bf_shift(bf_mul(sc[4], sx), 10));
        for (i = 0; i < FF; i++) {
            int16_t a = sat16(APPLY(h1[i], f1));               /* Q10 */
            int32_t hh = (a < -8192 ? -8192 : (a > 8191 ? 8191 : a)) + 8192;
            int j = (int)(hh >> 7), fr = (int)(hh & 127);
            int32_t sg = m->sigm[j] + (muls16((int16_t)(m->sigm[j + 1] - m->sigm[j]), (int16_t)fr) >> 7);
            int16_t silu = (int16_t)((muls16(a, (int16_t)sg) + 16384) >> 15);
            u_tmp[i] = muls16(silu, h3[i]);
        }
        PT(7);
        bf sg = bf_shift(bf_mul(bf_mul(quant8(u_tmp, xq, FF), sc[6]), sx), -10);
        PT(1);
        tab_t4(xq, tab, G96);
        PT(2);
        mv_t4_g24(S->w2a, ao, tab, D);
        PT(3);
        tab_t4(xq + 96, tab, G96);
        PT(2);
        mv_t4_g24_add(S->w2b, ao, tab, D);
        PT(3);
        scale_t f2 = make_scale(bf_shift(bf_mul(sc[5], sg), 12));
        for (i = 0; i < D; i++) x[i] += APPLY(ao[i], f2);
        PT(7);
    }

    /* classifier: int4 embedding in bit planes, 32 tokens at a time */
    {
        bf sx = rmsnorm_q8(x, m->g_fin, xq);
        PT(1);
        for (i = D; i < 7 * G7C; i++) xq[i] = 0;
        tab7(xq, tab, G7C);
        PT(8);
        /* logit Q8 = s * m_j * 2^exp * s_x * 256 = (s >> 1) * t_j * 2^(e + 15), t_j = m_j * fl.m >> 15 */
        bf fl = bf_mul(sx, bf_from(1, m->emb_exp + 1 + 8));
        scale_t ft;
        ft.sh = (int16_t)(-(fl.e + 15));
        if (ft.sh < 1) ft.sh = 1;
        if (ft.sh > 30) ft.sh = 30;
        ft.rnd = 1L << (ft.sh - 1);
        int c, r;
        for (c = 0; c < NV / 32; c++) {
            sums7_g10(m->emb + (uint32_t)c * 32 * 4 * G7C, partial, tab, 32 * 4);
            PT(9);
            for (r = 0; r < 32; r++) {
                const int16_t *P = partial + r * 4;
                int32_t s = (int32_t)P[0] + 2 * (int32_t)P[1] + 4 * (int32_t)P[2] - 8 * (int32_t)P[3];
                int j = c * 32 + r;
                int16_t tj = (int16_t)((muls16(m->emb_sc[j], fl.m) + 16384) >> 15);
                logit[j] = sat16((muls16((int16_t)(s >> 1), tj) + ft.rnd) >> ft.sh);
            }
            PT(10);
        }
    }
}

/* ---------- sampling ---------- */

static uint32_t xorshift(uint32_t *s)
{
    uint32_t v = *s;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *s = v;
    return v;
}

/* the logits become the weights (uint16) in place: exp((l - lmax) / T), 0 beyond 16 nats */
int engine_sample(const model_t *m, int16_t *logit, uint32_t *state)
{
    int j, arg = 0;
    int16_t lmax = logit[0];
    for (j = 1; j < NV; j++) if (logit[j] > lmax) { lmax = logit[j]; arg = j; }
    if (m->inv_temp <= 0) return arg;
    uint32_t sum = 0;
    for (j = 0; j < NV; j++) {
        uint32_t n = mulu16((uint16_t)(lmax - logit[j]), (uint16_t)m->inv_temp) >> 10;   /* 1/64 nat */
        uint16_t p = n >= 1024 ? 0 : (uint16_t)(mulu16(m->expa[n >> 6], m->expb[n & 63]) >> 16);
        logit[j] = (int16_t)p;
        sum += p;
    }
    uint32_t r = xorshift(state) % sum;
    for (j = 0; j < NV; j++) {
        uint16_t p = (uint16_t)logit[j];
        if (r < p) return j;
        r -= p;
    }
    return arg;
}

const uint8_t *engine_piece(const model_t *m, int token, int *len)
{
    const uint8_t *p = m->vocab;
    int i;
    for (i = 0; i < token; i++) p += 1 + p[0];
    *len = p[0];
    return p + 1;
}

int engine_story(model_t *m, int max_steps, void (*emit)(const uint8_t *p, int len),
                 void (*step)(int pos, int token))
{
    int16_t *logit = m->tab + 12 * 128;
    uint32_t state = m->seed;
    int pos, tok = m->prompt[0], prev = -1, len;
    const uint8_t *p;
    if (max_steps > SEQ) max_steps = SEQ;
    for (pos = 0; pos < max_steps; pos++) {
        if (prev >= 0) {
            p = engine_piece(m, tok, &len);
            if (prev == 1 && len && p[0] == ' ') { p++; len--; }
            emit(p, len);
        }
        engine_step(m, tok, pos, logit);
        P0();
        int next = pos + 1 < m->n_prompt ? m->prompt[pos + 1] : engine_sample(m, logit, &state);
        PT(11);
        if (step) step(pos, next);
        prev = tok;
        tok = next;
        if (tok == 1) return pos + 1;          /* BOS: the story is over */
    }
    p = engine_piece(m, tok, &len);
    emit(p, len);
    return pos;
}
