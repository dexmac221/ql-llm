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
static int16_t *h1, *h3;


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

static inline uint16_t divu16(uint32_t a, uint16_t b)      /* a / b, quotient < 65536 */
{
#ifdef __mc68000__
    __asm__("divu.w %1,%0" : "+d"(a) : "dmi"(b));
    return (uint16_t)a;
#else
    return (uint16_t)(a / b);
#endif
}

static inline int16_t divs16_up(int32_t a, int16_t b)      /* a / b rounded up, b > 0, quotient in 16 bits */
{
#ifdef __mc68000__
    __asm__("divs.w %1,%0" : "+d"(a) : "dmi"(b));          /* quotient toward zero, remainder in the high word */
    return (int16_t)(a > 0xFFFFL ? a + 1 : a);
#else
    return (int16_t)(a / b + (a % b > 0));
#endif
}

/* ---------- reading the file ---------- */

static uint16_t u16(const uint8_t *p) { return *(const uint16_t *)p; }   /* native byte order: _be / _le */
static uint32_t u32(const uint8_t *p) { return *(const uint32_t *)p; }

int engine_open(model_t *m, const uint8_t *f, int8_t *kv, int16_t *tab)
{
    if (f[0] != 'Q' || f[1] != 'L' || f[2] != 'L' || f[3] != 'M') return -1;
    if (u16(f + 4) != 2 || u16(f + 6) != 11 + NL) return -2;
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
    m->stop = -1;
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
    h1 = tab + 16 * 128;
    h3 = h1 + FF;
    u_tmp = (int32_t *)(tab + 21 * 128);
    return 0;
}

/* ---------- block floating point ---------- */

/* number of significant bits of v (0 for 0) */
static int bits16(uint16_t v)
{
    static const uint8_t nib[16] = {0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    int n = 0;
    if (v >= 256) { v >>= 8; n = 8; }
    if (v >= 16) { v >>= 4; n += 4; }
    return n + nib[v];
}

/* the shift that brings v below 2^15: v >> n < 32768, n >= 0 */
static int over15(uint32_t v) { return bits16((uint16_t)((v + v) >> 16)); }

/* m = ceil(v / 2^k), the same value as halving with round-up until it fits */
static bf bf_from(uint32_t v, int e)
{
    bf r;
    int k;
    if (v == 0) { r.m = 0; r.e = 0; return r; }
    if (v >= 32768UL) {
        k = over15(v);
        v = (v + (1UL << k) - 1) >> k;
        e += k;
        if (v == 32768UL) { v = 16384; e++; }
    }
    while (v < 16384UL) { v <<= 1; e--; }
    r.m = (int16_t)v;
    r.e = (int16_t)e;
    return r;
}

static bf bf_mul(bf a, bf b)            /* both normalized (or zero): the product is in [2^28, 2^30) */
{
    bf r;
    uint32_t v = (uint32_t)muls16(a.m, b.m);
    if (v == 0) { r.m = 0; r.e = 0; return r; }
    r.e = (int16_t)(a.e + b.e + 14);
    if (v <= 32767UL << 14) r.m = (int16_t)(((v + 16383) << 2) >> 16);
    else { r.m = (int16_t)(((v + 32767) << 1) >> 16); r.e++; }
    return r;
}

static bf bf_div(bf a, bf b)            /* b != 0; the quotient is in (16384, 65536) */
{
    if (a.m == 0) return a;
    return bf_from(divu16((uint32_t)a.m << 15, (uint16_t)b.m), a.e - b.e - 15);
}

static bf bf_shift(bf a, int k)         /* a * 2^k */
{
    a.e = (int16_t)(a.e + k);
    return a;
}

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

static uint16_t isqrt(uint32_t n)
{
    uint32_t r = 0, b = 1UL << 28;      /* n < 2^30 */
    while (b > n) b >>= 2;
    while (b) {
        if (n >= r + b) { n -= r + b; r = (r >> 1) + b; }
        else r >>= 1;
        b >>= 2;
    }
    return (uint16_t)r;
}

static const bf bf127 = {32512, -8};

/* v -> q in [-127, 127] given mx = max |v|; returns the value of one unit of q, in units of v */
static bf quant8(const int32_t *v, int16_t *q, int n, uint32_t mx)
{
    uint32_t mm = mx;
    int i, s;
    if (mx == 0) {
        for (i = 0; i < n; i++) q[i] = 0;
        return bf_from(0, 0);
    }
    s = over15(mx);
    mm >>= s;
    while (mm < 16384UL) { mm <<= 1; s--; }
    uint16_t r = divu16(127UL * 32768UL + (mm >> 1), (uint16_t)mm);
    quant_pass(v, q, n, s, r);
    if (mulu16((uint16_t)(mm + 1), r) > 127UL * 32768UL + 16384)     /* rare: only here can -128 come out */
        for (i = 0; i < n; i++) if (q[i] < -127) q[i] = -127;
    return bf_div(bf_from(mx, 0), bf127);
}

/* Large work vectors live in pages of the table area (TAB_WORDS, 24 pages of 256 B) that are not
   in use at that moment. The t4 tables use pages 0..15 (64-wide input) or 0..23 (half of w2),
   the classifier pages 0..9.
     logit   pages 12..13  written by the classifier, read by sampling before the next step
     S16     pages 0..3    attention (scores [t][h]): the wq/wk/wv tables are no longer needed, the wo
                           tables do not exist yet, the previous step's logits have already been sampled
     list    pages 4..6    attention, one head at a time: (p >> 1, 16 t) for the weights that are not zero
     h1, h3  pages 16..18  FFN, while the tables are in pages 0..15
     o32     page  19      attention, until quant8 copies it into xq
     u_tmp   pages 21..23  rmsnorm_q8 and FFN: always copied into xq before the tables are built
   The PC reference uses the same layout: a clash would change the text (md5). */

/* RMSNorm + int8 quantization; returns the real value of one unit of q. eps ignored. */
static bf rmsnorm_q8(const int32_t *x, const int16_t *g, int16_t *q)
{
    uint32_t mm = or_abs(x, D), S;      /* only its top bit is used: the OR has the same one as the max */
    int s = 0;
    if (mm == 0) mm = 1;
    while (mm >= 16384UL) { mm >>= 1; s++; }
    while (mm < 8192UL) { mm <<= 1; s--; }
    uint32_t mu = norm_pass(x, g, u_tmp, s, &S);
    uint16_t rms = isqrt(S);
    if (rms == 0) rms = 1;
    bf su = quant8(u_tmp, q, D, mu);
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

static int16_t cs[HD];                  /* cos, sin pairs of this position */

/* ---------- one step ---------- */

/* attention weights dropped below exp(-ATTN_CUTOFF/64) relative to the maximum (1024 = 16 nats) */
#ifndef ATTN_CUTOFF
#define ATTN_CUTOFF 384                 /* 6 nats: same loss, 42% of the weights (measured on the PC) */
#endif

/* smallest score s that is not cut off: (zmax - z(s)) >> 2 < ATTN_CUTOFF, z(s) = (s * m + rnd) >> sh.
   z grows with s, so the softmax can drop a position by comparing s, without computing z */
static int16_t threshold(int32_t zmax, const scale_t *f)
{
    int32_t n, z0 = zmax - 4 * ATTN_CUTOFF + 1;
    if (f->sh > 19) {                                      /* tiny scales: (z0 << sh) would not fit; bisection */
        int32_t lo = -32768L, hi = 32767;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if ((muls16((int16_t)mid, f->m) + f->rnd) >> f->sh >= z0) hi = mid;
            else lo = mid + 1;
        }
        return (int16_t)lo;
    }
    n = z0 * (1L << f->sh) - f->rnd;                       /* s * m >= n */
    if (n <= -((int32_t)f->m << 15)) return -32768;
    return divs16_up(n, f->m);
}

static int32_t x[D];                    /* residual stream, Q12 */
static int16_t xq[FF];                  /* quantized input of the kernels */
static int16_t aq[D], ak[KVD], av[KVD], ao[D];

void engine_step(model_t *m, int token, int pos, int16_t *logit)
{
    int i, l, h;
    int16_t *tab = m->tab;
    P0();

    /* int4 embedding from the bit planes: only 16 different values per row */
    {
        int32_t t16[16];
        int16_t sc = m->emb_sc[token];
        int sh = -(m->emb_exp + 12);
        for (i = 0; i < 16; i++) {
            int32_t v = muls16((int16_t)(i >= 8 ? i - 16 : i), sc);
            t16[i] = sh > 0 ? (v + (1L << (sh - 1))) >> sh : v << (-sh);
        }
        embed_row(m->emb + mulu16((uint16_t)token, EROW), t16, x);
    }
    for (i = 0; i < HD / 2; i++) {
        uint32_t f = m->phase[i];                          /* pos * phase_inc, accumulated */
        if (pos == 0) f = 0;
        cs[2 * i + 1] = sine24(m, f);
        cs[2 * i] = sine24(m, f + 0x400000UL);
        m->phase[i] = f + m->phase_inc[i];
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
        rotate(ak, cs);
        for (h = 0; h < NH; h++) rotate(aq + h * HD, cs);
        scale_t fk = make_scale(bf_div(bf_mul(sc[1], sx), sc[7]));
        scale_t fv = make_scale(bf_div(bf_mul(sc[2], sx), sc[8]));
        kv_store(ak, K + pos * KVD, &fk);
        kv_store(av, V + pos * KVD, &fv);
        /* q per head -> int8, interleaved (qi[d*4 + h]) for scores4 */
        {
            int16_t qi[NH * HD];
            int32_t num[HD];
            bf sqh[NH], sk = bf_mul(sx, sc[7]);
            int16_t *S16 = tab;                             /* pages 0..3: [t][h] */
            uint16_t *list = (uint16_t *)(tab + 4 * 128);   /* pages 4..6 */
            for (h = 0; h < NH; h++) {
                uint16_t mx = abs_max16(aq + h * HD), mm = mx;   /* < 16384 */
                int sh = 0;
                if (mx == 0) mm = 1;
                while (mm < 16384) { mm <<= 1; sh++; }
                quant16(aq + h * HD, qi + h, sh, divu16(127UL * 32768UL + (mm >> 1), mm));
                sqh[h] = bf_div(bf_from(mx, 0), bf127);
            }
            PT(4);
            scores4(K, qi, S16, pos + 1);
            PT(5);
            for (h = 0; h < NH; h++) {
                /* score Q8 = q.k * s_q * S_k / 4 * 256; |q.k| <= 258,064, q.k >> 3 fits in 16 bits */
                scale_t fs = make_scale(bf_shift(bf_mul(bf_mul(sqh[h], sc[0]), sk), 6 + 3));
                soft_t k;
                k.expa = m->expa;
                k.expb = m->expb;
                k.m = fs.m;
                k.sh = fs.sh;
                k.zmax = (muls16(max_s4(S16 + h, pos + 1), fs.m) + fs.rnd) >> fs.sh;
                k.thr = threshold(k.zmax, &fs);
                uint32_t sum = soft_list(S16 + h, list, pos + 1, &k);
                PT(5);
                bf R = bf_div(bf_from(256, 0), bf_from(sum, 0));
                sum_v(V, list, num);
                scale_num(num, o32 + h * HD, R.m, -R.e);       /* o_real = o32 * S_v / 128 */
                PT(6);
            }
        }
        bf so = bf_shift(bf_mul(quant8(o32, xq, D, abs_max(o32, D)), sc[8]), -7);
        PT(1);
        tab_t4(xq, tab, G64);
        PT(2);
        mv_t4_g16(S->wo, ao, tab, D);
        PT(3);
        scale_t fo = make_scale(bf_shift(bf_mul(sc[3], so), 12));
        add_scaled(x, ao, &fo);

        /* FFN */
        sx = rmsnorm_q8(x, S->g_ffn, xq);
        PT(1);
        tab_t4(xq, tab, G64);
        PT(2);
        mv_t4_g16(S->w1, h1, tab, FF);
        mv_t4_g16(S->w3, h3, tab, FF);
        PT(3);
        scale_t f1 = make_scale(bf_shift(bf_mul(sc[4], sx), 10));
        uint32_t mu = silu_pass(h1, h3, u_tmp, m->sigm, &f1);
        PT(7);
        bf sg = bf_shift(bf_mul(bf_mul(quant8(u_tmp, xq, FF, mu), sc[6]), sx), -10);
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
        add_scaled(x, ao, &f2);
        PT(7);
    }

    /* classifier: int4 embedding in bit planes */
    if (logit) {
        bf sx = rmsnorm_q8(x, m->g_fin, xq);
        PT(1);
        tab7(xq, tab, G7C);
        {   /* page 9: input 63 times its nibble; + 8064 undoes the offset of tab7 (9 * 896 * (8 - 4 - 2 - 1)) */
            int16_t *t = tab + G7C * 128, v = 8064;
            for (i = 0; i < 8; i++) { t[i] = v; t[i + 8] = (int16_t)(v - 8 * xq[63]); v = (int16_t)(v + xq[63]); }
        }
        PT(8);
        /* logit Q8 = s * m_j * 2^exp * s_x * 256 = (s >> 1) * t_j * 2^(e + 15), t_j = m_j * fl.m >> 15 */
        bf fl = bf_mul(sx, bf_from(1, m->emb_exp + 1 + 8));
        scale_t ft;
        ft.m = fl.m;
        ft.sh = (int16_t)(-(fl.e + 15));
        if (ft.sh < 1) ft.sh = 1;
        if (ft.sh > 30) ft.sh = 30;
        ft.rnd = 1L << (ft.sh - 1);
        classify(m->emb, m->emb_sc, logit, tab, &ft);
        PT(9);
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

/* the logits become the weights (uint16) in place: exp((l - lmax) / T), 0 beyond 11.1 nats */
int engine_sample(const model_t *m, int16_t *logit, uint32_t *state)
{
    int j, arg = 0;
    int16_t lmax = logit[0];
    for (j = 1; j < NV; j++) if (logit[j] > lmax) { lmax = logit[j]; arg = j; }
    if (m->inv_temp <= 0) return arg;
    uint32_t sum = 0;
    /* from n = 710 (1/64 nat) on the weight is 0: first distance from the maximum where that happens */
    uint16_t far = divu16(710UL * 1024 + (uint16_t)m->inv_temp - 1, (uint16_t)m->inv_temp);
    int16_t *q = logit;
    for (j = NV; j--; q++) {
        uint16_t d = (uint16_t)(lmax - *q), p = 0;
        if (d < far) {
            uint16_t n = (uint16_t)(mulu16(d, (uint16_t)m->inv_temp) >> 10);
            p = (uint16_t)(mulu16(m->expa[n >> 6], m->expb[n & 63]) >> 16);
            sum += p;
        }
        *q = (int16_t)p;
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
            if (prev == BOS && len && p[0] == ' ') { p++; len--; }
            emit(p, len);
        }
        engine_step(m, tok, pos, pos + 1 < m->n_prompt ? 0 : logit);     /* the prompt needs no logits */
        P0();
        int next = pos + 1 < m->n_prompt ? m->prompt[pos + 1] : engine_sample(m, logit, &state);
        PT(11);
        if (step) step(pos, next);
        prev = tok;
        tok = next;
        if (tok == BOS) return pos + 1;          /* BOS: the story is over */
        if (tok == m->stop && pos + 1 >= m->n_prompt) { pos++; break; }
    }
    p = engine_piece(m, tok, &len);
    emit(p, len);
    return pos;
}
