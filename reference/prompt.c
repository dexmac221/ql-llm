/* prompt.c - typed text -> prompt tokens: the same C on the PC and on the QL.
   Same tokens as SentencePiece with tok512.model: spaces collapsed, one space in front, then the adjacent pair
   that makes the piece with the lowest number is joined, leftmost first, until no pair makes a piece.
   Characters the model never saw enough of (6 7 8 ( ) / ...) are not in the vocabulary: they are skipped. */
#include "engine.h"

#define NONE 255                                /* no piece: token numbers are below NV = 228 */

/* the piece a + b (b may be empty), NONE if it is not in the vocabulary */
static int find(const uint8_t *vocab, const uint8_t *a, const uint8_t *b)
{
    int la = a[0], n = la + b[0], t, i;
    const uint8_t *p = vocab;
    for (t = 0; t < NV; t++, p += 1 + p[0]) {
        if (p[0] != n) continue;
        for (i = 1; i <= la && p[i] == a[i]; i++) ;
        if (i <= la) continue;
        for (; i <= n && p[i] == b[i - la]; i++) ;
        if (i > n) return t;
    }
    return NONE;
}

int engine_encode(const model_t *m, const uint8_t *s, int len, uint16_t *tok)
{
    static const uint8_t *piece[MAXTEXT + 2];   /* where each token's piece is (its length byte) */
    static uint8_t pair[MAXTEXT + 2];           /* number of the piece made by tokens i, i+1 */
    static const uint8_t nothing[1] = {0};
    uint8_t c[2];
    int n = 0, i, k, space = 1;
    c[0] = 1;
    for (i = 0; i < len && n < MAXTEXT; i++) {
        if (s[i] == ' ') { space = 1; continue; }
        c[1] = s[i];
        k = find(m->vocab, c, nothing);
        if (k == NONE) continue;
        if (space) {
            c[1] = ' ';
            tok[n++] = (uint16_t)find(m->vocab, c, nothing);
            space = 0;
        }
        tok[n++] = (uint16_t)k;
    }
    for (i = 0; i < n; i++) piece[i] = engine_piece(m, tok[i], &k) - 1;
    for (i = 0; i + 1 < n; i++) pair[i] = (uint8_t)find(m->vocab, piece[i], piece[i + 1]);
    for (;;) {
        int best = NONE, at = 0;
        for (i = 0; i + 1 < n; i++) if (pair[i] < best) { best = pair[i]; at = i; }
        if (best == NONE) return n;
        tok[at] = (uint16_t)best;
        piece[at] = engine_piece(m, best, &k) - 1;
        n--;
        for (i = at + 1; i < n; i++) { tok[i] = tok[i + 1]; piece[i] = piece[i + 1]; pair[i] = pair[i + 1]; }
        if (at) pair[at - 1] = (uint8_t)find(m->vocab, piece[at - 1], piece[at]);
        if (at + 1 < n) pair[at] = (uint8_t)find(m->vocab, piece[at], piece[at + 1]);
    }
}

/* What the user typed becomes the prompt. Text ending in '?' is a question: Lily asks it and the story stops when
   her mom's answer closes its quotation mark. Anything else is the beginning of the story. Nothing typed: the
   prompt in the model file. */
void engine_ask(model_t *m, const uint8_t *typed, int len)
{
    static uint16_t tok[SEQ];
    static uint8_t text[MAXTEXT];
    static const char before[] = "Lily asked her mom, \"", after[] = "\" Her mom said, \"";
    const char *q;
    uint8_t *t = text;
    int i, n;
    while (len && typed[len - 1] == ' ') len--;
    while (len && typed[0] == ' ') { typed++; len--; }
    if (len > MAXTYPED) len = MAXTYPED;
    if (!len) return;
    int question = typed[len - 1] == '?';
    if (question) for (q = before; *q; ) *t++ = (uint8_t)*q++;
    for (i = 0; i < len; i++) *t++ = typed[i];
    if (typed[0] >= 'a' && typed[0] <= 'z') t[-len] = (uint8_t)(typed[0] - 32);     /* capital letter */
    if (question) for (q = after; *q; ) *t++ = (uint8_t)*q++;
    tok[0] = BOS;
    n = engine_encode(m, text, (int)(t - text), tok + 1);
    if (!n) return;
    m->prompt = tok;
    m->n_prompt = n + 1;
    if (question) {
        uint8_t quote[2] = {1, '"'};
        static const uint8_t nothing[1] = {0};
        m->stop = (int16_t)find(m->vocab, quote, nothing);
        m->inv_temp = ASK_INV_TEMP;
    }
}
