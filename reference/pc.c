/* pc.c - the reference on the PC: same arithmetic as the QL.
   pc model_le.bin generate [max_tokens]     -> the story on stdout (bytes identical to the QL's)
   pc model_le.bin ask "text"                -> the same after typing that text on the QL
   pc model_le.bin encode < lines            -> token numbers of each line
   pc model_le.bin val val.bin [sequences]   -> validation loss (teacher forcing)
   pc model_le.bin trace [max_tokens]        -> per step: position -> next token */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "engine.h"

static uint8_t *read_file(const char *p, long *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n);
    if (fread(b, 1, *n, f) != (size_t)*n) { perror(p); exit(1); }
    fclose(f);
    return b;
}

static int trace;
static void emit(const uint8_t *p, int len) { if (!trace) fwrite(p, 1, len, stdout); }
static void step(int pos, int token) { if (trace) printf("%3d -> %3d\n", pos, token); }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: pc model_le.bin generate|ask|encode|val|trace ...\n"); return 2; }
    long n;
    uint8_t *f = read_file(argv[1], &n);
    static int8_t kv[KV_BYTES];
    static int16_t tab[TAB_WORDS];
    static model_t m;
    static int16_t logit[NV];
    if (engine_open(&m, f, kv, tab)) { fprintf(stderr, "invalid model\n"); return 1; }

    if (!strcmp(argv[2], "generate") || !strcmp(argv[2], "trace")) {
        trace = !strcmp(argv[2], "trace");
        engine_story(&m, argc > 3 ? atoi(argv[3]) : SEQ, emit, step);
        if (!trace) putchar('\n');
        return 0;
    }
    if (!strcmp(argv[2], "ask") && argc > 3) {
        engine_ask(&m, (const uint8_t *)argv[3], (int)strlen(argv[3]));
        engine_story(&m, SEQ, emit, step);
        putchar('\n');
        return 0;
    }
    if (!strcmp(argv[2], "encode")) {
        static char line[1024];
        while (fgets(line, sizeof line, stdin)) {
            uint16_t t[SEQ];
            int i, k = engine_encode(&m, (const uint8_t *)line, (int)strcspn(line, "\n"), t);
            for (i = 0; i < k; i++) printf("%d ", t[i]);
            putchar('\n');
        }
        return 0;
    }
    if (!strcmp(argv[2], "val")) {
        long nv;
        uint16_t *v = (uint16_t *)read_file(argv[3], &nv);
        int nseq = (int)(nv / 2 / (SEQ + 1));
        if (argc > 4 && atoi(argv[4]) < nseq) nseq = atoi(argv[4]);
        double tot = 0;
        long count = 0;
        int s, pos, j;
        for (s = 0; s < nseq; s++) {
            uint16_t *q = v + (long)s * (SEQ + 1);
            for (pos = 0; pos < SEQ; pos++) {
                engine_step(&m, q[pos], pos, logit);
                double mx = -1e30, z = 0;
                for (j = 0; j < NV; j++) if (logit[j] > mx) mx = logit[j];
                for (j = 0; j < NV; j++) z += exp((logit[j] - mx) / 256.0);
                tot += -((logit[q[pos + 1]] - mx) / 256.0 - log(z));
                count++;
            }
        }
        printf("sequences %d x %d: loss %.4f\n", nseq, SEQ, tot / count);

        return 0;
    }
    fprintf(stderr, "unknown mode\n");
    return 2;
}
