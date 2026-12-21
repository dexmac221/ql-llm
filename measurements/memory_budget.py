#!/usr/bin/env python3
"""memory_budget.py - does it fit in a stock QL? Explicit, parametric budget, to redo at every new measurement.

Measured (sQLux, Minerva 1.98 ROM, 128 KB, no SD driver, 20 Dec 2026):
    SV_BASIC - SV_FREE = 88,064 bytes free
To measure on the real QL (real ROM + SD driver):  PRINT PEEK_L(163856)-PEEK_L(163852)

Items marked ESTIMATE are estimates: replace them with measurements as soon as there are any.
"""

FREE_MEASURED = 87_040              # the real QL, JS ROM, vDrive (20 Dec); sQLux Minerva: 88_064
BASIC_RESERVE = 2_048               # ESTIMATE: SuperBASIC must be able to grow a little (the loader)
CODE = 8_192                        # ESTIMATE: C engine + assembly kernels (hello.bin = 1.6 KB)
SCREEN_REUSABLE = 16_384            # option: bottom half of the screen as KV cache (it shows!)


def budget(name, dim, layers, heads, kvdim, hidden, vocab, seq,
           weight_bits=2.0, emb="int8", kv_bytes=1, streaming=False, kv_on_screen=False):
    hdim = dim // heads
    per_layer = dim * dim + 2 * dim * kvdim + dim * dim + 3 * dim * hidden
    layer_weights = layers * per_layer
    b_layers = int(layer_weights * weight_bits / 8)
    b_emb = {"int8": vocab * dim + vocab * 2, "int4": vocab * dim // 2 + vocab * 2,   # + scale per row (int16)
             "ternary": vocab * dim // 4 + vocab * 2}[emb]
    kv = layers * seq * kvdim * 2 * kv_bytes
    tables = 512 + 512 + seq * (hdim // 2) * 2 * 2 + (2 * layers + 1) * dim * 2   # exp, silu, RoPE, RMSNorm
    activations = (6 * dim + 3 * hidden + seq) * 2 + vocab * 2                     # int16 vectors + logits
    vocabulary = 2_000                                                              # token strings
    sd_buffer = 8_192 if streaming else 0

    items = [("layer weights" + (" (from SD)" if streaming else ""), 0 if streaming else b_layers),
             ("embedding/classifier " + emb + (" (from SD)" if streaming else ""), 0 if streaming else b_emb),
             ("KV cache" + (" (on screen)" if kv_on_screen else ""), 0 if kv_on_screen else kv),
             ("tables", tables), ("activations", activations), ("vocabulary", vocabulary),
             ("SD read buffer", sd_buffer), ("code (ESTIMATE)", CODE), ("BASIC reserve (ESTIMATE)", BASIC_RESERVE)]
    total = sum(v for _, v in items)
    spare = FREE_MEASURED - total
    print(f"\n{name}")
    print(f"  dim {dim}, {layers} layers, {heads} heads, kv {kvdim}, hidden {hidden}, vocab {vocab}, seq {seq}")
    print(f"  ternary weights {layer_weights:,} ({weight_bits} bits) = {b_layers:,} B; embedding {vocab*dim:,} weights = {b_emb:,} B")
    if kv_on_screen:
        print(f"  KV cache {kv:,} B on screen ({'fits' if kv <= SCREEN_REUSABLE else 'does NOT fit'} in {SCREEN_REUSABLE:,})")
    if streaming:
        print(f"  read from SD at every token: {b_layers + b_emb:,} B")
    for n, v in items:
        if v:
            print(f"    {n:<40} {v:>7,} B")
    print(f"    {'TOTAL':<40} {total:>7,} B of {FREE_MEASURED:,}  spare {spare:+,}  "
          f"{'FITS' if spare >= 0 else 'DOES NOT FIT'}")
    return layer_weights


if __name__ == "__main__":
    # A) the shape of Karpathy's 260K (dim 64, 5 layers, GQA 8/4), ternary weights
    budget("A1) 260K shape, 2 bits, emb int8, KV int8, seq 128", 64, 5, 8, 32, 176, 512, 128)
    budget("A2) 260K shape, 1.6 bits, emb int4, KV int8, seq 64", 64, 5, 8, 32, 176, 512, 64,
           weight_bits=1.6, emb="int4")
    # B) designed to fit: a single KV head (MQA), 2-bit weights (simple decoding)
    budget("B1) dim 64, 4 layers, MQA kv 16, 2 bits, emb int4, KV int8, seq 128", 64, 4, 4, 16, 192, 512, 128,
           emb="int4")
    budget("B2) like B1 but 5 layers and KV cache on screen", 64, 5, 4, 16, 192, 512, 128,
           emb="int4", kv_on_screen=True)
    budget("B3) like B1 (4 layers) with the KV cache on the bottom half of the screen", 64, 4, 4, 16, 192, 512, 128,
           emb="int4", kv_on_screen=True)
    # E) the largest that fits in RAM without tricks: 1.6 bits (5 trits per byte), context 64
    budget("E) dim 64, 4 layers, MQA kv 16, hidden 160, 1.6 bits, emb int4, seq 64", 64, 4, 4, 16, 160, 512, 64,
           weight_bits=1.6, emb="int4")
    # C) dim 96: to see how much is missing
    budget("C) dim 96, 4 layers, MQA kv 16, 2 bits, emb int4", 96, 4, 6, 16, 256, 512, 128, emb="int4")
    # D) the ternary.c64 model (688K, MIT), weights read from SD at every token
    budget("D) ternary.c64 688K read from SD, KV int16, seq 128", 128, 4, 8, 16, 352, 512, 128,
           kv_bytes=2, streaming=True)
