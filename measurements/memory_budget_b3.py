#!/usr/bin/env python3
"""memory_budget_b3.py - the B3 budget with the engine's real formats, not with "2 bits per weight".

memory_budget.py counted the weights at 2.0 bits. The measured kernel (candidate 1, groups of 7) uses 2 bytes of
masks every 7 weights = 2.29 bits, and the bit-plane classifier uses 4 x 10 bytes per row (not 32).
Here the formats are the ones the engine really uses; estimates are marked.
"""
FREE = 87_040            # the real QL, JS ROM, 20 Dec
SCREEN = 32_768
TEXT_LINES = 70          # 7 text lines of 10 pixels at the top of the screen
DIM, LAYERS, KV, HIDDEN, VOCAB, SEQ = 64, 4, 16, 192, 512, 128
VOCAB_STRINGS = 1_354    # measured from tok512.model (bytes + 1 length per token)


def groups(n, g):
    return (n + g - 1) // g


def budget(name, format64, classif_bits=4, code=7_168, basic_reserve=1_024):
    rows64 = DIM + KV + KV + DIM + HIDDEN + HIDDEN        # wq wk wv wo w1 w3: input 64
    if format64 == "g7":
        b64 = rows64 * groups(DIM, 7) * 2
        tab64 = groups(DIM, 7) * 256
    elif format64 == "t4":                                # 4 trits per byte, 81-entry tables
        b64 = rows64 * groups(DIM, 4)
        tab64 = groups(DIM, 4) * 256
    b_w2 = DIM * groups(HIDDEN, 7) * 2                    # w2: input 192, groups of 7
    tab192 = groups(HIDDEN, 7) * 256
    weights = LAYERS * (b64 + b_w2)
    classif = VOCAB * classif_bits * groups(DIM, 7) + VOCAB * 2     # planes + scale per row
    kv = LAYERS * SEQ * KV * 2
    kernel_tables = max(tab64, tab192)
    small = (2 * LAYERS + 1) * DIM * 2 + 512 + 512 + 256 + LAYERS * DIM * 2   # norms, exp, sigmoid, RoPE, w2 corrections
    activations = 4 * DIM * 4 + 3 * HIDDEN * 2 + 7 * 28 * 2 + 4 * SEQ * 2 + VOCAB * 4  # estimate
    screen_data = SCREEN - TEXT_LINES * 128
    on_screen = kv + kernel_tables
    ram = [("layer weights", weights), ("embedding/classifier", classif), ("small tables", small),
           ("activations (estimate)", activations), ("vocabulary", VOCAB_STRINGS),
           ("code (ESTIMATE)", code), ("BASIC reserve (ESTIMATE)", basic_reserve)]
    tot = sum(v for _, v in ram)
    print(f"\n{name}")
    for n, v in ram:
        print(f"    {n:<28} {v:>7,} B")
    print(f"    {'TOTAL RAM':<28} {tot:>7,} B of {FREE:,}  spare {FREE - tot:+,}")
    print(f"    screen: KV cache {kv:,} + kernel tables {kernel_tables:,} = {on_screen:,} "
          f"of {screen_data:,} (text in {TEXT_LINES} pixel rows)  spare {screen_data - on_screen:+,}")


if __name__ == "__main__":
    budget("B3, groups of 7 everywhere (the measured kernel)", "g7")
    budget("B3, 4 trits per byte for the 64-wide inputs, groups of 7 for w2", "t4")
    budget("B3, as above with an int3 classifier (needs retraining)", "t4", classif_bits=3)
