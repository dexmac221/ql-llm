# The ternary kernel on the 68008 — design notes (20 Dec 2026, before the tests)

## The metric

Measured in sQLux (ZX8301 contention emulated): **~11 cycles per byte read from RAM**, instructions included
(215 → 156 frames going from 12 to 8 bytes per iteration). On the stock QL the code also sits in the contended
RAM, so the design counts **bytes on the bus per weight**: instructions + weights + tables + activations.
To be confirmed on the real QL with `ql_test`.

## Proposed arithmetic

- Input of every matrix-vector product quantized to **int8** with one scale per vector (as in BitNet b1.58).
- Sums of at most 192 int8 terms → |sum| ≤ 24,384: **16-bit accumulator**, no `add.l`.
- Tensor scale and input scale applied once per output (one `muls.w` per row, not per weight).
- The gate training does NOT quantize the activations. The final model will have to be retrained with
  simulated int8 activations (or at least checked on the bit-exact reference, as in ternary.c64).

## Candidates for the inner loop (to measure in sQLux, then on the QL)

1. **Partial-sum tables for masks of 7 weights** (bit planes). Each row has two masks per group of 7
   weights: the +1s and the −1s. The mask is stored already multiplied by 2, so the byte is directly the index
   into a table of 128 words. The table `T_g[m] = Σ x[k]` over the bits of `m` is built once per input vector
   (for 128 entries one addition each is enough). Per row and group:
   `move.b (a0)+,d1 / add.w 0(aT,d1.w),d0 / move.b (a0)+,d1 / sub.w 0(aT,d1.w),d0`
   i.e. about 18 bytes for 7 weights ≈ **2.6 B/weight → ~30 cycles/weight**. Memory: 2.29 bits per weight;
   tables 256 B per group (dim 64 → 10 groups = 2.5 KB; input 192 → 28 groups = 7 KB).
   Register d1 must always have its high byte at zero. It needs one address register per group or
   one `lea` per group (+4 B).
2. **Pairs with 9 sums** (as ternary.c64 on the 6502): 2 bits per weight, but decoding a byte into two
   indices costs instructions → probably more bytes per weight than candidate 1. To be measured anyway: it is
   the reference.
3. **5 trits per byte (1.6 bits)** with a table of 243 sums per group of 5 inputs: few weight bytes but
   large tables (486 B per group), expensive to build for the matrices with few rows (w2, wo).

The cost of building the tables is amortized over the rows that share the input:
wq+wk+wv (96 rows), w1+w3 (2 × FFN rows); worse for wo (64) and w2 (64 rows, FFN input).

## Other items not to forget
- Classifier: 512 × 64 int4×int8 products per token, i.e. 32K multiplications if done with `muls`. Better
  tables per group, or the embedding treated as 4-bit weights with the same bit-plane trick.
- Attention: with 128 positions and kv 16 they are small, but the q·k products are real multiplications
  (int8×int8): quarter-square with a table (as in ternary.c64: 908 → 81 cycles per MAC on the 6510).

## What was built (see `measurements/RESULTS.md`)
- Candidate 1 measured first (`gen_kernels.py`, `bench.c`): 26.8 cycles/weight (192×64), 24.4 (64×192).
- The engine uses **4 trits per byte** ("t4", 2.0 bits per weight, 81-entry tables): 21.9 cycles/weight
  (`bench_t4.c`); candidate 1 (groups of 7) is kept for the bit-plane classifier.
- 21 Dec: tables written a row at a time with `movem.l d1-d5,-(a1)` after one `add.l`/`sub.l` per register
  (two entries each): 105,000 → 64,900 cycles for 16 groups. The rows are 10 entries apart, so a weight byte is
  2 (10 hi + lo). Products: the offset sits in the table of group 0, rows unrolled by 4: 20.7 cycles/weight.
- Every kernel has a C twin in `reference/kernels_c.c`; `bench_t4.c` compares them all on random data.
