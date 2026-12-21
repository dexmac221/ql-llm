# Results — QL-LLM

Every number carries its provenance: **QL** (dexmac's real QL), **sQLux** (emulator, `--speed 1` with ZX8301
contention: an estimate, not an official measurement), **PC**. Official timings come only from the real QL.

## Memory

| what | value | where | date |
|---|---|---|---|
| total RAM (SV_RAMT) | 262,144 = $40000 → 128 KB | sQLux, Minerva 1.98 | 20 Dec |
| free area (SV_BASIC − SV_FREE) | **88,064 B** (86 KB) | sQLux, Minerva 1.98, no SD driver | 20 Dec |
| free area on dexmac's QL | **87,040 B** (85 KB), RAMT 262,144 | **QL**, JS ROM, vDrive connected, `PRINT PEEK_L(163856)-PEEK_L(163852)` | 20 Dec |

Budget of the candidate models: `python3 measurements/memory_budget.py` (summary in the README).

## 68008 speed (first calibration)

C test loop (`qdos/hello.c`): 256,000 int16 additions, gcc -O2 → `add.w (a0)+,d2 / cmpa.l #imm,a0 / bne.s`.

| | frames (50 Hz) | seconds | cycles per iteration | where |
|---|---|---|---|---|
| with ZX8301 contention | 215 | 4.30 | ~126 | sQLux `--speed 1` |
| without contention | 111 | 2.22 | ~65 | sQLux `--speed 1 --zx8301_contention 0` |
| `ql_test.c`: same calculation, 8-byte loop (`cmpa.l d0,a0`) | 156 | 3.12 | ~91 | sQLux, with contention |
| same | 82 | 1.64 | ~48 | sQLux, without contention |

**Contention doubles the times (×1.94 and ×1.90)**. The same calculation with 8 bytes of code per iteration
instead of 12 drops from 215 to 156 frames: **with contention every byte read from RAM costs ~11 cycles**,
instructions included. On the stock QL all RAM, code included, is on the video bus: the bytes that cross the
bus for each weight are the metric to minimize in the inner loop.
**Confirmed on the real QL (20 Dec, JS ROM)**: `ql_test` with `calibrate.S` (256,000 additions, 8 bytes on the
bus per addition, sum −17,408 correct) → **124 frames on the QL = 124 in sQLux with contention** (64 without
contention). sQLux's ZX8301 contention matches the real QL on this loop: kernel timings measured in sQLux are
good for design (the official numbers remain those of the QL).

32-bit arithmetic of `libmini.S` (signed mul/div/mod, udiv with divisor > 16 bits): identical to the PC.

## Storage speed (vDrive QL)

| | FS.LOAD (whole file) | 4 KB blocks | where |
|---|---|---|---|
| vDrive QL | **7.1 KB/s** | **1.2 KB/s** | **QL**, `ql_test`, 0 bad bytes out of 32,768 |
| emulated microdrive | 7.4 KB/s | 1.0 KB/s | sQLux |

The vDrive runs at microdrive tape speed: plan D (ternary.c64's model re-read for every token, 238,592 B)
would spend ~33 s per token on reading alone.

## The ternary inner loop (sQLux, with contention) — 20 Dec

`qdos/bench.c` + `qdos/gen_kernels.py` (candidate 1 of `qdos/KERNELS.md`: bit planes, groups of 7 inputs,
partial-sum tables). Pseudo-random weights and inputs, result compared with a product in C:
**0 errors** in all tests. 50 iterations per measurement.

| test | frames | cycles |
|---|---|---|
| matvec 192×64 (w1, w3 of B3) | 110 | **26.8 per weight** |
| matvec 64×192 (w2) | 100 | **24.4 per weight** |
| tables for 10 groups, 16-bit sums | 59 | 177,000 per build |
| tables for 10 groups, two sums in a long (x + 128) | 30 | **90,000** |
| tables for 28 groups, 16 / 32 bit | 163 / 84 | 489,000 / **252,000** |

Per group of 7 weights: 12 bytes of code + 2 of masks + 4 of table = 18 bytes → ~200 cycles with contention,
in line with the ~11 cycles per byte measured before. Estimate for one B3 token (188,416 weights, 4 layers):
matrices ~4.9 M cycles + tables ~2.1 M = **~7 M cycles ≈ 0.93 s**, before classifier, attention and norms.

## Model

(to do: parameters, bytes, validation loss against Karpathy's 260K, 1.297)

## Text and md5

(to do)

## Seconds per token on the real QL

(to do: median over several runs)

## The complete B3 engine (20 Dec, evening) — sQLux with contention, waiting for the real QL

| what | value | where |
|---|---|---|
| model | B3: dim 64, 4 layers, 4 heads (MQA, kv 16), FFN 192, vocab 512, context 128; 188,416 ternary weights + int4 embedding | gate 1 |
| model file | 71,924 B (weights 4 trits/byte, bit-plane classifier, tables, vocabulary) | export_ql.py |
| `qlllm_bin` binary | 81,616 B, RESPR(83,600): ~3.4 KB left on dexmac's QL | qdos/ |
| on the screen | KV cache 16 KB + tables 6 KB below 7 lines of text | |
| validation loss (128 seq. x 128) | floating point 1.7758 · integer engine **1.7762** | PC |
| story (prompt "Once upon a time", T 0.6, seed 42) | md5 **beaa75e0369032242b273f00ae2154c9** on PC, sQLux (win1 and microdrive) | |
| 128 steps | **18,585 frames = 372 s = 2.90 s/step** (first 2.1 s, last 3.7 s) | sQLux `--speed 1` |

Per-section profiles in `measurements/profiles/`; the final screen in
`measurements/20261220_screen_story_sqlux.png`.
