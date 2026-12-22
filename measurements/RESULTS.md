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

## The reference story on the real QL (22 Dec) — **QL**

Read off the screen by dexmac at the end of the run (stock QL, JS ROM, vDrive QL, `LRUN mdv4_boot`, ENTER alone):

| what | QL | sQLux `--speed 1` | PC |
|---|---|---|---|
| steps | 128 | 128 | 128 |
| crc of the text | **1292376746** | 1292376746 | 1292376746 (md5 beaa75e0369032242b273f00ae2154c9) |
| seconds per step | **1.56** | 1.56 | |
| total | **199.2 s** (9,960-9,964 frames: the program truncates to 0.1 s) | 199.3 s (9,966 frames) | |

- **The text written by the real QL is identical to the PC's**, and the emulator's timing holds over a whole run:
  2 to 6 frames of difference out of 9,966 (less than 0.1%). 1.56 s per token = 0.64 tokens per second.
- One run. Still missing: a second run, the per-step times (`times_txt`), and whether the files were written on the
  cartridge.
- **Typed questions are not confirmed on the real QL.** One attempt ("Where is the cat?") gave a crc different from the
  expected 1689160379. The text was probably typed with a space before the question mark, which gives another answer on
  the PC too (crc 2089927020), but the crc shown by the QL was not written down, so this is not verified. Repeated in sQLux with
  the real boot file and the emulated keyboard, alone and right after the default story: with the space 2089927020 every
  time (3,456 frames = 69.1 s at `--speed 1`), without it 1689160379 (2,167 frames = 43.3 s), both as on the PC
  (`20261222_question_space_sqlux.png`).
- The model (parameters, bytes, loss) is in the B3 section below.

## The complete B3 engine (20 Dec, evening) — sQLux with contention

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

## Typed prompts and questions (22 Dec) — sQLux; not confirmed on the real QL (see above)

| what | value |
|---|---|
| tokenizer against SentencePiece | 185,533 texts (85,533 from TinyStories, 100,000 random), 0 different |
| 7 prompts (standard story, typed beginnings, questions) × 6 sessions, full speed | 42 texts out of 42 identical to the PC |
| "Where is the cat?" (37 steps, 25 prompt tokens), `--speed 1` | 2,167 frames = **43.3 s**, crc 1689160379 = PC |
| reference story, `--speed 1` | 9,966 frames = 199.3 s = 1.56 s/step, same md5 |
| binary, RESPR | 75,180 B, 76,300: 10,740 B left on the real QL |

- Typed on the emulated keyboard with the real boot file: `measurements/20261222_question_sqlux.png`.
- **A fault found and fixed**: with a second run started right after the first, 1 story in 3 came out different. The
  microdrive driver works from the 50 Hz interrupt after the file is closed; when a write failed it printed "bad or
  changed medium" on `#0`, over the kernel tables. The program now waits for the microdrive to stop before computing and
  before returning to SuperBASIC.
- **Correction to 21 Dec**: this version of sQLux does not emulate microdrive *writes*. The files "written" on `mdv1_` were
  read back from QDOS's buffers in RAM, not from the cartridge. The only proof of real writes is `risultati_txt`,
  written by the test program on the real QL on 20 Dec.

## Faster engine (21 Dec, evening) — sQLux with contention (confirmed on the real QL on 22 Dec, see above)

Same story (md5 beaa75e0369032242b273f00ae2154c9), same loss (1.7762). All logits of the 16,384 validation steps
are identical to the previous engine's for the tokens kept.

| what | before | now |
|---|---|---|
| 128 steps | 18,585 frames = 372 s = 2.90 s/step | **9,966 = 199.3 s = 1.56 s/step** (first ~1.1 s, last ~2 s) |
| model file | 71,924 B | **58,740 B** |
| RESPR | 83,600 | **74,200**: 12,840 B left on the real QL (87,040 free) |
| files on `mdv1_` with that memory (sQLux) | not created | created, md5 correct **when read back from RAM** (see 22 Dec) |

Profile without masking the interrupt (frames; first 40 steps for the comparison, then all 128):

| section | before, 40 | now*, 40 | now, 128 |
|---|---|---|---|
| embedding+RoPE | 43 | 10 | 51 |
| norms, quantization | 662 | 310 | 932 |
| t4 tables | 696 | 400 | 1,284 |
| t4 products | 1,097 | 1,092 | 3,433 |
| RoPE, KV, q | 223 | 133 | 374 |
| scores, softmax | 409 | 339 | 2,517 |
| sum of V | 341 | 206 | 1,220 |
| scales, SiLU | 456 | 274 | 766 |
| classifier with its tables and logits | 762 | 215 | 725 |
| sampling | 142 | 59 | 130 |
| **total** | **4,831** | **3,038** | **11,432** |

\* first version of the new kernels, before the last refinements.

Where the time went:
- **The 50 Hz interrupt of QDOS takes ~13% of the CPU**: 16,000 passes of the calibration loop take 39 s with it
  and 34 s with interrupts masked. The engine masks them while it computes and lets them in at every token.
  The time is taken from the ZX8302 seconds counter.
- **284 of the 512 tokens are never chosen**: fewer than 1,000 occurrences each in 1.85 billion training tokens
  (3.6 per million in all), sampling weight 0 in every validation step. They are not in the model file any more.
- Norms, quantization, SiLU, RoPE and softmax moved from C to assembly; tables written with `movem`.

End to end from the emulated cartridge (`LRUN`, 87,040 B free as on the real QL): 9,966 again, crc 1292376746 on
the screen, `story_txt` and `times_txt` read back from `mdv1_` with the right md5
(`measurements/20261221_fast_engine_sqlux.png`).

Checks: `bench_t4` compares every assembly kernel with its C twin on random data (0 errors; a rounding broken on
purpose gives 98); no odd-address access in a whole story, counted by an sQLux build that logs them.
