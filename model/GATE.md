# Model gate — written on 20 Dec 2026, BEFORE any training

As in ternary.c64: the criterion is fixed before seeing the numbers and is not changed afterwards.
(Proposed by Claude, to be confirmed with dexmac before launching the training runs.)

## Candidates (from the memory budget, `measurements/memory_budget.py`)

- **B3**: dim 64, 4 layers, 4 heads, one KV head (kv 16), FFN 192, vocab 512, context 128, 2-bit weights,
  int4 embedding, KV cache in the lower half of the screen. ~188K ternary weights.
- **E**: dim 64, 4 layers, kv 16, FFN 160, context 64, 1.6-bit weights (5 trits per byte), int4 embedding,
  everything in normal RAM. ~164K ternary weights.
- Float reference with the same architecture, and Karpathy's 260K (validation loss 1.297).

Same 512-entry tokenizer for all, same number of training tokens for all.

## Criterion

A candidate passes if:
1. the validation loss of the ternary model (with int4 embedding) is ≤ that of its float twin + 0.25, **and**
   ≤ 1.80;
2. at least 6 stories out of 10 (fixed seed, same start "Once upon a time") form meaningful sentences.

## Outcomes decided in advance

- B3 passes → go with B3 (more parameters, and the KV cache filling up on the screen shows in the video).
- Only E passes → go with E.
- Neither passes → plan D: ternary.c64's 688K (MIT, credited) read from storage at every token, if the
  storage is fast enough. The negative result on "everything in 128 KB" is written up anyway.

## Details fixed at 11:55 on 20 Dec, before seeing the results

- Training on a second PC with an RTX 3060 (the RTX 3080 Ti machine was unavailable). 20,000 steps × 16,384
  tokens = 328 M tokens per run (about 1/6 of the 1.87 billion pretokenized). Speed test: 6.3 ms per step.
- Validation loss: the last estimate from `train.py` (100 batches of shard 0) at step 20,000.
- Stories: `sample.py` with its default values (temperature 1.0, top_k 300, seed 1337), 10 samples,
  start "Once upon a time", length = model context (128 tokens for B3, 64 for E, start included).
- dexmac has not confirmed the criterion yet: he is shown numbers and stories, and the criterion written here.

## Outcome of gate 1 (20 Dec, 12:03) — NONE PASSES

| run | val float | val ternary | difference (max 0.25) | ≤ 1.80 | sensible stories |
|---|---|---|---|---|---|
| B3 (ctx 128) | 1.3852 | 1.7554 | 0.370 ✗ | ✓ | ternary ~0/10 (invented words from the 2nd sentence) |
| E (ctx 64) | 1.4733 | 1.8465 | 0.373 ✗ | ✗ | ternary ~1/10 |

Stories in `measurements/20261220_gate_stories_{b3,e}.txt`. By the rule written above the outcome is **plan D**.
The B3 float (1.385) is 0.09 from Karpathy's 260K (1.297) with a third of the tokens: the pipeline works.

**The odd fact**: the ternary runs stay at 1.9-2.0 for 18,000 steps and drop by 0.155 in the last 2,000, when
the learning rate goes from 8e-5 to 0. Weights start with standard deviation 0.02 and Adam moves them by ~lr
at every step: with lr 3e-3 that is 15% of their value, the ternary signs keep flipping and the model only
settles at the end. The gap might come from the recipe, not from the capacity.

## Gate 2 — fixed at 12:05 on 20 Dec, before launching it (exploratory)

- **Only the peak learning rate** changes: ternary at 1e-3 and 3e-4; float also at 1e-3, and the reference is
  **the best float** between 3e-3 and 1e-3 (so the comparison stays fair). Everything else the same.
- 6 runs, two at a time on the RTX 3060 (~16 min). For each candidate the ternary run with the best validation
  is taken (selection made on the same validation shard: to be stated when the number is reported).
- **Criterion unchanged** (≤ float + 0.25, ≤ 1.80, ≥ 6/10 stories). Stories with the same parameters as gate 1.
- Gate 1 stays negative and is reported as such. If gate 2 passes, the choice between the candidate and plan D
  is dexmac's.

## Gate 2 — partial outcome (12:12): a lower learning rate does NOT help

B3 ternary: 1.7857 with lr 1e-3, 1.8488 with 3e-4 (against 1.7554 with 3e-3). E behaves the same at mid-run.
The final drop of ~0.16 is there in every run: it is not the high lr "shaking" the weights. It is the effect
described for BitNet b1.58 (2B4T technical report, arXiv 2504.12285): ternary models improve suddenly when the
lr goes down, and their recipe has two phases.

Exploratory, outside the gate (temperature chosen after seeing the stories): B3 ternary at temperature 0.5
gives sentences made almost entirely of real words (`measurements/20261220_exploratory_b3_tern_t05.txt`).

## Gate 3 — fixed at 12:16 on 20 Dec, before launching it: BitNet b1.58's two-phase recipe

- `train.py --schedule=bitnet2`: warm-up of 1,000 steps up to 3e-3; phase 1 cosine from 3e-3 to 1.5e-3
  until halfway; at halfway **drop to 5e-4** and cosine to 0; **weight decay 0.1 in phase 1, 0 in phase 2**.
  My numbers, inspired by the report (which does not give exact values for models this small).
- Same 20,000 steps, same data. 4 runs: B3 and E, ternary and float with the same recipe.
  The float reference stays the best among all recipes tried.
- Criterion unchanged. **Last attempt without discussing it with dexmac**: if it does not pass, go to plan D
  or decide with him.

## Final outcome of the three gates (12:33) — NONE PASSES

| recipe | B3 float | B3 ternary | E float | E ternary |
|---|---|---|---|---|
| gate 1: cosine, lr 3e-3 | **1.3852** | **1.7554** | **1.4733** | **1.8465** |
| gate 2: cosine, lr 1e-3 | 1.4345 | 1.7857 | 1.5202 | 1.8650 |
| gate 2: cosine, lr 3e-4 | — | 1.8488 | — | 1.9340 |
| gate 3: BitNet two phases | 1.3901 | 1.7568 | 1.4772 | 1.8517 |

Best: B3 1.3852 / 1.7554 (gap 0.370), E 1.4733 / 1.8465 (0.373, and above 1.80). Allowed: 0.25.
The two-phase recipe changes nothing; the ~0.16 drop in the last 2,000 steps is always there, and only when
the lr goes towards 0. By the rule written at the start: **plan D**, or dexmac decides (the criterion was my
proposal, which he had not confirmed yet).

## Decision (20 Dec, evening)

After the real-QL measurements (vDrive at 7.1 KB/s, so plan D would cost ~33 s of reading per token), dexmac
chose **B3** (gate 1 ternary run, whole model in RAM, KV cache on the screen). See `LOG.md`.
