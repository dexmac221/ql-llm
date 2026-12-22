# QL-LLM — a Transformer on a stock Sinclair QL

A small llama2-style language model with **ternary weights** {-1, 0, +1}, trained on TinyStories, that writes
stories on an **unexpanded Sinclair QL** (Motorola 68008 at 7.5 MHz, 8-bit data bus, 128 KB of RAM, no
expansions). The engine uses integer arithmetic only and is **bit-exact** against a C reference on the PC:
the story printed by the QL must have the same md5 as the one printed by the PC.

Author: dexmac ([github.com/dexmac221](https://github.com/dexmac221)).

Idea, hardware and tests on the real QL by dexmac; the code was written by Claude Code.

Development log: [`LOG.md`](LOG.md).
All measurements and their provenance: [`measurements/RESULTS.md`](measurements/RESULTS.md).

## Status (22 Dec 2026)

- **22 Dec: the reference story runs on the real QL: 128 steps in 199.2 s, 1.56 s per token, crc 1292376746 = the PC's text.**
  sQLux had given 199.3 s.
- **22 Dec: you can type the beginning of the story, or a question** (see "Typing a prompt"). In sQLux a question
  takes ~43 s; not confirmed on the real QL yet.
- **21 Dec, evening: 1.56 s per token in sQLux instead of 2.90**, with the same text (`measurements/RESULTS.md`,
  "Faster engine").
- **Works bit-exact in the sQLux emulator** (68008 timing and ZX8301 video contention emulated): the story has
  md5 `beaa75e0369032242b273f00ae2154c9` on the PC and in sQLux (from a host folder and from an emulated
  microdrive).
- Every number below is labelled **QL** (real machine), **sQLux** (emulator at `--speed 1` with contention: an
  estimate, not an official measurement) or **PC**.

| what | value | where |
|---|---|---|
| ROM, RAM top | JS, 262,144 (= 128 KB) | QL |
| free memory (`SV_BASIC − SV_FREE`) | **87,040 B** (sQLux Minerva 1.98: 88,064) | QL |
| calibration loop (256,000 int16 adds, 8 bus bytes per add) | **124 frames on the QL = 124 in sQLux** (64 without contention) | QL / sQLux |
| vDrive QL read speed | FS.LOAD **7.1 KB/s**, 4 KB blocks **1.2 KB/s** (sQLux: 7.4 and 1.0) | QL |
| model B3 | dim 64, 4 layers, 4 heads (MQA, kv 16), FFN 192, vocab 512 (the 228 tokens it can choose are stored), context 128; 188,416 ternary weights + int4 embedding | PC |
| model file / QL binary | 58,740 B / `qlllm_bin` 75,180 B, `RESPR(76300)`: 10.7 KB left on the real QL | PC |
| validation loss (128 seq. × 128) | ternary weights with float activations 1.7758 · integer engine **1.7762** (Karpathy's 260K float model: 1.297) | PC |
| 128 steps | **199.2 s = 1.56 s/step** on the QL (one run) · sQLux: 199.3 s (first ~1.1 s, last ~2 s) | QL / sQLux |

The model did **not** pass the gate fixed before training (ternary within 0.25 of its float twin: the best
gap was 0.370, see [`model/GATE.md`](model/GATE.md)). The author chose B3 anyway; at temperature 0.6 its stories are
mostly made of real words, while the meaning drifts from sentence to sentence.

### Memory map on the QL

The 32 KB screen at $20000 is part of the 128 KB. The story scrolls in the top 6 text lines; the attention KV
cache (16 KB, int8) and the kernel tables (6 KB) live in the rest of the screen memory, so the cache is
visible as coloured bands filling up while the model runs. Weights are packed 4 trits per byte (2.0 bits per
weight); the classifier uses the int4 embedding as bit planes.

Candidates considered before the engine was written (`measurements/memory_budget.py`, margins against the
87,040 B measured on the QL):

| | weights | where | RAM total | margin |
|---|---|---|---|---|
| Karpathy 260K shape, 2 bit | 230K | RAM | 151 KB | does not fit |
| **B3** dim 64, 4 layers, MQA, 2 bit | 188K | RAM + KV cache on screen | 86 KB | +816 B (estimate; the real engine needed the fixes in `LOG.md`) |
| **E** dim 64, 4 layers, MQA, 1.6 bit, context 64 | 164K | RAM | 78 KB | +9,328 B |
| **D** ternary.c64 688K | 688K | **storage, re-read every token** (232 KB) | 66 KB | +21,488 B, but ~33 s/token of reading at 7.1 KB/s |

## Repository layout

```
README.md             this file
LOG.md                dated development log
QL_INSTRUCTIONS.md    commands to type on a real QL with a vDrive QL
model/                training: copy of llama2.c with ternary quantization-aware training (llama2c/),
                      gate configs (config/), gate scripts (run_gate*.sh), prepare_data.py, GATE.md,
                      runs/20261220/ (training logs; checkpoints not included)
reference/            the integer engine in C shared by PC and QL (engine.c, engine.h, prompt.c, kernels_c.c),
                      the PC driver (pc.c), export_ql.py (checkpoint -> model file), sim_quant.py, stats.py
qdos/                 QL side: crt0.S, libmini.S, qdos.c/.h, ql.ld, reloc.py, qlllm.c (the program),
                      gen_kernels.py and kernels_hand.S (68008 assembly kernels), benches, ql_test.c, hello.c, Makefile, KERNELS.md
emulator/             sQLux helpers: run.sh (headless runs), screen_png.py (QL screen -> PNG), respr.py
sd/                   ready QL files, microdrive cartridge images for the vDrive QL, make_mdv.py
measurements/         RESULTS.md, memory budget scripts, screenshots, raw outputs, profiles/
notes/                PRIOR_WORK.md (who did what before), TOOLS.md (toolchain and emulator choices)
tools/                env.sh (PATH for the local m68k toolchain and Python venv; the tools are not in the repo)
```

Not in the repository: third-party downloads (sQLux sources, toolchain packages, TinyStories), training data
and checkpoints, build products.

## Building

### Toolchain

GCC 13.3 for m68k from the Ubuntu 24.04 packages (`binutils-m68k-linux-gnu`, `gcc-13-m68k-linux-gnu`,
`cpp-13-m68k-linux-gnu`, `gcc-13-m68k-linux-gnu-base`, `libgcc-13-dev-m68k-cross`). Either install them, or
fetch them with `apt-get download` and unpack each with `dpkg-deb -x <pkg>.deb tools/m68k/` (no root needed).
A Python venv in `tools/venv/` with numpy (plus torch and sentencepiece for training and export). Then:

```sh
. tools/env.sh
```

The packaged libgcc is 68020-only, so `qdos/libmini.S` replaces it; the build also runs `qdos/check_align.py`
to reject odd-address word/long accesses. Details in [`notes/TOOLS.md`](notes/TOOLS.md).

### 1. Train (GPU)

`model/llama2c/` is Karpathy's llama2.c (commit 350e04f) plus `quantize.py` (ternary absmean weights with a
straight-through estimator, int4 embedding per row), a memory-bounded pretokenizer (`QL_LLM_PROCS`
processes) and a `--schedule=bitnet2` option. `model/run_gate.sh` does everything for the gate: TinyStories
download, 512-token SentencePiece vocabulary, pretokenization, then the four runs of `model/config/` (20,000
steps × 16,384 tokens each). B3 is `config/gate_b3_tern.py`; one run took ~3 minutes on an RTX 3060
(6.3 ms/step).

### 2. Export the model

The trained B3 model is included in `model/b3/`: `ckpt.pt` (PyTorch checkpoint of `config/gate_b3_tern.py`),
`tok512.model`/`tok512.vocab` (tokenizer), and the exported files `b3_be.bin`, `b3_le.bin`, `b3_val.bin`. To skip
training and export, copy the three `b3_*.bin` files to `reference/build/`. To re-export:

```sh
python3 reference/export_ql.py model/runs/20261220/out/gate_b3_tern/ckpt.pt \
    model/llama2c/data/tok512.vocab model/llama2c/data/tok512/data00.bin reference/build/b3 \
    --prompt 1,403,407,261,378 --temp 0.6 --seed 42
```

Writes `reference/build/b3_be.bin` (big-endian, for the 68008), `b3_le.bin` (PC) and `b3_val.bin` (128
validation sequences). The prompt tokens are BOS + "Once upon a time".

### 3. PC reference

```sh
cc -O2 -o reference/build/pc reference/pc.c reference/engine.c reference/prompt.c reference/kernels_c.c -lm
reference/build/pc reference/build/b3_le.bin generate | md5sum     # beaa75e0369032242b273f00ae2154c9
reference/build/pc reference/build/b3_le.bin val reference/build/b3_val.bin    # loss 1.7762
```

### 4. QL binary

```sh
make -C qdos build/qlllm.bin       # engine + assembly kernels + model (MODEL_FILE=../reference/build/b3_be.bin)
python3 emulator/respr.py qdos/build/qlllm.bin    # bytes to reserve with RESPR
```

`make -C qdos` alone builds `hello.bin`, `ql_test.bin` and `bench.bin`. Other targets: `build/qlllm_c.bin`
(C kernels, slow, for checking bits), `build/qlllm_p.bin` (per-section profile, `PROFILE_STEPS` steps),
`build/bench_t4.bin` (assembly kernels against C). The binary is a raw relocatable image loaded with
`RESPR` + `LBYTES` + `CALL`; no QDOS executable header.

### 5. Emulator

Build sQLux ([SinclairQL/sQLux](https://github.com/SinclairQL/sQLux), tested at commit `eca8b7c`, needs CMake
≥ 3.30) into `emulator/sqlux-build/`. `emulator/run.sh` runs it without a window on a stock 128 KB QL, with
`emulator/win1/` as `WIN1_`; set `ROMDIR` to the sQLux `roms/` folder (Minerva 1.98).

```sh
cp qdos/build/qlllm.bin emulator/win1/
emulator/run.sh 'MODE 4:a=RESPR(76300):LBYTES win1_qlllm_bin,a:CALL a,9:emu_exit' 900 --speed 1 --fast_startup 1
md5sum emulator/win1/story_txt                   # same md5 as the PC
```

`CALL a,N` writes the story and per-step times to `mdvN_` (`CALL a,9`: `win1_`, `CALL a,0`: no files).
To grab the screen: `SBYTES win1_screen_scr,131072,32768`, then
`python3 emulator/screen_png.py emulator/win1/screen_scr screen.png 4`.

### 6. Cartridge for the vDrive QL

```sh
python3 sd/make_mdv.py sd/QLLLM_ENGINE.MDV QLLLM sd/boot qdos/build/qlllm.bin=qlllm_bin qdos/build/ql_test.bin=ql_test_bin
python3 sd/make_mdv.py --read sd/QLLLM_ENGINE.MDV       # list and check
```

`make_mdv.py` writes the `.mdv` format used by the vDrive QL (255 sectors of 686 bytes, QDOS-style allocation
with interleave 13); QDOS reads it in sQLux, which emulates the microdrive bit by bit.

## Running on a real QL

With a vDrive QL: copy the `.mdv` to the SD card and add it to `VDRIVEQL.CFG`. With the vDrive plugged
directly into the QL the first vDrive is `mdv3_`; on the author's card the cartridge is the second one, `mdv4_`
(`DIR mdvN_` shows the medium name `QLLLM`). Right after power-on:

```
LRUN mdv4_boot
```

Loading takes ~11 s, then the program asks for a text. ENTER alone gives the reference story: 128 steps, ~3 min 20 s
(1.56 s per step, measured on the QL). Full instructions, expected screen and checks: [`QL_INSTRUCTIONS.md`](QL_INSTRUCTIONS.md).

### Typing a prompt

- **The beginning of a story** (up to 60 characters): the model goes on from there.
- **A question** (the text ends with `?`): the program puts it in a scene, `Lily asked her mom, "..." Her mom said, "`,
  and the model writes what the mother says, until the quotation mark closes (temperature 0.4 instead of 0.6).

What to expect: the model has 188K ternary weights and has only read children's stories. It answers in the right
form, not with the right content ("Where is the cat?" → "Yes, you can go home,"). The prompt is shown in green, what the
model writes in white. The same text always gives the same answer, and the PC gives it too:

```sh
reference/build/pc reference/build/b3_le.bin ask "Where is the cat?"
```

The tokenizer (`reference/prompt.c`) runs on the QL and gives the same tokens as SentencePiece (185,533 texts compared).

## Not yet

- On the real QL: more than one timed run and the per-step times. Typed questions are checked in sQLux only: the one
  attempt on the QL gave an unexpected crc, probably a typing difference, not verified (`measurements/RESULTS.md`).
- Model quality below the pre-registered gate (ternary vs float gap 0.37, allowed 0.25).
- Tested in sQLux only with Minerva 1.98 (the real QL has JS).
- Prior work: no Transformer on the QL found so far, but the QL forums have not been searched by hand yet
  (see [`notes/PRIOR_WORK.md`](notes/PRIOR_WORK.md)), so no "first" claim.

## Credits and prior work

- [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT): training code and model
  architecture; the modified copy in `model/llama2c/` keeps its `LICENSE`.
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li
  (CDLA-Sharing-1.0): training data. Only the 128 tokenized validation sequences in `model/b3/b3_val.bin`
  are included here; the B3 model in `model/b3/` and `sd/` was trained on it.
- [ternary.c64](https://github.com/demartinogiuseppe/ternary.c64) by Giuseppe De Martino (MIT): a ternary llama2
  on the Commodore 64; the reference for ternary training on retro hardware and for the pre-registered gate.
- BitNet b1.58 ([arXiv 2402.17764](https://arxiv.org/abs/2402.17764); 2B4T technical report,
  [arXiv 2504.12285](https://arxiv.org/abs/2504.12285)):
  absmean ternary quantization and the two-phase learning-rate schedule.
- [sQLux](https://github.com/SinclairQL/sQLux): the QL emulator used for development, with 68008 timing and
  ZX8301 contention.
- vDriveQL: the microdrive emulator on the real QL; its manual gave the cartridge numbering.
- Other small models on old hardware: [`notes/PRIOR_WORK.md`](notes/PRIOR_WORK.md).

## License

MIT, see [`LICENSE`](LICENSE). `model/llama2c/` keeps the MIT license of llama2.c.
