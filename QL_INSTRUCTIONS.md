# Instructions for the real QL (vDrive QL)

## A. The model: story and questions (22 Dec)

Cartridge `QLLLM` built from `sd/QLLLM_ENGINE.MDV`: `boot`, `qlllm_bin` (75,180 bytes: engine + B3 model),
`ql_test_bin`, `test_dat`. After power-on (F1), without starting anything else:

```
LRUN mdv4_boot
```

- Loading takes ~11 s (75 KB at 7 KB/s). Then the program asks for a text:
  - **ENTER alone**: the reference story ("Once upon a time"), the one to measure;
  - **the beginning of a story**, in English, up to 60 characters: `The big dog`;
  - **a question**, ending with `?`: `Where is the cat?`. Lily asks it and her mom answers (~43 s in sQLux).
    No space before the `?`: with a space the text is different, and so are the answer and the crc.
- When it has finished it asks again. To leave: CTRL+SPACE. To go on after that: `GO TO 70`.
- The story scrolls in the top 6 lines; below them the attention cache fills the screen with coloured bands
  (that is the model's memory, not a fault), one dash per token. At the bottom the kernel tables flicker.
- It takes ~3 min 20 s (1.56 s per step on the QL, 22 Dec; in sQLux the first steps take ~1.1 s, the last ~2 s). At the end a green line:
  `[128 steps in ... s = ... s/step] crc 1292376746`. **That crc means the text is identical to the PC's.**
- While the model computes the keyboard is dead: the 50 Hz interrupt is masked, and let in once per token.
- After the green line the prompt comes back only when the microdrive has stopped.
- It writes `mdv4_story_txt` (md5 `beaa75e0369032242b273f00ae2154c9`) and `mdv4_times_txt` (total in 1/50 s, then
  the seconds elapsed after each step). Questions and typed stories go to `mdv4_asked_txt` and `mdv4_asked_times`,
  so they do not erase the measurement of the reference story.
- If "need RESPR(N)" appears, reset and change line 50 of the boot file.
- If the cartridge is not on `mdv4_`, change line 30 (`d=4`).

# Test on the real QL — 20 Dec 2026 (vDrive QL)

Purpose: find out the QL's ROM and free RAM, how much the video contention costs on the real QL (compared to
the emulator) and how fast the vDrive is. It takes about 5 minutes.

These steps use the **first test cartridge**, written on 20 Dec before the project was translated to English:
its files keep their original Italian names (`prova_ql_bin` = today's `qdos/ql_test.c`, `prova_dat` = test
data, `ciao_bin` = today's `qdos/hello.c`; the results file is `risultati_txt`).

## 1. The card (already prepared)

The vDrive's card holds a new cartridge, **`QLLLM.MDV`** (medium name `QLLLM`), with:

| file on the QL | bytes | md5 |
|---|---|---|
| `prova_ql_bin` | 4,080 | 7d7481ceadd9999301876dd3099a05e0 |
| `prova_dat` | 32,768 | 6583789e92246fde20583f344b203ded |
| `ciao_bin` | 1,640 | cf613d93618d873b03124cce6590202a |

A line was added to `VDRIVEQL.CFG` after the PACKMAN one, so QLLLM is the **second vDrive**: with the vDrive
plugged directly into the QL, PACKMAN is `mdv3_` and QLLLM is **`mdv4_`** (vDriveQL manual, ch. 2). With a
vMapQL the numbers change: `DIR` tells.
The card's original content is backed up (not in the repository). The cartridge was written by
`sd/make_mdv.py`, and QDOS reads it in sQLux, which emulates the microdrive bit by bit.

## 1b. Power-on and vDrive check (vDriveQL manual, ch. 1)

- With the QL off: vDrive in the microdrive connector on the right side of the QL, SD inserted, then power.
- vDrive LED: one amber flash (green with a vMapQL), then **off = all good**.
  Steady green = it does not see the SD. Steady amber = it rejects `VDRIVEQL.CFG` → restore the card from
  the backup.
- Start screen: F1 = monitor, F2 = TV.
- `DIR mdv3_` → medium `MD`: boot, Packman_code, Packman_doc. `DIR mdv4_` → medium `QLLLM`.
- Packman does not start with `LRUN mdv3_boot`, because its boot file reads from `mdv1_`. Start it like this:
  `a=RESPR(30000):MODE 8:LBYTES mdv3_Packman_code,a:CALL a+6870` (29,000 bytes: ~4 s if the vDrive runs at
  tape speed). Afterwards, **reset** before the test below.

## 2. On the QL, right after power-on (nothing else started, no vDrive toolkit)

```
PRINT VER$
PRINT PEEK_L(163872), PEEK_L(163856)-PEEK_L(163852)
DIR mdv4_
a=RESPR(44000):LBYTES mdv4_prova_ql_bin,a:CALL a,4
```

- If `DIR mdv4_` does not show QLLLM, try `DIR mdv3_` (then `mdv1_`): the right number goes in both
  `LBYTES mdvN_` and `CALL a,N`.
- If Toolkit II is present: also `PRINT FREE_MEM` (before RESPR).
- `RESPR` only works if no other job is running. To repeat the test: reset and start over.
- If the (Italian) message "RESPR troppo piccola: servono N byte" (RESPR too small: need N bytes) appears,
  repeat with `RESPR(N)`.

## 3. What is needed back

A photo of the screen, or the card itself: the program writes `risultati_txt` on the QLLLM cartridge and it
can be read on the PC. If possible, also time the "calcolo" (calculation) line by hand: it should take about
2.5 s.

Comparison with the emulator (sQLux, stock QL, Minerva 1.98, cartridge in `mdv1_`):

| line | sQLux | what it tells |
|---|---|---|
| `calcolo` (calculation) | **124 frames** (64 without contention) | if the QL gives ~124, the emulator's timings are good for design |
| free RAM (2nd value of PRINT) | **88,064** bytes | the memory budget of the model |
| `blocchi 4K` (4K blocks) | 1.0 KB/s | piecewise reading: a file's sectors are 13 apart on the tape |
| FS.LOAD | **7.4 KB/s** | loading a whole file, like LBYTES |

Does the vDrive emulate tape timing? If it gives ~7 KB/s yes, if much more no: that decides whether "plan D"
(model re-read for every word, 232 KB per token) costs ~30 s per word or less.

Outcome on the real QL (20 Dec): JS ROM, 262,144 = 128 KB, 87,040 B free, calculation 124 frames (= sQLux),
0 bad bytes out of 32,768, FS.LOAD 7.1 KB/s, 4K blocks 1.2 KB/s. See `measurements/RESULTS.md`.
