# Tools — chosen and tested on 20 Dec 2026

Everything local to the project, nothing installed system-wide (no sudo used).
Environment: `. tools/env.sh` (PATH and LD_LIBRARY_PATH for the m68k toolchain and the venv).

## Compiler: GCC 13.3 m68k (unpacked Ubuntu packages) — CHOSEN

- `apt-get download` of the Ubuntu 24.04 .debs (signed by the archive, ClamAV scan clean) into the local
  downloads folder, unpacked with `dpkg-deb -x` into `tools/m68k/`.
- `-m68000 -O2 -ffreestanding -nostdlib -fno-pic`: the generated code is pure 68000 (the assembler rejects
  68020 instructions).
- ⚠ **The packaged libgcc is for the 68020**: `__divsi3`, `__modsi3` and `__umodsi3` use `bsr.l` (68020).
  On the 68008 they would be illegal instructions. Replaced by `qdos/libmini.S` (32-bit mul/div, 68000 only),
  checked against the PC.
- ⚠ **Unaligned accesses**: Ubuntu's gcc, meant for the 68020 and later, merges byte stores into a
  `move.l` to an odd address (seen on 20 Dec: `move.l d2,-5(fp)` on a `char ver[5]`). On the 68008 that is
  an *address error*. **sQLux does not flag it**: it silently writes wrong data. `-mstrict-align` alone is not
  enough, `-fno-store-merging` is also needed. In addition `qdos/check_align.py` (in the Makefile) stops the
  build if the disassembly contains word/long accesses at known odd addresses.
- Why GCC: the **same C source** runs on the PC (reference) and on the QL. Bit-exactness comes by
  construction, and the assembly kernels are compared with the C they replace.

## Format and loading: raw relocatable binary, `RESPR` + `LBYTES` + `CALL`

- Linked at address 0 with `ld -q`. `qdos/reloc.py` appends the table of R_68K_32 relocations and fills in
  the header. `crt0.S` applies them at the load address (once) and clears the bss.
  It rejects 16/8-bit absolute relocations.
- **No QDOS executable file header**, which is easily lost on FAT/SD: `LBYTES` is enough, and it works with any
  SD interface. The price: `RESPR` must be called before any job runs.
- QDOS calls in `qdos/qdos.c`: IO.OPEN/CLOSE, IO.SSTRG/FSTRG, FS.LOAD, MT.RCLCK, and a 50 Hz counter hooked
  into the polled task list (MT.LPOLL/RPOLL) to time in frames.

## Emulator: sQLux (SinclairQL/sQLux, commit `eca8b7c` of 18 Dec 2026) — BUILT

- Sources in the local downloads folder, built in `emulator/sqlux-build/` (needs CMake ≥ 3.30:
  CMake 4.5.1 from pip in the `tools/venv` venv; the system has 3.28). SDL2 2.30 is already in the system.
- **Emulates 68008 timing** (8-bit bus, `--cpu_timing 68008`) and the **ZX8301 contention** on RAM
  (`--zx8301_contention 1`, calibrated on a real QL by Kilgus and Terdina's MiSTer core) at `--speed 1`.
  So the emulator's timings are a **serious estimate**. The official measurement remains the real QL.
- `--hw_trace 1` prints the 68008 cycles and the share lost to contention: useful for profiling.
- Mounts Linux folders as QDOS disks (`--device WIN1,folder,qdos-like`: `hello.bin` → `win1_hello_bin`)
  and also **QXL.WIN containers** (`qdos-fs`) and the old QL-SD's **BDI**: an image of the SD can be tested.
- `emu_exit` from BASIC closes the emulator: `emulator/run.sh` uses it for automatic runs without a window.
- ROMs shipped with sQLux: Minerva 1.98, TK2. **JS is missing** (available from Dilwyn Jones's site; dexmac's
  QL has JS).

## Rejected (for now)

- **xtc68** (cross C68, SinclairQL/xtc68, last commit 2018): it only builds as 32-bit (`-m32`) and the
  development PC lacks the 32-bit libraries (it would need `sudo apt install gcc-multilib`). Also the C68
  runtime is downloaded separately. To reconsider only if real QDOS jobs are needed.
- **vbcc**: no QL/QDOS target found.
- **vasm/vlink**: they support the QL through Free Pascal. We would need them only to write everything in
  assembly; for now the assembly parts go through `gcc`/`as`.
