# Prior work — checked on 20 Dec 2026

Rule: before writing "first" in a post, this page must say "none found" **and** the QL forum must have been
checked by hand.

## On the Sinclair QL (68008, QDOS): none found, but the check is not complete

| where | how | outcome |
|---|---|---|
| web | 4 searches (transformer/llama2.c/TinyStories/LLM/neural + Sinclair QL/68008) | nothing on the QL |
| GitHub | `gh search repos`: "sinclair ql llm", "qdos transformer", "sinclair ql llama", "68008 neural", "qdos neural network", "sinclair ql gpt", "ql tinystories" | 0 results out of 7 |
| theqlforum.com | phpBB search (transformer, llm, llama, "neural network", chatgpt, tinystories) | **HTTP 403 to automated requests: NOT checked** |
| qlforum.co.uk | same searches | the name does not resolve since 20 Dec: NOT checked |

**To do by hand** (dexmac or a browser): forum search for `transformer`, `llm`, `llama`, `neural`,
`chatgpt`, `tinystories`. Then Dilwyn Jones's archive and the Sinclair groups on Facebook.

## The closest technical reference: ternary.c64 (code read on 20 Dec)

https://github.com/demartinogiuseppe/ternary.c64 — Giuseppe De Martino, **MIT**, commit `d0d6cec` of 5 Nov 2026.

- llama2 with ternary weights, **dim 128, 4 layers, 8 heads (hdim 16), a single KV head (kv 16), FFN 352,
  vocabulary 512**, context 128. 688,128 ternary weights (172 KB at 2 bits) + int8 embedding 512×128 (64 KB),
  shared with the classifier. Model file: 242 KB.
- Training: Karpathy's llama2.c + `bitpatch.py` (BitLinear, per-tensor scale on the **median**,
  straight-through estimator). Applied with `patch_train.py` to a clean clone of llama2.c.
- **The gate** (`GATE.txt`, decided before the results): ternary at dim 64 rejected (validation loss
  2.25 against 1.81 for float), dim 128 promoted (1.439).
  ⚠ Their float at dim 64 (1.81) is much worse than Karpathy's 260K (dim 64, 5 layers: **1.297**, from the
  llama2.c README): their training was shorter, so "ternary dim 64 does not work" must be re-measured with a
  full training before discarding it.
- Arithmetic: int16 Q5.10, activations quantized to int8, tables for SiLU/exp/1/sqrt/RoPE (4 KB),
  scales as (mantissa, shift). Ternary kernel: table of the 9 sums ±xa±xb, **21 cycles per weight on the 6510**.
  The table is built once per input vector (wq, wk, wv share the input).
- The bottleneck was attention (the compiler's 32×32 multiplications), not the ternary weights.
- Verification: 22 bit-exact checks against a C oracle on the PC. **Only in VICE**: on a real C64 it had not
  been tried yet as of November (README).
- 39.2 s per word at the start, 45.9 s at full context.

## Other prior work (for the context of the story)

| project | machine | what | source |
|---|---|---|---|
| bitnet-6502, Matt Beton, Jun 2026 | BBC Micro Model B, 6502, 32 KB | Mamba (no attention), ternary weights, dim 56, 27 characters, 13 KB of weights (~52K) + 9 KB of code; timings on real hardware not given | https://mattbeton.com/blog/bitnet-6502.html · https://github.com/MattBeton/BitNet6502 |
| llama2.c64, Maciej Witkowiak, 2025 | C64 + 2 MB REU | Karpathy's 260K | https://github.com/ytmytm/llama2.c64 |
| TINY 2.1 | Amiga 500, 68000 7 MHz | 0.2-0.4 letters/s, C + 68000 asm | https://agihunt.info/en/p/1a1e9554697721564c7aa639e3b |
| Z80-μLM (HarryR) | Z80, CP/M 64 KB | **not a transformer**: 2-bit MLP with trigram input; 40 KB .COM | https://github.com/HarryR/z80ai |
| transformer on a PDP-11/44 | PDP-11 | thread on the retrocomputing forum | https://retrocomputingforum.com/t/running-an-ai-transformer-on-a-pdp-11-44/5675 |
| llama2.c on DOS | 286/386 | the author named "a 286 or a 68000" as the next step | https://hackaday.com/2025/04/19/will-it-run-llama-2-now-dos-can/ |

Listed in the original brief, not re-checked on 20 Dec: Soul Player C64, UnoLM (Arduino Uno), ESP32-S3, Apple
Newton 2100, watches.
