#!/usr/bin/env python3
"""export_ql.py - from the B3 checkpoint to the model file for the QL (and for the PC reference).

Writes two files with the same content: <base>_be.bin (big-endian, for the 68008) and <base>_le.bin (PC).
Format (engine.h mirrors it, version 2; token numbers are positions in KEEP):
    "QLLM", u16 version, u16 n_sections, u32 offset[n_sections] (from the start of the file)
    sections: 0 PROMPT  u16 n, u16 token[n]
              1 PHASE   u32[8]   RoPE: turns per position in Q24
              2 SINE    i16[66]  quarter wave, 65 entries Q15 (+1 padding)
              3 EXPA    u16[18]  exp(-k), k = 0..16, Q16 (+1)
              4 EXPB    u16[64]  exp(-j/64), j = 0..63, Q16
              5 SIGM    i16[130] sigmoid on [-8, 8] in steps of 1/8, 129 entries Q15 (+1)
              6 PARAM   u32 seed, i16 inv_temp (Q8), i16 common exponent of the embedding scales
              7 GFIN    i16[64]  final norm gains, Q14
              8 EMB     u8[228*37]  int4 embedding: per row planes 3,2,1,0 x 9 groups of 7 (masks x2), then
                        2 * nibble of input 63
              9 EMBSC   i16[229] scale per row (mantissa; value = m * 2^common exponent), 0 at the end
             10 VOCAB   per token: u8 length + bytes (already decoded: real spaces, raw bytes)
             11+l LAYER l: see LAYER below
Ternary weights "t4": 4 trits per byte, u_i = t_i + 1: lo = u_0 + 3 u_1, hi = u_2 + 3 u_3, byte = 2 (10 hi + lo).
KEEP: of the 512 tokens, 284 appear fewer than 1,000 times in the 1.85 billion training tokens (3.6 per million
in all: raw bytes, rare symbols) and get weight 0 at every sampling step of the validation set. They are left out:
same text, 13 KB less and less than half the classifier.
Scales "bf": i16 m, i16 e, value = m * 2^e, m in [16384, 32767].

Usage: python3 export_ql.py ckpt.pt data/tok512.vocab val.bin out_base --prompt 1,403,... [--temp 0.6] [--seed 42]
"""
import sys, os, math, struct, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import load_model          # also puts ../model/llama2c on sys.path
from sim_quant import forward_sim
import quantize

D, NL, NH, HD, KVD, FF, NV, SEQ = 64, 4, 4, 16, 16, 192, 512, 128
G64, G96, G7C = 16, 24, 9
KEEP = [1, 13] + list(range(259, 485))          # BOS, newline, the pieces up to 'é'
LAYER = [("GATT", 128), ("GFFN", 128), ("SC", 36), ("WQ", D * G64), ("WK", KVD * G64), ("WV", KVD * G64),
          ("WO", D * G64), ("W1", FF * G64), ("W3", FF * G64), ("W2A", D * G96), ("W2B", D * G96)]


def bf(v):
    assert v > 0
    e = math.floor(math.log2(v)) - 14
    m = round(v / 2.0 ** e)
    if m >= 32768:
        m //= 2; e += 1
    assert 16384 <= m <= 32767, (v, m, e)
    return m, e


def t4(q):
    """q: (rows, inputs) in {-1,0,1} -> bytes (rows x inputs/4)"""
    r, n = q.shape
    assert n % 4 == 0
    t = (q + 1).astype(np.int64).reshape(r, n // 4, 4)
    b = t[:, :, 0] + 3 * t[:, :, 1] + 10 * (t[:, :, 2] + 3 * t[:, :, 3])
    return (2 * b).astype(np.uint8).tobytes()


def planes(q4):
    """q4: (rows, 64) integers in [-8, 7] -> per row 4 x 9 masks (x2), planes 3 to 0, then 2 * nibble of input 63"""
    u = (q4.astype(np.int64) & 15)
    out = bytearray()
    for r in range(u.shape[0]):
        for p in (3, 2, 1, 0):
            for g in range(G7C):
                m = 0
                for k in range(7):
                    if (u[r, 7 * g + k] >> p) & 1:
                        m |= 1 << k
                out.append(m << 1)
        out.append(2 * int(u[r, 63]))
    return bytes(out)


def vocab(path):
    pieces = []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")[0]
        if p.startswith("<0x") and p.endswith(">") and len(p) == 6:
            b = bytes([int(p[3:5], 16)])
        elif p in ("<unk>", "<s>", "</s>"):
            b = b""
        else:
            b = p.replace("\u2581", " ").encode("utf-8")
        pieces.append(b)
    assert len(pieces) == NV, len(pieces)
    out = bytearray()
    for b in (pieces[t] for t in KEEP):
        assert len(b) < 256
        out.append(len(b)); out += b
    return bytes(out)


def calibrate_kv(m, data, n=64):
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(data) - SEQ - 1, n)
    X = torch.tensor(np.stack([data[i:i + SEQ] for i in idx]).astype(np.int64))
    coll = {}
    forward_sim(m, X, a_in=0, a_g=0, kv=None, a_q=0, collect=coll)
    sc = {}
    for li, l in coll.items():
        kk = torch.cat([x[0] for x in l]); vv = torch.cat([x[1] for x in l])
        sc[li] = (torch.quantile(kk[:500000], 0.9999).item() / 127, torch.quantile(vv[:500000], 0.9999).item() / 127)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("vocab"); ap.add_argument("val"); ap.add_argument("out")
    ap.add_argument("--prompt", required=True, help="comma-separated tokens of the 512-entry tokenizer, BOS included")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sequences", type=int, default=128, help="validation sequences for the reference")
    a = ap.parse_args()

    m, args = load_model(a.ckpt)
    assert (args["dim"], args["n_layers"], args["n_heads"], args["n_kv_heads"], args["vocab_size"]) == (D, NL, NH, 1, NV)
    data = np.memmap(a.val, dtype=np.uint16, mode="r")
    kv = calibrate_kv(m, data)

    prompt = [KEEP.index(int(x)) for x in a.prompt.split(",")]
    sec = {}
    sec[0] = [("H", len(prompt))] + [("H", t) for t in prompt]
    sec[1] = [("I", round((1.0 / (10000.0 ** (2 * i / HD))) / (2 * math.pi) * 2 ** 24)) for i in range(HD // 2)]
    sec[2] = [("h", round(math.sin(math.pi / 2 * i / 64) * 32767)) for i in range(65)] + [("h", 0)]
    sec[3] = [("H", min(65535, round(math.exp(-k) * 65536))) for k in range(17)] + [("H", 0)]
    sec[4] = [("H", min(65535, round(math.exp(-j / 64) * 65536))) for j in range(64)]
    sec[5] = [("h", round(32767 / (1 + math.exp(-(-8 + i / 8))))) for i in range(129)] + [("h", 0)]
    E = m.tok_embeddings.weight.detach()
    q4, s4 = quantize.int_per_row(E, 4)
    q4 = q4.numpy().astype(np.int64); s4 = s4.numpy().reshape(-1).astype(np.float64)
    emb_exp = math.ceil(math.log2(s4.max() / 32767))
    msc = np.round(s4 / 2.0 ** emb_exp).astype(np.int64)
    assert msc.max() <= 32767 and msc.min() > 0
    sec[6] = [("I", a.seed), ("h", round(256 / a.temp)), ("h", emb_exp)]
    sec[7] = [("h", round(v * 16384)) for v in m.norm.weight.detach().tolist()]
    sec[8] = planes(q4[KEEP])
    sec[9] = [("h", int(v)) for v in msc[KEEP]] + [("h", 0)]
    sec[10] = vocab(a.vocab)
    report = []
    for li, L in enumerate(m.layers):
        at, ff = L.attention, L.feed_forward
        parts = {"GATT": [("h", round(v * 16384)) for v in L.attention_norm.weight.detach().tolist()],
                 "GFFN": [("h", round(v * 16384)) for v in L.ffn_norm.weight.detach().tolist()]}
        sc = []
        for name, lin in (("WQ", at.wq), ("WK", at.wk), ("WV", at.wv), ("WO", at.wo), ("W1", ff.w1), ("W2", ff.w2), ("W3", ff.w3)):
            q, s = quantize.ternarize(lin.weight.detach())
            q = q.numpy().astype(np.int64)
            sc.append(bf(s.item()))
            if name == "W2":
                parts["W2A"] = t4(q[:, :96]); parts["W2B"] = t4(q[:, 96:])
            else:
                parts[name] = t4(q)
        sc.append(bf(kv[li][0])); sc.append(bf(kv[li][1]))
        parts["SC"] = [x for mm, ee in sc for x in (("h", mm), ("h", ee))]
        report.append(sc)
        sec[11 + li] = parts

    for order, suff in ((">", "be"), ("<", "le")):
        def pack(items):
            if isinstance(items, (bytes, bytearray)):
                return bytes(items)
            return b"".join(struct.pack(order + f, v) for f, v in items)
        bodies = []
        for k in range(11 + NL):
            if k >= 11:
                c = b""
                for name, length in LAYER:
                    pz = pack(sec[k][name]); assert len(pz) == length, (name, len(pz), length); c += pz
            else:
                c = pack(sec[k])
            if len(c) % 4:
                c += b"\0" * (4 - len(c) % 4)
            bodies.append(c)
        n = len(bodies)
        pos = 8 + 4 * n
        head = b"QLLM" + struct.pack(order + "HH", 2, n)
        offsets = []
        for c in bodies:
            offsets.append(pos); pos += len(c)
        file_data = head + b"".join(struct.pack(order + "I", p) for p in offsets) + b"".join(bodies)
        open(f"{a.out}_{suff}.bin", "wb").write(file_data)
        print(f"{a.out}_{suff}.bin: {len(file_data):,} bytes, {n} sections")
    print("fixed KV scales:", {k: (round(x, 5), round(y, 5)) for k, (x, y) in kv.items()})
    print(f"embedding: exponent {emb_exp}, mantissas {msc.min()}..{msc.max()}")

    # validation sequences for the C reference, and the simulated loss to beat
    rng = np.random.default_rng(2)
    idx = rng.integers(0, len(data) - SEQ - 1, a.sequences)
    block = np.stack([data[i:i + SEQ + 1] for i in idx]).astype("<u2")
    new = np.full(NV, 65535, dtype=np.int64)
    new[KEEP] = np.arange(len(KEEP))
    assert (new[block] < 65535).all(), "a validation token is not in KEEP"
    new[block].astype("<u2").tofile(f"{a.out}_val.bin")
    X = torch.tensor(block[:, :SEQ].astype(np.int64)); Y = torch.tensor(block[:, 1:].astype(np.int64))
    with torch.no_grad():
        for name, kw in (("floating point", dict(a_in=0, a_g=0, kv=None, a_q=0)),
                         ("int8 + fixed-scale KV (simulated)", dict(kv="fixed", kv_scale=kv))):
            lo = forward_sim(m, X, **kw)
            print(f"{a.out}_val.bin ({a.sequences} x {SEQ}): {name}: loss "
                  f"{torch.nn.functional.cross_entropy(lo.reshape(-1, NV), Y.reshape(-1)).item():.4f}")


if __name__ == "__main__":
    main()
