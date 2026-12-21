#!/usr/bin/env python3
"""sim_quant.py - how much B3 degrades with the engine's integer activations (simulated quantization).
Usage: python3 sim_quant.py ckpt.pt val.bin [sequences]"""
import sys, math, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from stats import load_model
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model", "llama2c"))
from model import apply_rotary_emb

def qabs(x, bit):          # absmax per vector (last dimension), as in BitNet
    if not bit: return x
    m = (2 ** (bit - 1)) - 1
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / m
    return (x / s).round().clamp(-m, m) * s

def qfixed(x, scale, bit=8):  # fixed scale per layer
    m = (2 ** (bit - 1)) - 1
    return (x / scale).round().clamp(-m, m) * scale

@torch.no_grad()
def forward_sim(m, X, a_in=8, a_g=8, kv="token", a_q=8, kv_scale=None, collect=None):
    h = m.tok_embeddings(X)
    bsz, sl = X.shape
    mask = torch.full((sl, sl), float("-inf")).triu(1)
    for li, L in enumerate(m.layers):
        at = L.attention
        xb = qabs(L.attention_norm(h), a_in)
        q = at.wq(xb).view(bsz, sl, 4, 16); k = at.wk(xb).view(bsz, sl, 1, 16); v = at.wv(xb).view(bsz, sl, 1, 16)
        q, k = apply_rotary_emb(q, k, m.freqs_cos[:sl], m.freqs_sin[:sl])
        if collect is not None:
            collect.setdefault(li, []).append((k.abs().flatten(), v.abs().flatten()))
        q = qabs(q, a_q)
        if kv == "token":
            k = qabs(k, 8); v = qabs(v, 8)
        elif kv == "fixed":
            k = qfixed(k, kv_scale[li][0]); v = qfixed(v, kv_scale[li][1])
        q, k, v = q.transpose(1, 2), k.transpose(1, 2).expand(-1, 4, -1, -1), v.transpose(1, 2).expand(-1, 4, -1, -1)
        sc = torch.matmul(q, k.transpose(2, 3)) / 4.0
        o = torch.matmul(torch.softmax(sc + mask, -1), v).transpose(1, 2).reshape(bsz, sl, 64)
        h = h + at.wo(qabs(o, a_in))
        ff = L.feed_forward
        xb = qabs(L.ffn_norm(h), a_in)
        g = torch.nn.functional.silu(ff.w1(xb)) * ff.w3(xb)
        h = h + ff.w2(qabs(g, a_g))
    return m.output(qabs(m.norm(h), a_in))

def main():
    m, a = load_model(sys.argv[1])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    data = np.memmap(sys.argv[2], dtype=np.uint16, mode="r")
    T = 128
    rng = np.random.default_rng(2)
    idx = rng.integers(0, len(data) - T - 1, n)
    X = torch.tensor(np.stack([data[i:i + T] for i in idx]).astype(np.int64))
    Y = torch.tensor(np.stack([data[i + 1:i + 1 + T] for i in idx]).astype(np.int64))
    def loss(**kw):
        lo = forward_sim(m, X, **kw)
        return torch.nn.functional.cross_entropy(lo.reshape(-1, 512), Y.reshape(-1)).item()
    # fixed KV-cache scales: 99.99th percentile on another sample
    coll = {}
    idx2 = rng.integers(0, len(data) - T - 1, 64)
    X2 = torch.tensor(np.stack([data[i:i + T] for i in idx2]).astype(np.int64))
    forward_sim(m, X2, a_in=0, a_g=0, kv=None, a_q=0, collect=coll)
    ks = {}
    for li, l in coll.items():
        kk = torch.cat([x[0] for x in l]); vv = torch.cat([x[1] for x in l])
        ks[li] = (torch.quantile(kk[:500000], 0.9999).item() / 127, torch.quantile(vv[:500000], 0.9999).item() / 127)
    print("fixed KV scales (p99.99/127):", {k: (round(a, 4), round(b, 4)) for k, (a, b) in ks.items()})
    trials = [("floating point", dict(a_in=0, a_g=0, kv=None, a_q=0)),
              ("inputs int8, g int8, KV int8 per token, q int8", dict()),
              ("inputs int8, g int10", dict(a_g=10)),
              ("inputs int8, g int12", dict(a_g=12)),
              ("inputs int10, g int10", dict(a_in=10, a_g=10)),
              ("only g int8 (rest float)", dict(a_in=0, a_g=8, kv=None, a_q=0)),
              ("only inputs int8 (g float)", dict(a_in=8, a_g=0, kv=None, a_q=0)),
              ("only KV int8 per token", dict(a_in=0, a_g=0, kv="token", a_q=0)),
              ("only KV int8 fixed scale", dict(a_in=0, a_g=0, kv="fixed", a_q=0, kv_scale=ks)),
              ("int8, g int10, fixed KV", dict(a_g=10, kv="fixed", kv_scale=ks)),
              ]
    for name, kw in trials:
        print(f"{name:<48} loss {loss(**kw):.4f}")

if __name__ == "__main__":
    main()
