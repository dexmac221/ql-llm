#!/usr/bin/env python3
"""stats.py - value ranges inside B3 (weights already quantized, activations in floating point).
Used to choose the engine's integer formats. Usage: python3 stats.py ckpt.pt val.bin [sequences]"""
import sys, math, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model", "llama2c"))
from model import Transformer, ModelArgs
import quantize

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["model_args"]; cfg = ck.get("config", {})
    m = Transformer(ModelArgs(**a))
    # checkpoints trained before the English rename store "ternario"/"emb_bit"
    quantize.apply(m, ternary=cfg.get("ternary", cfg.get("ternario", 0)),
                   emb_bits=cfg.get("emb_bits", cfg.get("emb_bit", 0)))
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    m.load_state_dict(sd); m.eval()
    return m, a

@torch.no_grad()
def main():
    m, a = load_model(sys.argv[1])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    data = np.memmap(sys.argv[2], dtype=np.uint16, mode="r")
    T = a["max_seq_len"]
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(data) - T - 1, n)
    X = torch.tensor(np.stack([data[i:i + T] for i in idx]).astype(np.int64))
    Y = torch.tensor(np.stack([data[i + 1:i + 1 + T] for i in idx]).astype(np.int64))
    st = {}
    def note(name, t):
        v = t.abs().flatten().float()
        s = st.setdefault(name, [0.0, [], []])
        s[0] = max(s[0], v.max().item()); s[1].append(torch.quantile(v[:100000], 0.999).item()); s[2].append(v.pow(2).mean().sqrt().item())
    h = m.tok_embeddings(X)
    for li, L in enumerate(m.layers):
        note(f"x{li}", h)
        xb = L.attention_norm(h); note(f"xb_att{li}", xb)
        at = L.attention
        bsz, sl, _ = xb.shape
        q = at.wq(xb).view(bsz, sl, at.n_local_heads, at.head_dim)
        k = at.wk(xb).view(bsz, sl, at.n_local_kv_heads, at.head_dim)
        v = at.wv(xb).view(bsz, sl, at.n_local_kv_heads, at.head_dim)
        from model import apply_rotary_emb, repeat_kv
        q, k = apply_rotary_emb(q, k, m.freqs_cos[:sl], m.freqs_sin[:sl])
        note(f"q{li}", q); note(f"k{li}", k); note(f"v{li}", v)
        k = repeat_kv(k, at.n_rep); v = repeat_kv(v, at.n_rep)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        sc = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(at.head_dim)
        mask = torch.full((sl, sl), float("-inf")).triu(1)
        note(f"scores{li}", sc + mask.nan_to_num(neginf=0) * 0)
        p = torch.softmax(sc + mask, -1)
        o = torch.matmul(p, v).transpose(1, 2).contiguous().view(bsz, sl, -1)
        note(f"att_out{li}", o)
        o = at.wo(o); note(f"wo{li}", o)
        h = h + o
        xb = L.ffn_norm(h); note(f"xb_ffn{li}", xb)
        ff = L.feed_forward
        h1 = ff.w1(xb); h3 = ff.w3(xb); note(f"h1_{li}", h1); note(f"h3_{li}", h3)
        g = torch.nn.functional.silu(h1) * h3; note(f"g{li}", g)
        o = ff.w2(g); note(f"w2_{li}", o)
        h = h + o
    note("x_fin", h)
    h = m.norm(h); note("xb_fin", h)
    logit = m.output(h); note("logit", logit)
    loss = torch.nn.functional.cross_entropy(logit.view(-1, logit.size(-1)), Y.view(-1)).item()
    ref = m(X, Y); ref = m.last_loss.item()
    print(f"sequences {n} x {T}: loss {loss:.4f} (llama2.c model: {ref:.4f})")
    print(f"{'value':<12} {'max':>9} {'p99.9':>9} {'rms':>8}")
    for k_, (mx, p, r) in st.items():
        print(f"{k_:<12} {mx:9.3f} {np.mean(p):9.3f} {np.mean(r):8.3f}")
    # weight scales
    for li, L in enumerate(m.layers):
        s = [quantize.ternarize(getattr(L.attention, n_).weight)[1].item() for n_ in ("wq", "wk", "wv", "wo")]
        s += [quantize.ternarize(getattr(L.feed_forward, n_).weight)[1].item() for n_ in ("w1", "w2", "w3")]
        print(f"layer {li} scales wq wk wv wo w1 w2 w3:", " ".join(f"{x:.4f}" for x in s))
    for li, L in enumerate(m.layers):
        print(f"layer {li} norm att max {L.attention_norm.weight.abs().max():.3f} ffn max {L.ffn_norm.weight.abs().max():.3f}")
    print(f"final norm max {m.norm.weight.abs().max():.3f}")
    q_, s_ = quantize.int_per_row(m.tok_embeddings.weight, 4)
    print(f"embedding scale per row: min {s_.min():.5f} max {s_.max():.5f}")

if __name__ == "__main__":
    main()
