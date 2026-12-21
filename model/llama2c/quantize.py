"""quantize.py - QL-LLM: quantization-aware training for the QL.

- Layers (wq wk wv wo w1 w2 w3): ternary weights {-1, 0, +1} x one scale per tensor = mean of the absolute
  values (absmean, as in BitNet b1.58), straight-through estimator. ternary.c64 uses the median: one of the
  few differences, chosen to follow BitNet.
- Embedding and classifier (the same tensor, llama2.c ties them): `emb_bits`-bit integers with one
  scale per row (absmax), straight-through estimator.
- Activations stay in floating point: their quantization (int16 fixed point on the QL) is measured by
  the bit-exact reference in reference/, not by training.

Applied by changing the class of the modules: parameter names stay those of llama2.c, so checkpoints
load as before.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def ternarize(w):
    """-> (q in {-1,0,1}, scale) with w ~ q * scale"""
    s = w.abs().mean().clamp(min=1e-5)
    return (w / s).round().clamp(-1, 1), s


def int_per_row(w, bits):
    """-> (q integers in [-qmax, qmax], scale per row) with w ~ q * scale"""
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    return (w / s).round().clamp(-qmax, qmax), s


class TernaryLinear(nn.Linear):
    def forward(self, x):
        q, s = ternarize(self.weight)
        w = self.weight + (q * s - self.weight).detach()
        return F.linear(x, w, self.bias)


class EmbeddingQ(nn.Embedding):
    bit = 4

    def forward(self, idx):
        q, s = int_per_row(self.weight, self.bit)
        w = self.weight + (q * s - self.weight).detach()
        return F.embedding(idx, w)


class OutputQ(nn.Linear):
    bit = 4

    def forward(self, x):
        q, s = int_per_row(self.weight, self.bit)
        w = self.weight + (q * s - self.weight).detach()
        return F.linear(x, w, self.bias)


def apply(model, ternary=0, emb_bits=0):
    n = 0
    if ternary:
        for layer in model.layers:
            for mod in (layer.attention, layer.feed_forward):
                for _, child in list(mod.named_children()):
                    if type(child) is nn.Linear:
                        child.__class__ = TernaryLinear
                        n += 1
    if emb_bits:
        model.tok_embeddings.__class__ = EmbeddingQ
        model.output.__class__ = OutputQ
        EmbeddingQ.bit = OutputQ.bit = int(emb_bits)
    print(f">>> QL-LLM quantize: {n} ternary matrices, embedding at "
          f"{int(emb_bits) if emb_bits else 'floating point'} bits")
    return model
