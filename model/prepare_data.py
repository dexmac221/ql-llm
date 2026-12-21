"""prepare_data.py - llama2.c tokenizer training and pre-tokenization WITHOUT torch (the dev PC had no torch).
Uses the same tinystories.py as model/llama2c (patched for memory) with a fake torch module:
train_vocab and pretokenize do not use it, it is only needed for the import.
Usage (from model/llama2c, data in data/):  python3 -I ../prepare_data.py vocab|pretok  [processes]
"""
import os, sys, types
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "llama2c"))
fake = types.ModuleType("torch")
fake.utils = types.SimpleNamespace(data=types.SimpleNamespace(IterableDataset=object))
sys.modules["torch"] = fake
sys.modules["torch.distributed"] = types.ModuleType("torch.distributed")
os.chdir(os.path.join(here, "llama2c"))
import tinystories
if sys.argv[1] == "vocab":
    tinystories.train_vocab(512)
else:
    if len(sys.argv) > 2:
        os.environ["QL_LLM_PROCS"] = sys.argv[2]
    tinystories.pretokenize(512)
