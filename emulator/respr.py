#!/usr/bin/env python3
"""respr.py bin -> the bytes to ask RESPR for (field +16 of the crt0 header, big-endian), rounded up to 100."""
import sys, struct
d = open(sys.argv[1], "rb").read(32)
assert d[24:28] == b"QLLM", "not a QL-LLM binary"
n = struct.unpack(">I", d[16:20])[0]
print((n + 99) // 100 * 100)
