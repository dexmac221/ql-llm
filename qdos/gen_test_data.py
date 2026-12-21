#!/usr/bin/env python3
"""gen_test_data.py OUT - 32,768 pseudo-random bytes for the SD read test.
Same generator as ql_test.c: x = x*1103515245 + 12345 (mod 2^32), byte = x >> 24, x0 = 12345."""
import sys

x, out = 12345, bytearray()
for _ in range(32768):
    x = (x * 1103515245 + 12345) & 0xFFFFFFFF
    out.append(x >> 24)
open(sys.argv[1], "wb").write(out)
