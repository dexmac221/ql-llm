#!/usr/bin/env python3
"""screen_png.py SCREEN.scr OUT.png [4|8] - converts the QL's 32 KB of video memory to PNG.

Get the file from the QL (or from sQLux) with:  SBYTES win1_screen_scr,131072,32768
Mode 4 (512x256, 4 colours): each word = 8 pixels, high byte = green, low byte = red.
Mode 8 (256x256, 8 colours): each word = 4 pixels, high byte G F G F..., low byte R B R B...
Standard library only (zlib), no PIL.
"""
import struct
import sys
import zlib

COL4 = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 255, 255)]      # index = green*2 + red
COL8 = [(0, 0, 0), (0, 0, 255), (255, 0, 0), (255, 0, 255),
        (0, 255, 0), (0, 255, 255), (255, 255, 0), (255, 255, 255)]  # index = G*4 + R*2 + B


def decode(mem, mode):
    rows = []
    for y in range(256):
        row = []
        for x in range(64):
            hi, lo = mem[y * 128 + 2 * x], mem[y * 128 + 2 * x + 1]
            if mode == 4:
                for b in range(7, -1, -1):
                    row.append(COL4[((hi >> b) & 1) * 2 + ((lo >> b) & 1)])
            else:
                for b in range(7, -1, -2):
                    g, r, bl = (hi >> b) & 1, (lo >> b) & 1, (lo >> (b - 1)) & 1
                    px = COL8[g * 4 + r * 2 + bl]
                    row += [px, px]            # double-width pixels: same geometry as mode 4
        rows.append(row)
    return rows


def write_png(name, rows):
    h, w = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(c for px in r for c in px) for r in rows)

    def chunk(ctype, data):
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data))

    with open(name, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


if __name__ == "__main__":
    mem = open(sys.argv[1], "rb").read()
    assert len(mem) >= 32768, len(mem)
    mode = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    write_png(sys.argv[2], decode(mem, mode))
