#!/usr/bin/env python3
"""make_mdv.py - microdrive cartridge .mdv (Q-emuLator/QLay format, the one the vDrive QL uses) with files in it.

Usage:  python3 make_mdv.py out.mdv NAME  pc_file[=ql_name] ...
        python3 make_mdv.py --read image.mdv [folder]     (list, check, and extract the files)

Format worked out from two cartridges that work on the vDrive (froggy.mdv, packman.mdv), 20 Dec 2026:
- 255 sectors of 686 bytes, in tape order: 0, 254, 253, ... 1.
- Sector: preamble (10 x 00, 2 x FF), header FF, number, medium name (10 bytes), 2 random bytes,
  checksum; preamble (10 x 00, 2 x FF), file, block, checksum; preamble (6 x 00, 2 x FF),
  512 data bytes, checksum; 120 filler bytes (5A). Checksums: 0x0F0F + sum of the bytes, little-endian.
- Sector 0: map (2 bytes per sector: file, block; F8 00 = map, FD 00 = free); its block carries
  80 00 as in the sample cartridges. Sector 1: directory (file 0), 64-byte entries; entry 0 is the
  directory itself. Every file starts with a copy of its 64-byte header, included in the length.
- Allocation as in QDOS: the first file from sector 242 downwards, the blocks of a file 13 sectors apart
  on the tape (the time to digest a sector before the next one passes).
"""
import os
import struct
import sys

SECTORS = 255
LENGTH = 686
ORDER = [0] + list(range(254, 0, -1))           # position on the tape -> sector number
STEP = 13
FIRST = 242
F_MAP, F_FREE = 0xF8, 0xFD


def checksum(b):
    return struct.pack("<H", (0x0F0F + sum(b)) & 0xFFFF)


def sector(num, name10, rnd, file_, block, data):
    assert len(data) == 512 and len(name10) == 10
    h = bytes([0xFF, num]) + name10 + rnd
    bh = bytes([file_, block])
    s = (b"\0" * 10 + b"\xff\xff" + h + checksum(h) +
         b"\0" * 10 + b"\xff\xff" + bh + checksum(bh) +
         b"\0" * 6 + b"\xff\xff" + data + checksum(data) + b"\x5a" * 120)
    assert len(s) == LENGTH
    return s


def header(length, ql_name, ftype=0):
    n = ql_name.encode("ascii")
    assert len(n) <= 36, ql_name
    return struct.pack(">IBB8sH36sIII", length, 0, ftype, b"\0" * 8, len(n), n.ljust(36, b"\0"), 0, 0, 0)


def make(out, medium_name, file_):
    name10 = medium_name.encode("ascii")[:10].ljust(10, b" ")
    rnd = os.urandom(2)
    secmap = {0: (F_MAP, 0), 1: (0, 0)}
    content = {}
    entries = []
    next_ = FIRST
    for number, (path, ql_name) in enumerate(file_, start=1):
        data = open(path, "rb").read()
        hdr = header(len(data) + 64, ql_name)
        entries.append(hdr)
        body = hdr + data
        blocks = [body[i:i + 512].ljust(512, b"\0") for i in range(0, len(body), 512)]
        s = next_
        for k, blk in enumerate(blocks):
            tries = 0
            while s in secmap or s < 2:              # free and not reserved, going down
                s = s - 1 if s > 2 else 254
                tries += 1
                if tries > SECTORS:
                    sys.exit("cartridge full")
            secmap[s] = (number, k)
            content[s] = blk
            s = s - STEP if s - STEP >= 2 else s - STEP + 253
        next_ = FIRST - number                       # as in QDOS: the next file starts one sector lower
    directory = header(64 * (len(entries) + 1), "") + b"".join(entries)
    assert len(directory) <= 512, "too many files for one directory block"
    content[1] = directory.ljust(512, b"\0")
    m = bytearray()
    for s in range(256):
        m += bytes(secmap.get(s, (F_FREE, 0))) if s < SECTORS else bytes([F_FREE, 0])
    content[0] = bytes(m)
    img = bytearray()
    for num in ORDER:
        f, b = secmap.get(num, (F_FREE, 0))
        if num == 0:
            f, b = 0x80, 0
        img += sector(num, name10, rnd, f, b, content.get(num, b"\0" * 512))
    open(out, "wb").write(img)
    used = len(secmap)
    print(f"{out}: {len(img)} bytes, {len(entries)} files, {used} sectors used of {SECTORS - 1} "
          f"(free {SECTORS - used} = {(SECTORS - used) * 512 // 1024} KB)")


def read(image, folder=None):
    img = open(image, "rb").read()
    assert len(img) == SECTORS * LENGTH, len(img)
    by_num = {}
    for p in range(SECTORS):
        e = img[p * LENGTH:(p + 1) * LENGTH]
        assert e[0:12] == b"\0" * 10 + b"\xff\xff"
        if e[12] != 0xFF:
            continue
        assert e[26:28] == checksum(e[12:26]), f"header checksum, position {p}"
        assert e[42:44] == checksum(e[40:42]), f"block checksum, position {p}"
        assert e[564:566] == checksum(e[52:564]), f"data checksum, position {p}"
        by_num[e[13]] = e
    names = {e[14:24] for e in by_num.values()}
    assert len(names) == 1
    m = by_num[0][52:564]
    blocks = {}
    for s in range(SECTORS):
        f, b = m[2 * s], m[2 * s + 1]
        if f not in (F_MAP, F_FREE):
            assert by_num[s][40:42] == bytes([f, b]), f"map and block differ at sector {s}"
            blocks[(f, b)] = by_num[s][52:564]
    d = blocks[(0, 0)]
    n_entries = struct.unpack(">I", d[0:4])[0] // 64
    print(f"{image}: medium {names.pop()!r}, {n_entries - 1} files, checksums all correct")
    for k in range(1, n_entries):
        v = d[64 * k:64 * k + 64]
        length, ftype, nl = struct.unpack(">I", v[0:4])[0], v[5], struct.unpack(">H", v[14:16])[0]
        name = v[16:16 + nl].decode("ascii", "replace")
        body = b"".join(blocks[(k, b)] for b in range((length + 511) // 512))[:length]
        assert body[:64] == v, f"header of {name} differs from the directory"
        print(f"  {name:20s} {length - 64:7d} bytes  type {ftype}")
        if folder:
            open(os.path.join(folder, name), "wb").write(body[64:])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--read":
        read(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif len(sys.argv) >= 4:
        files = []
        for a in sys.argv[3:]:
            pc, _, ql = a.partition("=")
            files.append((pc, ql or os.path.basename(pc)))
        make(sys.argv[1], sys.argv[2], files)
    else:
        sys.exit(__doc__)
