#!/usr/bin/env python3
"""reloc.py ELF BIN - appends the relocation table to the raw binary and fills in the header.

The program is linked at address 0 with `ld -q` (the relocations stay in the ELF).
Each R_68K_32 is a long word holding an absolute address: crt0.S adds the load base to it.
Any other absolute relocation (16 or 8 bits) is an error: it cannot be relocated and the
program would only work at address 0.
"""
import os
import re
import struct
import subprocess
import sys

READELF = "m68k-linux-gnu-readelf"


def symbols(elf):
    out = subprocess.run([READELF, "-sW", elf], check=True, capture_output=True, text=True).stdout
    tab = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 8 and p[0].endswith(":") and re.fullmatch(r"[0-9a-f]{8}", p[1]):
            tab[p[7]] = int(p[1], 16)
    return tab


def relocations(elf, loaded_sections):
    out = subprocess.run([READELF, "-rW", elf], check=True, capture_output=True, text=True).stdout
    offs, sec = [], None
    for line in out.splitlines():
        m = re.match(r"Relocation section '\.rela(\S+)'", line)
        if m:
            sec = m.group(1)
            continue
        p = line.split()
        if len(p) < 3 or not re.fullmatch(r"[0-9a-f]{8}", p[0]):
            continue
        rtype = p[2]
        if sec not in loaded_sections:
            continue
        if rtype == "R_68K_32":
            offs.append(int(p[0], 16))
        elif rtype in ("R_68K_16", "R_68K_8"):
            sys.exit(f"reloc: absolute relocation {rtype} at {p[0]} in {sec}: cannot be relocated")
        # R_68K_PC* are PC-relative: nothing to do
    return sorted(set(offs))


def main():
    elf, binf = sys.argv[1], sys.argv[2]
    s = symbols(elf)
    offs = relocations(elf, {".text", ".rodata", ".data"})
    data = bytearray(open(binf, "rb").read())
    assert data[24:28] == b"QLLM", "crt0.S header not found"
    file_end = s["__file_end"]
    assert len(data) <= file_end, (len(data), file_end)
    data += bytes(file_end - len(data))
    for o in offs:
        assert o % 2 == 0 and o + 4 <= file_end, hex(o)
        assert not (4 <= o < 24), "relocation inside the header"
    tab = len(data)
    data += b"".join(struct.pack(">I", o) for o in offs)
    bss_s, bss_e = s["__bss_start"], s["__bss_end"]
    struct.pack_into(">IIII", data, 4, tab, len(offs), bss_s, bss_e)
    open(binf, "wb").write(data)
    respr = max(len(data), bss_e)
    print(f"{os.path.basename(binf)}: file {len(data)} B, relocations {len(offs)}, "
          f"bss {bss_e - bss_s} B -> RESPR({respr})")


if __name__ == "__main__":
    main()
