#!/usr/bin/env python3
"""check_align.py ELF - looks for word/long accesses to odd addresses in 68000 code.

On a real 68008 a 16/32-bit access to an odd address is an address error (crash).
sQLux does NOT flag it: it silently writes wrong data. Ubuntu's m68k gcc (aimed at 68020+) sometimes
merges byte stores into a move.l to an odd address (seen on 20 Dec on a char[5] on the stack).
Constant displacements from fp/sp and absolute addresses are checked here; accesses through other
registers can only be flagged when the displacement is odd (the base might be odd too).
"""
import re
import subprocess
import sys

NOT_DATA = re.compile(r"^(b[a-z]*|db[a-z]*|jsr|jmp|lea|pea|moveq|swap|ext[bwl]?|link[wl]?|unlk|trap|rts|nop)$")


def main():
    elf = sys.argv[1]
    dis = subprocess.run(["m68k-linux-gnu-objdump", "-d", "--no-show-raw-insn", elf],
                         check=True, capture_output=True, text=True).stdout
    errors, warnings = [], []
    for line in dis.splitlines():
        m = re.match(r"\s+([0-9a-f]+):\s+(\S+)\s*(.*)$", line)
        if not m:
            continue
        addr, mnem, ops = m.groups()
        if not mnem.startswith("movem") and (NOT_DATA.match(mnem) or not mnem.endswith(("w", "l"))):
            continue                       # byte accesses, branches and the like: fine at any address
        for base, disp in re.findall(r"%(fp|sp|a[0-7])@\((-?\d+)", ops):
            if int(disp) % 2:
                (errors if base in ("fp", "sp", "a6", "a7") else warnings).append(line.strip())
        for absa in re.findall(r"(?:^|,)\s*([0-9a-f]+) <", ops):
            if int(absa, 16) % 2:
                errors.append(line.strip())
    for a in warnings:
        print("WARNING (unknown base):", a)
    for e in errors:
        print("ERROR odd access:", e)
    if errors:
        sys.exit(f"{elf}: {len(errors)} word/long accesses to odd addresses")


if __name__ == "__main__":
    main()
