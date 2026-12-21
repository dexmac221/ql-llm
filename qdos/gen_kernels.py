#!/usr/bin/env python3
"""gen_kernels.py OUT [engine] - writes the 68008 ternary matrix-vector kernels (build/kernels_gen.S).
With "engine" as second argument only the kernels qlllm uses are written (build/kernels_engine.S).

Candidate 1 of KERNELS.md: weights as bit planes, groups of 7 inputs. For each row and group two bytes:
the mask of the +1s and the mask of the -1s, already multiplied by 2 (word index). The tables
T_g[m] = sum of the x of group g over the bits of m sit one after the other (256 B per group).

The 68000 has no d16(An,Xn) addressing: only d8(An,Xn), displacement -128 to 127. To reach different
tables without extra instructions we use the high byte of the index registers: d1..d6 hold page 0..5
in the high byte (move.b only changes the low one) and a2..a6 point at blocks of 6 tables.
Group g -> register d(1 + g%6), register a(2 + g//6): up to 30 groups = 210 inputs.

Per group:  move.b (a0)+,dK / add.w 0(aJ,dK.w),d0 / move.b (a0)+,dK / sub.w 0(aJ,dK.w),d0
= 12 bytes of code + 2 bytes of masks + 4 bytes of table, for 7 weights.
"""
import os
import sys

def matvec(name, G):
    assert 1 <= G <= 30
    r = []
    e = r.append
    e(f"| void {name}(const uint8_t *masks, int16_t *out, const int16_t *tables, long rows)")
    e(f"| {G} groups = up to {7*G} inputs; masks: 2*{G} bytes per row")
    e(f"        .globl  {name}")
    e(f"{name}:")
    e( "        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e( "        move.l  48(%sp),%a0")
    e( "        move.l  52(%sp),%a1")
    e( "        move.l  56(%sp),%a2")
    nblocks = (G + 5) // 6
    for j in range(1, nblocks):
        e(f"        lea     {1536*j}(%a2),%a{2+j}")
    e( "        move.l  60(%sp),%d7")
    e( "        subq.w  #1,%d7")
    e( "        moveq   #0,%d1")
    for k in range(1, min(G, 6)):
        e(f"        move.w  #{k*256},%d{1+k}")
    e( "1:      moveq   #0,%d0")
    for g in range(G):
        d = f"%d{1 + g % 6}"
        a = f"%a{2 + g // 6}"
        e(f"        move.b  (%a0)+,{d}")
        e(f"        add.w   0({a},{d}.w),%d0")
        e(f"        move.b  (%a0)+,{d}")
        e(f"        sub.w   0({a},{d}.w),%d0")
    e( "        move.w  %d0,(%a1)+")
    e( "        dbra    %d7,1b")
    e( "        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e( "        rts")
    return "\n".join(r) + "\n"

def sums7(name, G):
    """Only 'plus' masks (one byte per group): sum of the x over the bits set to 1. Used by the classifier:
    int4 embedding = 4 bit planes, w = -8*b3 + 4*b2 + 2*b1 + b0, and each plane is one 'row' here."""
    r = []
    e = r.append
    e(f"| void {name}(const uint8_t *masks, int16_t *out, const int16_t *tables, long rows)")
    e(f"        .globl  {name}")
    e(f"{name}:")
    e( "        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e( "        move.l  48(%sp),%a0")
    e( "        move.l  52(%sp),%a1")
    e( "        move.l  56(%sp),%a2")
    for j in range(1, (G + 5) // 6):
        e(f"        lea     {1536*j}(%a2),%a{2+j}")
    e( "        move.l  60(%sp),%d7")
    e( "        subq.w  #1,%d7")
    e( "        moveq   #0,%d1")
    for k in range(1, min(G, 6)):
        e(f"        move.w  #{k*256},%d{1+k}")
    e( "1:      moveq   #0,%d0")
    for g in range(G):
        d = f"%d{1 + g % 6}"
        a = f"%a{2 + g // 6}"
        e(f"        move.b  (%a0)+,{d}")
        e(f"        add.w   0({a},{d}.w),%d0")
    e( "        move.w  %d0,(%a1)+")
    e( "        dbra    %d7,1b")
    e( "        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e( "        rts")
    return "\n".join(r) + "\n"

TAB7 = r"""
| void tab7(const int16_t *x, int16_t *tables, long groups)
| For each group: T[0] = 0, then for bit b: T[2^b + j] = T[j] + x[b], j < 2^b. 127 additions per group.
| x must have 7*groups elements (zero padded).
        .globl  tab7
tab7:
        movem.l %d2-%d7/%a2-%a6,-(%sp)
        move.l  48(%sp),%a0             | x
        move.l  52(%sp),%a1             | tables (written)
        move.l  56(%sp),%d7
        subq.w  #1,%d7
1:      move.l  %a1,%a2                 | start of the group's table
        clr.w   (%a1)+
        moveq   #0,%d6                  | how many entries to copy - 1 (2^b - 1)
        moveq   #6,%d5                  | 7 bits
2:      move.w  (%a0)+,%d1              | x[b]
        move.l  %a2,%a3
        move.w  %d6,%d4
3:      move.w  (%a3)+,%d0
        add.w   %d1,%d0
        move.w  %d0,(%a1)+
        dbra    %d4,3b
        add.w   %d6,%d6                 | 2^(b+1) - 1 = 2*(2^b - 1) + 1
        addq.w  #1,%d6
        dbra    %d5,2b
        dbra    %d7,1b
        movem.l (%sp)+,%d2-%d7/%a2-%a6
        rts
"""

def tab7b():
    """Tables with the additions done two at a time in a long: x' = x + 128 >= 0 (x int8), so T' <= 7*255 and
    the low half never carries into the high one. The product comes out offset by 128*(n+ - n-) per row:
    the correction is done once per row (together with the scale). Fully unrolled: 63 32-bit additions."""
    r = []
    e = r.append
    e("| void tab7b(const uint16_t *x_offset, int16_t *tables, long groups)")
    e("        .globl  tab7b")
    e("tab7b:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        move.l  48(%sp),%a0")
    e("        move.l  52(%sp),%a1")
    e("        move.l  56(%sp),%d7")
    e("        subq.w  #1,%d7")
    e("1:      move.l  %a1,%a2")
    e("        clr.w   (%a1)+                  | T[0] = 0")
    e("        move.w  (%a0)+,(%a1)+           | T[1] = x0")
    for b in range(1, 7):
        e(f"        move.w  (%a0),%d1               | bit {b}: x in both halves of d1")
        e( "        swap    %d1")
        e( "        move.w  (%a0)+,%d1")
        e( "        move.l  %a2,%a3")
        for _ in range(2 ** (b - 1)):
            e("        move.l  (%a3)+,%d0")
            e("        add.l   %d1,%d0")
            e("        move.l  %d0,(%a1)+")
    e("        dbra    %d7,1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"


def mv_t4(name, G, add=False):
    """Ternary weights, 4 trits per byte (byte = 2b, b = sum (t_i + 1) 3^i): one 81-entry table per group
    of 4 inputs, in its own 256 B page. The accumulator starts from -512*G (the tables carry +128 per
    input). add=True: y += result (second half of w2)."""
    assert 1 <= G <= 30
    r = []
    e = r.append
    e(f"| void {name}(const uint8_t *w, int16_t *y, const int16_t *tab, long rows)")
    e(f"        .globl  {name}")
    e(f"{name}:")
    e( "        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e( "        move.l  48(%sp),%a0")
    e( "        move.l  52(%sp),%a1")
    e( "        move.l  56(%sp),%a2")
    for j in range(1, (G + 5) // 6):
        e(f"        lea     {1536*j}(%a2),%a{2+j}")
    e( "        move.l  60(%sp),%d7")
    e( "        subq.w  #1,%d7")
    e( "        moveq   #0,%d1")
    for k in range(1, min(G, 6)):
        e(f"        move.w  #{k*256},%d{1+k}")
    e(f"1:      move.w  #{-512*G},%d0")
    for g in range(G):
        d = f"%d{1 + g % 6}"
        a = f"%a{2 + g // 6}"
        e(f"        move.b  (%a0)+,{d}")
        e(f"        add.w   0({a},{d}.w),%d0")
    e( "        add.w   %d0,(%a1)+" if add else "        move.w  %d0,(%a1)+")
    e( "        dbra    %d7,1b")
    e( "        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e( "        rts")
    return "\n".join(r) + "\n"

def tab_t4():
    """T[9a + b] = A[a] + B[b]: B from digits 0,1 (x0, x1), A from digits 2,3 (x2, x3), 9 entries each,
    entry = 256 + (-x_high, 0, +x_high) + (-x_low, 0, +x_low) >= 2. The 81 additions done in pairs in a long
    (B0|B1 + A|A ...): no carry, each half stays below 1021."""
    r = []
    e = r.append
    e("| void tab_t4(const int16_t *x, int16_t *tab, long groups)")
    e("        .globl  tab_t4")
    e("tab_t4:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        move.l  48(%sp),%a0")
    e("        move.l  52(%sp),%a1")
    e("        move.l  56(%sp),%d7")
    e("        subq.w  #1,%d7")
    e("        lea     -36(%sp),%sp            | B[9] at 0(sp), A[9] at 18(sp)")
    e("1:      move.l  %a1,%a2")
    e("        move.l  %sp,%a4")
    for _ in range(2):
        e("        move.w  (%a0)+,%d0              | x low")
        e("        move.w  (%a0)+,%d1              | x high")
        e("        move.w  #256,%d2")
        e("        sub.w   %d1,%d2")
        for k in range(3):
            if k:
                e("        add.w   %d1,%d2")
            e("        move.w  %d2,%d3")
            e("        sub.w   %d0,%d3")
            e("        move.w  %d3,(%a4)+")
            e("        move.w  %d2,(%a4)+")
            e("        move.w  %d2,%d3")
            e("        add.w   %d0,%d3")
            e("        move.w  %d3,(%a4)+")
    e("        movem.l (%sp),%d1-%d4             | B0|B1 .. B6|B7")
    e("        move.w  16(%sp),%d5               | B8")
    e("        lea     18(%sp),%a3               | A")
    for _ in range(9):
        e("        move.w  (%a3)+,%d6")
        e("        move.w  %d6,%d0")
        e("        swap    %d6")
        e("        move.w  %d0,%d6")
        for k in range(1, 5):
            e(f"        move.l  %d{k},%d0")
            e( "        add.l   %d6,%d0")
            e( "        move.l  %d0,(%a1)+")
        e("        move.w  %d5,%d0")
        e("        add.w   %d6,%d0")
        e("        move.w  %d0,(%a1)+")
    e("        lea     256(%a2),%a1")
    e("        dbra    %d7,1b")
    e("        lea     36(%sp),%sp")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"

def scores4():
    """s[t*4 + h] = sum_d qi[d*4 + h] * K[t*16 + d]: the 4 heads together (MQA: a single K).
    Each byte of K is loaded once, then 4 muls with the interleaved q (qi[d*4 + h], int16)."""
    r = []
    e = r.append
    e("| void scores4(const int8_t *K, const int16_t *qi, int32_t *s, long n)")
    e("        .globl  scores4")
    e("scores4:")
    e("        movem.l %d2-%d7/%a2,-(%sp)")
    e("        move.l  32(%sp),%a0")
    e("        move.l  36(%sp),%a1")
    e("        move.l  40(%sp),%a2")
    e("        move.l  44(%sp),%d3")
    e("        subq.w  #1,%d3")
    e("1:      moveq   #0,%d4")
    e("        moveq   #0,%d5")
    e("        moveq   #0,%d6")
    e("        moveq   #0,%d7")
    for d in range(16):
        e("        move.b  (%a0)+,%d1")
        e("        ext.w   %d1")
        for h in range(4):
            e("        move.w  %d1,%d2")
            e("        muls    (%a1)+,%d2")
            e(f"        add.l   %d2,%d{4+h}")
    e("        lea     -128(%a1),%a1")
    for h in range(4):
        e(f"        move.l  %d{4+h},(%a2)+")
    e("        dbra    %d3,1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2")
    e("        rts")
    return "\n".join(r) + "\n"

def sum_v():
    """num[d] = sum_t (pp[t] >> 1) * V[t*16 + d], d = 0..15, for one head. Two passes of 8 dimensions:
    sums in d2..d7, a2, a3. Positions with zero weight (softmax cutoff) cost 3 instructions."""
    r = []
    e = r.append
    e("| void sum_v(const int8_t *V, const uint16_t *pp, int32_t *num, long n)")
    e("        .globl  sum_v")
    e("sum_v:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        move.l  56(%sp),%a6             | num")
    e("        move.l  60(%sp),%d0")
    e("        add.l   %d0,%d0")
    e("        move.l  52(%sp),%a5")
    e("        add.l   %d0,%a5                 | end of pp")
    acc = ["%d2", "%d3", "%d4", "%d5", "%d6", "%d7", "%a2", "%a3"]
    for pass_no in range(2):
        e(f"        move.l  48(%sp),%a0")
        if pass_no:
            e("        addq.l  #8,%a0")
        e("        move.l  52(%sp),%a1")
        for a in acc:
            e(f"        moveq   #0,{a}" if a.startswith("%d") else f"        sub.l   {a},{a}")
        e(f"{3*pass_no+1}:      move.w  (%a1)+,%d0")
        e("        lsr.w   #1,%d0")
        e(f"        beq.s   {3*pass_no+2}f")
        for k, a in enumerate(acc):
            e("        move.b  (%a0)+,%d1")
            e("        ext.w   %d1")
            e("        muls    %d0,%d1")
            e(f"        add.l   %d1,{a}" if a.startswith("%d") else f"        adda.l  %d1,{a}")
        e("        lea     8(%a0),%a0")
        e(f"        cmpa.l  %a5,%a1")
        e(f"        bne.s   {3*pass_no+1}b")
        e(f"        bra.s   {3*pass_no+3}f")
        e(f"{3*pass_no+2}:      lea     16(%a0),%a0")
        e(f"        cmpa.l  %a5,%a1")
        e(f"        bne.s   {3*pass_no+1}b")
        e(f"{3*pass_no+3}:")
        for a in acc:
            e(f"        move.l  {a},(%a6)+")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"

if __name__ == "__main__":
    out = sys.argv[1]
    engine_only = len(sys.argv) > 2 and sys.argv[2] == "engine"     # only the kernels qlllm uses
    text = [f"| {os.path.basename(out)} - generated by gen_kernels.py, do not edit by hand", "        .text"]
    if not engine_only:
        for G in (10, 28):
            text.append(matvec(f"matvec7_g{G}", G))
    text.append(sums7("sums7_g10", 10))
    text.append(TAB7)
    if not engine_only:
        text.append(tab7b())
    text.append(mv_t4("mv_t4_g16", 16))
    text.append(mv_t4("mv_t4_g24", 24))
    text.append(mv_t4("mv_t4_g24_add", 24, add=True))
    text.append(tab_t4())
    text.append(scores4())
    text.append(sum_v())
    text.append('        .section .note.GNU-stack,"",@progbits\n')
    open(out, "w").write("\n".join(text))
