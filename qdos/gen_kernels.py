#!/usr/bin/env python3
"""gen_kernels.py OUT [engine] - writes the unrolled 68008 kernels.
Without "engine": the first candidate, measured by bench.c (build/kernels_gen.S). With "engine": the kernels of
qlllm (build/kernels_engine.S); the element-by-element loops are in kernels_hand.S.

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


def mv_t4(name, G, unroll, add=False):
    """Ternary weights, 4 trits per byte (byte = 2 * (10 hi + lo)): one table per group of 4 inputs, each in its
    own 256 B page. Group 0 carries the offset -512 * G, so its entry is loaded with move.w and the sum is exact.
    Per group: move.b (a0)+,dK / add.w 0(aJ,dK.w),d0 = 9 bytes on the bus for 4 weights.
    unroll = rows per loop (rows must be a multiple of it)."""
    assert 1 <= G <= 30
    r = []
    e = r.append
    e(f"| void {name}(const uint8_t *w, int16_t *y, const int16_t *tab, long rows)")
    e(f"        .globl  {name}")
    e(f"{name}:")
    e( "        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e( "        movem.l 48(%sp),%a0-%a2")
    for j in range(1, (G + 5) // 6):
        e(f"        lea     {1536*j}(%a2),%a{2+j}")
    e( "        move.l  60(%sp),%d7")
    e(f"        lsr.w   #{unroll.bit_length() - 1},%d7")
    e( "        subq.w  #1,%d7")
    e( "        moveq   #0,%d1")
    for k in range(1, min(G, 6)):
        e(f"        move.w  #{k*256},%d{1+k}")
    e("1:")
    for _ in range(unroll):
        for g in range(G):
            d = f"%d{1 + g % 6}"
            a = f"%a{2 + g // 6}"
            e(f"        move.b  (%a0)+,{d}")
            e(f"        {'add.w' if g else 'move.w'}   0({a},{d}.w),%d0")
        e( "        add.w   %d0,(%a1)+" if add else "        move.w  %d0,(%a1)+")
    e( "        dbra    %d7,1b")
    e( "        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e( "        rts")
    return "\n".join(r) + "\n"

def pair(src, dst, tmp):
    """dst = src * 65537 as a 32-bit integer (src sign-extended): adding it adds src to both halves of a long
    whose halves stay in 0..65535"""
    return [f"        move.l  {src},{tmp}", f"        swap    {tmp}", f"        clr.w   {tmp}",
            f"        add.l   {src},{tmp}"] + ([f"        move.l  {tmp},{dst}"] if dst != tmp else [])

def tab_t4():
    """9 rows of 10 words (9 used) per group: row hi in d1-d5 = (e0|e1)(e2|e3)(e4|e5)(e6|e7)(e8|-), written with one
    movem from the last row to the first; from a row to the previous one the change is -x2, or 2 x2 - x3 every third."""
    r = []
    e = r.append
    e("| void tab_t4(const int16_t *x, int16_t *tab, long groups)")
    e("        .globl  tab_t4")
    e("tab_t4:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        movem.l 48(%sp),%a0-%a1")
    e("        move.l  56(%sp),%d0")
    e("        lea     180(%a1),%a1            | end of the first table")
    e("        move.w  %d0,%a5")
    e("        lsl.w   #8,%d0")
    e("        add.w   %d0,%d0")
    e("        neg.w   %d0")
    e("        add.w   #512,%d0")
    e("        move.w  %d0,%a4                 | 512 - 512 * groups, then 512")
    e("1:      move.w  (%a0)+,%d6              | x0")
    e("        move.w  (%a0)+,%d7              | x1")
    e("        move.w  (%a0)+,%a2              | x2, sign-extended")
    e("        move.w  (%a0)+,%a3              | x3")
    e("        move.w  %a4,%d0")
    e("        add.w   %a2,%d0")
    e("        add.w   %a3,%d0                 | c = centre of the last row")
    e("        move.w  %d0,%d3")
    e("        swap    %d3")
    e("        move.w  %d0,%d3")
    e("        add.w   %d6,%d3                 | c | c + x0")
    e("        move.w  %d3,%d2")
    e("        sub.w   %d7,%d2")
    e("        swap    %d2")
    e("        move.w  %d0,%d2")
    e("        sub.w   %d6,%d2                 | c + x0 - x1 | c - x0")
    e("        move.w  %d0,%d5")
    e("        add.w   %d7,%d5")
    e("        move.w  %d5,%d4")
    e("        sub.w   %d6,%d4")
    e("        swap    %d4")
    e("        move.w  %d5,%d4                 | c - x0 + x1 | c + x1")
    e("        add.w   %d6,%d5")
    e("        swap    %d5")
    e("        move.w  %d0,%d5                 | c + x0 + x1 | unused, but it must never carry")
    e("        sub.w   %d7,%d0")
    e("        move.w  %d0,%d1")
    e("        sub.w   %d6,%d1")
    e("        swap    %d1")
    e("        move.w  %d0,%d1                 | c - x0 - x1 | c - x1")
    r.extend(pair("%a2", "%d6", "%d6"))
    e("        move.l  %a2,%a6")
    e("        add.l   %a2,%a6")
    e("        sub.l   %a3,%a6                 | 2 x2 - x3")
    r.extend(pair("%a6", "%d7", "%d7"))
    for row in range(8, -1, -1):
        e("        movem.l %d1-%d5,-(%a1)")
        if row:
            op, d = ("add.l", "%d7") if row % 3 == 0 else ("sub.l", "%d6")
            for k in range(1, 6):
                e(f"        {op}   {d},%d{k}")
    e("        lea     436(%a1),%a1            | end of the next table")
    e("        move.w  #512,%a4")
    e("        subq.w  #1,%a5")
    e("        move.w  %a5,%d0")
    e("        bne.w   1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"

def tab7():
    """T[m] = 896 + sum of the x over the bits of m, 128 words per group. Bits 0-2 give 8 words in d1-d4, bits 3-6 are
    walked in Gray order: one addition or subtraction per step, then one movem to the right place."""
    r = []
    e = r.append
    e("| void tab7(const int16_t *x, int16_t *tab, long groups)")
    e("        .globl  tab7")
    e("tab7:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        movem.l 48(%sp),%a0-%a1")
    e("        move.l  56(%sp),%d7")
    e("        subq.w  #1,%d7")
    e("1:      move.l  #896*65537,%d1")
    e("        add.w   (%a0)+,%d1              | b | b + x0")
    e("        move.w  (%a0)+,%a2")
    r.extend(pair("%a2", "%d0", "%d0"))
    e("        move.l  %d1,%d2")
    e("        add.l   %d0,%d2")
    e("        move.w  (%a0)+,%a2")
    r.extend(pair("%a2", "%d0", "%d0"))
    e("        move.l  %d1,%d3")
    e("        add.l   %d0,%d3")
    e("        move.l  %d2,%d4")
    e("        add.l   %d0,%d4")
    for a in ("%a2", "%a3", "%a4", "%a5"):
        e(f"        move.w  (%a0)+,{a}")
        r.extend(pair(a, a, "%d0"))
    e("        movem.l %d1-%d4,(%a1)")
    prev = 0
    for i in range(1, 16):
        gray = i ^ (i >> 1)
        bit = (gray ^ prev).bit_length() - 1
        op = "add.l" if gray > prev else "sub.l"
        for k in range(1, 5):
            e(f"        {op}   %a{2 + bit},%d{k}")
        e(f"        movem.l %d1-%d4,{16 * gray}(%a1)")
        prev = gray
    e("        lea     256(%a1),%a1")
    e("        dbra    %d7,1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"

def classify():
    """One token per loop: Horner over the 4 bit planes (9 masks each), then input 63 (page 9), then the logit.
    Index registers d1-d5 = pages 0..4 of a2 and a3 = tab + 5 pages."""
    r = []
    e = r.append
    e("| void classify(const uint8_t *m, const int16_t *sc, int16_t *logit, const int16_t *tab, const scale_t *k)")
    e("        .globl  classify")
    e("classify:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        move.l  48(%sp),%a0")
    e("        move.l  52(%sp),%a4")
    e("        move.l  56(%sp),%a1")
    e("        move.l  60(%sp),%a2")
    e("        lea     1280(%a2),%a3")
    e("        move.l  64(%sp),%a5")
    e("        move.w  (%a5)+,%d6              | m")
    e("        move.w  (%a5)+,%d7              | sh")
    e("        move.l  (%a5),%a6               | rnd")
    e("        move.w  #16384,%a5")
    e("        moveq   #0,%d1")
    for k in range(1, 5):
        e(f"        move.w  #{256*k},%d{1+k}")
    first = True
    for p in range(4):
        if p:
            e("        add.w   %d0,%d0")
        for g in range(9):
            d, a = f"%d{1 + g % 5}", f"%a{2 + g // 5}"
            e(("1:" if first else "  ") + f"      move.b  (%a0)+,{d}")
            e(f"        {'move.w' if first else 'add.w'}   0({a},{d}.w),%d0")
            first = False
        if p == 0:
            e("        neg.w   %d0")
    e("        move.b  (%a0)+,%d5")
    e("        add.w   0(%a3,%d5.w),%d0")
    e("        move.w  (%a4)+,%d1")
    e("        muls    %d6,%d1")
    e("        add.l   %a5,%d1")
    e("        add.l   %d1,%d1")
    e("        swap    %d1                     | t_j")
    e("        asr.w   #1,%d0")
    e("        muls    %d1,%d0")
    e("        add.l   %a6,%d0")
    e("        asr.l   %d7,%d0")
    e("        move.w  %d0,%d1")
    e("        ext.l   %d1")
    e("        cmp.l   %d0,%d1")
    e("        bne.s   3f")
    e("2:      move.w  %d0,(%a1)+")
    e("        moveq   #0,%d1")
    e("        tst.w   (%a4)")
    e("        bne.w   1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    e("3:      tst.l   %d0                     | out of 16 bits: saturate")
    e("        smi     %d0")
    e("        ext.w   %d0                     | 0 or -1")
    e("        eor.w   #32767,%d0              | 32767 or -32768")
    e("        bpl.s   2b")
    e("        addq.w  #1,%d0")
    e("        bra.s   2b")
    return "\n".join(r) + "\n"

def scores4():
    """s[t*4 + h] = sum_d qi[d*4 + h] * K[t*16 + d] >> 3: the 4 heads together (MQA: a single K)."""
    r = []
    e = r.append
    e("| void scores4(const int8_t *K, const int16_t *qi, int16_t *s, long n)")
    e("        .globl  scores4")
    e("scores4:")
    e("        movem.l %d2-%d7/%a2,-(%sp)")
    e("        movem.l 32(%sp),%a0-%a2")
    e("        move.l  44(%sp),%d3")
    e("        subq.w  #1,%d3")
    for d in range(16):
        e(("1:" if d == 0 else "  ") + "      move.b  (%a0)+,%d1")
        e("        ext.w   %d1")
        for h in range(4):
            r_ = "%d1" if h == 3 else "%d2"
            if h < 3:
                e("        move.w  %d1,%d2")
            e(f"        muls    (%a1)+,{r_}")
            e(f"        {'add.l' if d else 'move.l'}   {r_},%d{4+h}")
    e("        lea     -128(%a1),%a1")
    for h in range(4):
        e(f"        asr.l   #3,%d{4+h}")
        e(f"        move.w  %d{4+h},(%a2)+")
    e("        dbra    %d3,1b")
    e("        movem.l (%sp)+,%d2-%d7/%a2")
    e("        rts")
    return "\n".join(r) + "\n"

def sum_v():
    """num[d] = sum over the list (p >> 1, 16 t) of (p >> 1) * V[16 t + d], in two passes of 8 dimensions."""
    r = []
    e = r.append
    e("| void sum_v(const int8_t *V, const uint16_t *list, int32_t *num)")
    e("        .globl  sum_v")
    e("sum_v:")
    e("        movem.l %d2-%d7/%a2-%a6,-(%sp)")
    e("        move.l  48(%sp),%a5             | V")
    e("        move.l  56(%sp),%a6             | num")
    acc = ["%d2", "%d3", "%d4", "%d5", "%d6", "%d7", "%a2", "%a3"]
    for q in range(2):
        e("        move.l  52(%sp),%a1             | list")
        for a in acc:
            e(f"        moveq   #0,{a}" if a[1] == "d" else f"        sub.l   {a},{a}")
        e("        move.w  (%a1)+,%d0              | never empty: the largest score is always in it")
        e(f"{q+1}:      move.w  (%a1)+,%d1")
        e("        lea     0(%a5,%d1.w),%a0")
        for a in acc:
            e("        move.b  (%a0)+,%d1")
            e("        ext.w   %d1")
            e("        muls    %d0,%d1")
            e(f"        add.l   %d1,{a}")
        e("        move.w  (%a1)+,%d0")
        e(f"        bne.s   {q+1}b")
        e("        movem.l %d2-%d7/%a2-%a3,(%a6)")
        if q == 0:
            e("        lea     32(%a6),%a6")
            e("        addq.l  #8,%a5")
    e("        movem.l (%sp)+,%d2-%d7/%a2-%a6")
    e("        rts")
    return "\n".join(r) + "\n"

def engine_kernels():
    return [mv_t4("mv_t4_g16", 16, 4), mv_t4("mv_t4_g24", 24, 2), mv_t4("mv_t4_g24_add", 24, 2, add=True),
            tab_t4(), tab7(), classify(), scores4(), sum_v()]

if __name__ == "__main__":
    out = sys.argv[1]
    engine_only = len(sys.argv) > 2 and sys.argv[2] == "engine"     # only the kernels qlllm uses
    text = [f"| {os.path.basename(out)} - generated by gen_kernels.py, do not edit by hand", "        .text"]
    if engine_only:
        text += engine_kernels()
        text.append('        .section .note.GNU-stack,"",@progbits\n')
        open(out, "w").write("\n".join(text))
        sys.exit(0)
    for G in (10, 28):
        text.append(matvec(f"matvec7_g{G}", G))
    text.append(sums7("sums7_g10", 10))
    text.append(TAB7)
    text.append(tab7b())
    text.append('        .section .note.GNU-stack,"",@progbits\n')
    open(out, "w").write("\n".join(text))
