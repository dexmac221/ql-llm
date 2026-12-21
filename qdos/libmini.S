| libmini.S - 32-bit arithmetic for the 68000/68008.
| The libgcc of the Ubuntu m68k package is built for the 68020 (bsr.l in __divsi3):
| on the 68008 that is an illegal instruction. Only 68000 instructions here.
| gcc convention: arguments on the stack, result in d0, d0-d1/a0-a1 are scratch.
        .text
        .globl  __mulsi3, __udivsi3, __divsi3, __umodsi3, __modsi3

__mulsi3:                               | (a*b) mod 2^32
        move.w  4(%sp),%d0              | a.high
        mulu.w  10(%sp),%d0             | * b.low
        move.w  6(%sp),%d1              | a.low
        mulu.w  8(%sp),%d1              | * b.high
        add.w   %d1,%d0
        swap    %d0
        clr.w   %d0
        move.w  6(%sp),%d1
        mulu.w  10(%sp),%d1             | a.low * b.low
        add.l   %d1,%d0
        rts

| udiv32: d0 = d0 / d1, d1 = d0 % d1 (unsigned). Uses d2-d3, saved.
| Bit-by-bit division: 32 iterations, slow but correct; it is not in the hot loops.
udiv32:
        movem.l %d2-%d3,-(%sp)
        cmp.l   #0x10000,%d1
        bcc.s   5f
        | 16-bit divisor: two divu.w (fast)
        move.l  %d0,%d2
        clr.w   %d2
        swap    %d2                     | d2 = high
        divu.w  %d1,%d2                 | d2 = remainder:high quotient
        move.w  %d2,%d3                 | high quotient
        swap    %d3
        move.w  %d0,%d2                 | remainder:low
        divu.w  %d1,%d2
        move.w  %d2,%d3                 | low quotient
        clr.w   %d2
        swap    %d2                     | remainder
        move.l  %d3,%d0
        move.l  %d2,%d1
        movem.l (%sp)+,%d2-%d3
        rts
5:      moveq   #0,%d2                  | remainder
        moveq   #31,%d3
6:      add.l   %d0,%d0
        addx.l  %d2,%d2
        bcs.s   8f                      | carry out: certainly >= divisor
        cmp.l   %d1,%d2
        bcs.s   7f
8:      sub.l   %d1,%d2
        addq.l  #1,%d0
7:      dbra    %d3,6b
        move.l  %d2,%d1
        movem.l (%sp)+,%d2-%d3
        rts

__udivsi3:
        move.l  4(%sp),%d0
        move.l  8(%sp),%d1
        bra.w   udiv32

__umodsi3:
        move.l  4(%sp),%d0
        move.l  8(%sp),%d1
        bsr.w   udiv32
        move.l  %d1,%d0
        rts

| signed: quotient truncated toward zero, remainder takes the dividend's sign (as in C99)
__divsi3:
        move.l  %d2,-(%sp)
        moveq   #0,%d2
        move.l  8(%sp),%d0
        bpl.s   1f
        neg.l   %d0
        not.b   %d2
1:      move.l  12(%sp),%d1
        bpl.s   2f
        neg.l   %d1
        not.b   %d2
2:      bsr.w   udiv32
        tst.b   %d2
        beq.s   3f
        neg.l   %d0
3:      move.l  (%sp)+,%d2
        rts

__modsi3:
        move.l  %d2,-(%sp)
        move.l  8(%sp),%d0
        smi     %d2
        bpl.s   1f
        neg.l   %d0
1:      move.l  12(%sp),%d1
        bpl.s   2f
        neg.l   %d1
2:      bsr.w   udiv32
        move.l  %d1,%d0
        tst.b   %d2
        beq.s   3f
        neg.l   %d0
3:      move.l  (%sp)+,%d2
        rts

        .section .note.GNU-stack,"",@progbits
