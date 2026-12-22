| kernels_hand.S - the element-by-element loops of the engine for the 68008 (C twins: reference/kernels_c.c).
| On the stock QL every byte read or written waits for the video chip: the loops are short and unrolled,
| and roundings use the X flag (asr.l leaves the last bit shifted out there: addx adds it).
        .text

| ---- void embed_row(const uint8_t *r, const int32_t *t16, int32_t *x)
        .globl  embed_row
embed_row:
        movem.l %d2-%d5/%a2,-(%sp)
        movem.l 24(%sp),%a0-%a2
        moveq   #8,%d5
1:      move.b  27(%a0),%d0             | plane 0
        move.b  18(%a0),%d1
        move.b  9(%a0),%d2
        move.b  (%a0)+,%d3              | plane 3
        lsr.b   #1,%d0                  | bit 0 of a mask is always 0
        lsr.b   #1,%d1
        lsr.b   #1,%d2
        lsr.b   #1,%d3
        .rept   7
        moveq   #0,%d4
        lsr.b   #1,%d3
        addx.w  %d4,%d4
        lsr.b   #1,%d2
        addx.w  %d4,%d4
        lsr.b   #1,%d1
        addx.w  %d4,%d4
        lsr.b   #1,%d0
        addx.w  %d4,%d4
        add.w   %d4,%d4
        add.w   %d4,%d4
        move.l  0(%a1,%d4.w),(%a2)+
        .endr
        dbra    %d5,1b
        moveq   #0,%d4
        move.b  27(%a0),%d4             | 2 * nibble of input 63 (a0 is at r + 9)
        add.w   %d4,%d4
        move.l  0(%a1,%d4.w),(%a2)
        movem.l (%sp)+,%d2-%d5/%a2
        rts

| ---- uint32_t or_abs(const int32_t *v, long n)        n multiple of 8
        .globl  or_abs
or_abs: move.l  4(%sp),%a0
        move.l  8(%sp),%a1
        move.l  %d2,-(%sp)
        move.w  %a1,%d2
        lsr.w   #3,%d2
        subq.w  #1,%d2
        moveq   #0,%d0
1:      .rept   8
        move.l  (%a0)+,%d1
        bpl.s   2f
        neg.l   %d1
2:      or.l    %d1,%d0
        .endr
        dbra    %d2,1b
        move.l  (%sp)+,%d2
        rts

| ---- uint32_t abs_max(const int32_t *v, long n)       n multiple of 8
        .globl  abs_max
abs_max:
        move.l  4(%sp),%a0
        move.l  8(%sp),%a1
        move.l  %d2,-(%sp)
        move.w  %a1,%d2
        lsr.w   #3,%d2
        subq.w  #1,%d2
        moveq   #0,%d0
1:      .irp    k,0,1,2,3,4,5,6,7
        move.l  (%a0)+,%d1
        bpl.s   2f
        neg.l   %d1
2:      cmp.l   %d0,%d1
        bhi.s   .Lam_new\k              | the usual case (not a new maximum) falls through
.Lam_go\k:
        .endr
        dbra    %d2,1b
        move.l  (%sp)+,%d2
        rts
        .irp    k,0,1,2,3,4,5,6,7
.Lam_new\k:
        move.l  %d1,%d0
        bra.s   .Lam_go\k
        .endr

| ---- uint32_t norm_pass(const int32_t *x, const int16_t *g, int32_t *u, long s, uint32_t *S)   64 elements
| xs = x >> s (or << -s); S = sum xs^2 >> 6; u = g * xs; returns max |u|
        .globl  norm_pass
norm_pass:
        movem.l %d2-%d6/%a2,-(%sp)
        movem.l 28(%sp),%a0-%a2
        move.l  40(%sp),%d2
        moveq   #0,%d0
        moveq   #0,%d3
        moveq   #15,%d6
        tst.w   %d2
        bmi.w   5f
        .macro  NORM shift,id
        .irp    k,0,1,2,3
        move.l  (%a0)+,%d1
        \shift  %d2,%d1
        move.w  %d1,%d4
        muls    %d4,%d4
        lsr.l   #6,%d4
        add.l   %d4,%d3
        muls    (%a1)+,%d1
        move.l  %d1,(%a2)+
        bpl.s   2f
        neg.l   %d1
2:      cmp.l   %d0,%d1
        bhi.s   .Lnp_new\id\k
.Lnp_go\id\k:
        .endr
        .endm
        .macro  NORMNEW id
        .irp    k,0,1,2,3
.Lnp_new\id\k:
        move.l  %d1,%d0
        bra.s   .Lnp_go\id\k
        .endr
        .endm
1:      NORM    asr.l,a
        dbra    %d6,1b
        bra.w   7f
        NORMNEW a
5:      neg.w   %d2
6:      NORM    lsl.l,b
        dbra    %d6,6b
        bra.s   7f
        NORMNEW b
7:      move.l  44(%sp),%a0
        move.l  %d3,(%a0)
        movem.l (%sp)+,%d2-%d6/%a2
        rts

| ---- void quant_pass(const int32_t *v, int16_t *q, long n, long s, long r)    n multiple of 8
| q = ((v >> s) * r + 16384) >> 15. For s >= 8 the shift is done to the left by 16 - s, then swap: fewer cycles
        .globl  quant_pass
quant_pass:
        movem.l %d2-%d5,-(%sp)
        movem.l 20(%sp),%a0-%a1
        move.l  28(%sp),%d3
        lsr.w   #3,%d3
        subq.w  #1,%d3
        move.l  32(%sp),%d2
        move.l  36(%sp),%d4
        add.w   %d4,%d4                 | 2 r <= 510
        move.l  #32768,%d5
        .macro  QUANT
        muls    %d4,%d0
        add.l   %d5,%d0
        swap    %d0
        move.w  %d0,(%a1)+
        .endm
        tst.w   %d2
        bmi.w   3f
        cmp.w   #8,%d2
        blt.w   5f
        neg.w   %d2
        add.w   #16,%d2
1:      .rept   8
        move.l  (%a0)+,%d0
        lsl.l   %d2,%d0
        swap    %d0
        QUANT
        .endr
        dbra    %d3,1b
        bra.w   9f
3:      neg.w   %d2
4:      .rept   8
        move.l  (%a0)+,%d0
        lsl.l   %d2,%d0
        QUANT
        .endr
        dbra    %d3,4b
        bra.w   9f
5:      .rept   8
        move.l  (%a0)+,%d0
        asr.l   %d2,%d0
        QUANT
        .endr
        dbra    %d3,5b
9:      movem.l (%sp)+,%d2-%d5
        rts

| ---- uint16_t abs_max16(const int16_t *v)     16 elements
        .globl  abs_max16
abs_max16:
        move.l  4(%sp),%a0
        moveq   #0,%d0
        .rept   16
        move.w  (%a0)+,%d1
        bpl.s   1f
        neg.w   %d1
1:      cmp.w   %d1,%d0
        bcc.s   2f
        move.w  %d1,%d0
2:
        .endr
        rts

| ---- void quant16(const int16_t *v, int16_t *q4, long sh, long r)     16 elements, output every 4 words
        .globl  quant16
quant16:
        movem.l %d2-%d5,-(%sp)
        movem.l 20(%sp),%a0-%a1
        movem.l 28(%sp),%d2/%d4
        add.w   %d4,%d4
        move.l  #32768,%d5
        moveq   #3,%d3
1:      .rept   4
        move.w  (%a0)+,%d0
        lsl.w   %d2,%d0
        muls    %d4,%d0
        add.l   %d5,%d0
        swap    %d0
        move.w  %d0,(%a1)
        addq.l  #8,%a1
        .endr
        dbra    %d3,1b
        movem.l (%sp)+,%d2-%d5
        rts

| ---- void rotate(int16_t *a, const int16_t *cs)       8 pairs; |a| < 2^14, so the sums stay below 2^30
        .globl  rotate
rotate: movem.l %d2-%d7,-(%sp)
        movem.l 28(%sp),%a0-%a1
        move.l  #16384,%d6
        moveq   #7,%d7
1:      move.w  (%a0),%d0
        move.w  2(%a0),%d1
        move.w  (%a1)+,%d2              | cos
        move.w  (%a1)+,%d3              | sin
        move.w  %d0,%d4
        muls    %d2,%d4
        move.w  %d1,%d5
        muls    %d3,%d5
        sub.l   %d5,%d4
        add.l   %d6,%d4
        add.l   %d4,%d4
        swap    %d4
        move.w  %d4,(%a0)+
        muls    %d3,%d0
        muls    %d2,%d1
        add.l   %d1,%d0
        add.l   %d6,%d0
        add.l   %d0,%d0
        swap    %d0
        move.w  %d0,(%a0)+
        dbra    %d7,1b
        movem.l (%sp)+,%d2-%d7
        rts

| ---- void kv_store(const int16_t *a, int8_t *k, const scale_t *f)     16 elements
        .globl  kv_store
kv_store:
        movem.l %d2-%d4,-(%sp)
        movem.l 16(%sp),%a0-%a1
        move.l  24(%sp),%d0
        exg     %d0,%a0
        move.w  (%a0)+,%d2
        move.w  (%a0),%d3
        exg     %d0,%a0
        moveq   #15,%d1
        moveq   #0,%d4
1:      move.w  (%a0)+,%d0
        muls    %d2,%d0
        asr.l   %d3,%d0
        addx.l  %d4,%d0
        cmp.l   #127,%d0
        ble.s   2f
        moveq   #127,%d0
2:      cmp.l   #-127,%d0
        bge.s   3f
        moveq   #-127,%d0
3:      move.b  %d0,(%a1)+
        dbra    %d1,1b
        movem.l (%sp)+,%d2-%d4
        rts

| ---- int16_t max_s4(const int16_t *s4, long n)        every 4th word
        .globl  max_s4
max_s4: move.l  4(%sp),%a0
        move.l  8(%sp),%d1
        move.w  %d1,%a1
        move.l  %d2,-(%sp)
        move.w  %a1,%d2
        subq.w  #1,%d2
        move.w  #-32768,%d0
1:      move.w  (%a0),%d1
        addq.l  #8,%a0
        cmp.w   %d1,%d0
        bge.s   2f
        move.w  %d1,%d0
2:      dbra    %d2,1b
        move.l  (%sp)+,%d2
        ext.l   %d0
        rts

| ---- uint32_t soft_list(const int16_t *s4, uint16_t *list, long n, const soft_t *k)
        .globl  soft_list
soft_list:
        movem.l %d2-%d7/%a2-%a5,-(%sp)
        movem.l 44(%sp),%a0-%a1
        move.l  52(%sp),%d7
        subq.w  #1,%d7
        move.l  56(%sp),%a4
        movem.l (%a4)+,%a2-%a3          | expa, expb
        move.l  (%a4)+,%d3              | zmax
        move.w  (%a4)+,%d5              | m
        move.w  (%a4)+,%d6              | sh
        move.w  (%a4),%a5               | thr
        moveq   #0,%d2                  | sum
        moveq   #0,%d4
        move.l  %d2,%a4                 | 16 t
1:      move.w  (%a0),%d0
        addq.l  #8,%a0
        cmp.w   %a5,%d0
        blt.s   2f
        muls    %d5,%d0
        asr.l   %d6,%d0
        addx.l  %d4,%d0
        sub.l   %d3,%d0
        neg.l   %d0                     | zmax - z, 0..1535
        lsr.w   #2,%d0
        moveq   #63,%d1
        and.w   %d0,%d1
        add.w   %d1,%d1
        move.w  0(%a3,%d1.w),%d1        | exp(-(n & 63) / 64)
        lsr.w   #6,%d0
        add.w   %d0,%d0
        mulu    0(%a2,%d0.w),%d1        | * exp(-(n >> 6))
        swap    %d1
        moveq   #0,%d0
        move.w  %d1,%d0
        add.l   %d0,%d2
        lsr.w   #1,%d1
        move.w  %d1,(%a1)+
        move.w  %a4,(%a1)+
2:      lea     16(%a4),%a4
        dbra    %d7,1b
        clr.w   (%a1)
        move.l  %d2,%d0
        movem.l (%sp)+,%d2-%d7/%a2-%a5
        rts

| ---- void scale_num(const int32_t *num, int32_t *o, long m, long sh)  16 elements
| v is halved until it fits in 16 bits (k times), then v * m >> (sh - k), rounded
        .globl  scale_num
scale_num:
        movem.l %d2-%d7/%a2,-(%sp)
        movem.l 32(%sp),%a0-%a1
        movem.l 40(%sp),%d2/%d3
        lea     bitlen(%pc),%a2
        moveq   #0,%d4
        moveq   #15,%d7
1:      move.l  (%a0)+,%d0
        move.l  %d0,%d1
        bpl.s   2f
        not.l   %d1
2:      add.l   %d1,%d1
        swap    %d1                     | (v or ~v) >> 15: k = its bit length
        move.w  %d3,%d5
        cmp.w   #255,%d1
        bls.s   3f
        lsr.w   #8,%d1
        subq.w  #8,%d5
        asr.l   #8,%d0
3:      and.w   #255,%d1
        move.b  0(%a2,%d1.w),%d1
        asr.l   %d1,%d0
        sub.w   %d1,%d5
        muls    %d2,%d0
        asr.l   %d5,%d0
        addx.l  %d4,%d0
        move.l  %d0,(%a1)+
        dbra    %d7,1b
        movem.l (%sp)+,%d2-%d7/%a2
        rts
bitlen: .byte   0,1
        .fill   2,1,2
        .fill   4,1,3
        .fill   8,1,4
        .fill   16,1,5
        .fill   32,1,6
        .fill   64,1,7
        .fill   128,1,8

| ---- uint32_t silu_pass(const int16_t *h1, const int16_t *h3, int32_t *u, const int16_t *sigm, const scale_t *f)
| a = h1 * m >> sh (Q10); u = silu(a) * h3, silu(a) = a * sigmoid(a), sigmoid from a table with interpolation
        .globl  silu_pass
silu_pass:
        movem.l %d2-%d7/%a2-%a6,-(%sp)
        movem.l 48(%sp),%a0-%a4
        move.w  (%a4)+,%d6              | m
        move.w  (%a4)+,%d7              | sh (< 17: 8192 << sh fits)
        move.l  #8192,%d0
        lsl.l   %d7,%d0
        add.l   (%a4),%d0
        move.l  %d0,%a5                 | rnd + (8192 << sh): the shift gives a + 8192, the table index
        move.w  #16384,%a6
        move.w  #8192,%a4
        moveq   #0,%d5                  | max
        add.w   #95*256,%d7             | counter in the high byte: shifts use the low 6 bits only
1:      .irp    k,0,1
        move.w  (%a0)+,%d0
        muls    %d6,%d0
        add.l   %a5,%d0
        asr.l   %d7,%d0
        cmp.l   %a6,%d0
        bcc.w   .Lsi_far\k                      | |a| >= 8 (Q10): rare
        move.w  %d0,%d1
        sub.w   %a4,%d0                 | a
.Lsi_in\k:
        move.w  %d1,%d2
        moveq   #127,%d4
        and.w   %d4,%d1                 | position between two entries
        lsr.w   #7,%d2
        add.w   %d2,%d2
        move.w  0(%a3,%d2.w),%d3
        move.w  2(%a3,%d2.w),%d4
        sub.w   %d3,%d4
        muls    %d1,%d4
        asr.l   #7,%d4
        add.w   %d4,%d3                 | sigmoid, Q15
        muls    %d0,%d3
        add.l   %a6,%d3
        add.l   %d3,%d3
        swap    %d3                     | silu, Q10
        muls    (%a1)+,%d3
        move.l  %d3,(%a2)+
        bpl.s   4f
        neg.l   %d3
4:      cmp.l   %d5,%d3
        bhi.s   .Lsi_new\k
.Lsi_go\k:
        .endr
        sub.w   #256,%d7
        bcc.w   1b
        move.l  %d5,%d0
        movem.l (%sp)+,%d2-%d7/%a2-%a6
        rts
        .irp    k,0,1
.Lsi_new\k:
        move.l  %d3,%d5
        bra.s   .Lsi_go\k
.Lsi_far\k:
        bsr.s   far_a
        bra.w   .Lsi_in\k
        .endr
| d0 = a + 8192 out of 0..16383: a saturated to 16 bits in d0, table index clamped in d1
far_a:  sub.l   %a4,%d0
        bmi.s   2f
        move.w  #16383,%d1
        cmp.l   #32767,%d0
        ble.s   1f
        move.w  #32767,%d0
1:      rts
2:      moveq   #0,%d1
        cmp.l   #-32767,%d0
        bge.s   1b
        move.w  #-32767,%d0
        rts

| ---- void add_scaled(int32_t *x, const int16_t *y, const scale_t *f)  64 elements: x += y * m >> sh
        .globl  add_scaled
add_scaled:
        movem.l %d2-%d4/%a2,-(%sp)
        movem.l 20(%sp),%a0-%a2
        move.w  (%a2)+,%d1
        move.w  (%a2),%d2
        moveq   #0,%d4
        moveq   #7,%d3
1:      .rept   8
        move.w  (%a1)+,%d0
        muls    %d1,%d0
        asr.l   %d2,%d0
        addx.l  %d4,%d0
        add.l   %d0,(%a0)+
        .endr
        dbra    %d3,1b
        movem.l (%sp)+,%d2-%d4/%a2
        rts

        .section .note.GNU-stack,"",@progbits
