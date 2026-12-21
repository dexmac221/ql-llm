| calibrate.S - the calibration loop of ql_test in assembly, so it does not change with gcc.
| long calibrate(const int16_t *v, long iters): iters x 256 int16 additions, returns the sum (16 bits, sign-extended).
| Per addition: add.w (a0)+,d0 / dbra = 2 + 4 bytes of code + 2 of data = 8 bytes over the bus.
        .text
        .globl  calibrate
calibrate:
        move.l  %d2,-(%sp)
        move.l  8(%sp),%a1
        move.l  12(%sp),%d1
        moveq   #0,%d0
1:      move.l  %a1,%a0
        move.w  #255,%d2
2:      add.w   (%a0)+,%d0
        dbra    %d2,2b
        subq.l  #1,%d1
        bne.s   1b
        ext.l   %d0
        move.l  (%sp)+,%d2
        rts
        .section .note.GNU-stack,"",@progbits
