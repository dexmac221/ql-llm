| crt0.S - startup for CALL from SuperBASIC.
| Header at fixed offsets: reloc.py fills in the zero fields after linking
| (they carry no relocations, so reloc.py never touches them twice).
|   +0  bra.w entry
|   +4  .long offset of the relocation table (in the file)
|   +8  .long number of relocations
|  +12  .long bss start
|  +16  .long bss end = minimum bytes to ask RESPR for (reloc.py prints the maximum)
|  +20  .word 1 if already relocated
|  +22  .word reserved
|  +24  "QLLM"
|  +28  .word length of the text typed by the user (0 = none), POKEd by the boot file before CALL
|  +30  62 bytes for that text
        .section .text.start,"ax"
        .globl  _start
_start:
        bra.w   entry
        .long   0, 0, 0, 0
        .word   0, 0
        .ascii  "QLLM"
        .globl  typed
typed:  .space  64
entry:
        movem.l %d1-%d7/%a0-%a6,-(%sp)
        lea     _start(%pc),%a2
        tst.w   20(%a2)
        bne.s   2f
        move.l  4(%a2),%d0
        lea     0(%a2,%d0.l),%a0
        move.l  8(%a2),%d1
        move.l  %a2,%d2
        bra.s   1f
0:      move.l  (%a0)+,%d0
        add.l   %d2,0(%a2,%d0.l)
1:      subq.l  #1,%d1
        bpl.s   0b
        move.w  #1,20(%a2)
2:      move.l  12(%a2),%d0             | clear the bss (afterwards: the table lies over it)
        lea     0(%a2,%d0.l),%a0
        move.l  16(%a2),%d1
        sub.l   %d0,%d1
        bra.s   4f
3:      clr.b   (%a0)+
4:      subq.l  #1,%d1
        bpl.s   3b
        move.l  %a2,program_base        | absolute: already relocated above
        move.l  (%sp),param_d1          | first parameter of CALL a,k (d1 saved by movem)
        jsr     main
        movem.l (%sp)+,%d1-%d7/%a0-%a6
        rts                             | d0 = QDOS error code (0 = ok)

        .bss
        .globl  program_base
        .align  2
program_base:   .space 4
        .globl  param_d1
param_d1:       .space 4

        .section .note.GNU-stack,"",@progbits
