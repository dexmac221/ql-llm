| model_data.S - the model file (export_ql.py, big-endian) inside the binary: a single LBYTES.
        .section .rodata
        .balign 4
        .globl  model_data
model_data:
        .incbin MODEL_FILE
        .section .note.GNU-stack,"",@progbits
