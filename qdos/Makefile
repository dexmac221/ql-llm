# Makefile - the engine for QDOS. First:  . ../tools/env.sh
CROSS   = m68k-linux-gnu-
CC      = $(CROSS)gcc-13
LD      = $(CROSS)ld
OBJCOPY = $(CROSS)objcopy
CFLAGS  = -m68000 -mstrict-align -fno-store-merging -O2 -ffreestanding -fno-builtin -nostdlib -fno-pic -fno-pie \
          -fomit-frame-pointer -fno-common -Wall -Wextra -Wno-unused-parameter
ASFLAGS = -m68000
B = build

all: $(B)/hello.bin $(B)/ql_test.bin $(B)/bench.bin

$(B)/%.o: %.c qdos.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/%.o: %.S | $(B)
	$(CC) $(ASFLAGS) -c $< -o $@
$(B):
	mkdir -p $(B)

COMMON = $(B)/crt0.o $(B)/qdos.o $(B)/libmini.o $(B)/calibrate.o

$(B)/%.elf: $(COMMON) $(B)/%.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/$*.o -o $@ -Map $(B)/$*.map
$(B)/%.bin: $(B)/%.elf reloc.py
	python3 check_align.py $<
	$(OBJCOPY) -O binary -j .text -j .rodata -j .data $< $@
	python3 reloc.py $< $@

# the generated kernels (gen_kernels.py) and the test bench that uses them
$(B)/kernels_gen.S: gen_kernels.py | $(B)
	python3 gen_kernels.py $@
$(B)/kernels_gen.o: $(B)/kernels_gen.S
	$(CC) $(ASFLAGS) -c $< -o $@
$(B)/bench.elf: $(COMMON) $(B)/bench.o $(B)/kernels_gen.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/bench.o $(B)/kernels_gen.o -o $@ -Map $(B)/bench.map

# the engine (source shared with the PC reference) and the model inside the binary
MODEL_FILE ?= ../reference/build/b3_be.bin
REF = ../reference
$(B)/engine.o: $(REF)/engine.c $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/prompt.o: $(REF)/prompt.c $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -Os -c $< -o $@
$(B)/kernels_c.o: $(REF)/kernels_c.c $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/qlllm.o: qlllm.c qdos.h $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -Os -c $< -o $@
$(B)/model_data.o: model_data.S $(MODEL_FILE) | $(B)
	$(CC) $(ASFLAGS) -DMODEL_FILE='"$(MODEL_FILE)"' -c $< -o $@
# qlllm_c: kernels in C (slow, to check the bits); qlllm: kernels in assembly
$(B)/qlllm_c.elf: $(COMMON) $(B)/qlllm.o $(B)/engine.o $(B)/prompt.o $(B)/kernels_c.o $(B)/model_data.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/qlllm.o $(B)/engine.o $(B)/prompt.o $(B)/kernels_c.o $(B)/model_data.o -o $@ -Map $(B)/qlllm_c.map
$(B)/kernels_engine.S: gen_kernels.py | $(B)
	python3 gen_kernels.py $@ engine
$(B)/kernels_hand.o: kernels_hand.S | $(B)
	$(CC) $(ASFLAGS) -c $< -o $@
$(B)/kernels_engine.o: $(B)/kernels_engine.S
	$(CC) $(ASFLAGS) -c $< -o $@
$(B)/qlllm.elf: $(COMMON) $(B)/qlllm.o $(B)/engine.o $(B)/prompt.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/model_data.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/qlllm.o $(B)/engine.o $(B)/prompt.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/model_data.o -o $@ -Map $(B)/qlllm.map

# bench of the engine kernels: assembly against C (kernels_c.c with every symbol prefixed by c_)
KERNELS = tab_t4 mv_t4_g16 mv_t4_g24 mv_t4_g24_add tab7 classify embed_row or_abs \
          norm_pass abs_max quant_pass abs_max16 quant16 rotate kv_store scores4 \
          max_s4 soft_list sum_v scale_num silu_pass add_scaled
RENAME = $(foreach k,$(KERNELS),-D$(k)=c_$(k))
$(B)/kernels_c_ren.o: $(REF)/kernels_c.c $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) $(RENAME) -c $< -o $@
$(B)/bench_t4.o: bench_t4.c qdos.h $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/bench_t4.elf: $(COMMON) $(B)/bench_t4.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/kernels_c_ren.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/bench_t4.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/kernels_c_ren.o -o $@ -Map $(B)/bench_t4.map

# with the per-section profile (-DPROFILE): qlllm_p, only PROFILE_STEPS steps
PROFILE_STEPS ?= 40
$(B)/engine_p.o: $(REF)/engine.c $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -DPROFILE -c $< -o $@
$(B)/qlllm_p.o: qlllm.c qdos.h $(REF)/engine.h | $(B)
	$(CC) $(CFLAGS) -Os -DPROFILE -DSTEPS=$(PROFILE_STEPS) -c $< -o $@
$(B)/qlllm_p.elf: $(COMMON) $(B)/qlllm_p.o $(B)/engine_p.o $(B)/prompt.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/model_data.o ql.ld
	$(LD) -q -z noexecstack --no-warn-rwx-segments -T ql.ld $(COMMON) $(B)/qlllm_p.o $(B)/engine_p.o $(B)/prompt.o $(B)/kernels_engine.o $(B)/kernels_hand.o $(B)/model_data.o -o $@ -Map $(B)/qlllm_p.map

clean:
	rm -rf $(B)
.PRECIOUS: $(B)/%.elf $(B)/%.o
