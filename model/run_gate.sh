#!/bin/bash
# run_gate.sh - runs in ~/ql-llm/llama2c on the training machine, copied there from model/.
# On a two-GPU machine pick the card first, e.g.: export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
# Launch:  cd ~/ql-llm/llama2c && setsid nohup bash run_gate.sh > gate.log 2>&1 < /dev/null &
# Phases: TinyStories extraction, 512-entry SentencePiece tokenizer, pre-tokenization,
# 200 test steps for speed, then the 4 gate runs (model/GATE.md), two at a time.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/ql-llm/venv/bin/python
export QL_LLM_PROCS=${QL_LLM_PROCS:-4}   # 406 MB per process measured on the dev PC; the default of 24 froze the RTX 3080 Ti box
# no work if the machine is short of free memory
[ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -gt 8000 ] || { echo "less than 8 GB free: exiting"; exit 1; }
now() { date '+%H:%M:%S'; }

echo "$(now) start"
if [ ! -f data/tok512/data49.bin ]; then   # data already there (copied from the dev PC): nothing is redone
    [ -d data/TinyStories_all_data ] || $PY tinystories.py download
    [ -f data/tok512.model ] || echo y | $PY tinystories.py train_vocab --vocab_size=512   # y: deletes data/tiny.txt (740 MB)
    $PY tinystories.py pretokenize --vocab_size=512
fi
echo "$(now) data ready"; du -sh data/tok512

# speed test: 200 steps of the heaviest run, no checkpoints
$PY train.py config/gate_b3_tern.py --max_iters=200 --eval_interval=100000 --out_dir=out/speed_test \
    --always_save_checkpoint=False 2>&1 | grep -E 'QL-LLM|tokens per iteration|^200 \||^199 \|' || true
echo "$(now) speed test done"

for pair in "b3_f32 b3_tern" "e_f32 e_tern"; do
    for g in $pair; do
        $PY train.py config/gate_$g.py > log_gate_$g.txt 2>&1 &
        echo "$(now) started gate_$g pid $!"
    done
    wait
    echo "$(now) pair $pair done"
done
echo "$(now) end"
