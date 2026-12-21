#!/bin/bash
# run_gate2.sh - gate 2 (model/GATE.md): only the learning rate changes. On the training machine:
#   cd ~/ql-llm/llama2c && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 && setsid nohup bash run_gate2.sh > gate2.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
PY=~/ql-llm/venv/bin/python
[ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -gt 8000 ] || { echo "less than 8 GB free: exiting"; exit 1; }
now() { date '+%H:%M:%S'; }
run() {  # run <config> <lr> <name>
    $PY -u train.py config/gate_$1.py --learning_rate=$2 --out_dir=out/gate2_$3 > log_gate2_$3.txt 2>&1 &
    echo "$(now) started gate2_$3 pid $!"
}
echo "$(now) start"
run b3_tern 1e-3 b3_tern_lr1e-3; run b3_tern 3e-4 b3_tern_lr3e-4; wait
run e_tern 1e-3 e_tern_lr1e-3;   run e_tern 3e-4 e_tern_lr3e-4;   wait
run b3_f32 1e-3 b3_f32_lr1e-3;   run e_f32 1e-3 e_f32_lr1e-3;     wait
echo "$(now) end"
