#!/bin/bash
# run_gate3.sh - gate 3 (model/GATE.md): the two-phase BitNet b1.58 recipe. On the training machine:
#   cd ~/ql-llm/llama2c && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 && setsid nohup bash run_gate3.sh > gate3.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
PY=~/ql-llm/venv/bin/python
now() { date '+%H:%M:%S'; }
while pgrep -u "$USER" -f "train.py config/gate" > /dev/null; do sleep 15; done   # wait for gate 2
[ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -gt 8000 ] || { echo "less than 8 GB free: exiting"; exit 1; }
run() {  # run <config>
    $PY -u train.py config/gate_$1.py --schedule=bitnet2 --out_dir=out/gate3_$1 > log_gate3_$1.txt 2>&1 &
    echo "$(now) started gate3_$1 pid $!"
}
echo "$(now) start"
run b3_tern; run b3_f32; wait
run e_tern;  run e_f32;  wait
echo "$(now) end"
