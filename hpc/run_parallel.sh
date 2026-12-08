#!/bin/bash
# Parallel-by-beta launcher: one process per beta value, 5 seeds each.
# Usage: bash run_parallel.sh <mnist|emnist|cifar10>
# Run one dataset at a time (or mnist+emnist together) on the single H20.
set -e
DS=${1:-mnist}
PY=${PY:-/640003/11-4/flenv/bin/python}
cd "$(dirname "$0")"
mkdir -p results_gpu

BETAS="0.3 0.5 0.9 1.2 1.7 2.1 3.0"
for b in $BETAS; do
  echo "launch beta=$b  ->  log_${DS}_b${b}.txt"
  nohup $PY exp_dpsgd_gpu.py --dataset "$DS" --betas "$b" --seeds 5 \
        --suffix "_b${b}" > "log_${DS}_b${b}.txt" 2>&1 &
done
echo "launched 7 beta-processes for $DS; check with: tail -n 3 log_${DS}_b*.txt"
wait
echo "ALL beta runs for $DS finished. Results in results_gpu/results_${DS}_gpu_b*.json"
