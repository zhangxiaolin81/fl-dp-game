#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Scale-generalization sweep for the DP-SGD experiments (JoCC revision).
#
# Purpose: verify that the empirical threshold beta* is stable as the client
# population grows from 8 (main experiment) to 16/32/64 clients.
# Matches the paper protocol exactly:
#   * noise map z = k/beta with k = 0.35 (MNIST/EMNIST), 0.25 (CIFAR-10)
#   * 20 rounds x 50 local steps, batch 64, lr 0.05, clip C = 1
#   * fixed client population per scale (pop_seed = 0, partition & tau_i
#     identical across seeds; only training stochasticity varies)
#   * 7-point beta grid, 3 seeds (the 8-client reference already has 5 seeds
#     in results_dpsgd_gpu.json and is NOT rerun)
#
# Usage (H20 single card):
#   bash run_scale_sweep.sh            # sequential, ~half a day total
#   bash run_scale_sweep.sh &          # or launch individual blocks in
#                                      # parallel shells -- each run writes a
#                                      # distinct file via --suffix
# Outputs: results_gpu_scale/results_{dataset}_gpu_c{16,32,64}.json
# ---------------------------------------------------------------------------

set -e
export PYTHONUNBUFFERED=1

SEEDS=3
BETAS="0.3 0.5 0.9 1.2 1.7 2.1 3.0"

for N in 16 32 64; do
    for DS in mnist emnist cifar10; do
        echo "=== dataset=${DS} clients=${N} ==="
        python exp_dpsgd_gpu.py \
            --dataset "${DS}" \
            --clients "${N}" \
            --seeds "${SEEDS}" \
            --betas ${BETAS} \
            --pop_seed 0 \
            --suffix "_c${N}" \
            --outdir ./results_gpu_scale
    done
done

echo "=== all runs finished, merging ==="
python merge_scale_results.py --results_dir ./results_gpu_scale
