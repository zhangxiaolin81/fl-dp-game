#!/bin/bash
# 无 Slurm 平台使用：直接顺序执行三个基准
set -e
python exp_dpsgd_gpu.py --dataset mnist   --seeds 5 --plots 2>&1 | tee log_mnist.txt
python exp_dpsgd_gpu.py --dataset emnist  --seeds 5 --plots 2>&1 | tee log_emnist.txt
python exp_dpsgd_gpu.py --dataset cifar10 --seeds 5 --plots 2>&1 | tee log_cifar10.txt
