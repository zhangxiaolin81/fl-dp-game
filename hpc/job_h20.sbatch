#!/bin/bash
#SBATCH --job-name=fl_dpsgd
#SBATCH --partition=gpu            # <-- 按平台实际分区名修改
#SBATCH --gres=gpu:1               # H20 单卡
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=fl_dpsgd_%j.log

# 规范 DP-SGD 主实验：三个基准顺序执行（合计约 6-9 小时）
set -e
echo "=== node: $(hostname)  gpu: $(nvidia-smi -L | head -1) ==="

python exp_dpsgd_gpu.py --dataset mnist   --seeds 5 --plots
python exp_dpsgd_gpu.py --dataset emnist  --seeds 5 --plots
python exp_dpsgd_gpu.py --dataset cifar10 --seeds 5 --plots

echo "=== ALL DONE ==="
ls -la results_gpu/
