# H20 超算实验包 — 规范 DP-SGD 主实验（GPU 版）

本包是修订稿的**最终实验管线**：在 H20 单卡上以规范 DP-SGD（per-sample clipping + 高斯噪声 + 精确会计）重跑论文主实验，覆盖 MNIST / EMNIST(balanced) / CIFAR-10 三个基准、Dirichlet non-IID 划分、5 种子。结果 JSON 的字段与论文 `results/results_dpsgd.json` 同构，回传后可直接更新论文数字与图。

## 1. 环境准备（登录节点执行）

```bash
# 建议使用平台提供的 conda 或 module 环境，Python >= 3.9
pip install -r requirements_gpu.txt "typing_extensions>=4.13"
python -c "import torch, dp_accounting; print('env OK')"   # 必须通过
```

依赖仅 `torch / torchvision / numpy / scipy / matplotlib / dp_accounting`（CUDA 版 torch，按平台说明选择 cu118/cu121 轮子）。

**注意**：`dp_accounting` 安装时可能把 `typing_extensions` 降级到 <4.13，导致 torch 报 `cannot import name 'TypeIs'`——所以上面必须带上 `"typing_extensions>=4.13"` 并跑验证行。

隐私会计使用 **Google `dp_accounting` 的紧 PLD 会计器**（PoissonSampledDpEvent × GaussianDpEvent），与 Opacus 的 RDPAccountant 独立交叉验证一致；训练本身不依赖 Opacus（per-sample 梯度用 `torch.func` 实现）。

## 2. 数据准备（仅需一次）

计算节点通常无外网。先在**登录节点**执行一次下载（脚本自带 `download=True`）：

```bash
python exp_dpsgd_gpu.py --dataset mnist --rounds 1 --steps_per_round 1 --betas 0.9 --seeds 1   # 仅触发下载
python exp_dpsgd_gpu.py --dataset emnist --rounds 1 --steps_per_round 1 --betas 0.9 --seeds 1
python exp_dpsgd_gpu.py --dataset cifar10 --rounds 1 --steps_per_round 1 --betas 0.9 --seeds 1
```

若登录节点也无外网：在本地下载后，将 `data/MNIST`、`data/EMNIST`、`data/cifar-10-batches-py`（及压缩包）一并上传到 `hpc/data/`。数据集总大小约 1.5 GB。

## 3. 提交作业

`job_h20.sbatch` 是 Slurm 模板（单卡 H20），按平台实际分区名/队列名修改头部后提交：

```bash
sbatch job_h20.sbatch        # 一次跑完三个基准
```

无 Slurm 的平台（如 PBS/直连交互节点）可直接：

```bash
bash run_all.sh              # 或逐条执行其中的 python 命令
```

## 4. 预计耗时（H20 单卡，默认参数）

| 实验 | 命令 | 规模 | 预计耗时 |
|---|---|---|---|
| MNIST | `--dataset mnist` | 7β × 5种子 × 20轮 | ≈ 1.5–2.5 h |
| EMNIST | `--dataset emnist` | 7β × 5种子 × 20轮 | ≈ 1.5–2.5 h |
| CIFAR-10 | `--dataset cifar10` | 7β × 5种子 × 20轮 | ≈ 3–4 h |

合计约 6–9 小时，单卡一天内完成。H20 显存充裕（96 GB），可把三个数据集拆成 2–3 个并发进程同卡跑，或用 `--seeds 5` 保持默认。

## 5. 关键参数（默认值即论文设置）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--clients 8` | 8 客户端 | Dirichlet(0.5) non-IID 划分 |
| `--rounds 20` | T=20 | 全局轮数 |
| `--clip 1.0` | C=1 | per-sample 梯度裁剪范数 |
| `--k 0.35`（CIFAR 0.25） | z=k/β | 噪声映射，β 越大噪声越小 |
| `--tau_lo/hi 0.4/3.5` | τ_c ~ U[0.4,3.5] | 参与规则：τ_c ≥ β |
| `--betas` | 0.3–3.0 七点 | 预算扫描网格 |
| `--steps_per_round 50` | 每客户端每轮本地步数 | 控制单次运行时长 |

## 6. 产出与回传

```
results_gpu/
  results_mnist_gpu.json      # rows[]: 每 β 的 acc/U 均值±标准差、参与率、ε；threshold: β*, U*, regime
  results_emnist_gpu.json
  results_cifar10_gpu.json
  fig_*_gpu.png               # 加 --plots 时生成
```

把三个 JSON（和图）发回，我将：
1. 用 GPU 结果替换论文 §7.8（DP-SGD 实验）的数字与图；
2. 在 §7.2–7.3 增加 EMNIST 列，回应"更大基准"；
3. 复核 regime 预测（interior/boundary）与解析判据的一致性；
4. 重编译论文并核对全文数字。

## 7. 与旧实验的差异（论文表述同步）

| 旧（CPU 仓库） | 新（本包） |
|---|---|
| 对平均模型加尺度化噪声（近似） | 规范 DP-SGD：per-sample clipping + 噪声 |
| 会计 ρ=Tq²/(2z²)（偏低约 4 倍，已弃用） | Google dp_accounting 紧 PLD 会计（与 Opacus 交叉验证） |
| 每种子重抽客户端划分与 τ | 固定客户端总体（pop_seed=0），仅训练随机性随种子变化 |
| 单 CPU 线程、一天 | H20 单卡并行（按 β 7 进程）、约半天 |
| MNIST + CIFAR-10 | MNIST + EMNIST + CIFAR-10 |
| 单种子主实验 + 5 种子复验 | 默认 5 种子出误差棒 |
