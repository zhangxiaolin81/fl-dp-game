# Game-Theoretic Incentive Mechanism for Personalized Differential Privacy in Federated Learning

Reproduction package for the paper:

> **Game-Theoretic Incentive Mechanism for Personalized Differential Privacy in Federated Learning: Analytic Budget Threshold and Verifiable Compliance under f-DP Accounting**
> Xiaolin Zhang, Lei Lu.

The paper models the server-client interaction in federated learning as a Stackelberg game under tight f-DP (Gaussian Differential Privacy) accounting, derives the phase-transition threshold $\delta^*$ of the privacy budget in closed form, and adds a verifiable budget mechanism based on black-box privacy auditing.

## Repository structure

```
fl-dp-game/
├── src/                          # CPU pipeline (single deterministic thread)
│   ├── fastfail_sim.py           # §7.1  Parametric verification of δ*
│   ├── train_fl.py               # §7.2  FL training loop (MNIST, non-IID)
│   ├── train_fl2.py              # §7.2  FL training loop (variant, main curves)
│   ├── train_seeds.py            # §7.2–7.3  Multi-seed (5 seeds) MNIST/CIFAR-10 runs
│   ├── train_cifar.py            # §7.3  CIFAR-10 large-scale instantiation
│   ├── verify_sim.py             # §7.4  Verifiable budget mechanism simulation
│   ├── sensitivity.py            # §7.5  Sensitivity to k, α, N_c + γ̂ fit (writes gamma_fit.json)
│   ├── supp_stackelberg_game.py  # §7.6  Full-game Stackelberg equilibrium (8 clients)
│   ├── baseline_compare.py       # §7.7  Comparison with standard practice
│   ├── train_dpsgd.py            # §7.8  Canonical DP-SGD (CPU prototype; definitive
│   │                             #        numbers come from the GPU pipeline below)
│   ├── merge_gpu_results.py      # §7.8  Merge per-β GPU result files
│   ├── plot_robust.py            # figure generation (robustness/supplementary panels)
│   └── mnist_probe.py            # dataset probe utility
├── hpc/                          # GPU pipeline (HPC single-card, definitive §7.8 study)
│   ├── exp_dpsgd_gpu.py          # §7.8  Canonical DP-SGD with exact PLD accounting
│   ├── merge_scale_results.py    # scale-generalisation merge + threshold-stability report
│   ├── run_scale_sweep.sh        # client-scale sweep (16/32/64 clients)
│   ├── run_all.sh / run_parallel.sh  # main 3-benchmark sweeps
│   ├── job_h20.sbatch            # SLURM submission script
│   ├── requirements_gpu.txt      # GPU environment (torch CUDA + dp_accounting)
│   └── README_H20.md             # HPC setup guide (env, data download, submission)
├── results/                      # committed result JSONs consumed by the paper
└── paper/                        # LaTeX source of the manuscript (Springer sn-jnl)
```

## Requirements

- Python 3.10+
- `numpy`, `scipy`, `matplotlib` — CPU pipeline (`pip install -r requirements.txt`)
- GPU pipeline additionally needs CUDA torch and Google `dp_accounting`
  (see `hpc/requirements_gpu.txt` and the setup notes in `hpc/README_H20.md`)

```bash
pip install -r requirements.txt
```

The parametric studies (`fastfail_sim.py`, `verify_sim.py`, `sensitivity.py`,
`supp_*.py`, `baseline_compare.py`) finish in minutes on one CPU thread. The
training studies (`train_*.py`) are deterministic single-thread CPU runs
(within a day on a desktop machine). The canonical DP-SGD study of §7.8
(`hpc/exp_dpsgd_gpu.py`) requires one data-centre GPU (results in the paper
were produced on a single NVIDIA H20).

## Reproducing the paper

| Paper section | Command |
|---|---|
| §7.1 Fast-fail verification | `python src/fastfail_sim.py` |
| §7.2 MNIST instantiation | `python src/train_fl2.py` |
| §7.3 CIFAR-10 instantiation | `python src/train_cifar.py` |
| §7.2–7.3 Multi-seed (5 seeds) | `python src/train_seeds.py` |
| §7.4 Verifiable budget mechanism | `python src/verify_sim.py` |
| §7.5 Sensitivity sweeps + γ̂ fit | `python src/sensitivity.py theory` / `python src/sensitivity.py fit` |
| §7.6 Full-game equilibrium | `python src/supp_stackelberg_game.py` |
| §7.7 Baseline comparison | `python src/baseline_compare.py` |
| §7.8 Canonical DP-SGD (GPU) | `bash hpc/run_all.sh` (see `hpc/README_H20.md`) |
| §7.8 Client-scale sweep (16/32/64) | `bash hpc/run_scale_sweep.sh` → `python hpc/merge_scale_results.py` |

Each script writes its result JSON into `results/` and prints/saves the
figures referenced in the paper. The committed `results/*.json` are exactly
the files used to produce the numbers in the manuscript; the fitted
elasticity parameters (γ̂) used across scripts are persisted in
`results/gamma_fit.json` and re-derived by `python src/sensitivity.py fit`.
The client-scale sweep of §7.8 lands in
`results/results_*_gpu_c{16,32,64}.json` with the merged stability report
in `results/scale_summary.{json,md}`.

## Data

All experimental data are derived from the **public MNIST, EMNIST (balanced)
and CIFAR-10 benchmarks** (downloaded automatically by `torchvision` on first
run) plus synthetic parametric verification. No proprietary or personal data
are used.

## Key results

- Phase-transition threshold δ\* ≈ 1.18 under uniform tolerance
  (participation at the threshold 0.80) and ≈ 0.70 under log-normal
  tolerances; measured multi-seed localisation δ\* ≈ 0.90 (MNIST, interior
  regime) and ≈ 0.40 (CIFAR-10, boundary regime), both predicted in advance
  from the fitted elasticity γ̂ (`results/gamma_fit.json`).
- f-DP (GDP) accounting is consistently tighter than the first-order RDP
  route at the same target (mean ratio ≈ 1.11, range 1.07–1.14 across the
  tested settings; see `results/results_fastfail.json`).
- The threshold survives the change of noise model: under canonical DP-SGD
  (per-sample clipping + exact PLD accounting) all three benchmarks localise
  at the same participation-saturated boundary β\* = 0.5, and the regime
  classification tracks the analytic condition. The localisation is stable
  from 8 to 64 clients: the utility peak always sits on the participation-
  saturation edge, and U\* is preserved or improves with scale
  (`results/scale_summary.md`).
- The closed-form accounting bound under-reports the true privacy consumption
  by more than two orders of magnitude (471× on CIFAR-10 at β = 3.0); verifiable
  deployment therefore requires exact PLD accounting.

## License

Released under the MIT License.

## Citation

If you use this code, please cite the paper (citation block to be updated
upon acceptance).
