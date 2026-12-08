"""Merge H20 GPU DP-SGD results (3 datasets x 7 betas x 5 seeds) and produce
the paper figure(s) + merged JSON for paper section 'Standard DP-SGD with exact
accounting'.

Inputs : results/mnist_gpu/results_gpu/results_{mnist,emnist,cifar10}_gpu_b*.json
         (extracted from mnist_gpu_results.tar.gz / emnist_gpu_results.tar.gz /
          cifar_gpu_results.tar.gz)
Outputs: results/results_dpsgd_gpu.json
         figures/fig_dpsgd.png      (utility structure: acc / participation / U per dataset)
         figures/fig_dpsgd_eps.png  (epsilon(beta): tight PLD vs Abadi first-order bound)
"""
import json, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "mnist_gpu", "results_gpu")
RES = os.path.join(ROOT, "results")
FIGD = os.path.join(ROOT, "figures")

DATASETS = ["mnist", "emnist", "cifar10"]
LABELS = {"mnist": "MNIST", "emnist": "EMNIST (balanced)", "cifar10": "CIFAR-10"}
K_NOISE, TAU_LO, DELTA = 0.35, 0.4, 1e-5
COL = {"acc": "#185FA5", "part": "#993C1D", "U": "#0F6E56"}

merged = {}
for ds in DATASETS:
    files = glob.glob(os.path.join(SRC, f"results_{ds}_gpu_b*.json"))
    assert len(files) == 7, f"{ds}: expected 7 per-beta JSONs, found {len(files)}"
    files.sort(key=lambda x: float(re.search(r"_b([\d.]+)\.json$", x).group(1)))
    rows = [json.load(open(f))["rows"][0] for f in files]
    setting = json.load(open(files[0]))["setting"]

    # threshold on the FULL grid (per-beta files only saw their own single row)
    u_idx = int(np.argmax([r["U_mean"] for r in rows]))
    best = rows[u_idx]
    # sigma-margin of the peak over the smallest beta
    r0 = rows[0]
    margin = best["U_mean"] - r0["U_mean"]
    margin_sd = float(np.hypot(best["U_std"], r0["U_std"]))
    # participation saturation: last beta with part == 1.0, first drop
    sat = [r["beta"] for r in rows if r["participation"] >= 1.0 - 1e-9]
    cliff = next((r["beta"] for r in rows if r["participation"] < 1.0 - 1e-9), None)
    # regime: boundary iff the peak does not exceed the saturation edge
    # (min_i tau_i > sat[-1] because participation is still 1.0 there)
    regime = "boundary" if best["beta"] <= sat[-1] else "interior"
    # underestimate factor of the Abadi first-order bound vs tight PLD
    under = [round(r["eps_1e_5"] / r["eps_abadi_bound_1e_5"], 1) for r in rows]

    merged[ds] = {"setting": setting, "rows": rows,
                  "threshold": {"beta_star_empirical": best["beta"],
                                "U_star": best["U_mean"], "U_star_std": best["U_std"],
                                "margin_over_beta_min": round(margin, 4),
                                "margin_sigma": round(margin / margin_sd, 2),
                                "saturation_plateau": sat, "first_cliff_beta": cliff,
                                "regime": regime},
                  "abadi_underestimate_factor": under}

# ---------------- fig 1: utility structure ----------------
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharex=True)
for ax, ds in zip(axes, DATASETS):
    rows = merged[ds]["rows"]
    b = [r["beta"] for r in rows]
    ax.plot(b, [r["acc_mean"] for r in rows], "o-", color=COL["acc"], label="test accuracy")
    ax.plot(b, [r["participation"] for r in rows], "s-", color=COL["part"], label="participation")
    ax.plot(b, [r["U_mean"] for r in rows], "^-", color=COL["U"], lw=2.2, label="system utility $U$")
    ax.errorbar(b, [r["U_mean"] for r in rows], yerr=[r["U_std"] for r in rows],
                fmt="none", ecolor=COL["U"], elinewidth=0.9, capsize=2.5)
    t = merged[ds]["threshold"]
    ax.axvline(t["beta_star_empirical"], color=COL["U"], ls="--", lw=1.3)
    if t["first_cliff_beta"] is not None:
        ax.axvline(t["first_cliff_beta"], color=COL["part"], ls=":", lw=1.2)
    ax.set_title(f"{LABELS[ds]}  ($\\beta^*{{=}}{t['beta_star_empirical']}$, {t['regime']})", fontsize=10)
    ax.set_xlabel("encouraged budget $\\beta$")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("value")
axes[0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
os.makedirs(FIGD, exist_ok=True)
fig.savefig(os.path.join(FIGD, "fig_dpsgd.png"), dpi=150)
plt.close(fig)

# ---------------- fig 2: epsilon accounting ----------------
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharex=True)
for ax, ds in zip(axes, DATASETS):
    rows = merged[ds]["rows"]
    b = [r["beta"] for r in rows]
    ax.plot(b, [r["eps_1e_5"] for r in rows], "o-", color="#8A1F1F",
            label="tight PLD accountant")
    ax.plot(b, [r["eps_abadi_bound_1e_5"] for r in rows], "s--", mfc="none",
            color="#444444", label="Abadi first-order bound")
    ax.axvspan(K_NOISE, 3.0, color="#F2C4C4", alpha=0.35, lw=0)
    ax.set_yscale("log")
    ax.annotate("$z{<}1$\n(bound invalid)", xy=(1.62, 0.06), xycoords="axes fraction",
                ha="center", fontsize=8, color="#8A1F1F")
    ax.set_title(LABELS[ds], fontsize=10)
    ax.set_xlabel("encouraged budget $\\beta$")
    ax.grid(alpha=0.25, which="both")
    ax.set_xticks([0.3, 0.9, 1.7, 3.0])
    ax.set_xticklabels(["0.3", "0.9", "1.7", "3.0"], fontsize=9)
axes[0].set_ylabel("$\\varepsilon$ at $\\delta=10^{-5}$ (log scale)")
axes[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIGD, "fig_dpsgd_eps.png"), dpi=150)
plt.close(fig)

with open(os.path.join(RES, "results_dpsgd_gpu.json"), "w") as fh:
    json.dump(merged, fh, indent=1)

for ds in DATASETS:
    t = merged[ds]["threshold"]
    print(f"[{ds}] beta*={t['beta_star_empirical']} U*={t['U_star']}±{t['U_star_std']} "
          f"regime={t['regime']} margin_over_b0.3={t['margin_over_beta_min']} "
          f"({t['margin_sigma']}sigma) plateau={t['saturation_plateau']} "
          f"cliff@{t['first_cliff_beta']} underest={merged[ds]['abadi_underestimate_factor']}")
print("WROTE results/results_dpsgd_gpu.json, figures/fig_dpsgd.png, figures/fig_dpsgd_eps.png")
