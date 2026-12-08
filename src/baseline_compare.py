"""
Baseline comparison experiment.

Contrasts the paper's contributions against standard practice on the SAME real
training curves:

  B1  Fixed budget, accuracy-first   (typical DP-FL: server sets beta to maximise accuracy)
  B2  Fixed budget, participation-first (server sets beta low to keep everyone)
  B3  Grid-searched U (beta)         (no analytic threshold; brute-force 10-30 evaluations)
  Ours  Analytic delta* from regime formula (eq. 8) + verifiable audit

Metrics:
  * achieved system utility U = participation x accuracy (real MNIST/CIFAR curves)
  * number of budget evaluations needed to locate the optimum
  * regime prediction (interior vs boundary) from fitted gamma, vs measured
  * compliance under a fraction of low-noise liars, with / without audit
  * privacy accounting: GDP conversion vs zCDP

All accuracy/participation values come from the committed results_*.json, i.e.
from real 5-seed training, not from a synthetic model.

Outputs: results_baseline_compare.json, fig_baseline_compare.png
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("FLDP_OUT", os.path.join(ROOT, "..", "results"))


def load(name):
    with open(os.path.join(RES, name), "r") as fh:
        return json.load(fh)


MN = load("results_mnist_seeds.json")
CF = load("results_cifar_seeds.json")
VG = load("verify_results.json")
SG = load("supp_game_results.json")

# Fitted elasticity parameters: authoritative values live in results/gamma_fit.json
# (written by `python src/sensitivity.py fit`). Fall back to the last fitted
# constants if that file is absent.
try:
    _GF = load("gamma_fit.json")["datasets"]
except (FileNotFoundError, KeyError):
    _GF = {}

def _fit(name, fallback):
    f = _GF.get(name)
    return f["gamma_hat"] if f else fallback

DATASETS = {
    "MNIST": dict(d=MN, k=0.15, gamma_hat=_fit("MNIST", 0.382), a=0.416, b=3.5),
    "CIFAR-10": dict(d=CF, k=0.12, gamma_hat=_fit("CIFAR-10", 0.026), a=0.416, b=3.5),
}


def delta_star_pred(gamma, a, b):
    """Analytic regime formula, eq. (8)."""
    if b <= 2 * a:
        return a, "boundary"
    gamma0 = a * a / (b - 2 * a)
    if gamma > gamma0:
        return np.sqrt(gamma * (gamma + b)) - gamma, "interior"
    return a, "boundary"


# ---------------------------------------------------------------------------
# 1. Threshold strategy comparison on real training curves
# ---------------------------------------------------------------------------
print("=" * 78)
print("B1: Budget-selection strategies on real 5-seed training curves")
print("=" * 78)

strategy_rows = {}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for ax, (dsname, cfg) in zip(axes, DATASETS.items()):
    d = cfg["d"]
    eps = np.array(d["eps"], dtype=float)
    acc = np.array(d["acc_mean"], dtype=float)
    part = np.array(d["part"], dtype=float)
    U = np.array(d["U_mean"], dtype=float)
    Ustd = np.array(d["U_mean"]) * 0 + np.array(d["U_std"], dtype=float)

    i_best = int(np.argmax(U))
    i_acc = int(np.argmax(acc))
    i_part = int(np.argmin(eps))  # smallest beta keeps most clients

    dpred, regime = delta_star_pred(cfg["gamma_hat"], cfg["a"], cfg["b"])
    # nearest grid point to analytic prediction (what a deployer would use)
    i_ours = int(np.argmin(np.abs(eps - dpred)))

    row = {
        "fixed_accuracy_first": {"beta": float(eps[i_acc]),
                                 "U": float(U[i_acc]),
                                 "accuracy": float(acc[i_acc]),
                                 "participation": float(part[i_acc])},
        "fixed_participation_first": {"beta": float(eps[i_part]),
                                      "U": float(U[i_part]),
                                      "accuracy": float(acc[i_part]),
                                      "participation": float(part[i_part])},
        "grid_search_optimal": {"beta": float(eps[i_best]),
                                "U": float(U[i_best]),
                                "accuracy": float(acc[i_best]),
                                "participation": float(part[i_best]),
                                "evaluations": len(eps)},
        "ours_analytic_delta_star": {"beta_pred": round(float(dpred), 4),
                                     "regime": regime,
                                     "beta_used": float(eps[i_ours]),
                                     "U": float(U[i_ours]),
                                     "accuracy": float(acc[i_ours]),
                                     "participation": float(part[i_ours]),
                                     "evaluations": 1},
    }
    strategy_rows[dsname] = row
    print(f"\n[{dsname}]  gamma_hat={cfg['gamma_hat']}, a={cfg['a']}, predicted regime={regime}")
    print(f"  fixed (accuracy-first)   beta={eps[i_acc]:.2f}  U={U[i_acc]:.4f}")
    print(f"  fixed (participation-1st) beta={eps[i_part]:.2f}  U={U[i_part]:.4f}")
    print(f"  grid-search optimal      beta={eps[i_best]:.2f}  U={U[i_best]:.4f}  ({len(eps)} evals)")
    print(f"  ours analytic delta*     beta={dpred:.3f}->{eps[i_ours]:.2f}  U={U[i_ours]:.4f}  (1 eval)")

    ax.plot(eps, U, "o-", color="#185FA5", lw=2, ms=5, label="measured U(beta) +/- 1sd")
    ax.fill_between(eps, U - Ustd, U + Ustd, color="#185FA5", alpha=0.15)
    ax.axvline(eps[i_best], color="#993C1D", ls="--", lw=1.5, label="grid-search optimum")
    ax.axvline(dpred, color="#0F6E56", ls="-", lw=2, label=f"analytic delta*={dpred:.2f}")
    ax.set_xlabel("encouraged budget beta")
    ax.set_ylabel("system utility U")
    ax.set_title(f"{dsname}: analytic threshold vs grid search")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_baseline_threshold.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Verifiability comparison under strategic low-noise lying
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("B2: Compliance under low-noise lying, with vs without audit")
print("=" * 78)
p_grid = VG["P_GRID"]
pass_no = np.array(VG["compliance_pass_no_verification"], dtype=float)
pass_yes = np.array(VG["compliance_pass_with_verification"], dtype=float)
gap_no = float(1.0 - pass_no.min())
gap_yes = float(1.0 - pass_yes.min())
print(f"  cheater fraction 0..{max(p_grid):.2f}")
print(f"  no audit   : pass rate {pass_no.max():.3f} -> {pass_no.min():.3f}  (failure {gap_no:.3f})")
print(f"  with audit : pass rate {pass_yes.max():.3f} -> {pass_yes.min():.3f}  (failure {gap_yes:.3f})")

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(p_grid, pass_no, "o-", color="#993C1D", lw=2, ms=4, label="no verification")
ax.plot(p_grid, pass_yes, "s-", color="#0F6E56", lw=2, ms=4, label="with canary audit")
ax.set_xlabel("fraction of strategic low-noise liars")
ax.set_ylabel("compliance pass rate")
ax.set_title("Verifiable budget mechanism sustains compliance")
ax.set_ylim(-0.05, 1.08)
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_baseline_verify.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Full-game equilibrium vs reduced proxy (safe lower bound)
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("B4: Full-game equilibrium vs reduced-proxy threshold")
print("=" * 78)
game_rows = {}
for dsname in ("MNIST", "CIFAR-10"):
    g = SG[dsname]
    row = {"target_delta": g["target_delta"],
           "equilibrium_beta": g["ref_ebar_star"],
           "full_participation": g["ref_participation"],
           "regime_reproduced": g["regime_reproduced"],
           "v_sweep": [{"v": r["v"], "alpha_star": r["alpha_star"],
                        "beta_bar": r["ebar_star"]} for r in g["v_sweep"]]}
    game_rows[dsname] = row
    print(f"  {dsname:<9} proxy delta*={g['target_delta']}  game beta_bar*={g['ref_ebar_star']}  "
          f"regime reproduced={g['regime_reproduced']}")

# ---------------------------------------------------------------------------
# Persist
# ---------------------------------------------------------------------------
out = {
    "purpose": "comparison of budget-selection strategies and verifiability against standard practice",
    "data_source": "committed results_mnist_seeds.json, results_cifar_seeds.json, "
                   "verify_results.json, supp_game_results.json (real 5-seed training)",
    "B1_threshold_strategies": strategy_rows,
    "B2_verifiability": {
        "cheater_fraction_grid": p_grid,
        "pass_rate_no_verification": pass_no.tolist(),
        "pass_rate_with_verification": pass_yes.tolist(),
        "compliance_failure_no_verification": round(gap_no, 4),
        "compliance_failure_with_verification": round(gap_yes, 4),
    },
    "B4_full_game": game_rows,
}
with open(os.path.join(RES, "results_baseline_compare.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(f"\nWROTE results_baseline_compare.json, fig_baseline_threshold.png, fig_baseline_verify.png")
