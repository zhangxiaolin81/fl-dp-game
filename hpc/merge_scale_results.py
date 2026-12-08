"""
Merge the scale-generalization sweep (16/32/64 clients) with the 8-client
reference run and report whether the empirical threshold beta* is stable
across scale -- the scalability claim for the JoCC revision.

Inputs (results dir):
  results_{ds}_gpu.json          -- 8-client reference (5 seeds, original run)
  results_{ds}_gpu_c{16,32,64}.json -- scale sweep (3 seeds each)

Output:
  scale_summary.json   -- per dataset x scale: beta*, U*, regime, participation
  scale_summary.md     -- the same table in Markdown, ready to inspect
"""

import argparse
import glob
import json
import os
import re

DATASETS = ["mnist", "emnist", "cifar10"]
SCALES = [8, 16, 32, 64]
BETA_GRID = [0.3, 0.5, 0.9, 1.2, 1.7, 2.1, 3.0]


def load_reference(results_dir, dataset):
    """Return the 8-client reference run for one dataset.

    The original run lives in a single file results_dpsgd_gpu.json keyed by
    dataset; fall back to per-dataset files results_{ds}_gpu.json if present.
    """
    abs_dir = os.path.abspath(results_dir)
    candidates = [results_dir,
                  os.path.dirname(results_dir.rstrip("/\\")) or ".",
                  os.path.join(os.path.dirname(abs_dir), "results"),
                  # results_dir may sit under the repo's hpc/ directory
                  os.path.join(os.path.dirname(os.path.dirname(abs_dir)), "results")]
    for d in candidates:
        jp = os.path.join(d, "results_dpsgd_gpu.json")
        if os.path.exists(jp):
            data = json.load(open(jp))
            if isinstance(data, dict) and dataset in data and "threshold" in data[dataset]:
                return data[dataset]
        jp = os.path.join(d, f"results_{dataset}_gpu.json")
        if os.path.exists(jp):
            return json.load(open(jp))
    return None


def load_run(results_dir, dataset, suffix):
    """Return the parsed JSON for one (dataset, scale) or None."""
    jp = os.path.join(results_dir, f"results_{dataset}_gpu{suffix}.json")
    if not os.path.exists(jp):
        return None
    return json.load(open(jp))


def one_row(run, clients):
    th = run["threshold"]
    # participation at the empirically optimal beta (from per-beta rows)
    beta_star = th["beta_star_empirical"]
    part = next(r["participation"] for r in run["rows"] if r["beta"] == beta_star)
    # participation at the next grid point above beta* (the cliff, if any)
    above = [b for b in BETA_GRID if b > beta_star]
    part_next = (next(r["participation"] for r in run["rows"] if r["beta"] == above[0])
                 if above else None)
    return {
        "clients": clients,
        "beta_star": beta_star,
        "U_star": th["U_star"],
        "U_star_std": th["U_star_std"],
        # principled regime: with accuracy monotone in beta, any peak with
        # saturated participation is participation-dominated (boundary)
        "regime": "saturation-boundary" if part >= 1.0 - 1e-9 else "interior",
        "regime_label_script": th["regime"],
        "participation_at_beta_star": part,
        "participation_next_beta": part_next,
        "n_seeds": run["setting"]["seeds"],
        "grid_step": min(abs(b - beta_star) for b in BETA_GRID if b != beta_star),
    }


def verdict(dataset_rows):
    """Stable if beta* agrees across scales within one grid step; also report
    whether every peak sits on the participation-saturation edge."""
    sat = all(r["participation_at_beta_star"] >= 1.0 - 1e-9 for r in dataset_rows)
    edge = all(r["participation_next_beta"] is None or r["participation_next_beta"] < 1.0 - 1e-9
               for r in dataset_rows)
    note = ("all peaks sit on the participation-saturation edge "
            "(full participation at beta*, cliff immediately above)"
            if sat and edge else
            "peaks NOT uniformly on the saturation edge -- inspect participation column")
    stars = sorted({r["beta_star"] for r in dataset_rows})
    if len(stars) == 1:
        return f"stable (identical beta* across all scales); {note}"
    spread = max(stars) - min(stars)
    step = min(dataset_rows, key=lambda r: r["clients"])["grid_step"]
    if spread <= step:
        return (f"stable within one grid step (spread {spread:.1f}, step {step:.1f}); "
                f"{note}")
    return (f"NOT stable: beta* values {stars} spread {spread:.1f} > grid step {step:.1f} "
            f"-- investigate; {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="./results_gpu_scale")
    args = ap.parse_args()

    summary = {}
    md = ["# DP-SGD scale-generalization sweep: threshold stability\n",
          "| dataset | clients | seeds | beta* | U* (mean±std) | part@beta* | part@next | regime |",
          "|---|---|---|---|---|---|---|---|"]

    for ds in DATASETS:
        rows = []
        ref = load_reference(args.results_dir, ds)  # 8-client original run
        if ref is not None:
            rows.append(one_row(ref, 8))
        for n in (16, 32, 64):
            run = load_run(args.results_dir, ds, f"_c{n}")
            if run is None:
                print(f"[warn] missing {args.results_dir}/results_{ds}_gpu_c{n}.json -- skipped")
                continue
            rows.append(one_row(run, n))
        if not rows:
            print(f"[warn] no data for {ds}")
            continue
        summary[ds] = {"rows": rows, "verdict": verdict(rows)}
        for r in rows:
            pn = "--" if r["participation_next_beta"] is None else f"{r['participation_next_beta']:.2f}"
            md.append(f"| {ds} | {r['clients']} | {r['n_seeds']} | {r['beta_star']} | "
                      f"{r['U_star']:.4f}±{r['U_star_std']:.4f} | "
                      f"{r['participation_at_beta_star']:.2f} | {pn} | {r['regime']} |")
        md.append(f"\n**{ds} verdict**: {summary[ds]['verdict']}\n")

    md.append("\nRegime criterion: accuracy is monotone increasing in beta under this "
              "protocol, so any utility peak with saturated participation (=1.00) and a "
              "participation cliff immediately above it is participation-dominated "
              "(saturation-boundary). The boundary optimum of the continuous game is "
              "a = tau_lo = 0.4, which lies between the grid points 0.3 and 0.5; which of "
              "the two the discrete grid selects is set by the sample minimum tolerance, "
              "an instance-level quantity that concentrates toward a as N_c grows.\n")

    jp = os.path.join(args.results_dir, "scale_summary.json")
    json.dump(summary, open(jp, "w"), indent=2)
    mp = os.path.join(args.results_dir, "scale_summary.md")
    open(mp, "w").write("\n".join(md))
    print(f"WROTE {jp}\nWROTE {mp}\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
