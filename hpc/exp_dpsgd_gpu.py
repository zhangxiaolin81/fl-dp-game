"""
GPU re-run of the paper's main experiments under canonical DP-SGD.

This is the definitive experimental pipeline for the revised submission:
per-sample gradient clipping (Abadi et al. DP-SGD), batch subsampling,
exact zCDP/GDP accounting, federated averaging over Dirichlet non-IID
clients, participation governed by heterogeneous privacy-tolerance
ceilings tau_c.

Design (differs from the earlier CPU repository on purpose):
  * canonical DP-SGD per-sample clipping instead of scale-free noise
    added to the averaged model
  * GPU (H20 single card) instead of a single CPU thread
  * three benchmarks: MNIST, EMNIST(balanced), CIFAR-10
  * multi-seed by default (5 seeds), threshold located from the seed-mean
    utility curve U(beta) = participation x accuracy

Per-sample gradients are computed with torch.func (vmap + grad), so the
only dependency is torch itself -- no Opacus needed on the cluster.

Outputs (schema mirrors results/results_dpsgd.json so the paper update is
mechanical):
  results_{dataset}_gpu.json
  fig_{dataset}_gpu.png            (only with --plots)
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torchvision import datasets, transforms


# --------------------------------------------------------------------------
# Models (GroupNorm only -- no running buffers, so vmap per-sample grads work)
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """MNIST / EMNIST (28x28)."""
    def __init__(self, n_cls=10):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


class CifarCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


# --------------------------------------------------------------------------
# Canonical DP-SGD step (per-sample clipping + Gaussian noise, Abadi et al.)
# --------------------------------------------------------------------------
def make_loss_grad(model):
    def loss_one(params, x, y):
        out = functional_call(model, (params, {}), (x.unsqueeze(0),))
        return F.cross_entropy(out, y.unsqueeze(0))

    return vmap(grad(loss_one), in_dims=(None, 0, 0))


def dpsgd_step(model, per_sample_grad, x, y, C, z, lr, device):
    """One canonical DP-SGD step: clip each per-sample gradient to C,
    add Gaussian noise N(0, (zC)^2) to the sum, average over the batch."""
    params = {k: v for k, v in model.named_parameters()}
    psg = per_sample_grad(params, x.to(device), y.to(device))   # dict, batch dim first
    B = x.shape[0]
    sq_norms = torch.zeros(B, device=device)
    for v in psg.values():
        sq_norms = sq_norms + v.flatten(1).pow(2).sum(1)
    clip = torch.clamp(C / (sq_norms.sqrt() + 1e-12), max=1.0)  # [B]
    noisy = {}
    for k, v in psg.items():
        coef = clip.view(-1, *([1] * (v.dim() - 1)))
        s = (v * coef).sum(0) + torch.randn_like(v[0]) * (z * C)
        noisy[k] = s / B
    with torch.no_grad():
        for k, p in model.named_parameters():
            p.grad = noisy[k]
    model._opt.step()
    model._opt.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------
# FL scaffolding
# --------------------------------------------------------------------------
def dirichlet_split(labels, n_clients, alpha, rng):
    idx = [[] for _ in range(n_clients)]
    for c in np.unique(labels):
        ci = np.where(labels == c)[0]
        rng.shuffle(ci)
        p = rng.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(p) * len(ci)).astype(int)[:-1]
        for i, part in enumerate(np.split(ci, cuts)):
            idx[i].extend(part.tolist())
    return idx


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1)
            correct += (pred == y.to(device)).sum().item()
            total += y.numel()
    return correct / total


def run_one(make_model, train_ds, test_loader, beta, seed, args, device):
    torch.manual_seed(seed)

    n_clients = args.clients
    # Fixed population protocol (matches the paper: partition and tau_i are held
    # fixed across seeds; only training stochasticity varies with `seed`).
    rng_data = np.random.default_rng(args.pop_seed)
    labels = np.array([int(y) for _, y in train_ds])
    parts = dirichlet_split(labels, n_clients, args.dirichlet, rng_data)
    taus = rng_data.uniform(args.tau_lo, args.tau_hi, size=n_clients)
    part_rate = float((taus >= beta).mean())

    global_model = make_model().to(device)
    global_model._psg = make_loss_grad(global_model)

    z = args.k / beta
    batch = args.batch
    clients = []
    for i in range(n_clients):
        xs = torch.stack([train_ds[j][0] for j in parts[i]])
        ys = torch.tensor([int(train_ds[j][1]) for j in parts[i]])
        clients.append({"x": xs.to(device), "y": ys.to(device), "n": len(parts[i]), "tau": taus[i]})

    t0 = time.time()
    for r in range(args.rounds):
        states, weights = [], []
        for c in clients:
            if c["tau"] >= beta:
                local = make_model().to(device)
                local.load_state_dict(global_model.state_dict())
                local._opt = torch.optim.SGD(local.parameters(), lr=args.lr)
                ns = min(args.steps_per_round, args.max_local_steps)
                sel = torch.randint(0, c["n"], (ns, batch), device=device) % c["n"]
                for b in range(ns):
                    idx = sel[b]
                    dpsgd_step(local, global_model._psg,
                               c["x"][idx], c["y"][idx], args.clip, z, args.lr, device)
                states.append(local.state_dict())
                weights.append(c["n"])
        if states:
            wsum = sum(weights)
            avg = {}
            for k in states[0]:
                if states[0][k].dtype.is_floating_point:
                    avg[k] = sum(s[k].float() * (n / wsum) for s, n in zip(states, weights)).to(states[0][k].dtype)
                else:
                    avg[k] = states[0][k]
            global_model.load_state_dict(avg)
        print(f"    round {r+1}/{args.rounds}  participants={len(states)}/{n_clients}  ({time.time()-t0:.0f}s)")

    acc = evaluate(global_model, test_loader, device)

    # Privacy accounting. Primary: Google dp_accounting (tight PLD-based RDP for
    # the Poisson-sampled Gaussian mechanism). Cross-check: the Abadi et al.
    # (2016, Thm 2) first-order bound rho = 2 q^2 T / z^2, which is conservative
    # only in the large-noise regime (z >= ~1); at small z the true epsilon is
    # much larger, which dp_accounting captures and the bound does not.
    q = args.batch / float(np.mean([c["n"] for c in clients]))
    T_total = args.rounds * min(args.steps_per_round, args.max_local_steps)
    rho_bound = 2 * q * q * T_total / (z * z)
    mu_bound = math.sqrt(2 * rho_bound)
    from scipy.stats import norm
    from scipy.optimize import brentq
    f = lambda e: norm.cdf(mu_bound / 2 - e / mu_bound) - np.exp(e + norm.logcdf(-mu_bound / 2 - e / mu_bound)) - args.delta
    eps_bound = brentq(f, 1e-6, max(100.0, mu_bound * mu_bound / 2 + 12 * mu_bound))
    try:
        import logging
        logging.getLogger("absl").setLevel(logging.ERROR)
        import dp_accounting
        from dp_accounting import dp_event
        from dp_accounting.rdp import RdpAccountant as _RdpAcc
        ev = dp_event.PoissonSampledDpEvent(
            sampling_probability=q, event=dp_event.GaussianDpEvent(noise_multiplier=z))
        orders = np.logspace(np.log10(1.1), np.log10(1000), 200)
        acct = _RdpAcc(orders=orders)
        acct.compose(ev, T_total)
        eps = float(acct.get_epsilon(args.delta))
        accountant = "dp-accounting-tight-pld"
    except ImportError:
        eps = float(eps_bound)
        accountant = "abadi-bound (conservative; loose for z<1)"

    return {"beta": beta, "seed": seed, "accuracy": round(acc, 4),
            "participation": round(part_rate, 4), "U": round(acc * part_rate, 4),
            "eps_1e_5": round(eps, 3), "eps_abadi_bound_1e_5": round(float(eps_bound), 3),
            "rho_abadi_bound": round(rho_bound, 6),
            "accountant": accountant}

    return {"beta": beta, "seed": seed, "accuracy": round(acc, 4),
            "participation": round(part_rate, 4), "U": round(acc * part_rate, 4),
            "eps_1e_5": round(eps, 3), "eps_abadi_bound_1e_5": round(float(eps_bound), 3),
            "rho_abadi_bound": round(rho_bound, 6),
            "accountant": accountant}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mnist", "emnist", "cifar10"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps_per_round", type=int, default=50)
    ap.add_argument("--max_local_steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--k", type=float, default=None, help="noise map z = k/beta")
    ap.add_argument("--dirichlet", type=float, default=0.5)
    ap.add_argument("--tau_lo", type=float, default=0.4)
    ap.add_argument("--tau_hi", type=float, default=3.5)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--pop_seed", type=int, default=0,
                    help="rng seed for the fixed client population (partition & tau_i)")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.3, 0.5, 0.9, 1.2, 1.7, 2.1, 3.0])
    ap.add_argument("--seed_from", type=int, default=1)
    ap.add_argument("--seed_to", type=int, default=None, help="inclusive; defaults to --seeds")
    ap.add_argument("--suffix", default="", help="appended to output filenames (for parallel runs)")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--outdir", default="./results_gpu")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"device = {device}  ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    if args.k is None:
        args.k = 0.35 if args.dataset != "cifar10" else 0.25

    tf = transforms.ToTensor()
    if args.dataset == "mnist":
        train_ds = datasets.MNIST(args.data, train=True, download=True, transform=tf)
        test_ds = datasets.MNIST(args.data, train=False, download=True, transform=tf)
        make_model = lambda: SmallCNN(10)
    elif args.dataset == "emnist":
        train_ds = datasets.EMNIST(args.data, split="balanced", train=True, download=True, transform=tf)
        test_ds = datasets.EMNIST(args.data, split="balanced", train=False, download=True, transform=tf)
        make_model = lambda: SmallCNN(47)
    else:
        tr = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])
        train_ds = datasets.CIFAR10(args.data, train=True, download=True, transform=tr)
        test_ds = datasets.CIFAR10(args.data, train=False, download=True, transform=tr)
        make_model = CifarCNN
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1024)

    t0 = time.time()
    seed_to = args.seed_to if args.seed_to is not None else args.seeds
    rows = []
    for beta in args.betas:
        per_seed = []
        for seed in range(args.seed_from, seed_to + 1):
            r = run_one(make_model, train_ds, test_loader, beta, seed, args, device)
            per_seed.append(r)
            print(f"[{args.dataset}] beta={beta} seed={seed} acc={r['accuracy']} "
                  f"part={r['participation']} U={r['U']} eps={r['eps_1e_5']} "
                  f"({time.time()-t0:.0f}s elapsed)")
        accs = [r["accuracy"] for r in per_seed]
        us = [r["U"] for r in per_seed]
        rows.append({"beta": beta, "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                     "participation": per_seed[0]["participation"],
                     "U_mean": float(np.mean(us)), "U_std": float(np.std(us)),
                     "per_seed": per_seed,
                     "eps_1e_5": per_seed[0]["eps_1e_5"],
                     "eps_abadi_bound_1e_5": per_seed[0]["eps_abadi_bound_1e_5"],
                     "rho_abadi_bound": per_seed[0]["rho_abadi_bound"],
                     "accountant": per_seed[0]["accountant"]})

    u_star_i = int(np.argmax([r["U_mean"] for r in rows]))
    regime = "interior" if rows[u_star_i]["beta"] > args.tau_lo else "boundary"
    out = {
        "setting": {"dataset": args.dataset, "clients": args.clients, "dirichlet_alpha": args.dirichlet,
                    "rounds": args.rounds, "local_steps_per_round": args.steps_per_round,
                    "batch": args.batch, "lr": args.lr, "clip_norm_C": args.clip,
                    "noise_map_k": args.k, "target_delta": args.delta,
                    "seeds": args.seeds, "pop_seed": args.pop_seed,
                    "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                    "mechanism": "canonical DP-SGD: per-sample clipping (torch.func vmap) "
                                 "+ Gaussian noise z=k/beta + FedAvg over Dirichlet non-IID clients; "
                                 "fixed client population (partition & tau_i identical across seeds); "
                                 "privacy accounting via Opacus RDP accountant (Abadi-bound cross-check)"},
        "tolerances_note": "tau_c ~ U[%.1f, %.1f], participation iff tau_c >= beta" % (args.tau_lo, args.tau_hi),
        "rows": rows,
        "threshold": {"beta_star_empirical": rows[u_star_i]["beta"],
                      "U_star": round(rows[u_star_i]["U_mean"], 4),
                      "U_star_std": round(rows[u_star_i]["U_std"], 4),
                      "regime": regime},
    }
    jp = os.path.join(args.outdir, f"results_{args.dataset}_gpu{args.suffix}.json")
    json.dump(out, open(jp, "w"), indent=2)
    print(f"WROTE {jp}")

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bs = [r["beta"] for r in rows]
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.errorbar(bs, [r["U_mean"] for r in rows], yerr=[r["U_std"] for r in rows],
                    marker="o", capsize=3, label="$U(\\beta)$, seed mean $\\pm$1 std")
        ax2 = ax.twinx()
        ax2.plot(bs, [r["participation"] for r in rows], ls="--", color="gray", label="participation")
        ax2.set_ylabel("participation")
        ax.axvline(rows[u_star_i]["beta"], color="crimson", ls=":",
                   label=f"$\\beta^*={rows[u_star_i]['beta']}$")
        ax.set_xlabel("encouraged budget $\\beta$")
        ax.set_ylabel("system utility $U$")
        ax.set_title(f"Canonical DP-SGD, {args.dataset.upper()} ({args.seeds} seeds)")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fp = os.path.join(args.outdir, f"fig_{args.dataset}_gpu.png")
        fig.savefig(fp, dpi=150)
        print(f"WROTE {fp}")


if __name__ == "__main__":
    main()
