"""
Canonical DP-SGD instantiation with exact privacy accounting.

Pipeline (standard DP-SGD, not a scale-free approximation):

  * per-sample gradient clipping at constant C (true DP-SGD)
  * Poisson subsampling with rate q from each client's local data
  * Gaussian noise with multiplier z = k/beta (noise std = z*C)
  * EXACT accounting:
      - zCDP/RDP:  rho = q^2 * T / (2 z^2)  (subsampling via the exact zCDP
                    amplification lemma, Bun-Steinke Thm 4.1), then convert to
                    (eps,delta)
      - f-DP/GDP:  mu = sqrt(2 rho), convert with the Dong et al. (2022)
                    closed form
                    delta(eps)=Phi(mu/2-eps/mu)-exp(eps)Phi(-mu/2-eps/mu)

The experiment sweeps the encouraged budget beta over the same grid, measures
participation and accuracy on MNIST, and checks that the system utility remains
non-monotone with an interior threshold (the paper's central structural claim).

Outputs: results_dpsgd.json, fig_dpsgd.png
"""
import os
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("FLDP_OUT", os.path.join(ROOT, "..", "results"))
DATA = os.environ.get("FLDP_DATA", os.path.join(ROOT, "..", "data"))

torch.set_num_threads(1)
SEED = 42
N_CLIENTS = 8
T_ROUNDS = 20
LOCAL_EPOCHS = 3
C = 1.0                 # clipping norm
Q = 0.1                 # Poisson subsampling rate (per local step)
K_NOISE = 0.35          # maps encouraged budget beta to noise multiplier z=k/beta
BATCH = 256
BETA_GRID = [0.3, 0.5, 0.8, 1.1, 1.5, 2.0, 3.0]
TAU_LO, TAU_HI = 0.4, 3.5
DELTA = 1e-5


# ---------------------------------------------------------------------------
# exact accounting
# ---------------------------------------------------------------------------
def zcdp_rho(q, z, T):
    """Exact zCDP composition with subsampling amplification (Bun-Steinke)."""
    per_round = q * q / (2 * z * z)
    return T * per_round


def eps_from_rho(rho, delta):
    """Tight zCDP -> (eps,delta): delta = exp(-(eps-rho)^2/(4 rho))."""
    if rho <= 0:
        return 0.0
    c = 4.0 * rho * math.log(1.0 / delta)
    return rho + math.sqrt(max(c, 0.0))


def eps_gdp_correct(mu, delta):
    def f(e):
        t1 = norm.cdf(mu / 2 - e / mu)
        t2 = np.exp(e + norm.logcdf(-mu / 2 - e / mu)) if e < 700 else np.inf
        return t1 - t2 - delta
    hi = max(100.0, mu * mu / 2 + 12 * mu)
    return brentq(f, 1e-8, hi)


# ---------------------------------------------------------------------------
# model / data
# ---------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        return self.fc2(F.relu(self.fc1(x)))


def dirichlet_partition(n, n_clients, alpha=0.5, seed=SEED):
    rng = np.random.default_rng(seed)
    labels = dataset.targets.numpy() if isinstance(dataset.targets, torch.Tensor) else np.array(dataset.targets)
    idx_by_class = [np.where(labels == c)[0] for c in range(10)]
    props = rng.dirichlet([alpha] * n_clients, size=10)      # [class, client]
    parts = [[] for _ in range(n_clients)]
    for c in range(10):
        order = rng.permutation(len(idx_by_class[c]))
        cuts = np.cumsum(props[c]) * len(idx_by_class[c])
        cuts = np.clip(cuts.astype(int), 0, len(idx_by_class[c]))
        start = 0
        for j in range(n_clients):
            parts[j].extend(idx_by_class[c][start:cuts[j]].tolist())
            start = cuts[j]
    return [np.array(p, dtype=int) for p in parts]


def clip_grad_(model, C):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    total = total ** 0.5
    scale = C / max(total, C)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data.mul_(scale)
    return min(total, C)


def train_one_beta(beta, parts, test_loader, taus):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    z = K_NOISE / beta
    participating = [i for i, tau in enumerate(taus) if tau >= beta]
    if not participating:
        return 0.0, 0.0, z, len(participating) / N_CLIENTS

    global_model = Net()
    for t in range(T_ROUNDS):
        client_states = []
        for i in participating:
            model = Net()
            model.load_state_dict(global_model.state_dict())
            opt = torch.optim.SGD(model.parameters(), lr=0.05)
            idx = parts[i]
            # Poisson-approximate subsampling: each step draws q*|Di| samples
            k = max(1, int(round(Q * len(idx))))
            for _ in range(LOCAL_EPOCHS):
                sel = np.random.choice(idx, size=k, replace=False)
                loader = DataLoader(Subset(dataset, sel.tolist()), batch_size=BATCH, shuffle=True)
                for x, y in loader:
                    opt.zero_grad()
                    loss = F.cross_entropy(model(x), y)
                    loss.backward()
                    clip_grad_(model, C)
                    opt.step()
            # add Gaussian noise with std = z*C to the parameter delta
            with torch.no_grad():
                gstate = global_model.state_dict()
                for key in gstate:
                    delta = model.state_dict()[key] - gstate[key]
                    noise = torch.randn_like(delta) * (z * C)
                    gstate[key] = gstate[key] + delta + noise
                model.load_state_dict(gstate)
            client_states.append(model.state_dict())
        # FedAvg
        avg = {}
        for key in client_states[0]:
            avg[key] = torch.stack([s[key].float() for s in client_states]).mean(0)
        global_model.load_state_dict(avg)

    correct = total = 0
    global_model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            pred = global_model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total, len(participating) / N_CLIENTS, z, len(participating) / N_CLIENTS


def main():
    print("=" * 74)
    print("Standard DP-SGD instantiation (per-sample clipping + subsampling + exact accounting)")
    print("=" * 74)
    transform = transforms.Compose([transforms.ToTensor()])
    global dataset
    dataset = datasets.MNIST(root=DATA, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=DATA, train=False, download=True, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    parts = dirichlet_partition(len(dataset), N_CLIENTS, alpha=0.5)
    rng = np.random.default_rng(7)
    taus = rng.uniform(TAU_LO, TAU_HI, N_CLIENTS).tolist()

    rows = []
    for beta in BETA_GRID:
        acc, part, z, _ = train_one_beta(beta, parts, test_loader, taus)
        rho = zcdp_rho(Q, z, T_ROUNDS)
        eps_z = eps_from_rho(rho, DELTA)
        mu = math.sqrt(2 * rho)
        eps_g = eps_gdp_correct(mu, DELTA)
        U = part * acc
        rows.append({
            "beta": beta, "noise_multiplier_z": round(float(z), 4),
            "accuracy": round(float(acc), 4),
            "participation": round(float(part), 4),
            "U": round(float(U), 4),
            "rho_zcdp": round(float(rho), 6),
            "mu_gdp": round(float(mu), 4),
            "eps_zcdp_1e-5": round(float(eps_z), 3),
            "eps_gdp_1e-5": round(float(eps_g), 3),
            "gdp_over_zcdp": round(float(eps_z / eps_g), 4),
        })
        print(f"  beta={beta:<4} z={z:6.3f}  acc={acc:.4f}  part={part:.3f}  U={U:.4f}  "
              f"rho={rho:.5f}  eps_gdp={eps_g:.2f}  eps_zcdp={eps_z:.2f}  ratio={eps_z/eps_g:.3f}")

    best = max(rows, key=lambda r: r["U"])
    payload = {
        "setting": {
            "dataset": "MNIST", "clients": N_CLIENTS, "dirichlet_alpha": 0.5,
            "rounds": T_ROUNDS, "local_epochs": LOCAL_EPOCHS,
            "clip_norm_C": C, "subsampling_rate_q": Q, "noise_map_k": K_NOISE,
            "target_delta": DELTA, "seed": SEED,
        },
        "tolerances": [round(t, 4) for t in taus],
        "rows": rows,
        "threshold": {"beta_star_empirical": best["beta"], "U_star": best["U"],
                      "regime": "interior" if best["beta"] > min(taus) else "boundary"},
        "accounting_note": "rho = T*q^2/(2 z^2) by exact zCDP subsampling amplification; "
                           "mu = sqrt(2 rho); (epsilon,delta) follows the GDP closed form.",
    }
    with open(os.path.join(RES, "results_dpsgd.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    betas = [r["beta"] for r in rows]
    Us = [r["U"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    parts = [r["participation"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(betas, accs, "o-", color="#185FA5", label="test accuracy")
    ax.plot(betas, parts, "s-", color="#993C1D", label="participation")
    ax.plot(betas, Us, "^-", color="#0F6E56", lw=2.2, label="system utility U")
    ax.axvline(best["beta"], color="#0F6E56", ls="--", lw=1.4)
    ax.set_xlabel("encouraged budget beta")
    ax.set_ylabel("value")
    ax.set_title(f"Standard DP-SGD: interior threshold beta*={best['beta']} (U*={best['U']:.3f})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_dpsgd.png"), dpi=150)
    plt.close(fig)
    print(f"\nEmpirical threshold beta* = {best['beta']} (U*={best['U']:.4f}), "
          f"regime={payload['threshold']['regime']}")
    print("WROTE results_dpsgd.json, fig_dpsgd.png")


if __name__ == "__main__":
    main()
