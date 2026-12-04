"""Where the optimizer's steps land in the weight spectrum (Kallel et al., arXiv 2611.38717, Sections 2.2 and 4.1),
from the `--snapshots` of belief_geometry.py: for each window t1 → t2 between snapshots and each block matrix W at
t1, fit the Marchenko–Pastur bulk (Gavish–Donoho median estimator) and take the singular modes above it as the
upper edge (U_E, V_E). Then compare, as the share of squared Frobenius norm in the edge-involving part
X − (I − P_U) X (I − P_V):
- entries: the share of matrix entries in that part (what a spectrum-blind step would put there);
- grad: the task-loss gradient at t1 (where the task pulls, before any optimizer);
- msign: its polar factor U Vᵀ (what one Newton–Schulz step makes of that gradient);
- step: the actual displacement W(t2) − W(t1) (what the optimizer did).
step / grad is the conversion: below 1, the optimizer spreads the pull out of the edge; above 1, it piles it in.
Matrices are reported in two groups: random-init (qkv, mlp_in), the paper's setting, where the bulk at init is
the MP noise; and zero-init (attn_out, mlp_out), whose whole spectrum is written by the optimizer, so their
"bulk" is whatever the steps leave unstructured. Shares are means over the matrices that have an edge (all blocks; zero-initialized matrices are skipped until they
have a spectrum); "edge k" is the mean edge size over all matrices with a spectrum.

    python experiments/spectral_edge.py RUN_DIR [RUN_DIR ...]   (each with snapshots/<name>-step<N>.pt)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch


def mp_median(beta: float, n: int = 200_000) -> float:
    """Median of the Marchenko–Pastur law with aspect ratio beta ≤ 1 and unit variance."""
    lo, hi = (1 - beta ** .5) ** 2, (1 + beta ** .5) ** 2
    x = lo + (hi - lo) * (torch.arange(n, dtype=torch.float64) + .5) / n  # midpoints: at beta 1 the density diverges at 0
    dens = ((hi - x) * (x - lo)).clamp_min(0).sqrt() / (2 * torch.pi * beta * x)
    cdf = torch.cumsum(dens, 0)
    return x[torch.searchsorted(cdf / cdf[-1], torch.tensor([.5], dtype=torch.float64))].item()


def edge_share(x: torch.Tensor, ue: torch.Tensor, ve: torch.Tensor) -> float:
    """Share of ||x||² in the part involving the edge's output (ue) or input (ve) directions."""
    rest = x - ue @ (ue.T @ x)
    rest = rest - (rest @ ve) @ ve.T
    return 1 - (rest.square().sum() / x.square().sum()).item()


def window(w1: torch.Tensor, w2: torch.Tensor, g: torch.Tensor) -> dict | None:
    m, n = w1.shape
    u, s, vh = torch.linalg.svd(w1, full_matrices=False)
    big, small = max(m, n), min(m, n)
    med = s.square().median()
    if med <= 1e-12 * max(s.square().max().item(), 1e-30):
        return None  # zero-initialized: no bulk yet
    sigma = (med / (big * mp_median(small / big))).sqrt()
    upper = s > sigma * (big ** .5 + small ** .5)
    k = int(upper.sum())
    if k == 0:
        return {"k": 0}
    ue, ve = u[:, upper], vh[upper].T
    gu, _, gvh = torch.linalg.svd(g, full_matrices=False)
    return {"k": k, "entries": 1 - (1 - k / m) * (1 - k / n), "grad": edge_share(g, ue, ve),
            "msign": edge_share(gu @ gvh, ue, ve), "step": edge_share(w2 - w1, ue, ve)}


def main(runs: list[Path]) -> None:
    for run in runs:
        by_seed = defaultdict(dict)
        for f in (run / "snapshots").glob("*.pt"):
            name, step = re.match(r"(.*)-step(\d+)\.pt", f.name).groups()
            by_seed[name][int(step)] = f
        rows = defaultdict(lambda: defaultdict(list))  # (group, t1, t2) → metric → per-matrix values
        for name, snaps in by_seed.items():
            steps = sorted(snaps)
            for t1, t2 in zip(steps, steps[1:]):
                a, b = torch.load(snaps[t1]), torch.load(snaps[t2])
                for key, w1 in a["weight"].items():
                    r = window(w1.double(), b["weight"][key].double(), a["grad"][key].double())
                    if r is not None:
                        for k, v in r.items():
                            group = "random-init" if key.endswith(("qkv.weight", "mlp_in.weight")) else "zero-init"
                            rows[(group, t1, t2)][k].append(v)
        print(f"## {run}  ({len(by_seed)} seeds; mean over matrices)")
        print(f"{'group':>11} {'window':>12} {'edge k':>7} {'entries':>8} {'grad':>6} {'msign':>6} {'step':>6} {'step/grad':>9}")
        for (group, t1, t2), r in sorted(rows.items(), key=lambda kv: (kv[0][0] == "zero-init", kv[0][1])):
            mean = {k: sum(v) / len(v) for k, v in r.items()}
            if "grad" not in mean:
                print(f"{group:>11} {t1:>5} → {t2:<4} {0:7.1f}  no edge yet")
                continue
            conv = mean["step"] / mean["grad"] if mean["grad"] else float("nan")
            print(f"{group:>11} {t1:>5} → {t2:<4} {mean['k']:7.1f} {mean['entries']:8.3f} {mean['grad']:6.3f} {mean['msign']:6.3f}"
                  f" {mean['step']:6.3f} {conv:9.2f}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
