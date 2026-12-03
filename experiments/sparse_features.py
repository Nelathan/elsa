"""Sparse features in superposition: can a geometric prior find latent structure that helps learning, without a teacher?

The world: `n` nonnegative sparse latents `a` (magnitude U[0, 1]), observed through a fixed dictionary as
`x = a D + sigma xi` in `d_in` dimensions (`n >> d_in`, so the input is a superposition of the latents):
- `flat`: D's rows are random unit vectors, latents independent (each active with probability `active / n`).
- `families`: latents come in families; a sample activates one or two families and each member with probability
  `member_p`. A family's rows share a mean direction (pairwise cosine `fam_cos`): clusters that exist, with members
  that differ.

The target is `y = a W` with a dense random `W` [n, n_out], `n_out` small (64): every output depends on every latent,
and since `a` is not a linear function of `x`, the network must decode the sparse latents to predict it. The labels
name no latent, as in real training. A fixed labelled set (`--train-size`) leaves a generalization gap, and an
optional unlabelled pool (`--unlabeled-size`) gives the priors more `x` than there are labels.

The model is a pre-norm residual MLP (RMSNorm, SwiGLU, linear readout); there is no sequence, so no attention.

Arms (each a loss next to the task loss; pulls start at `--reg-onset`, before which their atoms learn passively;
`reg_grad_ratio` logs ||g_reg|| / ||g_task|| over the block matrices at every eval):
- task only;
- `--elsa-lam`: ELSA, the library's hard nearest-centroid pull, at each block's SwiGLU hidden (input of `w_down`);
- `--sparse-lam`: the k-sparse dictionary pull (`SparseDictPull`), at the hidden or at the block output
  (`--sparse-site`);
- `--l1-lam`: generic sparsity, the mean absolute hidden activation (the control for "any sparsity");
- `--repa oracle`: REPA toward the true latents, an MLP projector from one block's output with a cosine loss. Its
  teacher exists in no real run; it is the ceiling, and decides whether this task can show that structure helps;
- `--repa dict`: REPA toward the codes of a k-sparse dictionary learned on `x` alone before training (no teacher,
  no labels): REPA from scratch. The codes are box-constrained lasso solutions over the atoms and their negatives
  (`fista`, the latent prior's support), computed once for every training and unlabelled row. `--dict-steps 0` keeps the random initial dictionary, the same force without
  structure;
- `--repa truedict`: the same codes computed with the true dictionary D: the right prior, inferred from `x` as a
  learned dictionary would be, which separates "the prior helps" from "the prior can be found".

The oracle also sees the true latents of unlabelled rows (it is a ceiling). `--world-seed` fixes D, W and the
families; `--seed` varies the training set, the initialization and the batch order.

`--freeze-atoms` keeps the ELSA and sparse banks at their random initial atoms (same force, no learned structure).
A lam of 0 with a bank attached runs it as a passive observer: the control for what the task builds on its own.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402
from elsa import Elsa  # noqa: E402
from elsa.bank import center_l2  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# The world


@dataclass
class World:
    variant: str
    dictionary: torch.Tensor  # [n, d_in], unit rows
    readout: torch.Tensor  # [n, n_out]
    family: torch.Tensor | None  # [n] family id
    n_families: int
    active: float
    member_p: float
    sigma: float
    y_mean: torch.Tensor | None = None
    y_std: torch.Tensor | None = None


def make_world(a, device) -> World:
    gen = torch.Generator(device=device).manual_seed(a.world_seed)
    n, d = a.n_latents, a.d_in
    family = None
    if a.variant == "flat":
        dictionary = F.normalize(torch.randn(n, d, generator=gen, device=device), dim=1)
    else:
        family = torch.arange(n, device=device) // (n // a.n_families)
        means = F.normalize(torch.randn(a.n_families, d, generator=gen, device=device), dim=1)[family]
        spread = torch.randn(n, d, generator=gen, device=device)
        spread = F.normalize(spread - (spread * means).sum(1, keepdim=True) * means, dim=1)
        theta = math.acos(math.sqrt(a.fam_cos))  # cos(D_i, D_j) = cos^2(theta) within a family
        dictionary = math.cos(theta) * means + math.sin(theta) * spread
    readout = torch.randn(n, a.n_out, generator=gen, device=device)
    world = World(a.variant, dictionary, readout, family, a.n_families, a.active, a.member_p, a.sigma)
    _, _, y = sample(world, 1 << 16, gen)
    world.y_mean, world.y_std = y.mean(0), y.std(0).clamp_min(1e-6)
    return world


def sample(world: World, count: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Latents `a` [count, n], observations `x` [count, d_in], raw targets `y` [count, n_out]."""
    n, d_in = world.dictionary.shape
    dev = world.dictionary.device
    if world.variant == "flat":
        mask = torch.rand(count, n, generator=gen, device=dev) < world.active / n
    else:
        chosen = torch.zeros(count, world.n_families, dtype=torch.bool, device=dev)
        rows = torch.arange(count, device=dev)
        chosen[rows, torch.randint(world.n_families, (count,), generator=gen, device=dev)] = True
        second = torch.randint(world.n_families, (count,), generator=gen, device=dev)
        two = torch.rand(count, generator=gen, device=dev) < 0.5
        chosen[rows[two], second[two]] = True
        mask = chosen[:, world.family] & (torch.rand(count, n, generator=gen, device=dev) < world.member_p)
    lat = mask * torch.rand(count, n, generator=gen, device=dev)
    x = lat @ world.dictionary + world.sigma * torch.randn(count, d_in, generator=gen, device=dev) / math.sqrt(d_in)
    return lat, x, lat @ world.readout


def standardize(world: World, y: torch.Tensor) -> torch.Tensor:
    return (y - world.y_mean) / world.y_std


# ---------------------------------------------------------------------------------------------------------------------
# The model


class Block(nn.Module):
    def __init__(self, d: int, hidden: int, n_blocks: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.norm = nn.RMSNorm(d)
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2 * n_blocks))
        self.hidden: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        self.hidden = F.silu(self.w_gate(h)) * self.w_up(h)
        return x + self.w_down(F.dropout(self.hidden, self.dropout, self.training))


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d: int, hidden: int, n_blocks: int, n_out: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(Block(d, hidden, n_blocks, dropout) for _ in range(n_blocks))
        self.norm = nn.RMSNorm(d)
        self.readout = nn.Linear(d, n_out)
        self.residuals: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.embed(x)
        self.residuals = []
        for block in self.blocks:
            r = block(r)
            self.residuals.append(r)
        return self.readout(self.norm(r))


# ---------------------------------------------------------------------------------------------------------------------
# The k-sparse dictionary


class SparseDictPull:
    """A k-sparse dictionary on centered, normalized rows, and the pull toward each row's reconstruction.

    Per batch: `z = center_l2(h)`; the `k` atoms with the largest |<z, c>| are selected and their coefficients `b`
    solve the k x k normal equations (ridge 1e-3), `z_hat = sum_j b_j c_j`; the pull is `mean ||z - sg(z_hat)||^2`.
    It removes only what `k` atoms cannot explain, so a row that is a sparse sum of several features keeps all of
    them, unlike the hard pull toward one centroid (`k = 1` is that pull, with a gain).

    Atoms learn once per step like a k-sparse dictionary (MOD/K-SVD in EMA form, with the polar update of ELSA's
    `polar_sum`): atom j's share of row i is `t_ij = r_i + b_ij c_j` with `r_i = z_i - z_hat_i`, the sum
    `s_j = sum_i b_ij t_ij` enters `y_j <- (1 - alpha) y_j + alpha s_j / n_bar`, and `c_j <- normalize(c_j + y_j)`.
    Every `resample_every` steps, atoms unused over the window restart at the worst-explained rows (the standard
    remedy for dead dictionary atoms).

    `norm` sets the space the rows live in before the unit normalization. `l2` is ELSA's `center_l2` (batch-centered),
    where inflating one channel makes all rows alike and so is a cheap way to satisfy any pull. `std` divides each
    channel by its running standard deviation first and `white` multiplies by the running inverse square root of the
    covariance (refitted every 100 steps); both are constants of the step (no gradient through them), so a channel
    or direction that grows is scaled back down and the shortcut is gone."""

    def __init__(self, dim: int, n_atoms: int, k: int, alpha: float, resample_every: int, device, seed: int,
                 frozen: bool = False, norm: str = "l2") -> None:
        gen = torch.Generator(device=device).manual_seed(seed)
        self.norm = norm
        self.first = True
        self.mean = torch.zeros(dim, device=device)
        self.cov = torch.eye(dim, device=device)
        self.scale = torch.eye(dim, device=device) if norm == "white" else torch.ones(dim, device=device)
        self.atoms = F.normalize(torch.randn(n_atoms, dim, generator=gen, device=device), dim=1)
        self.y = torch.zeros_like(self.atoms)
        self.window_use = torch.zeros(n_atoms, device=device)
        self.k, self.alpha, self.resample_every, self.frozen = k, alpha, resample_every, frozen
        self.pending: tuple | None = None
        self.steps = 0
        self.stats: dict[str, float] = {}

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Atom indices [N, k], coefficients [N, k] and reconstruction [N, dim] of unit rows `z`."""
        sims = z @ self.atoms.T
        idx = sims.abs().topk(self.k, dim=1).indices
        ca = self.atoms[idx]
        gram = ca @ ca.mT + 1e-3 * torch.eye(self.k, device=z.device)
        coef = torch.linalg.solve(gram, sims.gather(1, idx).unsqueeze(-1)).squeeze(-1)
        return idx, coef, (coef.unsqueeze(-1) * ca).sum(1)

    def rows(self, h: torch.Tensor, update: bool = True) -> torch.Tensor:
        """Unit rows of `h` in this bank's space; with `update`, first moves the running statistics (no gradient)."""
        if self.norm == "l2":
            return center_l2(h)
        if update:
            self._update_stats(h)
        u = (h.float() - self.mean) * self.scale if self.norm == "std" else (h.float() - self.mean) @ self.scale
        return u * torch.rsqrt(u.square().sum(1, keepdim=True) + 1e-10)

    @torch.no_grad()
    def _update_stats(self, h: torch.Tensor) -> None:
        hd = h.detach().float()
        rate = 1.0 if self.first else 0.01  # the first batch sets the statistics outright
        self.first = False
        self.mean.lerp_(hd.mean(0), rate)
        c = hd - self.mean
        self.cov.lerp_(c.T @ c / len(c), rate)
        if self.norm == "std":
            var = self.cov.diagonal()
            self.scale = var.clamp_min(1e-2 * var.mean()).rsqrt()
        elif self.steps % 100 == 0:
            cov = self.cov.double().cpu()
            # Shrunk toward the mean variance, so the many weak bulk directions are not blown up to unit size.
            vals, vecs = torch.linalg.eigh(cov + 0.1 * cov.trace() / len(cov) * torch.eye(len(cov), dtype=cov.dtype))
            self.scale = ((vecs * vals.rsqrt()) @ vecs.T).float().to(h.device)

    def loss(self, h: torch.Tensor) -> torch.Tensor:
        z = self.rows(h)
        idx, coef, z_hat = self.encode(z.detach())
        self.pending = (z.detach(), idx, coef, z_hat)
        return (z - z_hat).square().sum(1).mean()

    def observe(self, h: torch.Tensor) -> None:
        z = self.rows(h.detach())
        self.pending = (z, *self.encode(z))

    @torch.no_grad()
    def step(self) -> None:
        z, idx, coef, z_hat = self.pending
        self.pending = None
        resid = z - z_hat
        self.stats = dict(explained=1.0 - resid.square().sum(1).mean().item(),
                          coef_l1=coef.abs().sum(1).mean().item())
        self.steps += 1
        if self.frozen:
            return
        n_atoms = self.atoms.shape[0]
        share = coef.unsqueeze(-1) * (resid.unsqueeze(1) + coef.unsqueeze(-1) * self.atoms[idx])  # b_ij t_ij
        s = torch.zeros_like(self.atoms).index_add_(0, idx.flatten(), share.flatten(0, 1))
        self.y.mul_(1 - self.alpha).add_(s, alpha=self.alpha * n_atoms / idx.numel())
        self.atoms = F.normalize(self.atoms + self.y, dim=1)
        self.window_use.index_add_(0, idx.flatten(), torch.ones(idx.numel(), device=z.device))
        if self.steps % self.resample_every == 0:
            dead = (self.window_use == 0).nonzero().flatten()
            self.stats["resampled"] = len(dead)
            if len(dead):
                worst = resid.square().sum(1).topk(min(len(dead), len(z))).indices
                self.atoms[dead[: len(worst)]] = F.normalize(resid[worst], dim=1)
                self.y[dead] = 0.0
            self.window_use.zero_()


# ---------------------------------------------------------------------------------------------------------------------
# Readouts


@torch.no_grad()
def forward_all(model: ResidualMLP, x: torch.Tensor, chunk: int = 8192):
    """Predictions, residual after each block and SwiGLU hidden of each block, over `x` in chunks."""
    res = [[] for _ in model.blocks]
    hid = [[] for _ in model.blocks]
    preds = []
    for i in range(0, len(x), chunk):
        preds.append(model(x[i:i + chunk]))
        for b, block in enumerate(model.blocks):
            res[b].append(model.residuals[b])
            hid[b].append(block.hidden)
    return torch.cat(preds), [torch.cat(r) for r in res], [torch.cat(h) for h in hid]


def ridge_r2(fit_x, fit_y, ev_x, ev_y) -> torch.Tensor:
    """Per-target R^2 of a ridge regression fitted on (fit_x, fit_y), scored on (ev_x, ev_y)."""
    mx, my = fit_x.mean(0), fit_y.mean(0)
    xf = fit_x - mx
    gram = (xf.T @ xf).double()
    gram += 1e-3 * gram.trace() / gram.shape[0] * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    w = torch.linalg.solve(gram, (xf.T @ (fit_y - my)).double()).float()
    sse = (ev_y - ((ev_x - mx) @ w + my)).square().sum(0)
    sst = (ev_y - ev_y.mean(0)).square().sum(0).clamp_min(1e-12)
    return 1 - sse / sst


def feature_directions(z: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
    """Per latent, its unit direction in this space: the ridge coefficients of `z` on all latents jointly, so a
    latent's direction does not absorb its co-active family members."""
    lc = lat - lat.mean(0)
    gram = (lc.T @ lc).double()
    gram += 1e-3 * gram.trace() / len(gram) * torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
    return F.normalize(torch.linalg.solve(gram, (lc.T @ (z - z.mean(0))).double()).float(), dim=1)


def atom_match(atoms: torch.Tensor, directions: torch.Tensor) -> dict:
    """How well the atoms cover the true features: per latent, the best |cos| to any atom."""
    best = (directions @ atoms.T).abs().amax(1)
    return dict(mean_best_cos=best.mean().item(), frac_above_07=(best > 0.7).float().mean().item(),
                frac_above_05=(best > 0.5).float().mean().item())


def with_chance(atoms: torch.Tensor, directions: torch.Tensor) -> dict:
    """The atoms' match next to that of as many random unit atoms (chance level for that bank size)."""
    return dict(atoms=atom_match(atoms, directions),
                chance=atom_match(F.normalize(torch.randn_like(atoms), dim=1), directions))


@torch.no_grad()
def evaluate(model, world, sets, banks, sparse, a, geo_gen, full: bool) -> dict:
    tr_x, tr_y = sets["train_eval"]
    row = {}
    model.eval()
    row["train_fvu"] = (model(tr_x) - standardize(world, tr_y)).square().mean().item()
    for split in ("val", "test"):
        _, sx, sy = sets[split]
        pred, _, _ = forward_all(model, sx)
        row[f"{split}_fvu"] = (pred - standardize(world, sy)).square().mean().item()
    if full:
        pl, px, _ = sets["probe"]
        pl, px = pl[: a.probe_size], px[: a.probe_size]
        _, res, hid = forward_all(model, px)
        half = len(px) // 2
        r2 = {"input": ridge_r2(px[:half], pl[:half], px[half:], pl[half:])}
        for b, r in enumerate(res):
            r2[f"b{b}"] = ridge_r2(r[:half], pl[:half], r[half:], pl[half:])
        row["latent_r2"] = {k: dict(mean=v.mean().item(), above_05=(v > 0.5).float().mean().item(),
                                    above_09=(v > 0.9).float().mean().item()) for k, v in r2.items()}
        row["hidden"] = {}
        for b, h in enumerate(hid):
            entry = dict(spectrum={k: v for k, v in G.activation_spectrum(h[:8192], geo_gen).items()
                                   if k not in ("top", "top_corr")})
            if banks is not None:
                entry["elsa"] = with_chance(banks[b].centroids, feature_directions(center_l2(h), pl))
            if sparse is not None:
                site = h if a.sparse_site == "hidden" else res[b]
                z = torch.cat([sparse[b].rows(site[i:i + 8192], update=False) for i in range(0, len(site), 8192)])
                entry["sparse"] = with_chance(sparse[b].atoms, feature_directions(z, pl))
            row["hidden"][f"b{b}"] = entry
    model.train()
    torch.cuda.empty_cache()  # parallel runs share the card; return the readouts' memory
    return row


# ---------------------------------------------------------------------------------------------------------------------
# Training


def build_optimizers(model, extra_params, a, device):
    """AdamW for everything, or UsuiTrack for the blocks' matrices (fixed rule, norm ceiling sqrt(fan_out), as the
    mod 97 harness uses it) plus AdamW for the rest."""
    params = list(model.parameters()) + extra_params
    matrices = [p for p in model.blocks.parameters() if p.ndim == 2] if a.opt == "usuitrack" else []
    decay = [p for p in params if p.ndim == 2 and not any(p is q for q in matrices)]
    other = [p for p in params if p.ndim != 2]
    adamw = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}],
                              lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    if a.opt == "adamw":
        return [adamw], [a.lr]
    from usuitrack import UsuiTrack

    by_fan_out: dict[int, list] = {}
    for p in matrices:
        by_fan_out.setdefault(p.shape[0], []).append(p)
    groups = [{"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(f))} for f, ps in by_fan_out.items()]
    usui = UsuiTrack(groups, lr=a.usui_lr, beta=0.9, rank_fraction=a.rank_fraction)
    return [usui, adamw], [a.usui_lr, a.lr]


def schedule(step: int, a) -> float:
    if step < a.warmup:
        return (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return 0.5 * (1 + math.cos(math.pi * t))


def fit_input_dictionary(world: World, pool: torch.Tensor | None, a, gen, device) -> tuple[SparseDictPull, dict]:
    """The `--repa dict` teacher: a k-sparse dictionary learned on `x` alone (the training pool, or fresh draws)."""
    teacher = SparseDictPull(a.d_in, a.atoms, a.topk, a.alpha, a.resample_every, device, seed=7 + a.seed)
    for _ in range(a.dict_steps):
        x = pool[torch.randint(len(pool), (a.batch,), generator=gen, device=device)] if pool is not None \
            else sample(world, a.batch, gen)[1]
        teacher.observe(x)
        teacher.step()
    teacher.frozen = True
    return teacher, with_chance(teacher.atoms, world.dictionary)


@torch.no_grad()
def fista(x: torch.Tensor, dictionary: torch.Tensor, lam: float, iters: int = 400, chunk: int = 4096) -> torch.Tensor:
    """argmin_a 1/2 ||x - a D||^2 + lam sum(a) subject to 0 <= a <= 1 (the prior's support), per row."""
    lip = torch.linalg.matrix_norm(dictionary, ord=2).item() ** 2
    gram = dictionary @ dictionary.T
    out = []
    for xc in x.split(chunk):
        xdt = xc @ dictionary.T
        a = torch.zeros_like(xdt)
        v, t = a.clone(), 1.0
        for _ in range(iters):
            a_next = (v - (v @ gram - xdt + lam) / lip).clamp(0.0, 1.0)
            t_next = (1 + (1 + 4 * t * t) ** 0.5) / 2
            v = a_next + (t - 1) / t_next * (a_next - a)
            a, t = a_next, t_next
        out.append(a)
    return torch.cat(out)


def signed_codes(x: torch.Tensor, atoms: torch.Tensor, lam: float) -> torch.Tensor:
    """FISTA codes of `x` over the atoms and their negatives (a learned atom's sign is arbitrary), folded back to one
    nonnegative coefficient per atom, in bfloat16 (a pool's float32 codes over both signs do not fit next to a run)."""
    signed = torch.cat([atoms, -atoms])
    out = []
    for xc in x.split(8192):
        c = fista(xc, signed, lam)
        out.append((c[:, : len(atoms)] + c[:, len(atoms):]).bfloat16())
    return torch.cat(out)


def name_part(key: str, value) -> str:
    key = key.replace("_", "")
    if isinstance(value, bool):
        return key
    return f"{key}{value:g}" if isinstance(value, float) else f"{key}{value}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variant", choices=["flat", "families"], required=True)
    p.add_argument("--train-size", type=int, required=True, help="labelled set size; 0 = fresh data every step")
    p.add_argument("--out", type=Path, required=True)
    # world
    p.add_argument("--world-seed", type=int, default=0)
    p.add_argument("--n-latents", type=int, default=2048)
    p.add_argument("--d-in", type=int, default=256)
    p.add_argument("--active", type=float, default=8.0, help="flat: expected active latents per sample")
    p.add_argument("--n-families", type=int, default=128)
    p.add_argument("--member-p", type=float, default=0.25, help="families: member activation probability")
    p.add_argument("--fam-cos", type=float, default=0.5, help="families: cosine between members' directions")
    p.add_argument("--sigma", type=float, default=0.3, help="observation noise norm (signal norm is about 1.4)")
    p.add_argument("--n-out", type=int, default=64)
    p.add_argument("--unlabeled-size", type=int, default=0, help="extra unlabelled x the regularizers also see")
    # model and optimizer
    p.add_argument("--d", type=int, default=512, help="model size from sf3-capacity: fresh data reaches the floor")
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--opt", choices=["adamw", "usuitrack"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4, help="default tuned in sf4-tune (8x512, N 8192)")
    p.add_argument("--wd", type=float, default=3.0)
    p.add_argument("--usui-lr", type=float, default=1e-2)
    p.add_argument("--rank-fraction", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0, help="control: dropout on each block's hidden")
    p.add_argument("--augment-noise", action="store_true",
                   help="control: redraw the observation noise of every training row each step (knows the noise model)")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--full-every", type=int, default=5000, help="probes, atom match and spectra every this many steps")
    p.add_argument("--probe-size", type=int, default=8192, help="rows of the probe set the readouts use")
    # regularizers
    p.add_argument("--reg-onset", type=int, default=0, help="pulls (ELSA, sparse) are off until this step")
    p.add_argument("--freeze-atoms", action="store_true", help="ELSA and sparse banks keep their random atoms")
    p.add_argument("--elsa-lam", type=float, default=None, help="ELSA hard pull at every w_down input; 0 = observer")
    p.add_argument("--elsa-k", type=int, default=128)
    p.add_argument("--conscience", type=float, default=0.0)
    p.add_argument("--sparse-lam", type=float, default=None, help="k-sparse dictionary pull; 0 = observer")
    p.add_argument("--sparse-site", choices=["hidden", "residual"], default="hidden")
    p.add_argument("--sparse-norm", choices=["l2", "std", "white"], default="l2", help="see SparseDictPull")
    p.add_argument("--atoms", type=int, default=2048)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--resample-every", type=int, default=500)
    p.add_argument("--l1-lam", type=float, default=0.0, help="mean absolute hidden activation")
    p.add_argument("--repa", choices=["none", "oracle", "dict", "truedict"], default="none")
    p.add_argument("--repa-lam", type=float, default=0.5)
    p.add_argument("--repa-block", type=int, default=3, help="0-based block whose output REPA aligns (mid-depth)")
    p.add_argument("--dict-steps", type=int, default=5000, help="--repa dict: steps fitting the input dictionary")
    p.add_argument("--fista-lam", type=float, default=0.03, help="teacher codes' lasso penalty (sf_reference.py)")
    a = p.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(a.seed)
    world = make_world(a, device)
    data_gen = torch.Generator(device=device).manual_seed(10_000 + a.seed)
    eval_gen = torch.Generator(device=device).manual_seed(20_000)  # the same test and probe sets for every run
    sets = {"test": sample(world, 1 << 14, eval_gen), "probe": sample(world, 1 << 15, eval_gen),
            "val": sample(world, 1 << 14, eval_gen)}  # choose lam and stopping on val; report test
    train = unlabeled = None
    if a.train_size:
        train = sample(world, a.train_size, data_gen)
        sets["train_eval"] = (train[1][:8192], train[2][:8192])
    if a.unlabeled_size:
        unlabeled = sample(world, a.unlabeled_size, data_gen)
    model = ResidualMLP(a.d_in, a.d, a.hidden, a.blocks, a.n_out, a.dropout).to(device)

    teacher_match, projector, train_codes, unlabeled_codes = None, None, None, None
    if a.repa != "none":
        if a.repa == "dict":
            pool = None if not a.train_size else train[1] if unlabeled is None else torch.cat([train[1], unlabeled[1]])
            dict_gen = torch.Generator(device=device).manual_seed(30_000 + a.seed)
            teacher, teacher_match = fit_input_dictionary(world, pool, a, dict_gen, device)
            atoms = teacher.atoms
        elif a.repa == "truedict":
            atoms = world.dictionary
        if a.repa != "oracle":
            assert a.train_size, "the teacher codes are computed once, for a fixed training set"
            train_codes = signed_codes(train[1], atoms, a.fista_lam)
            if unlabeled is not None:
                unlabeled_codes = signed_codes(unlabeled[1], atoms, a.fista_lam)
        width = a.atoms if a.repa == "dict" else a.n_latents
        projector = nn.Sequential(nn.Linear(a.d, 2 * a.d), nn.SiLU(), nn.Linear(2 * a.d, width)).to(device)
    optimizers, peaks = build_optimizers(model, list(projector.parameters()) if projector else [], a, device)

    elsa = banks = frozen = None
    if a.elsa_lam is not None:
        elsa = Elsa.attach(model, names=[f"blocks.{i}.w_down" for i in range(a.blocks)], k=a.elsa_k,
                           alpha=a.alpha, conscience=a.conscience, diagnostics=True, seed=a.seed)
        banks = [elsa.banks[f"blocks.{i}.w_down"] for i in range(a.blocks)]
        frozen = [b.centroids.clone() for b in banks] if a.freeze_atoms else None
    sparse = None
    if a.sparse_lam is not None:
        dim = a.hidden if a.sparse_site == "hidden" else a.d
        sparse = [SparseDictPull(dim, a.atoms, a.topk, a.alpha, a.resample_every, device, seed=a.seed * 100 + i,
                                 frozen=a.freeze_atoms, norm=a.sparse_norm) for i in range(a.blocks)]

    changed = [k for k in vars(a) if k not in ("seed", "variant", "train_size", "out") and getattr(a, k) != p.get_default(k)]
    name = f"seed{a.seed:02d}-{a.variant}-n{a.train_size}" + "".join(f"-{name_part(k, getattr(a, k))}" for k in changed)
    a.out.mkdir(parents=True, exist_ok=True)
    geo_gen = torch.Generator(device=device).manual_seed(1234)

    log, t0 = [], time.time()
    for step in range(a.steps):
        for opt, peak in zip(optimizers, peaks):
            for g in opt.param_groups:
                g["lr"] = peak * schedule(step, a)
        if a.train_size:
            pick = torch.randint(a.train_size, (a.batch,), generator=data_gen, device=device)
            lat, x, y = train[0][pick], train[1][pick], train[2][pick]
            codes = train_codes[pick] if train_codes is not None else None
        else:
            lat, x, y = sample(world, a.batch, data_gen)
        if unlabeled is not None:  # the regularizers see these rows too; the task loss does not
            pick = torch.randint(a.unlabeled_size, (a.batch,), generator=data_gen, device=device)
            lat, x = torch.cat([lat, unlabeled[0][pick]]), torch.cat([x, unlabeled[1][pick]])
            if unlabeled_codes is not None:
                codes = torch.cat([codes, unlabeled_codes[pick]])
        if a.augment_noise:
            x = lat @ world.dictionary + world.sigma * torch.randn(x.shape, generator=data_gen, device=device) \
                / math.sqrt(a.d_in)
        pulling = step >= a.reg_onset
        if elsa is not None:
            elsa.set_strength(a.elsa_lam if pulling else 0.0)
            elsa.set_active(True)
        pred = model(x)
        task = (pred[: len(y)] - standardize(world, y)).square().mean()
        total = task
        if sparse is not None:
            for s, b, block in zip(sparse, model.residuals, model.blocks):
                site = block.hidden if a.sparse_site == "hidden" else b
                if pulling and a.sparse_lam:
                    total = total + a.sparse_lam * s.loss(site)
                else:
                    s.observe(site)
        if a.l1_lam:
            total = total + a.l1_lam * sum(b.hidden.abs().mean() for b in model.blocks)
        if projector is not None:
            target = lat if a.repa == "oracle" else codes.float()
            total = total + a.repa_lam * (1 - F.cosine_similarity(projector(model.residuals[a.repa_block]), target,
                                                                  dim=1)).mean()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        last = step + 1 == a.steps
        evaluating = (step + 1) % a.eval_every == 0 or last
        grad_ratio = None
        if evaluating and elsa is None and total is not task:  # ELSA reports its own (its gradient is in backward)
            mats = [q for q in model.blocks.parameters() if q.ndim == 2]
            g_task = torch.autograd.grad(task, mats, retain_graph=True)
            g_reg = torch.autograd.grad(total - task, mats, retain_graph=True, allow_unused=True)
            norm = lambda gs: math.sqrt(sum(g.square().sum().item() for g in gs if g is not None))
            grad_ratio = norm(g_reg) / max(norm(g_task), 1e-30)
        total.backward()
        for opt in optimizers:
            opt.step()
        if elsa is not None:
            elsa.step()
            if frozen is not None:
                for bank, c in zip(banks, frozen):
                    bank.centroids.copy_(c)
        if sparse is not None:
            for s in sparse:
                s.step()
        if evaluating:
            full = (step + 1) % a.full_every == 0 or last
            if not a.train_size:
                sets["train_eval"] = (x[: len(y)], y)
            row = dict(step=step + 1, task_loss=task.item(), reg_grad_ratio=grad_ratio,
                       **evaluate(model, world, sets, banks, sparse, a, geo_gen, full))
            if elsa is not None:
                row["elsa"] = elsa.pop_diagnostics()
            if sparse is not None:
                row["sparse"] = [dict(s.stats) for s in sparse]
            log.append(row)
            print(f"{name} step {step + 1} train {row['train_fvu']:.4f} val {row['val_fvu']:.4f} "
                  f"test {row['test_fvu']:.4f}", flush=True)
    record = dict(name=name, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                  teacher=teacher_match, wall_s=round(time.time() - t0, 1), log=log)
    (a.out / f"{name}.json").write_text(json.dumps(record))
    print(name, "test_fvu", log[-1]["test_fvu"], "wall", record["wall_s"], "s")


if __name__ == "__main__":
    main()
