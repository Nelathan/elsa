"""Next-token prediction on hidden-state processes whose belief geometry is known exactly.

    python experiments/belief_geometry.py --process mess3 --out DIR [options]
    python experiments/belief_geometry.py --process mixture --components 32 --out DIR [options]

The question (PLAN.md, "Direction 2026-12-03 evening"): which term, at which site, makes a transformer find the
geometry real language models build (predictive-state manifolds in the residual stream) faster, on the strongest
baseline?

- **Processes.** A process is a token-labelled HMM `T[a, i, j] = P(token a, next state j | state i)`.
  - `mess3`: Shai et al. 2024 (x = .05, α = .85); its belief states form a fractal in the 2-simplex.
  - `mixture`: M random sticky HMMs over a shared vocabulary, one drawn per sequence. Beliefs are joint over
    (component, state): M simplices weighted by the posterior over components, a galaxy of solar systems.
- **Ground truth.** The belief after each token comes from exact forward filtering. Its predictive distribution
  is the Bayes-optimal predictor, so the loss has a known floor.
- **Model.** The block follows modded-nanogpt's tuned block: pre-RMSNorm without gain, causal attention with
  RoPE and QK-norm, ReLU² MLP, zero-initialized output projections, final RMSNorm, untied zero-initialized head.
- **Optimizer.** UsuiTrack on the blocks' matrices (fixed rule, norm ceiling sqrt(fan_out), as nanodit and the
  mod 97 harness use it), AdamW on embeddings and head. `--rank-fraction` 1 (default) steps every matrix in its
  full space; a matrix is tracked only when its wanted rank (at least 32) is below a quarter of its shorter side,
  so at d 256 `.1` tracks qkv and attn_out at 32 and `.05` tracks every block matrix at 32. `--opt adamw` puts everything on AdamW.
- **Alignment to the true beliefs** (positive controls: the toy must show a speedup from a known-good target
  before teacher-free terms are judged in it). Both read the residual after block `--align-layer` through an MLP
  projector and regress the standardized beliefs.
  - `repa`: the projector loss only (REPA, Yu et al. 2024).
  - `sra`: teacher-free (SRA, Jiang et al. 2025): the projector regresses, by REPA's cosine, the RMS-normalized
    residual of an EMA copy of the model after the deeper block `--sra-target`, on the same tokens. SRA's table:
    a deeper EMA target helps, the same layer hurts; `--sra-target` = `--align-layer` is that control.
    `--sra-shift k` takes the teacher's state k positions later, after it has read k more tokens: privileged
    information available only in training, as SRA's cleaner-noise teacher in a DiT (a smoothed posterior).
  - `mtp`: teacher-free, from the data alone: the projector predicts the next `--mtp-horizon` tokens by cross
    entropy. A predictive state is by definition a sufficient statistic of the future, and in this toy the
    future's distribution is linear in the joint belief, so this asks the residual at the site for exactly the
    belief geometry, with no teacher (multi-token prediction moved from the top to mid depth).
  - `rad`: RAD (Representation-Augmented Diffusions, 2611.38485) carried to next-token prediction. Each training
    sequence draws a noise level s ~ U(0, 1); the control u = (1 - s) b + s ε, built from the *true* beliefs b
    (reference policy), is added to the residual after the projector through a zero-initialized linear map that
    also reads s. Later blocks are trained to read the representation from step 0. The projector loss is weighted
    by (1 - s)² / ((1 - s)² + s²), RAD's SNR weight. At evaluation the control is built from the model's own
    projection at noise `--rad-noise`, so no ground truth enters the logged loss or geometry. There is no
    diffusion time in an LM; s plays the role of RAD's t-dependent policy noise and is told to the model.
- **Projector** (`--proj`): `mlp` is REPA's head, free to warp the residual onto the target. `stiefel` is a
  row-orthonormal map times a learned scale (OrthoSphere, Clifford 2026: rotate, do not warp): the residual must
  then hold the target's geometry isometrically in a subspace, neighbourhoods included, and stays free outside it.
- **Self-code** (teacher-free, `--code`): K learned tiles in the RMS-normalized residual after block
  `--code-layer`. Each row's code is a softmax over its k nearest tiles; its reconstruction c is their weighted mix
  (k = 1: the nearest tile; k = K: soft over all). The tiles learn as a k-means codebook (gradient only to the
  tiles), and a tile unused for 200 steps is reset to a current row.
  - `pull`: λ ‖r − sg(c)‖² pulls each row toward its reconstruction. With k > 1 that is the local span of its
    nearest tiles, so it removes scatter off the tiled manifold and keeps the position along it (simplex.pub
    character counts: an SAE of L0 10 leaves gaps, L0 60 follows the helix).
  - `inject`: the noised reconstruction is added back to the residual, as RAD injects its representation, but
    built from the model's own code. Forward carries the code, later blocks learn to read it, and the backward
    carries their need for it into the blocks that make it: a feedback loop with no teacher.
  - `both`.
- **Logged every `--eval-every` steps:**
  - validation loss and its gap to the Bayes loss;
  - per residual site (embedding, each block output), the R² of an affine ridge from activations to the true
    beliefs, fitted on half the validation tokens and scored on the other half (`r2`), and the same for the
    forecast, the next `--horizon` tokens' Bayes distributions concatenated (`r2_forecast`). Michaud et al.
    (simplex.pub/character-counts) find early layers place predictive states by their coordinates and later
    layers by what they predict; a site that keeps the forecast but drops belief directions is doing the latter.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------- processes


def mess3(x: float = 0.05, alpha: float = 0.85) -> torch.Tensor:
    """`T[a, i, j]`: move to j (stay 1 - 2x, else x each), then emit token a with prob alpha if a == j."""
    move = torch.full((3, 3), x).fill_diagonal_(1 - 2 * x)
    emit = torch.full((3, 3), (1 - alpha) / 2).fill_diagonal_(alpha)  # emit[j, a]
    return move[None] * emit.T[:, None, :]


def random_hmm(states: int, vocab: int, stay: float, concentration: float, gen: torch.Generator) -> torch.Tensor:
    """Sticky transitions, sparse Dirichlet emissions per destination state."""
    off = torch.rand(states, states, generator=gen)
    off.fill_diagonal_(0)
    move = (1 - stay) * off / off.sum(1, keepdim=True)
    move += stay * torch.eye(states)
    gam = torch.empty(states, vocab).exponential_(generator=gen) ** (1 / concentration)  # heavy-tailed weights
    emit = gam / gam.sum(1, keepdim=True)
    return move[None] * emit.T[:, None, :]


def stationary(t: torch.Tensor) -> torch.Tensor:
    """Left eigenvector of `sum_a T[a]` with eigenvalue 1, by power iteration."""
    m = t.sum(0).double()
    p = torch.full((len(m),), 1 / len(m), dtype=torch.float64)
    for _ in range(10_000):
        p = p @ m
    return (p / p.sum()).float()


class Process:
    """One block-diagonal HMM: a mixture of components, each started from its own stationary distribution."""

    def __init__(self, components: list[torch.Tensor], device: torch.device):
        vocab = components[0].shape[0]
        sizes = [c.shape[1] for c in components]
        n = sum(sizes)
        t = torch.zeros(vocab, n, n)
        init = torch.zeros(n)
        o = 0
        for c, s in zip(components, sizes):
            t[:, o:o + s, o:o + s] = c
            init[o:o + s] = stationary(c) / len(components)
            o += s
        self.t, self.init = t.to(device), init.to(device)
        self.vocab, self.states = vocab, n
        # sampling table: from state i, the joint over (token a, next state j)
        self.joint = self.t.permute(1, 0, 2).reshape(n, vocab * n)

    @torch.no_grad()
    def sample(self, batch: int, length: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens `[B, L]` and beliefs `[B, L, S]`: the belief after reading tokens 0..t."""
        state = torch.multinomial(self.init.expand(batch, -1), 1, generator=gen).squeeze(1)
        belief = self.init.expand(batch, -1)
        tokens, beliefs = [], []
        for _ in range(length):
            pick = torch.multinomial(self.joint[state], 1, generator=gen).squeeze(1)
            tok, state = pick // self.states, pick % self.states
            belief = torch.einsum("bi,bij->bj", belief, self.t[tok])
            belief = belief / belief.sum(1, keepdim=True)
            tokens.append(tok)
            beliefs.append(belief)
        return torch.stack(tokens, 1), torch.stack(beliefs, 1)

    def predictive(self, beliefs: torch.Tensor) -> torch.Tensor:
        """Bayes-optimal next-token distribution `[..., V]` from beliefs `[..., S]`."""
        return torch.einsum("...i,aij->...a", beliefs, self.t)

    def forecast(self, beliefs: torch.Tensor, horizon: int) -> torch.Tensor:
        """The Bayes distributions of the next `horizon` tokens, concatenated: `[..., horizon * V]`."""
        move = self.t.sum(0)
        out, b = [], beliefs
        for _ in range(horizon):
            out.append(self.predictive(b))
            b = b @ move
        return torch.cat(out, -1)


def build_process(a, device) -> Process:
    if a.process == "mess3":
        return Process([mess3()], device)
    gen = torch.Generator().manual_seed(a.world_seed)
    comps = [random_hmm(a.hmm_states, a.vocab, a.stay, a.concentration, gen) for _ in range(a.components)]
    return Process(comps, device)


# ---------------------------------------------------------------- model


def rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


class Rotary(nn.Module):
    def __init__(self, head_dim: int, length: int, base: float = 10_000.0):
        super().__init__()
        freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        ang = torch.arange(length).float()[:, None] * freq[None]
        self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, H, D]
        x1, x2 = x.chunk(2, dim=-1)
        c, s = self.cos[:, : x.shape[1]], self.sin[:, : x.shape[1]]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def linear(fan_in: int, fan_out: int, zero: bool = False) -> nn.Linear:
    lin = nn.Linear(fan_in, fan_out, bias=False)
    if zero:
        nn.init.zeros_(lin.weight)
    else:
        bound = math.sqrt(3) * 0.5 * fan_in ** -0.5  # modded-nanogpt's CastedLinear init
        nn.init.uniform_(lin.weight, -bound, bound)
    return lin


class Block(nn.Module):
    def __init__(self, d: int, heads: int, length: int):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.qkv = linear(d, 3 * d)
        self.attn_out = linear(d, d, zero=True)
        self.mlp_in = linear(d, 4 * d)
        self.mlp_out = linear(4 * d, d, zero=True)
        self.rotary = Rotary(self.head_dim, length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(rms(x)).view(b, l, 3, self.heads, self.head_dim).unbind(2)
        q, k = self.rotary(rms(q)), self.rotary(rms(k))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.attn_out(y.transpose(1, 2).reshape(b, l, d))
        return x + self.mlp_out(F.relu(self.mlp_in(rms(x))).square())


class Stiefel(nn.Module):
    """`scale · Q x` with Q row-orthonormal (`fan_out <= fan_in`) or column-orthonormal: a similarity onto a subspace."""

    def __init__(self, fan_in: int, fan_out: int):
        super().__init__()
        self.map = nn.utils.parametrizations.orthogonal(nn.Linear(fan_in, fan_out, bias=False))
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.map(x)


class Code(nn.Module):
    """k-sparse soft code of RMS-normalized rows over `tiles` learned tiles (module docstring, "Self-code")."""

    def __init__(self, d: int, tiles: int, k: int, tau: float, mode: str):
        super().__init__()
        self.k, self.tau, self.mode = k, tau, mode
        self.tiles = nn.Parameter(torch.randn(tiles, d))
        self.register_buffer("idle", torch.zeros(tiles, dtype=torch.long))
        if mode in ("inject", "both"):
            self.inject = linear(d + 1, d, zero=True)
        self.pull = self.tile_loss = None
        self.hits = self.entropy = None  # evaluation readouts, accumulated while `hits` is a tensor

    @torch.no_grad()
    def revive(self) -> None:
        """Reset tiles no row has had as its nearest for 200 steps to rows of the last batch (after the step: the
        tiles are in the backward graph until then)."""
        dead = (self.idle > 200).nonzero().squeeze(1)
        if len(dead):
            rows = self.rows[torch.randint(len(self.rows), (len(dead),), device=self.rows.device)]
            self.tiles[dead] = rows.to(self.tiles.dtype)
            self.idle[dead] = 0

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        r = rms(x).float()
        flat = r.flatten(0, 1)
        dist = torch.cdist(flat, self.tiles.float()).square() / r.shape[-1]  # 2 (1 - cos) scale for unit-RMS rows
        near, idx = dist.topk(self.k, dim=1, largest=False)
        w = torch.softmax(-near / self.tau, dim=1)
        dense = torch.zeros_like(dist).scatter(1, idx, w)  # rows × tiles: k = tiles must not gather rows × k × d
        recon = dense @ self.tiles.float()
        # codebook: tiles move toward the rows they code, rows feel nothing from this term
        far = torch.cdist(flat.detach(), self.tiles.float()).square() / r.shape[-1]
        self.tile_loss = (dense.detach() * far).sum(1).mean()
        self.pull = (flat - recon.detach()).square().mean() if self.mode in ("pull", "both") else None
        if not self.training and self.hits is not None:
            self.hits += torch.bincount(idx[:, 0], minlength=len(self.hits))
            self.entropy.append(-(w * w.clamp_min(1e-12).log()).sum(1).mean())
        if self.training:
            with torch.no_grad():
                used = torch.zeros_like(self.idle, dtype=torch.bool)
                used[idx[:, 0]] = True
                self.idle = torch.where(used, 0, self.idle + 1)
                self.rows = flat.detach()
        if self.mode not in ("inject", "both"):
            return x
        u = recon.view_as(r)
        sv = s[:, None, None].to(u.dtype)
        u = (1 - sv) * u + sv * torch.randn_like(u)
        return x + self.inject(torch.cat([u, sv.expand(*u.shape[:2], 1)], -1).to(x.dtype))


def mtp_loss(proj: torch.Tensor, tokens: torch.Tensor, horizon: int) -> torch.Tensor:
    """Mean cross entropy of `proj` (batch, length, horizon · vocab) at position t predicting tokens[t + j],
    j = 1 … horizon, over the offsets that fall inside the sequence (`tokens` is one longer than `proj`)."""
    length = proj.shape[1]
    logits = proj.float().unflatten(-1, (horizon, -1))
    losses = [F.cross_entropy(logits[:, :length + 1 - j, j - 1].flatten(0, 1), tokens[:, j:length + 1].flatten())
              for j in range(1, horizon + 1)]
    return torch.stack(losses).mean()


class Transformer(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, length: int, align: str = "none",
                 align_layer: int = 0, states: int = 0, code: Code | None = None, code_layer: int = 0,
                 proj: str = "mlp", mtp_horizon: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, length) for _ in range(layers))
        self.head = linear(d, vocab, zero=True)
        self.align, self.align_layer = align, align_layer
        out = {"sra": d, "mtp": mtp_horizon * vocab}.get(align, states)
        if align != "none" and proj == "mlp":  # REPA's projector shape: two hidden layers, SiLU
            self.projector = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d), nn.SiLU(),
                                           nn.Linear(2 * d, out))
        elif align != "none":
            self.projector = Stiefel(d, out)
        if align == "rad":
            self.inject = linear(states + 1, d, zero=True)
        self.code, self.code_layer = code, code_layer
        self.checkpoint = False  # recompute block activations in backward (--grad-checkpoint): same math, less memory

    def forward(self, tokens: torch.Tensor, keep: bool = False, control=None, code_noise=None):
        """`control` (RAD only) is `(target, s)`: standardized beliefs to noise (None: the model's own projection)
        and the per-sequence noise level `[B]`. Returns logits, the residual sites if `keep`, and the projection."""
        x = self.embed(tokens)
        sites = [x] if keep else None
        proj = None
        for i, blk in enumerate(self.blocks):
            x = checkpoint(blk, x, use_reentrant=False) if self.checkpoint and torch.is_grad_enabled() else blk(x)
            if keep:
                sites.append(x)
            if i + 1 == self.align_layer and self.align != "none":
                proj = self.projector(rms(x))
                if self.align == "rad":
                    target, s = control
                    u = proj if target is None else target
                    s = s[:, None, None].to(u.dtype)
                    u = (1 - s) * u + s * torch.randn_like(u)
                    x = x + self.inject(torch.cat([u, s.expand(*u.shape[:2], 1)], -1))
            if self.code is not None and i + 1 == self.code_layer:
                x = self.code(x, code_noise)
        logits = self.head(rms(x)).float()
        return logits, sites, proj


# ---------------------------------------------------------------- optimizers and metrics


def build_optimizers(model: Transformer, a, device):
    # the projector and the injection map are auxiliary heads: AdamW, as REPA and RAD train them
    matrices = [p for p in model.blocks.parameters() if p.ndim == 2] if a.opt == "usuitrack" else []
    rest = [p for p in model.parameters() if not any(p is q for q in matrices)]
    adamw = torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
    if a.opt == "adamw":
        return [adamw], [a.lr]
    from usuitrack import UsuiTrack

    by_fan_out: dict[int, list] = {}
    for p in matrices:
        by_fan_out.setdefault(p.shape[0], []).append(p)
    groups = [{"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(f))} for f, ps in by_fan_out.items()]
    return [UsuiTrack(groups, lr=a.usui_lr, beta=0.9, rank_fraction=a.rank_fraction), adamw], [a.usui_lr, a.lr]


def lr_factor(step: int, a) -> float:
    if step < a.warmup:
        return (step + 1) / a.warmup
    cool = int(a.cooldown * a.steps)
    return min(1.0, (a.steps - step) / cool) if cool else 1.0


def belief_r2(acts: torch.Tensor, beliefs: torch.Tensor) -> float:
    """Affine ridge from activations to beliefs, fitted on the first half of the tokens, R² on the second."""
    n = len(acts) // 2
    x, y = acts.double(), beliefs.double()
    mx, my = x[:n].mean(0), y[:n].mean(0)
    xf = x[:n] - mx
    gram = xf.T @ xf
    gram += 1e-4 * gram.trace() / len(gram) * torch.eye(len(gram), device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(gram, xf.T @ (y[:n] - my))
    pred = (x[n:] - mx) @ w + my
    return 1 - ((pred - y[n:]).square().sum() / (y[n:] - y[n:].mean(0)).square().sum()).item()


def save_snapshot(model, proc, a, step: int, path: Path) -> None:
    """The block matrices and the gradient of the plain next-token loss at them, averaged over 8 batches from a
    fixed stream of their own (the training stream is untouched), before this step's update: the weights fix the
    spectral basis, the gradient says where the task pulls before the optimizer turns it into a step."""
    gen = torch.Generator(device=a.device).manual_seed(20_000 + a.world_seed)
    for _ in range(8):
        tokens, _ = proc.sample(a.batch, a.length + 1, gen)
        logits = model(tokens[:, :-1])[0]
        (F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten()) / 8).backward()
    mats = {n: p for n, p in model.blocks.named_parameters() if p.ndim == 2}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "weight": {n: p.detach().cpu() for n, p in mats.items()},
                "grad": {n: p.grad.detach().cpu() for n, p in mats.items()}}, path)
    model.zero_grad(set_to_none=True)


@torch.no_grad()
@torch.no_grad()
def val_loss(model, val, a) -> float:
    tokens = val[0]
    losses = [F.cross_entropy(model(tokens[s:s + a.batch, :-1])[0].flatten(0, 1), tokens[s:s + a.batch, 1:].flatten(),
                              reduction="sum") for s in range(0, len(tokens), a.batch)]
    return (torch.stack(losses).sum() / tokens[:, 1:].numel()).item()


def evaluate(model, proc, val, a, std) -> dict:
    """Loss and geometry with the deployable model: under RAD, the control comes from the model's own projection
    at `--rad-noise`. RAD runs also log the loss when the control is pure noise (`loss_blind`: what the blocks do
    without it) and when it is built from the true beliefs (`loss_teacher`: the reader's ceiling)."""
    tokens, beliefs = val
    model.eval()
    n_pred = tokens[:, 1:].numel()
    pred = proc.predictive(beliefs[:, :-1])
    bayes = -(pred.gather(-1, tokens[:, 1:, None]).clamp_min(1e-30).log()).mean().item()
    target = beliefs[:, :-1].flatten(0, 1)
    forecast = proc.forecast(beliefs[:, :-1], a.horizon).flatten(0, 1)

    def run(source: str, noise: float, keep: bool):
        losses, sites_all, proj_err = [], None, []
        for s in range(0, len(tokens), a.batch):
            tok, bel = tokens[s:s + a.batch], beliefs[s:s + a.batch, :-1]
            control = None
            if a.align == "rad":
                control = (std(bel) if source == "teacher" else None, torch.full((len(tok),), noise, device=tok.device))
            code_noise = torch.full((len(tok),), noise, device=tok.device)
            logits, sites, proj = model(tok[:, :-1], keep=keep, control=control, code_noise=code_noise)
            losses.append(F.cross_entropy(logits.flatten(0, 1), tok[:, 1:].flatten(), reduction="sum"))
            if proj is not None and a.align not in ("sra", "mtp"):
                proj_err.append((proj.float() - std(bel)).square().mean())
            if keep:
                flat = [z.flatten(0, 1).float() for z in sites]
                sites_all = flat if sites_all is None else [torch.cat([p, q]) for p, q in zip(sites_all, flat)]
        loss = (torch.stack(losses).sum() / n_pred).item()
        return loss, sites_all, (torch.stack(proj_err).mean().item() if proj_err else None)

    if model.code is not None:
        model.code.hits, model.code.entropy = torch.zeros(len(model.code.tiles), device=tokens.device), []
    loss, sites_all, proj_mse = run("own", a.rad_noise, keep=True)
    row = {"loss": loss, "bayes": bayes, "gap": loss - bayes, "r2": [belief_r2(z, target) for z in sites_all],
           "r2_forecast": [belief_r2(z, forecast) for z in sites_all]}
    if proj_mse is not None:
        row["proj_mse"] = proj_mse
    if model.code is not None:  # tiles that are some row's nearest; entropy (nats) of the k-sparse code weights
        share = model.code.hits / model.code.hits.sum()
        row["live_tiles"] = int((model.code.hits > 0).sum())
        row["tile_perplexity"] = float(torch.exp(-(share * share.clamp_min(1e-12).log()).sum()))
        row["code_entropy"] = float(torch.stack(model.code.entropy).mean())
        model.code.hits = model.code.entropy = None
    if a.align == "rad" or a.code in ("inject", "both"):
        row["loss_blind"] = run("own", 1.0, keep=False)[0]
    if a.align == "rad":
        row["loss_teacher"] = run("teacher", a.rad_noise, keep=False)[0]
    model.train()
    return row


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--process", choices=["mess3", "mixture"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--world-seed", type=int, default=0)
    p.add_argument("--components", type=int, default=32)
    p.add_argument("--hmm-states", type=int, default=3)
    p.add_argument("--vocab", type=int, default=16)
    p.add_argument("--stay", type=float, default=0.9)
    p.add_argument("--concentration", type=float, default=0.5, help="emission sparsity: lower is peakier")
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--opt", choices=["usuitrack", "adamw"], default="usuitrack")
    p.add_argument("--usui-lr", type=float, default=1e-2)
    p.add_argument("--rank-fraction", type=float, default=1.0,
                   help="UsuiTrack tracked rank; at d 256 every matrix steps in full space above ~.1 (frame.rank)")
    p.add_argument("--lr", type=float, default=3e-3, help="AdamW lr (embeddings and head, or everything)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--snapshots", type=int, nargs="*", default=[],
                   help="steps at which to save the block matrices and their task-loss gradient (spectral_edge.py)")
    p.add_argument("--grad-checkpoint", action="store_true", help="recompute block activations in backward (depth 16 fits 12 GB)")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--cooldown", type=float, default=0.2)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--val-seqs", type=int, default=512)
    p.add_argument("--align", choices=["none", "repa", "rad", "sra", "mtp"], default="none")
    p.add_argument("--mtp-horizon", type=int, default=8, help="tokens ahead the mtp projector predicts")
    p.add_argument("--proj", choices=["mlp", "stiefel"], default="mlp")
    p.add_argument("--sra-target", type=int, default=4, help="EMA teacher's block whose output is the target")
    p.add_argument("--sra-shift", type=int, default=0,
                   help="SRA target taken k positions later: the EMA has read k more tokens (SRA's cleaner-noise view)")
    p.add_argument("--sra-decay", type=float, default=0.995, help="EMA decay (SRA's teacher and the gap_ema readout)")
    p.add_argument("--align-layer", type=int, default=2, help="the projector reads the residual after this block")
    p.add_argument("--align-lam", type=float, default=0.5)
    p.add_argument("--align-stop", type=int, default=0,
                   help="decay the alignment weight linearly to 0 at this step (0: constant; HASTE stops REPA early)")
    p.add_argument("--rad-noise", type=float, default=0.3, help="control noise at evaluation (RAD's beta_inf role)")
    p.add_argument("--horizon", type=int, default=8, help="tokens ahead in the forecast R²")
    p.add_argument("--code", choices=["none", "pull", "inject", "both"], default="none")
    p.add_argument("--code-layer", type=int, default=2)
    p.add_argument("--code-tiles", type=int, default=128)
    p.add_argument("--code-k", type=int, default=8, help="tiles per row; = --code-tiles for a soft code over all")
    p.add_argument("--code-tau", type=float, default=0.1, help="softmax temperature on the 2(1 - cos) distance")
    p.add_argument("--code-lam", type=float, default=0.1, help="pull strength")
    a = p.parse_args()
    assert a.align == "none" or a.code == "none", "one intervention at a time"

    device = a.device = torch.device("cuda")
    torch.manual_seed(a.seed)
    proc = build_process(a, device)
    val = proc.sample(a.val_seqs, a.length + 1, torch.Generator(device=device).manual_seed(10_000 + a.world_seed))
    data_gen = torch.Generator(device=device).manual_seed(a.seed)
    code = Code(a.d, a.code_tiles, a.code_k, a.code_tau, a.code) if a.code != "none" else None
    model = Transformer(proc.vocab, a.d, a.layers, a.heads, a.length, a.align, a.align_layer,
                        proc.states, code, a.code_layer, a.proj, a.mtp_horizon).to(device)
    model.checkpoint = a.grad_checkpoint
    opts, peaks = build_optimizers(model, a, device)
    # EMA weights: SRA's teacher, and for every run the `gap_ema` readout, so a gain from distilling toward the EMA
    # can be told from the EMA's own averaging (which the cooldown also gives)
    ema = None
    if a.align != "rad" and a.code == "none":
        ema = copy.deepcopy(model).requires_grad_(False).eval()
    # beliefs standardized per channel with fixed validation statistics (no statistics over the sequence: causal)
    flat = val[1].flatten(0, 1)
    mean, scale = flat.mean(0), flat.std(0).clamp_min(1e-3)

    def std(b: torch.Tensor) -> torch.Tensor:
        return (b - mean) / scale

    name = "-".join([f"seed{a.seed:02d}", a.process] + (
        [f"m{a.components}"] if a.process == "mixture" else []) + [a.opt, f"d{a.d}"] + (
        [f"rf{a.rank_fraction:g}"] if a.opt == "usuitrack" and a.rank_fraction != 1.0 else []) + (
        [f"{a.align}{a.align_layer}" + (f"to{a.sra_target}" + (f"shift{a.sra_shift}" if a.sra_shift else "") if a.align == "sra" else "") + (f"h{a.mtp_horizon}" if a.align == "mtp" else "") + ("-stiefel" if a.proj == "stiefel" else "") + f"-lam{a.align_lam:g}" + (f"to0at{a.align_stop}" if a.align_stop else "")]
        if a.align != "none" else []) + (
        [f"code{a.code}{a.code_layer}-k{a.code_k}of{a.code_tiles}-lam{a.code_lam:g}"] if a.code != "none" else []))
    a.out.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "time": time.time() - t0, **evaluate(model, proc, val, a, std)}
            if ema is not None:
                row["gap_ema"] = val_loss(ema, val, a) - row["bayes"]
            log.append(row)
            extra = "".join(f" {k} {row[k]:.4f}" for k in ("gap_ema", "proj_mse", "loss_blind", "loss_teacher", "tile_perplexity",
                                                             "code_entropy") if k in row)
            print(f"{step:6d} loss {row['loss']:.4f} gap {row['gap']:.4f} r2 "
                  + " ".join(f"{r:.3f}" for r in row["r2"]) + " fc " + " ".join(f"{r:.3f}" for r in row["r2_forecast"])
                  + extra, flush=True)
        if step in a.snapshots:
            save_snapshot(model, proc, a, step, a.out / "snapshots" / f"{name}-step{step}.pt")
        if step == a.steps:
            break
        tokens, beliefs = proc.sample(a.batch, a.length + 1, data_gen)
        target = std(beliefs[:, :-1])
        s = torch.rand(a.batch, device=device)
        logits, _, proj = model(tokens[:, :-1], control=(target, s) if a.align == "rad" else None, code_noise=s)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        lam = a.align_lam * (max(0.0, 1 - step / a.align_stop) if a.align_stop else 1.0)
        if a.align == "repa":
            loss = loss + lam * (proj.float() - target).square().mean()
        elif a.align == "sra":
            with torch.no_grad():
                teacher = rms(ema(tokens[:, :-1], keep=True)[1][a.sra_target]).float()
            k = a.sra_shift  # the teacher at position t + k has read k more tokens: a smoothed, privileged view
            student = proj.float()[:, :proj.shape[1] - k]
            loss = loss + lam * (1 - F.cosine_similarity(student, teacher[:, k:], dim=-1)).mean()
        elif a.align == "mtp":
            loss = loss + lam * mtp_loss(proj, tokens, a.mtp_horizon)
        elif a.align == "rad":
            w = (1 - s).square() / ((1 - s).square() + s.square())
            loss = loss + lam * (w[:, None, None] * (proj.float() - target).square()).mean()
        if model.code is not None:
            loss = loss + model.code.tile_loss
            if model.code.pull is not None:
                loss = loss + a.code_lam * model.code.pull
        loss.backward()
        f = lr_factor(step, a)
        for opt, peak in zip(opts, peaks):
            for g in opt.param_groups:
                g["lr"] = peak * f
            opt.step()
            opt.zero_grad(set_to_none=True)
        if model.code is not None:
            model.code.revive()
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.sra_decay)
    (a.out / f"{name}.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}))


if __name__ == "__main__":
    main()
