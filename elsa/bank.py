"""Spherical centroid bank and backward-only autograd tap for ELSA.

Design contract:
- `_ElsaTap` is identity in forward (`return x`) and injects ELSA's analytic
  gradient `g_x` in backward while returning micro-batch cluster statistics as
  gradients of storage-free anchor leaves.
- Zero extra activation VRAM, safe under `torch.utils.checkpoint` (both
  `use_reentrant=True` and `False`), exact micro-batch accumulation via
  autograd's leaf `.grad` summation, and zero graph breaks under `torch.compile`.
- Centroids stay frozen across all micro-batches of a step and update once in
  `ElsaBank.step()`, outside the compiled graph.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

ENGINES = ("polar_sum", "emeans_fixed")
REVIVALS = ("none", "cost_axis_split")

_INIT_USAGE = 2.0**-16
_MASS_THRESHOLD = 0.1
_REMOVAL_THRESHOLD = 0.3
_SPLIT_GAIN = 2.0 / math.pi
_NORM_EPS = 1e-5


def _anchor(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    """Storage-free leaf for autograd-accumulated micro-batch statistics."""
    return torch.zeros((), dtype=dtype, device=device).expand(shape).requires_grad_()


def _add_grad(grad_y: Tensor, g_x: Tensor) -> Tensor:
    """Add fp32 `g_x` onto `grad_y`, using stochastic rounding for bf16 to avoid the sub-ULP dead-zone."""
    if grad_y.dtype is torch.bfloat16:
        total = (grad_y.float() + g_x).contiguous()
        noise = torch.randint_like(total, dtype=torch.int32, low=0, high=(1 << 16))
        bits = (total.view(torch.int32) + noise).bitwise_and_(-65536)
        return bits.view(torch.float32).to(torch.bfloat16)
    return grad_y + g_x.to(grad_y.dtype)


def center_l2(x: Tensor, eps: float = _NORM_EPS) -> Tensor:
    """Zero-mean across tokens (dim 0), then smooth L2-normalize onto `S^{d-1}` in fp32.

    Strictly invariant to constant shifts `x_i -> x_i + b` (blocks constant-bias
    collapse) and strictly equivariant under orthogonal rotations `x -> x R`
    (no per-coordinate `1/sigma_j` distortion).
    """
    flat = x.reshape(-1, x.shape[-1]).float()
    centered = flat - flat.mean(dim=0, keepdim=True)
    inv_r = torch.rsqrt(centered.square().sum(dim=-1, keepdim=True) + eps * eps)
    return centered * inv_r


class _ElsaTap(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        centroids: Tensor,
        axes: Tensor | None,
        scale: Tensor,
        token_mask: Tensor | None,
        track_removal: bool,
        acc_sums: Tensor,
        acc_counts: Tensor,
        acc_n: Tensor,
        acc_diag: Tensor,
        acc_rem: Tensor | None,
        acc_axis: Tensor | None,
    ) -> Tensor:
        ctx.save_for_backward(x, centroids, axes, scale, token_mask)
        ctx.track_removal = track_removal
        return x

    @staticmethod
    def backward(ctx, grad_y: Tensor):
        x, centroids, axes, scale, token_mask = ctx.saved_tensors
        track_removal = ctx.track_removal

        flat = x.reshape(-1, x.shape[-1]).float()
        n = flat.shape[0]
        k, d = centroids.shape

        if token_mask is None:
            centered = flat - flat.mean(dim=0, keepdim=True)
            inv_r = torch.rsqrt(centered.square().sum(dim=-1, keepdim=True) + _NORM_EPS * _NORM_EPS)
            z = centered * inv_r  # [N, d]
            w = None
            n_eff = z.new_full((), float(n))
        else:
            w = token_mask.reshape(-1, 1)  # [N, 1], 1.0 valid / 0.0 masked out
            n_eff = w.sum().clamp_min(1.0)
            mean = (flat * w).sum(dim=0, keepdim=True) / n_eff
            centered = (flat - mean) * w
            inv_r = torch.rsqrt(centered.square().sum(dim=-1, keepdim=True) + _NORM_EPS * _NORM_EPS)
            z = centered * inv_r  # masked-out rows are identically 0

        sims = z @ centroids.mT  # [N, K]
        if track_removal and k >= 2:
            top2_vals, top2_idx = sims.topk(2, dim=-1)
            labels = top2_idx[:, 0]
            margin = 2.0 * (top2_vals[:, 0] - top2_vals[:, 1]).clamp_min(0.0)
        else:
            labels = sims.argmax(dim=-1)
            margin = None

        targets = centroids[labels]  # [N, d]

        # Exact analytic gradient of `(scale / N_eff) * sum_i w_i ||z_i - sg(c_i)||_2^2` w.r.t. `x`.
        diff = z - targets
        g_z = (2.0 * scale / n_eff) * diff
        if w is None:
            g_u = inv_r * (g_z - (g_z * z).sum(dim=-1, keepdim=True) * z)
            g_x = (g_u - g_u.mean(dim=0, keepdim=True)).reshape_as(x)
            one_hot = F.one_hot(labels, num_classes=k).to(torch.float32)  # [N, K]
            loss_sum = diff.square().sum()
            g_task_sq = grad_y.float().square().sum()
        else:
            g_u = (inv_r * (g_z - (g_z * z).sum(dim=-1, keepdim=True) * z)) * w
            g_x = ((g_u - (g_u * w).sum(dim=0, keepdim=True) / n_eff) * w).reshape_as(x)
            one_hot = F.one_hot(labels, num_classes=k).to(torch.float32) * w  # [N, K]
            loss_sum = (diff.square().sum(dim=-1, keepdim=True) * w).sum()
            g_task_sq = (grad_y.float().reshape(-1, d).square().sum(dim=-1, keepdim=True) * w).sum()

        grad_x = _add_grad(grad_y, g_x)

        # Functional micro-batch cluster statistics returned into anchor leaves.
        batch_counts = one_hot.sum(dim=0)  # [K]
        batch_sums = one_hot.mT @ z  # [K, d]
        batch_n = n_eff.squeeze()

        # On-device diagnostics: [loss_sum, ||g_x||^2, ||grad_y||^2, micro_batches].
        g_elsa_sq = g_x.square().sum()
        batch_diag = torch.stack([loss_sum, g_elsa_sq, g_task_sq, z.new_ones(())])

        if track_removal and margin is not None and axes is not None:
            batch_rem = (one_hot * margin.unsqueeze(-1)).sum(dim=0)  # [K]
            # 1D Oja axis pull: sum_{i in j} w_i <z_i - c_j, u_j> * (z_i - c_j)
            proj = (diff * axes[labels]).sum(dim=-1, keepdim=True)
            batch_axis = one_hot.mT @ (proj * diff)  # [K, d]
        else:
            batch_rem = None
            batch_axis = None

        return (
            grad_x,
            None,
            None,
            None,
            None,
            None,
            batch_sums,
            batch_counts,
            batch_n,
            batch_diag,
            batch_rem,
            batch_axis,
        )


def elsa_tap(x: Tensor, bank: ElsaBank) -> Tensor:
    """Identity in forward; injects ELSA gradient and accumulates centroid stats in backward."""
    if not bank.active or not torch.is_grad_enabled() or not x.requires_grad:
        return x
    return _ElsaTap.apply(
        x,
        bank.centroids,
        bank.axes,
        bank.scale,
        bank._token_mask,
        bank.revival == "cost_axis_split" and bank.k >= 2,
        bank._acc_sums,
        bank._acc_counts,
        bank._acc_n,
        bank._acc_diag,
        bank._acc_rem,
        bank._acc_axis,
    )


class StepMetrics(NamedTuple):
    """On-device 0-dim fp32 tensors from one `ElsaBank.step()`, drained later."""

    loss: Tensor
    grad_elsa_sq: Tensor
    grad_task_sq: Tensor
    mean_cos: Tensor
    effective_k: Tensor
    dead_frac: Tensor
    step_rad: Tensor
    revivals: Tensor


class ElsaBank:
    """Per-site fp32 spherical centroid bank on `S^{d-1}`.

    State is allocated eagerly on `device` with fixed shapes so `_ElsaTap` has
    no lazy allocation, no Python branching, and no Dynamo recompiles.
    """

    def __init__(
        self,
        dim: int,
        num_clusters: int,
        *,
        device: torch.device | str = "cpu",
        engine: str = "polar_sum",
        alpha: float = 0.05,
        rho: float = 1.0,
        revival: str = "none",
        revival_every: int = 5,
        seed: int = 0,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"Unknown engine {engine!r}; expected one of {ENGINES}")
        if revival not in REVIVALS:
            raise ValueError(f"Unknown revival {revival!r}; expected one of {REVIVALS}")
        if dim < 1 or num_clusters < 1:
            raise ValueError(f"dim and num_clusters must be >= 1, got dim={dim}, k={num_clusters}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if rho < 0.0:
            raise ValueError(f"rho must be >= 0, got {rho}")

        self.dim = dim
        self.k = num_clusters
        self.device = torch.device(device)
        self.engine = engine
        self.alpha = float(alpha)
        self.rho = float(rho)
        self.revival = revival
        self.revival_every = max(1, int(revival_every))
        self.seed = int(seed)
        self.step_count = 0
        self.active = True
        self._token_mask: Tensor | None = None

        self._gen = torch.Generator(device=self.device).manual_seed(self.seed)
        # Random unit centroids surround the origin; under `center_l2`, activations
        # are zero-mean around the origin so centroids engage immediately.
        raw_c = torch.randn(self.k, self.dim, generator=self._gen, device=self.device, dtype=torch.float32)
        self.centroids: Tensor = F.normalize(raw_c, p=2, dim=-1, eps=1e-8)
        self.moment: Tensor = (
            torch.zeros_like(self.centroids) if engine == "polar_sum" else self.centroids.clone()
        )
        self.usage: Tensor = torch.full((self.k,), _INIT_USAGE, dtype=torch.float32, device=self.device)
        self.scale: Tensor = torch.zeros((), dtype=torch.float32, device=self.device)

        if revival == "cost_axis_split":
            self.removal_cost: Tensor | None = torch.zeros(self.k, dtype=torch.float32, device=self.device)
            self.axis_moment: Tensor | None = torch.zeros(self.k, self.dim, dtype=torch.float32, device=self.device)
            raw_a = torch.randn(self.k, self.dim, generator=self._gen, device=self.device, dtype=torch.float32)
            self.axes: Tensor | None = F.normalize(raw_a, p=2, dim=-1, eps=1e-8)
        else:
            self.removal_cost = None
            self.axis_moment = None
            self.axes = None

        self._build_anchors()

    def _build_anchors(self) -> None:
        self._acc_sums = _anchor((self.k, self.dim), self.device)
        self._acc_counts = _anchor((self.k,), self.device)
        self._acc_n = _anchor((), self.device)
        self._acc_diag = _anchor((4,), self.device)
        if self.revival == "cost_axis_split":
            self._acc_rem: Tensor | None = _anchor((self.k,), self.device)
            self._acc_axis: Tensor | None = _anchor((self.k, self.dim), self.device)
        else:
            self._acc_rem = None
            self._acc_axis = None

    def set_scale(self, value: float) -> None:
        """Update gradient scale (`lam / accum_steps`) in place without recompiling."""
        self.scale.fill_(float(value))

    def tap(self, x: Tensor) -> Tensor:
        return elsa_tap(x, self)

    def zero_grad(self) -> int:
        """Drop unconsumed micro-batch accumulations; returns 1 if any were dropped."""
        dropped = int(self._acc_n.grad is not None)
        self._acc_sums.grad = None
        self._acc_counts.grad = None
        self._acc_n.grad = None
        self._acc_diag.grad = None
        if self._acc_rem is not None:
            self._acc_rem.grad = None
        if self._acc_axis is not None:
            self._acc_axis.grad = None
        return dropped

    @torch.no_grad()
    def step(self) -> StepMetrics | None:
        """Consume accumulated micro-batch stats, update centroids once, optionally revive."""
        if self._acc_n.grad is None:
            return None

        sums = self._acc_sums.grad
        counts = self._acc_counts.grad
        total_n = self._acc_n.grad
        diag = self._acc_diag.grad
        rem = self._acc_rem.grad if self._acc_rem is not None else None
        axis_pull = self._acc_axis.grad if self._acc_axis is not None else None
        self.zero_grad()

        c_prev = self.centroids.clone()
        alpha = self.alpha
        decay = 1.0 - alpha

        # Update removal cost and 1D Oja principal axis before moving centroids.
        if self.revival == "cost_axis_split" and rem is not None and axis_pull is not None:
            self.removal_cost.mul_(decay).add_(rem, alpha=alpha)
            self.axis_moment.mul_(decay).add_(axis_pull, alpha=alpha)
            axis_norm = self.axis_moment.norm(dim=-1, keepdim=True)
            valid = axis_norm > 1e-12
            self.axes.copy_(torch.where(valid, self.axis_moment / axis_norm.clamp_min(1e-12), self.axes))

        new_usage = self.usage * decay + alpha * counts
        if self.engine == "polar_sum":
            # Pure rank-1 UsuiTrack twin: occupancy-scaled pull moment, anchored spherical polar.
            mean_count = (total_n / self.k).clamp_min(1e-6)
            self.moment.mul_(decay).add_(sums / mean_count, alpha=alpha)
            self.usage.copy_(new_usage)
            self.centroids.copy_(F.normalize(self.rho * self.centroids + self.moment, p=2, dim=-1, eps=1e-8))
        else:
            # Standard fixed-alpha spherical e-means (control engine).
            touched = counts > 0
            safe_counts = counts.clamp_min(1.0).unsqueeze(-1)
            mean_batch = sums / safe_counts
            weight = (alpha * counts / new_usage.clamp_min(1e-30)).unsqueeze(-1)
            updated = self.moment + weight * (mean_batch - self.moment)
            self.moment.copy_(torch.where(touched.unsqueeze(-1), updated, self.moment))
            self.usage.copy_(new_usage)
            self.centroids.copy_(F.normalize(self.moment, p=2, dim=-1, eps=1e-8))

        self.step_count += 1
        revivals = torch.zeros((), dtype=torch.float32, device=self.device)
        if self.revival == "cost_axis_split" and self.k >= 2 and (self.step_count % self.revival_every == 0):
            revivals = self._revive_cost_axis()

        # On-device telemetry (zero host transfers).
        denom_n = total_n.clamp_min(1.0)
        loss = diag[0] / denom_n
        mean_cos = (1.0 - 0.5 * loss).clamp(-1.0, 1.0)
        p = counts / denom_n
        entropy = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()
        effective_k = entropy.exp()
        dead_frac = (self.usage < _MASS_THRESHOLD * self.usage.mean()).float().mean()
        cos_step = (c_prev * self.centroids).sum(dim=-1).clamp(-1.0, 1.0)
        step_rad = torch.acos(cos_step).mean()

        return StepMetrics(
            loss=loss,
            grad_elsa_sq=diag[1],
            grad_task_sq=diag[2],
            mean_cos=mean_cos,
            effective_k=effective_k,
            dead_frac=dead_frac,
            step_rad=step_rad,
            revivals=revivals,
        )

    @torch.no_grad()
    def _revive_cost_axis(self) -> Tensor:
        med = self.removal_cost.median()
        cand_mask = (self.removal_cost <= 0) | (self.removal_cost < _REMOVAL_THRESHOLD * med)
        cands = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        if cands.numel() == 0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        cands = cands[torch.argsort(self.removal_cost[cands], stable=True)]
        donor_mask = self.usage > 0
        donor_mask[cands] = False
        donors_all = torch.nonzero(donor_mask, as_tuple=False).squeeze(-1)
        if donors_all.numel() == 0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        axis_norms = self.axis_moment.norm(dim=-1)
        donors_all = donors_all[torch.argsort(-axis_norms[donors_all], stable=True)]
        n_pair = min(cands.numel(), donors_all.numel())
        cands, donors = cands[:n_pair], donors_all[:n_pair]
        gain = _SPLIT_GAIN * axis_norms[donors]
        pays = (self.removal_cost[cands] <= 0) | (gain > self.removal_cost[cands])
        n_split = int(torch.cumprod(pays.to(torch.int64), dim=0).sum().item())
        if n_split == 0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        donors, targets = donors[:n_split], cands[:n_split]

        donor_c = self.centroids[donors]
        u_axis = self.axes[donors]
        u_tang = u_axis - (u_axis * donor_c).sum(dim=-1, keepdim=True) * donor_c
        u_tang = F.normalize(u_tang, p=2, dim=-1, eps=1e-8)
        spread = torch.sqrt(
            (2.0 * axis_norms[donors] / (math.pi * self.usage[donors].clamp_min(1e-12))).clamp(0.0, 1.0)
        ).clamp_min(1e-3).unsqueeze(-1)
        c_left = F.normalize(donor_c - spread * u_tang, p=2, dim=-1, eps=1e-8)
        c_right = F.normalize(donor_c + spread * u_tang, p=2, dim=-1, eps=1e-8)

        half_u = self.usage[donors] * 0.5
        self.centroids[donors] = c_left
        self.centroids[targets] = c_right
        self.usage[donors] = half_u
        self.usage[targets] = half_u

        half_rem = self.removal_cost[donors] * 0.5
        self.removal_cost[donors] = half_rem
        self.removal_cost[targets] = half_rem.clone()
        half_axis = self.axis_moment[donors] * 0.5
        self.axis_moment[donors] = half_axis
        self.axis_moment[targets] = half_axis.clone()
        self.axes[targets] = self.axes[donors].clone()

        if self.engine == "polar_sum":
            half_m = self.moment[donors] * 0.5
            self.moment[donors] = half_m
            self.moment[targets] = half_m.clone()
        else:
            r_len = self.moment[donors].norm(dim=-1, keepdim=True)
            self.moment[donors] = c_left * r_len
            self.moment[targets] = c_right * r_len
        return torch.tensor(float(n_split), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def rotate(self, matrix: Tensor) -> None:
        """Right-multiply vector state by an orthogonal `[d, d]` rotation (for subspace A/Bs)."""
        mat = matrix.to(device=self.device, dtype=torch.float32)
        self.centroids.copy_(F.normalize(self.centroids @ mat, p=2, dim=-1, eps=1e-8))
        self.moment.copy_(self.moment @ mat)
        if self.axis_moment is not None and self.axes is not None:
            self.axis_moment.copy_(self.axis_moment @ mat)
            self.axes.copy_(F.normalize(self.axes @ mat, p=2, dim=-1, eps=1e-8))

    def state_dict(self) -> dict:
        state = {
            "centroids": self.centroids.detach().clone(),
            "moment": self.moment.detach().clone(),
            "usage": self.usage.detach().clone(),
            "step_count": self.step_count,
        }
        if self.removal_cost is not None:
            state["removal_cost"] = self.removal_cost.detach().clone()
            state["axis_moment"] = self.axis_moment.detach().clone()
            state["axes"] = self.axes.detach().clone()
        return state

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        self.centroids.copy_(state["centroids"].to(device=self.device, dtype=torch.float32))
        self.moment.copy_(state["moment"].to(device=self.device, dtype=torch.float32))
        self.usage.copy_(state["usage"].to(device=self.device, dtype=torch.float32))
        self.step_count = int(state["step_count"])
        if self.removal_cost is not None and "removal_cost" in state:
            self.removal_cost.copy_(state["removal_cost"].to(device=self.device, dtype=torch.float32))
            self.axis_moment.copy_(state["axis_moment"].to(device=self.device, dtype=torch.float32))
            self.axes.copy_(state["axes"].to(device=self.device, dtype=torch.float32))
        self.zero_grad()
