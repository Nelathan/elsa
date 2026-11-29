"""High-level ELSA manager, explicit `ElsaLayer`, and on-device diagnostics."""

from __future__ import annotations

import warnings
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor

from .bank import ElsaBank, StepMetrics


def _round_pow2(val: float) -> int:
    if val <= 2.0:
        return 2
    lo = 2 ** int(val).bit_length() // 2
    hi = lo * 2
    return lo if val / lo < hi / val else hi


def inverse_depth_clusters(num_layers: int, k_early: int = 16, k_late: int = 64, *, power_of_two: bool = True) -> list[int]:
    """Geometric schedule increasing centroid count with depth (inverse of ANNA's shrinking k).

    Snaps to powers of two by default so `torch.compile` shares compiled graphs
    across layers (e.g. only 3 distinct `K` values for 16 -> 64 across 24 layers).
    """
    if num_layers <= 1:
        return [_round_pow2(k_late) if power_of_two else max(2, int(k_late))]
    ratio = k_late / k_early
    raw = [k_early * (ratio ** (i / (num_layers - 1))) for i in range(num_layers)]
    if power_of_two:
        return [_round_pow2(v) for v in raw]
    return [max(2, int(round(v))) for v in raw]


def _elsa_pre_hook(module: nn.Module, args: tuple) -> tuple:
    """Single shared hook function so Dynamo does not specialize per layer closure."""
    bank: ElsaBank = getattr(module, "_elsa_bank")
    return (bank.tap(args[0]), *args[1:])


class ElsaLayer(nn.Module):
    """Explicit drop-in identity layer for models preferring direct calls over hooks.

    Place right before a residual writer (`x = self.elsa(x); out = self.out(x)`).
    """

    def __init__(self, bank: ElsaBank) -> None:
        super().__init__()
        self.bank = bank

    def forward(self, x: Tensor) -> Tensor:
        return self.bank.tap(x)


class Elsa:
    """Manages spherical e-means banks across chosen writer layers of a model.

    Two ways to wire:
    1. `Elsa.attach(model, ...)`: installs forward pre-hooks on selected `nn.Linear`
       modules (preserving `type(module) is nn.Linear` so `Molegrad` wraps them
       cleanly whether attached before or after `Molegrad`).
    2. `Elsa(banks)`: wraps explicitly placed `ElsaLayer(bank)` modules.
    """

    def __init__(self, banks: dict[str, ElsaBank], *, lam: float = 0.0, accum_steps: int = 1, diagnostics: bool = False) -> None:
        self.banks = banks
        self.lam = float(lam)
        self.accum_steps = max(1, int(accum_steps))
        self.diagnostics = bool(diagnostics)
        self._handles: list = []
        self._diag_accum: dict[str, Tensor] = {}
        self._diag_steps = 0
        self.set_strength(self.lam, accum_steps=self.accum_steps)

    @classmethod
    def attach(
        cls,
        model: nn.Module,
        *,
        site_filter: Callable[[str, nn.Linear], bool] | None = None,
        names: list[str] | None = None,
        k_early: int = 16,
        k_late: int = 64,
        lam: float = 0.0,
        accum_steps: int = 1,
        engine: str = "polar_sum",
        alpha: float = 0.05,
        rho: float = 1.0,
        revival: str = "none",
        revival_every: int = 5,
        diagnostics: bool = False,
        seed: int = 0,
    ) -> Elsa:
        """Attach ELSA forward pre-hooks to matching `nn.Linear` inputs in depth order."""
        if site_filter is None and names is None:
            raise ValueError("Pass either `site_filter` or `names` to choose writer sites (never hook the residual stream blindly)")
        name_set = set(names) if names is not None else None
        matched: list[tuple[str, nn.Linear]] = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name_set is not None and name not in name_set:
                continue
            if site_filter is not None and not site_filter(name, module):
                continue
            matched.append((name, module))
        if not matched:
            raise ValueError("Elsa.attach matched 0 nn.Linear modules")

        ks = inverse_depth_clusters(len(matched), k_early=k_early, k_late=k_late)
        banks: dict[str, ElsaBank] = {}
        for i, ((name, linear), k) in enumerate(zip(matched, ks, strict=True)):
            banks[name] = ElsaBank(
                linear.in_features,
                k,
                device=linear.weight.device,
                engine=engine,
                alpha=alpha,
                rho=rho,
                revival=revival,
                revival_every=revival_every,
                seed=seed + i,
            )
        elsa = cls(banks, lam=lam, accum_steps=accum_steps, diagnostics=diagnostics)
        elsa._hooked_modules = []
        for name, linear in matched:
            linear._elsa_bank = banks[name]
            handle = linear.register_forward_pre_hook(_elsa_pre_hook)
            elsa._handles.append(handle)
            elsa._hooked_modules.append(linear)
        return elsa

    def set_strength(self, lam: float, accum_steps: int | None = None) -> None:
        """Set ELSA loss strength `lam` (and optional `accum_steps`) in place without recompiling."""
        self.lam = float(lam)
        if accum_steps is not None:
            self.accum_steps = max(1, int(accum_steps))
        scale = self.lam / self.accum_steps
        for bank in self.banks.values():
            bank.set_scale(scale)

    @torch.no_grad()
    def step(self) -> None:
        """Update all centroid banks once from accumulated micro-batch stats."""
        metrics_list: list[StepMetrics] = []
        for bank in self.banks.values():
            m = bank.step()
            if m is not None:
                metrics_list.append(m)
        if not self.diagnostics or not metrics_list:
            return

        # Accumulate on-device 0-dim tensors (zero host transfers during step).
        n_sites = len(metrics_list)
        loss = torch.stack([m.loss for m in metrics_list]).mean()
        mean_cos = torch.stack([m.mean_cos for m in metrics_list]).mean()
        effective_k = torch.stack([m.effective_k for m in metrics_list]).mean()
        dead_frac = torch.stack([m.dead_frac for m in metrics_list]).mean()
        step_rad = torch.stack([m.step_rad for m in metrics_list]).mean()
        revivals = torch.stack([m.revivals for m in metrics_list]).sum()
        g_elsa = torch.stack([m.grad_elsa_sq for m in metrics_list]).sum().sqrt()
        g_task = torch.stack([m.grad_task_sq for m in metrics_list]).sum().sqrt()
        grad_ratio = g_elsa / g_task.clamp_min(1e-30)

        step_vals = {
            "elsa_loss": loss,
            "mean_cos": mean_cos,
            "effective_k": effective_k,
            "dead_frac": dead_frac,
            "centroid_step_rad": step_rad,
            "grad_ratio": grad_ratio,
            "revivals": revivals,
        }
        if not self._diag_accum:
            self._diag_accum = {k: v.clone() for k, v in step_vals.items()}
        else:
            for k, v in step_vals.items():
                self._diag_accum[k].add_(v)
        self._diag_steps += 1
        _ = n_sites

    def zero_grad(self, *, warn: bool = True) -> None:
        """Drop unconsumed micro-batch accumulations (e.g., on OOM retry)."""
        dropped = sum(bank.zero_grad() for bank in self.banks.values())
        if dropped and warn:
            warnings.warn(
                f"Elsa: zero_grad() dropped accumulated stats of {dropped} banks before step() consumed them.",
                stacklevel=2,
            )

    def pop_diagnostics(self) -> dict[str, float]:
        """Drain accumulated on-device telemetry in one device-to-host transfer."""
        if not self.diagnostics or self._diag_steps == 0:
            return {}
        keys = list(self._diag_accum.keys())
        packed = torch.stack([self._diag_accum[k] for k in keys]).cpu().tolist()
        n = float(self._diag_steps)
        out = {k: (v if k == "revivals" else v / n) for k, v in zip(keys, packed, strict=True)}
        self._diag_accum.clear()
        self._diag_steps = 0
        return out

    def state_dict(self) -> dict:
        return {
            "lam": self.lam,
            "accum_steps": self.accum_steps,
            "banks": {name: bank.state_dict() for name, bank in self.banks.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.set_strength(state["lam"], accum_steps=state.get("accum_steps", self.accum_steps))
        for name, bank in self.banks.items():
            if name in state["banks"]:
                bank.load_state_dict(state["banks"][name])

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for m in getattr(self, "_hooked_modules", ()):
            if hasattr(m, "_elsa_bank"):
                delattr(m, "_elsa_bank")
        if hasattr(self, "_hooked_modules"):
            self._hooked_modules.clear()
