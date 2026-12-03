"""Grokking x / y mod 97 with ELSA, on the UFO paper's task, model, data split, batches and grok criterion.

Sheppard et al., "Are UFOs Real? Introducing Unified Factored Organizers" (arXiv 2611.11862), code at
github.com/fl97inc/are-ufos-real (`e1ee009`), imported unchanged from `UFO_REPO`
(default `experiments/third_party/are-ufos-real`). ANNA's grokking runs use the same code.

ELSA taps the representation the paper's UFO and ANNA regularize, per example at the "=" token: the MLP hidden
units (the input of the block's residual writer `ffn.output`), or the attention weights (4 heads x 5 keys). The tap
sits in the forward that produces the task loss, so its gradient enters there. Strength follows the paper's
`lambda_at_step` ramp (0 until step 250, full from step 500).

`--opt adamw` is the paper's optimizer and lr schedule. `--opt usuitrack` steps the blocks' matrices with UsuiTrack
at full rank on the same lr schedule shape (see `build_optimizers`); the embedding, the output head and the LayerNorms
stay on the paper's AdamW.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

UFO_REPO = Path(os.environ.get("UFO_REPO", Path(__file__).resolve().parent / "third_party" / "are-ufos-real"))
sys.path.insert(0, str(UFO_REPO))

import ufo.training as T  # noqa: E402
from ufo.config import (  # noqa: E402
    GROK_ACCURACY_THRESHOLD,
    LEARNING_RATE_WARMUP_STEPS,
    MAX_LEARNING_RATE,
    TRANSFORMER_ADAM_BETAS,
    TRANSFORMER_ADAM_EPSILON,
    ExperimentConfig,
    canonical_max_steps,
    lambda_at_step,
)
from ufo.data import BatchStream, build_data, full_batch, readout_position  # noqa: E402
from ufo.model import ArithmeticTransformer, DecoderBlock, MultiHeadAttention  # noqa: E402

from elsa import Elsa, ElsaBank  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402


def tap(bank: ElsaBank, row: torch.Tensor) -> torch.Tensor:
    """`row` through the bank's tap. With `bank.chan_var` set (`--elsa-norm std`), ELSA sees each channel divided by
    its running standard deviation `sigma` (a constant of the step): `tap(row / sigma) * sigma` is `row` in the
    forward, and adds ELSA's gradient on the standardized row, divided by `sigma`, in the backward."""
    var = getattr(bank, "chan_var", None)
    if var is None:
        return bank.tap(row)
    if torch.is_grad_enabled():
        with torch.no_grad():
            v = row.detach().float().var(dim=0)
            var.copy_(v if bank.chan_fresh else var.lerp(v, 0.01))
            bank.chan_fresh = False
    sigma = var.clamp_min(1e-2 * var.mean()).sqrt().to(row.dtype)
    return bank.tap(row / sigma) * sigma


def tap_row(x: torch.Tensor, pos: int, bank: ElsaBank) -> torch.Tensor:
    """`x[:, pos]` through the bank's tap, the rest unchanged."""
    return torch.cat([x[:, :pos], tap(bank, x[:, pos]).unsqueeze(1), x[:, pos + 1 :]], dim=1)


class TappedAttention(MultiHeadAttention):
    """The paper's attention with the "=" query's weights over keys `0..pos` tapped, as one 4 x (pos + 1) row.

    Every forward keeps the "=" token's attention row and `Wo` input (`captured_*`, with their graph)."""

    bank: ElsaBank | None = None
    pos: int = 0

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, context_length = inputs.shape[:2]
        queries, keys, values = self._project(inputs, inputs, inputs)
        logits = (queries @ keys.transpose(-2, -1)) / self.d_key**0.5
        attention = F.softmax(logits.masked_fill(mask == 0, float("-inf")), dim=-1)
        if self.bank is not None:
            p = self.pos
            row = attention[:, :, p, : p + 1].reshape(batch_size, -1)
            row = tap(self.bank, row).view(batch_size, self.n_heads, 1, p + 1)
            attention = torch.cat(
                [attention[:, :, :p], torch.cat([row, attention[:, :, p : p + 1, p + 1 :]], dim=-1), attention[:, :, p + 1 :]],
                dim=2,
            )
        self.captured_row = attention[:, :, self.pos, : self.pos + 1].reshape(batch_size, -1)
        result = (attention @ values).transpose(1, 2).reshape(batch_size, context_length, -1)
        self.captured_writer_in = result[:, self.pos]
        return self.Wo(result)


class TappedBlock(DecoderBlock):
    """The paper's block with the "=" token's MLP hidden units tapped before `ffn.output`.

    Every forward keeps the "=" token's MLP hidden units and block output, the residual (`captured_*`, with graph)."""

    bank: ElsaBank | None = None
    pos: int = 0

    def forward(self, inputs, mask, capture):
        attended = self.self_attn_norm(inputs + self.self_attn(inputs, mask))
        hidden = F.relu(self.ffn.input(attended))
        if self.bank is not None:
            hidden = tap_row(hidden, self.pos, self.bank)
        self.captured_hidden = hidden[:, self.pos]
        out = self.ffn_norm(attended + self.ffn.output(hidden))
        self.captured_residual = out[:, self.pos]
        return out, None


def build_model(device: torch.device, pos: int) -> ArithmeticTransformer:
    """The paper's transformer, same init draws, with tap-capable attention and blocks reading the "=" token `pos`."""
    model = ArithmeticTransformer().to(device)
    for block in model.blocks:
        block.__class__ = TappedBlock
        block.self_attn.__class__ = TappedAttention
        block.pos = block.self_attn.pos = pos
    return model


def site_rows(model: ArithmeticTransformer) -> dict[str, torch.Tensor]:
    """The last forward's "=" token rows at every measured site, per block."""
    out = {}
    for i, block in enumerate(model.blocks):
        out[f"blocks.{i}.attention"] = block.self_attn.captured_row
        out[f"blocks.{i}.attn_writer_in"] = block.self_attn.captured_writer_in
        out[f"blocks.{i}.mlp"] = block.captured_hidden
        out[f"blocks.{i}.residual"] = block.captured_residual
    return out


def measured_weights(model: ArithmeticTransformer) -> dict[str, torch.Tensor]:
    """Each block's stacked Q, K, V, and its Wo, ffn.input, ffn.output; the embedding and the output head."""
    out = {"embedding": model.embedding.weight, "output": model.output.weight}
    for i, block in enumerate(model.blocks):
        heads = block.self_attn.attn_heads
        for kind in ("Wq", "Wk", "Wv"):
            out[f"blocks.{i}.{kind}"] = torch.cat([getattr(h, kind).weight for h in heads])
        out[f"blocks.{i}.Wo"] = block.self_attn.Wo.weight
        out[f"blocks.{i}.ffn.input"] = block.ffn.input.weight
        out[f"blocks.{i}.ffn.output"] = block.ffn.output.weight
    return out


@torch.no_grad()
def geometry_report(model, probes: dict[str, torch.Tensor], elsa: Elsa | None, gen: torch.Generator) -> dict:
    """Spectra of every site on the train and validation "=" rows, of every measured weight, and ELSA's nuance."""
    model.eval()
    out: dict = {"weights": {n: G.weight_spectrum(w, gen) for n, w in measured_weights(model).items()}}
    for split, inputs in probes.items():
        model(inputs)
        rows = site_rows(model)
        out[split] = {n: G.activation_spectrum(x, gen) for n, x in rows.items()}
        if elsa is not None:
            out[f"{split}_nuance"] = {n: G.cluster_nuance(rows[n], bank.centroids, gen) for n, bank in elsa.banks.items()}
    model.train()
    return out


def attach(model: ArithmeticTransformer, site: str, k: int, revival: str, alpha: float, push: float, conscience: float,
           device) -> Elsa:
    banks: dict[str, ElsaBank] = {}
    for i, block in enumerate(model.blocks):
        owner = block if site == "mlp" else block.self_attn
        dim = block.ffn.input.out_features if site == "mlp" else block.self_attn.n_heads * (block.pos + 1)
        banks[f"blocks.{i}.{site}"] = owner.bank = ElsaBank(dim, k, device=device, alpha=alpha, push=push,
                                                            conscience=conscience, revival=revival, seed=i)
    return Elsa(banks, diagnostics=True)


def centroid_spread(elsa: Elsa) -> dict[str, dict[str, float]]:
    """Per bank: the closest pair's cosine and the mean cosine to each centroid's nearest neighbour."""
    out = {}
    for name, bank in elsa.banks.items():
        cos = bank.centroids @ bank.centroids.T
        cos.fill_diagonal_(-2.0)
        nearest = cos.max(dim=1).values
        out[name] = dict(max_cos=nearest.max().item(), nn_cos=nearest.mean().item())
    return out


def build_optimizers(model, args, device):
    """Paper AdamW for everything, or UsuiTrack for the blocks' matrices plus paper AdamW for the rest.

    UsuiTrack as nanodit pretrains with it: full rank, `step_rule="fixed"` (`lr` an absolute step), no weight decay, and a
    norm ceiling `sqrt(fan_out)` per matrix, the expected norm of a `1/sqrt(fan_in)` init."""
    if args.opt == "adamw":
        return [T.build_transformer_optimizer(model, args.wd, device)], [MAX_LEARNING_RATE]
    from usuitrack import UsuiTrack

    matrices = [p for p in model.blocks.parameters() if p.ndim == 2]
    by_fan_out: dict[int, list[torch.Tensor]] = {}
    for p in matrices:
        by_fan_out.setdefault(p.shape[0], []).append(p)
    groups = [{"params": ps, "step_rule": "fixed", "norm_bounds": (None, math.sqrt(fan_out))} for fan_out, ps in by_fan_out.items()]
    usui = UsuiTrack(groups, lr=args.lr, beta=args.beta, rank_fraction=args.rank_fraction)
    rest = [p for p in model.parameters() if not any(p is q for q in matrices)]
    adamw = torch.optim.AdamW(rest, lr=0.0, betas=TRANSFORMER_ADAM_BETAS, eps=TRANSFORMER_ADAM_EPSILON,
                              weight_decay=args.wd, fused=device.type == "cuda")
    return [usui, adamw], [args.lr, MAX_LEARNING_RATE]


class MomentProbe:
    """How much of each UsuiTrack matrix's moment and step is ELSA's.

    UsuiTrack's moment is `M = beta M + (1 - beta) G / ||G||` per matrix. With `G = G_t + G_e` (task and ELSA parts)
    sharing the normalizer, `M = M_t + M_e` exactly, each an EMA of its own part `c = G_part / ||G||`. The sizes `n` are
    EMAs of `||c||` at the same `beta`, so both shares weight the same steps. Per matrix: `grad_share = n_e / n_t`;
    `moment_share = ||M_e|| / ||M_t||`; `coherence = ||M|| / n` per part, 1 for a part that keeps its direction and about
    `sqrt((1 - beta) / (1 + beta))` for white noise; `boost = moment_share / grad_share`, the ratio of the two
    coherences; `drive_share = <U, M_e> / <U, M>` with `U = polar(M)`, ELSA's part of the step UsuiTrack takes (the task
    and ELSA drives sum to one)."""

    def __init__(self, named: list[tuple[str, torch.Tensor]], beta: float) -> None:
        self.named, self.beta = named, beta
        self.m_t = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
        self.m_e = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
        self.n_t = {n: torch.zeros((), device=p.device) for n, p in named}
        self.n_e = {n: torch.zeros((), device=p.device) for n, p in named}

    @torch.no_grad()
    def record(self, task_grads: dict[str, torch.Tensor]) -> None:
        """Call after the full backward, with the task-only gradients of the same batch; reads `p.grad` as `G`."""
        b = self.beta
        for n, p in self.named:
            g = p.grad.float()
            norm = g.norm().clamp_min(1e-12)
            c_t, c_e = task_grads[n] / norm, (g - task_grads[n]) / norm
            self.m_t[n].mul_(b).add_(c_t, alpha=1 - b)
            self.m_e[n].mul_(b).add_(c_e, alpha=1 - b)
            self.n_t[n].mul_(b).add_(c_t.norm(), alpha=1 - b)
            self.n_e[n].mul_(b).add_(c_e.norm(), alpha=1 - b)

    @torch.no_grad()
    def report(self) -> dict[str, dict[str, float | None]]:
        from usuitrack.polar import unit_polar

        out = {}
        for n, _ in self.named:
            m = self.m_t[n] + self.m_e[n]
            n_t, n_e = self.n_t[n].item(), self.n_e[n].item()
            mt, me = self.m_t[n].norm().item(), self.m_e[n].norm().item()
            grad_share = n_e / n_t if n_t > 0 else None
            moment_share = me / mt if mt > 0 else None
            out[n] = dict(grad_share=grad_share, moment_share=moment_share,
                          boost=moment_share / grad_share if grad_share and moment_share is not None else None,
                          coherence_task=mt / n_t if n_t > 0 else None, coherence_elsa=me / n_e if n_e > 0 else None,
                          drive_share=((unit_polar(m) * self.m_e[n]).sum() / (unit_polar(m) * m).sum()).item())
        return out

def envelope(step: int, ease_out: int, onset: int) -> float:
    """Schedule direction on top of the paper's ramp: (A) `ease_out` > 0 fades ELSA linearly to 0 by that step;
    (B) `onset` > 0 holds it at 0 until `onset`, then ramps it in over `onset / 4` steps."""
    e = 1.0
    if ease_out > 0:
        e *= max(0.0, 1.0 - step / ease_out)
    if onset > 0:
        e *= min(1.0, max(0.0, (step - onset) / (onset / 4)))
    return e


def warmup(step: int) -> float:
    """The paper's lr schedule shape: linear over the first `LEARNING_RATE_WARMUP_STEPS`, then constant."""
    return min(step / LEARNING_RATE_WARMUP_STEPS, 1.0)


def name_part(key: str, value) -> str:
    key = key.replace("_", "")
    if isinstance(value, bool):
        return key
    return f"{key}{value:g}" if isinstance(value, float) else f"{key}{value}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--opt", choices=["adamw", "usuitrack"], required=True)
    p.add_argument("--site", choices=["none", "mlp", "attention"], default="none")
    p.add_argument("--lam", type=float, default=1.0, help="ELSA strength after the paper's ramp")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--freeze-centroids", action="store_true",
                   help="control: keep the random initial centroids (same force, no learned archetypes)")
    p.add_argument("--elsa-norm", choices=["l2", "std"], default="l2",
                   help="std: ELSA sees channels divided by their running std (removes the one-channel shortcut)")
    p.add_argument("--revival", default="none")
    p.add_argument("--push", type=float, default=0.0, help="repulsion between a bank's centroids (ElsaBank push)")
    p.add_argument("--period", type=int, default=1, help="ELSA taps every P-th step only")
    p.add_argument("--conscience", type=float, default=0.0, help="ElsaBank conscience: assignment bias beta log usage ratio")
    p.add_argument("--ease-out", type=int, default=0, help="schedule A: ELSA fades to 0 by this step")
    p.add_argument("--onset", type=int, default=0, help="schedule B: ELSA off until this step")
    p.add_argument("--pca-pull", type=float, default=0.0, help="residual PCA regularizer: bulk-variance share weight")
    p.add_argument("--pca-push", type=float, default=0.0, help="residual PCA regularizer: signal concentration weight")
    p.add_argument("--pca-refresh", type=int, default=100, help="steps between signal-subspace refits")
    p.add_argument("--spectrum", action="store_true", help="log activation and weight spectra at every eval")
    p.add_argument("--after-grok", type=int, default=0, help="keep training this many steps past the grok step")
    p.add_argument("--wd", type=float, default=0.03, help="AdamW weight decay (the paper's 0.03); UsuiTrack's matrices take none")
    p.add_argument("--lr", type=float, default=1e-2, help="UsuiTrack absolute step (fixed rule)")
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--rank-fraction", type=float, default=1.0, help="UsuiTrack rank_fraction")
    p.add_argument("--eval-every", type=int, default=1000, help="the paper evaluates every 1000 steps")
    p.add_argument("--max-steps", type=int, default=canonical_max_steps(0.03))
    p.add_argument("--probe", action="store_true", help="per-matrix ELSA share of UsuiTrack's moment (a second, task-only backward per step)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    device = T.resolve_device("auto")
    data = build_data(seed=0)
    T.set_seed(a.seed)
    pos = readout_position(data.train[:1])
    model = build_model(device, pos)
    optimizers, peak_lrs = build_optimizers(model, a, device)
    cfg = ExperimentConfig(seed=a.seed, treatment="baseline", weight_decay=a.wd, max_steps=a.max_steps)
    batches = BatchStream(data.train, device, cfg.batch_seed)
    elsa = attach(model, a.site, a.k, a.revival, a.alpha, a.push, a.conscience, device) if a.site != "none" else None
    frozen = {n: b.centroids.clone() for n, b in elsa.banks.items()} if a.freeze_centroids else None
    if a.elsa_norm == "std":
        for b in elsa.banks.values():
            b.chan_var, b.chan_fresh = torch.ones(b.dim, device=device), True
    probes = {"train": full_batch(data.train, device)[0], "val": full_batch(data.validation, device)[0]}
    geo_gen = torch.Generator(device=device).manual_seed(1234)
    pca = None
    if a.pca_pull or a.pca_push:
        pca = G.ResidualPCA(len(model.blocks), a.pca_pull, a.pca_push, a.pca_refresh, seed=a.seed)

    probe = None
    if a.probe:
        assert a.opt == "usuitrack" and elsa is not None, "--probe measures ELSA's share of UsuiTrack's moment"
        probe = MomentProbe([(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2], a.beta)

    # Every setting that differs from its default is in the name, so runs of one grid never overwrite each other.
    changed = [k for k in vars(a) if k not in ("seed", "opt", "site", "out") and getattr(a, k) != p.get_default(k)]
    name = f"seed{a.seed:02d}-{a.opt}-{a.site}" + "".join(f"-{name_part(k, getattr(a, k))}" for k in changed)
    a.out.mkdir(parents=True, exist_ok=True)
    for opt, peak in zip(optimizers, peak_lrs):
        T.set_learning_rate(opt, peak * warmup(0))
    log, grok, step, t0 = [], None, 0, time.time()
    for inputs, target in batches:
        step += 1
        tapping = elsa is not None and step % a.period == 0
        if elsa is not None:
            elsa.set_strength(lambda_at_step(a.lam, step) * envelope(step, a.ease_out, a.onset))
            elsa.set_active(tapping)
        if pca is not None and (step == 1 or step % a.pca_refresh == 0):
            with torch.no_grad():
                model(probes["train"])
            pca.refit([b.captured_residual for b in model.blocks])
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        if probe is not None:
            elsa.set_active(False)
            T.task_loss_and_accuracy(model(inputs), target)[0].backward()
            task_grads = {n: p.grad.float().clone() for n, p in probe.named}
            elsa.set_active(tapping)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
        task, train_acc = T.task_loss_and_accuracy(model(inputs), target)
        total = task
        if pca is not None:
            total = task + pca.loss([b.captured_residual for b in model.blocks], lambda_at_step(1.0, step))
        total.backward()
        if probe is not None:
            probe.record(task_grads)
        for opt in optimizers:
            opt.step()
        if elsa is not None:
            elsa.step()
            if frozen is not None:
                for n, b in elsa.banks.items():
                    b.centroids.copy_(frozen[n])
        for opt, peak in zip(optimizers, peak_lrs):
            T.set_learning_rate(opt, peak * warmup(step))
        if step % a.eval_every == 0 or step >= a.max_steps:
            val_loss, val_acc = T.evaluate(model, data, device)
            row = dict(step=step, val_acc=val_acc, val_loss=val_loss, train_acc=float(train_acc), task_loss=task.item())
            if elsa is not None:
                row["elsa"] = elsa.pop_diagnostics()
                row["spread"] = centroid_spread(elsa)
            if probe is not None:
                row["moment"] = probe.report()
            if pca is not None:
                row["pca"] = dict(pca.last)
            if a.spectrum:
                row["geometry"] = geometry_report(model, probes, elsa, geo_gen)
            log.append(row)
            if val_acc >= GROK_ACCURACY_THRESHOLD and grok is None:
                grok = step
        if (grok is not None and step >= grok + a.after_grok) or step >= a.max_steps:
            break
    record = dict(name=name, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, grok_step=grok,
                  stop_step=step, wall_s=round(time.time() - t0, 1), log=log)
    (a.out / f"{name}.json").write_text(json.dumps(record))
    print(name, "grok_step", grok, "wall", record["wall_s"], "s")


if __name__ == "__main__":
    main()
