![ELSA — E-means Local Spherical Alignment](assets/banner.jpg)

# ELSA — E-means Local Spherical Alignment

$O(NK)$ spherical activation clustering regularizer and research sandbox for teacher-free representation geometry.

> **Read the story so far:** [Trying to Build REPA Without a Teacher: What Worked, What Broke, and Why](docs/blog/structure-from-scratch.md) — what happened when we put ELSA on `mod 97`, a superposition toy, a belief-geometry transformer, and `nanodit`, why UsuiTrack ate our AdamW speedup, and where the research goes next.

## Status

ELSA replaces ANNA's $O(N^2)$ within-batch cosine $k$-NN with persistent spherical centroids updated by a rank-1 anchored polar pull integrator (with optional DeSieno conscience bias).

**Honest scorecard:**
- **What works cleanly:** the implementation—zero extra activation VRAM, checkpointing-safe, `torch.compile(fullgraph=True)` clean, exact gradient accumulation, and ~0.6% step time / +23 MB transient VRAM on LFM3-1.7B (`P=10`).
- **What we learned (retracting the early grokking headline):** ELSA's ~3× `mod 97` grokking speedup under AdamW is matched by frozen random centroids (dynamics, not learned structure), and [UsuiTrack](https://github.com/Nelathan/usuitrack) groks 30× faster on its own with ELSA neutral. On a 240M DiT (`nanodit`), pulling every step at high $\lambda$ over-tightened writer activations (`mean_cos` 0.97, effective $K \approx 34/64$) and hurt fine mid/low-$t$ detail while leaving high-$t$ structure intact.
- **Active direction:** testing teacher-free geometric forces that actually help on top of a strong UsuiTrack baseline—top-$k$ superposition instead of 1-sparse, activation-level dispersion (never centroid repulsion), internal Harmax / Lorentz hyperbolic prototypes, and annealed codebook scaffolding.

## Properties

- **Zero extra activation VRAM & checkpointing-safe:** forward is identity; the analytic gradient and cluster statistics run once per micro-batch in backward on the already-recomputed input `x`.
- **Exact gradient accumulation:** centroids stay frozen across micro-batches, autograd accumulates cluster sums/counts into storage-free leaves, and `elsa.step()` performs one update per optimizer step.
- **`torch.compile(fullgraph=True)` clean:** the backward is one opaque custom op (`elsa::tap_grad`) whose in-place gradient update is declared to functionalization; no lazy allocation, no host syncs, and in-place device `scale` updates so changing $\lambda(t)$ never triggers a recompile.
- **Standalone:** depends only on PyTorch (the CUDA kernels use the Triton that ships with it); compatible with standard autograd, `AdamW`, `UsuiTrack`, and `Molegrad`.

## Usage

```python
from elsa import Elsa

# Attach to residual writers' inputs (e.g. attention/mixer `out` or `o_proj`),
# never the accumulated residual stream (`qkv`, `w_up`, `fc1`).
elsa = Elsa.attach(
    model,
    site_filter=lambda name, _m: name.endswith(("o_proj", "out_proj")),
    k=64,
    lam=0.0,
    accum_steps=grad_accum,
    conscience=0.0,  # optional DeSieno usage bias for continuous dead-centroid revival
    revival="none",  # or "cost_axis_split" for Zipf-heavy / large-K streams
    diagnostics=True,
)

for step in range(total_steps):
    elsa.set_strength(current_lam(step), accum_steps=grad_accum)
    for micro in micro_batches:
        # Optional for padded / prompt-masked LMs (omit for packed or image grids):
        # elsa.set_token_mask(micro["labels"] != -100)
        (loss_fn(model(micro)) / grad_accum).backward()
    optimizer.step()
    elsa.step()
    optimizer.zero_grad()
```

See [SPEC.md](SPEC.md) for the exact math, invariants, and site rules.

## Credits & License

- **ANNA** (Activation Nearest-Neighbour Alignment): Matteo, [*Beautiful on the Inside*](https://the-puzzler.github.io/blog/beautiful-on-the-inside/) — the core idea of pulling normalized hidden activations toward their local neighborhood, and the name nod (Anna's frozen sister).
- **e-means**: Bessa et al., [*e-means: outperforming k-means (in one-tenth the epochs)*](https://arxiv.org/abs/2611.09501) (2026) and Meta FAIR's Faiss `contrib/e_means` (`MIT`) — mini-batch EMA centroids and removal-cost / principal-axis revival.
- **UsuiTrack**: [Nelathan/usuitrack](https://github.com/Nelathan/usuitrack) (`MIT`) — the anchored polar pull integrator (`polar(rho Q + Y)`) and storage-free anchor-leaf backward pattern (`Molegrad`).

Reimplemented cleanly from scratch in PyTorch. Released under the [MIT License](LICENSE).
