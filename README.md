![ELSA — E-means Local Spherical Alignment](assets/banner.jpg)

# ELSA — E-means Local Spherical Alignment

$O(NK)$ spherical activation clustering regularizer replacing ANNA's $O(N^2)$
within-batch cosine $k$-NN with persistent spherical centroids updated by a
rank-1 anchored polar pull integrator.

## Why

ELSA rewards a network for reusing a small set of activation patterns. This is
the structured, compressible organization that Sheppard et al.'s *unified
factored organizer* (UFO) obtains with a second compressing network, but here
it comes from a direct pull toward $K$ persistent centroids instead.

- **Structure:** on `mod 97` grokking, validation accuracy is `+46.9pp` at step
  1600 and reaches 95% 200 steps earlier. In an LFM3-1.7B finetune, the
  optimizer's tracked subspace captures `+0.9pp` more of the gradient
  (UsuiTrack's `grad_capture_probe`, 1k steps).
- **Residual writers only:** ELSA attaches to the inputs of the layers that
  write into the residual stream. It never touches the accumulated stream
  itself; pulling there destabilizes training.
- **Cheap:** on LFM3-1.7B (48 writer sites, $K=64$, batch $16 \times 1024$), an
  active ELSA step adds `+23 MB` of peak transient VRAM and `0.2 s` to a
  `3.0 s` step, about 0.6% over training at `P=10`. Unbiased bf16 stochastic
  rounding keeps a small $\lambda$ effective, so running every step at lower
  $\lambda$ is an option.
- **Untested on pretraining.** The evidence so far is grokking and finetuning.

## Properties

- **Zero extra activation VRAM & checkpointing-safe:** forward is identity; the
  analytic gradient and cluster statistics run once per micro-batch in backward
  on the already-recomputed input `x`.
- **Exact gradient accumulation:** centroids stay frozen across micro-batches,
  autograd accumulates cluster sums/counts into storage-free leaves, and
  `elsa.step()` performs one update per optimizer step.
- **`torch.compile(fullgraph=True)` clean:** the backward is one opaque custom
  op (`elsa::tap_grad`) whose in-place gradient update is declared to
  functionalization; no lazy allocation, no host syncs, and in-place device
  `scale` updates so changing $\lambda(t)$ never triggers a recompile.
- **Standalone:** depends only on PyTorch (the CUDA kernels use the Triton that
  ships with it); compatible with standard autograd, `AdamW`, `UsuiTrack`, and
  `Molegrad`.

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
