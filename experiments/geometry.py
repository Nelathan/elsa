"""Spectral geometry for the mod 97 harness: what is signal and what is bulk, in activations and in weights.

Measurement (handover "better than stable rank"): eigenvalues of a centered activation covariance, against an
empirical bulk edge from a null that shuffles each channel independently across rows (keeps every channel's
distribution, destroys every cross-channel correlation). For a weight matrix the null shuffles its entries (keeps the
entry distribution, destroys the structure). Directions above the edge are signal; the count over training shows
features forming (count rises), ELSA squeezing noise (count holds while stable rank falls), or eating signal (both
fall), and for weights the transient BBP picture (outliers leave the bulk, later fall back into it).

Regularizer (handover "agreed direction 2", the residual-compatible relaxation of k-means, i.e. PCA): on the residual
stream, squeeze the variance outside the signal subspace (pull) and flatten the variance inside it (push).
"""

from __future__ import annotations

import torch

TOP = 32  # eigen/singular values stored per site and eval
NULL_DRAWS = 8


def _shuffle_columns(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    order = torch.rand(x.shape, generator=gen, device=x.device).argsort(dim=0)
    return x.gather(0, order)


def _cov(x: torch.Tensor) -> torch.Tensor:
    """Covariance in float64 on the CPU: the GPU eigensolver fails to converge on ill-conditioned covariances."""
    xc = x.double() - x.double().mean(dim=0, keepdim=True)
    return (xc.mT @ xc / x.shape[0]).cpu()


def _cov_eigs(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvalsh(_cov(x)).flip(0).clamp_min(0.0).float()


def null_edge(x: torch.Tensor, gen: torch.Generator) -> float:
    """Largest covariance eigenvalue over `NULL_DRAWS` column-shuffled copies of `x` [N, d]."""
    return max(_cov_eigs(_shuffle_columns(x, gen))[0].item() for _ in range(NULL_DRAWS))


def summarize(vals: torch.Tensor, edge: float) -> dict:
    total = vals.sum().item()
    return dict(n_signal=int((vals > edge).sum().item()), edge=edge, total=total,
                signal_var=(vals[vals > edge].sum().item() / total) if total > 0 else 0.0,
                stable_rank=total / vals[0].item() if vals[0] > 0 else 0.0,
                participation=total**2 / vals.square().sum().item() if total > 0 else 0.0,
                top=[round(v, 6) for v in vals[:TOP].tolist()])


@torch.no_grad()
def activation_spectrum(x: torch.Tensor, gen: torch.Generator) -> dict:
    """Covariance spectrum against the column-shuffled null, plus the same count on standardized channels.

    The shuffle keeps every channel's variance, so a few high-variance channels (massive activations) raise the
    covariance null's edge and hide structure among the rest. `n_signal_corr` counts the correlation-matrix
    eigenvalues above the shuffled null of the standardized live channels (variance above 1e-6 of the mean), which
    is blind to channel scale. `chan_max_share` is the largest channel's share of the total variance."""
    x = x.float()
    out = summarize(_cov_eigs(x), null_edge(x, gen))
    var = x.var(dim=0)
    live = var > 1e-6 * var.mean().clamp_min(1e-30)
    out["chan_max_share"] = (var.max() / var.sum().clamp_min(1e-30)).item()
    out["n_live"] = int(live.sum().item())
    if live.sum() > 1:
        xs = (x[:, live] - x[:, live].mean(dim=0)) / var[live].sqrt()
        corr = summarize(_cov_eigs(xs), null_edge(xs, gen))
        out.update(n_signal_corr=corr["n_signal"], edge_corr=corr["edge"], participation_corr=corr["participation"],
                   top_corr=corr["top"])
    return out


@torch.no_grad()
def weight_spectrum(w: torch.Tensor, gen: torch.Generator) -> dict:
    """Squared singular values of `w` against those of entry-shuffled copies (same units as a covariance)."""
    w = w.detach().double().cpu()
    gen = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=gen.device)))
    sq = torch.linalg.svdvals(w).square().float()
    flat = w.flatten()
    edge = max(torch.linalg.svdvals(flat[torch.randperm(flat.numel(), generator=gen, device=w.device)].view_as(w))[0]
               .square().item() for _ in range(NULL_DRAWS))
    # Second null: entries permuted within each row, which keeps the row norms (unit scales) and destroys the rest.
    edge_rows = max(torch.linalg.svdvals(_shuffle_columns(w.mT, gen).mT)[0].square().item() for _ in range(NULL_DRAWS))
    out = summarize(sq, edge)
    out.update(n_signal_rows=int((sq > edge_rows).sum().item()), edge_rows=edge_rows)
    return out


@torch.no_grad()
def cluster_nuance(x: torch.Tensor, centroids: torch.Tensor, gen: torch.Generator) -> dict:
    """What survives around the centroids: within-cluster spread and the signal count of `z - c_a(z)`.

    `z` is `center_l2(x)` as ELSA sees it, assigned to the nearest centroid. `within` is the mean `1 - cos(z, c)`;
    `between` is the mean `1 - cos` to each used centroid's nearest used neighbour; `nuance` is the spectrum of the
    residuals `z - c`, the structure the archetypes do not carry."""
    from elsa.bank import center_l2

    z = center_l2(x)
    sims = z @ centroids.T
    s, lab = sims.max(dim=1)
    used = lab.unique()
    cu = centroids[used]
    cc = cu @ cu.T
    cc.fill_diagonal_(-2.0)
    between = (1.0 - cc.max(dim=1).values).mean().item() if len(used) > 1 else 0.0
    return dict(within=(1.0 - s).mean().item(), between=between, used=len(used),
                nuance=activation_spectrum(z - centroids[lab], gen))


class ResidualPCA:
    """Pull the residual's bulk variance down and flatten its signal variance, at the "=" token of each block output.

    Every `refresh` steps the signal subspace `V_s` is re-estimated, as a constant, from a fixed probe set: covariance
    eigenvectors above the column-shuffled null edge; `V_b` is the rest. Per batch, with `X` centered:
    pull = ||X V_b||^2 / ||X||^2 (the share of variance in the bulk), and push = tr(S^2) / tr(S)^2 with
    `S = V_s^T X^T X V_s` (1 / participation ratio of the signal variance; its minimum spreads the signal equally over
    the signal directions). Both are scale-free, so the post-LN renorm does not interact with them."""

    def __init__(self, n_blocks: int, pull: float, push: float, refresh: int, seed: int) -> None:
        self.pull, self.push, self.refresh = pull, push, refresh
        self.gen: torch.Generator | None = None
        self.seed = seed
        self.bases: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_blocks
        self.last: dict = {}

    @torch.no_grad()
    def refit(self, probe_rows: list[torch.Tensor]) -> None:
        if self.gen is None:
            self.gen = torch.Generator(device=probe_rows[0].device).manual_seed(self.seed)
        for i, x in enumerate(probe_rows):
            x = x.float()
            vals, vecs = (t.to(x.device, torch.float32) for t in torch.linalg.eigh(_cov(x)))
            edge = null_edge(x, self.gen)
            sig = vals > edge
            if not sig.any():
                sig[-1] = True  # always keep the leading direction as signal
            self.bases[i] = (vecs[:, sig].contiguous(), vecs[:, ~sig].contiguous())
        self.last = dict(n_signal=[int(b[0].shape[1]) for b in self.bases])

    def loss(self, rows: list[torch.Tensor], strength: float) -> torch.Tensor:
        total = rows[0].new_zeros((), dtype=torch.float32)
        pulls, pushes = [], []
        for x, basis in zip(rows, self.bases):
            if basis is None:
                continue
            v_s, v_b = basis
            xc = x.float() - x.float().mean(dim=0, keepdim=True)
            energy = xc.square().sum().clamp_min(1e-12)
            pull = (xc @ v_b).square().sum() / energy if v_b.shape[1] else xc.new_zeros(())
            ys = xc @ v_s
            s = ys.mT @ ys
            push = (s.square().sum() / s.diagonal().sum().square().clamp_min(1e-12)) if v_s.shape[1] > 1 else xc.new_zeros(())
            total = total + strength * (self.pull * pull + self.push * push)
            pulls.append(pull.item())
            pushes.append(push.item())
        self.last.update(pull=pulls, push=pushes)
        return total
