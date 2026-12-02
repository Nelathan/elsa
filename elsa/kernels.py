"""Triton kernels for the CUDA `elsa::tap_grad` backward.

Four passes stream the `[N, d]` activation `x` in its own dtype and never
materialize an fp32 `[N, d]` tensor; every centered/normalized quantity is
formed per tile in registers:

1. `_colsum`  : masked column sum of `x` (for the token mean).
2. `_assign`  : `(x - mean) @ C^T` (and `@ axes^T`), row norms, labels, the
   per-row scalars of the analytic gradient, and per-block `[K]` partials.
3. `_scatter` : label-weighted `[K, d]` sums of `(x - mean)` (cluster sums,
   Oja axis pull) and the `[d]` gradient mean term.
4. `_apply`   : `g_x` elementwise, added in place onto `grad_y` with bf16
   stochastic rounding, plus `||g_x||^2` and `||grad_y||^2` partials.

The tile matmuls run on bf16 tensor cores at ~fp32 accuracy by splitting
fp32 operands into `hi + lo` bf16 pairs (`_split`): ~16 mantissa bits per
operand, and centering happens in fp32 before the split, so large shared
offsets cause no cancellation. Cross-program reductions write partials that
the caller sums, so results are deterministic (no atomics).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .bank import rounding_generator


@triton.jit
def _split(v):
    hi = v.to(tl.bfloat16)
    return hi, (v - hi.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _dot3(a_hi, a_lo, b_hi, b_lo, acc):
    """`acc + a @ b` for fp32 `a`, `b` given as bf16 hi/lo pairs (lo @ lo dropped)."""
    acc = tl.dot(a_hi, b_hi, acc)
    acc = tl.dot(a_lo, b_hi, acc)
    return tl.dot(a_hi, b_lo, acc)


@triton.jit
def _colsum(x_ptr, w_ptr, out_ptr, N, D, stride_x, rows_per_split,
            HAS_MASK: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    pid_d = tl.program_id(0)
    pid_s = tl.program_id(1)
    cols = pid_d * BD + tl.arange(0, BD)
    cmask = cols < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    lo = pid_s * rows_per_split
    hi = tl.minimum(lo + rows_per_split, N)
    for r0 in range(lo, hi, BM):
        rows = r0 + tl.arange(0, BM)
        rmask = rows < hi
        xt = tl.load(x_ptr + rows.to(tl.int64)[:, None] * stride_x + cols[None, :],
                     mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        if HAS_MASK:
            w = tl.load(w_ptr + rows, mask=rmask, other=0.0)
            xt = xt * w[:, None]
        acc += tl.sum(xt, axis=0)
    tl.store(out_ptr + pid_s * D + cols, acc, mask=cmask)


@triton.jit
def _assign(x_ptr, w_ptr, mean_ptr, ch_ptr, cl_ptr, ah_ptr, al_ptr, csq_ptr, caxis_ptr, coef_ptr, bias_ptr,
            lab_ptr, aw_ptr, bw_ptr, alpha_ptr, beta_ptr, gamma_ptr,
            pcount_ptr, pbw_ptr, pproj_ptr, prem_ptr, ploss_ptr,
            N, D, K, stride_x, eps_sq,
            HAS_MASK: tl.constexpr, TRACK: tl.constexpr, HAS_BIAS: tl.constexpr,
            BM: tl.constexpr, BD: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    ks = tl.arange(0, KP)
    kmask = ks < K
    if HAS_MASK:
        w = tl.load(w_ptr + rows, mask=rmask, other=0.0)
    else:
        w = rmask.to(tl.float32)

    acc = tl.zeros((BM, KP), dtype=tl.float32)
    acc_a = tl.zeros((BM, KP), dtype=tl.float32)
    r2 = tl.zeros((BM,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        cmask = cols < D
        m2 = rmask[:, None] & cmask[None, :]
        xt = tl.load(x_ptr + rows64[:, None] * stride_x + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        mu = tl.load(mean_ptr + cols, mask=cmask, other=0.0)
        xm = tl.where(m2, xt - mu[None, :], 0.0)
        r2 += tl.sum(xm * xm, axis=1)
        x_hi, x_lo = _split(xm)
        ck = cmask[:, None] & kmask[None, :]
        kt = ks[None, :] * D + cols[:, None]  # [BD, KP] view of the row-major [K, D] bank
        acc = _dot3(x_hi, x_lo, tl.load(ch_ptr + kt, mask=ck, other=0.0), tl.load(cl_ptr + kt, mask=ck, other=0.0), acc)
        if TRACK:
            acc_a = _dot3(x_hi, x_lo, tl.load(ah_ptr + kt, mask=ck, other=0.0),
                          tl.load(al_ptr + kt, mask=ck, other=0.0), acc_a)

    # xc = (x - mean) w, z = xc inv_r: every per-row quantity follows from r2 and acc.
    r2 = r2 * w * w
    inv_r = 1.0 / tl.sqrt(r2 + eps_sq)
    q = r2 * inv_r * inv_r
    zs = w * inv_r
    sims = tl.where(kmask[None, :], acc * zs[:, None], float("-inf"))
    if HAS_BIAS:
        # Conscience: assign by sim - bias; `s` stays the true similarity to the assigned centroid.
        scores = sims - tl.load(bias_ptr + ks, mask=kmask, other=0.0)[None, :]
    else:
        scores = sims
    lab = tl.argmax(scores, axis=1, tie_break_left=True)
    hot = ks[None, :] == lab[:, None]
    s = tl.sum(tl.where(hot, sims, 0.0), axis=1)

    c = tl.load(coef_ptr)
    csq = tl.load(csq_ptr + lab, mask=rmask, other=0.0)
    b = c * inv_r
    a = b * (1.0 - q + s) * inv_r
    tl.store(lab_ptr + rows, lab, mask=rmask)
    tl.store(aw_ptr + rows, a * w, mask=rmask)
    tl.store(bw_ptr + rows, b * w, mask=rmask)
    tl.store(alpha_ptr + rows, w * zs, mask=rmask)
    tl.store(gamma_ptr + rows, a * w * w, mask=rmask)
    tl.store(ploss_ptr + pid, tl.sum((q - 2.0 * s + csq) * w, axis=0))

    pk = pid * K + ks
    tl.store(pcount_ptr + pk, tl.sum(tl.where(hot, w[:, None], 0.0), axis=0), mask=kmask)
    tl.store(pbw_ptr + pk, tl.sum(tl.where(hot, (b * w)[:, None], 0.0), axis=0), mask=kmask)
    if TRACK:
        lab2 = tl.argmax(tl.where(hot, float("-inf"), scores), axis=1, tie_break_left=True)
        s2 = tl.sum(tl.where(ks[None, :] == lab2[:, None], sims, 0.0), axis=1)
        margin = 2.0 * tl.maximum(s - s2, 0.0)
        caxis = tl.load(caxis_ptr + lab, mask=rmask, other=0.0)
        proj = tl.sum(tl.where(hot, acc_a, 0.0), axis=1) * zs - caxis  # <z - c, u>
        tl.store(beta_ptr + rows, w * proj * zs, mask=rmask)
        tl.store(pproj_ptr + pk, tl.sum(tl.where(hot, (w * proj)[:, None], 0.0), axis=0), mask=kmask)
        tl.store(prem_ptr + pk, tl.sum(tl.where(hot, (w * margin)[:, None], 0.0), axis=0), mask=kmask)


@triton.jit
def _scatter(x_ptr, mean_ptr, lab_ptr, alpha_ptr, beta_ptr, gamma_ptr,
             psum_ptr, paxis_ptr, pgu_ptr,
             N, D, K, stride_x, rows_per_split,
             TRACK: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, KP: tl.constexpr):
    pid_d = tl.program_id(0)
    pid_s = tl.program_id(1)
    cols = pid_d * BD + tl.arange(0, BD)
    cmask = cols < D
    ks = tl.arange(0, KP)
    mu = tl.load(mean_ptr + cols, mask=cmask, other=0.0)
    acc_s = tl.zeros((KP, BD), dtype=tl.float32)
    acc_a = tl.zeros((KP, BD), dtype=tl.float32)
    acc_g = tl.zeros((BD,), dtype=tl.float32)
    lo = pid_s * rows_per_split
    hi = tl.minimum(lo + rows_per_split, N)
    for r0 in range(lo, hi, BM):
        rows = r0 + tl.arange(0, BM)
        rmask = rows < hi
        m2 = rmask[:, None] & cmask[None, :]
        xt = tl.load(x_ptr + rows.to(tl.int64)[:, None] * stride_x + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        xm = tl.where(m2, xt - mu[None, :], 0.0)
        lab = tl.load(lab_ptr + rows, mask=rmask, other=-1)
        hot_t = tl.trans((ks[None, :] == lab[:, None]).to(tl.bfloat16))  # exact one-hot
        alpha = tl.load(alpha_ptr + rows, mask=rmask, other=0.0)
        y_hi, y_lo = _split(alpha[:, None] * xm)
        acc_s = tl.dot(hot_t, y_lo, tl.dot(hot_t, y_hi, acc_s))
        if TRACK:
            beta = tl.load(beta_ptr + rows, mask=rmask, other=0.0)
            y_hi, y_lo = _split(beta[:, None] * xm)
            acc_a = tl.dot(hot_t, y_lo, tl.dot(hot_t, y_hi, acc_a))
        gamma = tl.load(gamma_ptr + rows, mask=rmask, other=0.0)
        acc_g += tl.sum(gamma[:, None] * xm, axis=0)
    out = pid_s * K * D + ks[:, None] * D + cols[None, :]
    om = (ks < K)[:, None] & cmask[None, :]
    tl.store(psum_ptr + out, acc_s, mask=om)
    if TRACK:
        tl.store(paxis_ptr + out, acc_a, mask=om)
    tl.store(pgu_ptr + pid_s * D + cols, acc_g, mask=cmask)


@triton.jit
def _apply(x_ptr, g_ptr, w_ptr, mean_ptr, mgu_ptr, c_ptr, lab_ptr, aw_ptr, bw_ptr, seed_ptr,
           pgx_ptr, ptask_ptr,
           N, D, stride_x, stride_g,
           HAS_MASK: tl.constexpr, STOCHASTIC: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    rows = pid_n * BM + tl.arange(0, BM)
    cols = pid_d * BD + tl.arange(0, BD)
    rmask = rows < N
    cmask = cols < D
    m2 = rmask[:, None] & cmask[None, :]
    rows64 = rows.to(tl.int64)
    if HAS_MASK:
        w = tl.load(w_ptr + rows, mask=rmask, other=0.0)
    else:
        w = rmask.to(tl.float32)
    lab = tl.load(lab_ptr + rows, mask=rmask, other=0)
    aw = tl.load(aw_ptr + rows, mask=rmask, other=0.0)
    bw = tl.load(bw_ptr + rows, mask=rmask, other=0.0)
    xt = tl.load(x_ptr + rows64[:, None] * stride_x + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    mu = tl.load(mean_ptr + cols, mask=cmask, other=0.0)
    mgu = tl.load(mgu_ptr + cols, mask=cmask, other=0.0)
    t = tl.load(c_ptr + lab.to(tl.int64)[:, None] * D + cols[None, :], mask=m2, other=0.0)
    gx = (aw[:, None] * (xt - mu[None, :]) - bw[:, None] * t - mgu[None, :]) * w[:, None]
    gx = tl.where(m2, gx, 0.0)
    g_offs = rows64[:, None] * stride_g + cols[None, :]
    gy = tl.load(g_ptr + g_offs, mask=m2, other=0.0).to(tl.float32)
    total = gy + gx
    if STOCHASTIC:
        # Unbiased bf16 stochastic rounding: add uniform noise below the bf16 ULP, truncate.
        offs = (rows64[:, None] * D + cols[None, :]).to(tl.uint32)
        noise = (tl.randint(tl.load(seed_ptr), offs) & 0xFFFF).to(tl.int32)
        bits = (total.to(tl.int32, bitcast=True) + noise) & -65536
        total = bits.to(tl.float32, bitcast=True)
    tl.store(g_ptr + g_offs, total.to(g_ptr.dtype.element_ty), mask=m2)
    pid = pid_n * tl.num_programs(1) + pid_d
    tl.store(pgx_ptr + pid, tl.sum(tl.sum(gx * gx, axis=1), axis=0))
    tl.store(ptask_ptr + pid, tl.sum(tl.sum(gy * gy * w[:, None], axis=1), axis=0))


def _splits(n: int, d_tiles: int, bm: int, device: torch.device) -> tuple[int, int]:
    """Row splits so `d_tiles * splits` covers the GPU ~4x; returns (splits, rows_per_split)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    blocks = triton.cdiv(n, bm)
    splits = max(1, min(blocks, triton.cdiv(4 * sms, d_tiles)))
    rows = triton.cdiv(blocks, splits) * bm
    return triton.cdiv(n, rows), rows


def _split_host(v: Tensor) -> tuple[Tensor, Tensor]:
    hi = v.to(torch.bfloat16)
    return hi, (v - hi.float()).to(torch.bfloat16)


def tap_grad(x: Tensor, grad: Tensor, centroids: Tensor, axes: Tensor | None, scale: Tensor,
             mask: Tensor | None, bias: Tensor | None, eps: float) -> tuple[Tensor, ...]:
    """CUDA implementation of `elsa::tap_grad`; see `elsa.bank._tap_grad_reference` for the math."""
    k, d = centroids.shape
    flat = x.reshape(-1, d)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    gflat = grad.view(-1, d)  # written in place
    n = flat.shape[0]
    dev = x.device
    f32 = dict(dtype=torch.float32, device=dev)
    has_mask = mask is not None
    track = axes is not None
    w = mask.reshape(-1).to(torch.float32).contiguous() if has_mask else torch.empty(0, **f32)
    n_eff = (w.sum() if has_mask else torch.tensor(float(n), **f32)).clamp_min(1.0)
    coef = (2.0 * scale / n_eff).reshape(1)
    centroids = centroids.contiguous()
    kp = max(16, triton.next_power_of_2(k))

    bd = 64
    d_tiles = triton.cdiv(d, bd)
    splits, rows_per_split = _splits(n, d_tiles, 64, dev)
    part = torch.empty((splits, d), **f32)
    _colsum[(d_tiles, splits)](flat, w, part, n, d, flat.stride(0), rows_per_split,
                               HAS_MASK=has_mask, BM=64, BD=bd)
    mean = part.sum(0) / n_eff

    # Wide centroid banks: shrink the streamed tile so the [rows, KP] accumulators fit.
    bm, bdk, warps = (64, 64, 4) if kp <= 64 else (32, 32, 8)
    blocks = triton.cdiv(n, bm)
    lab = torch.empty(n, dtype=torch.int32, device=dev)
    aw, bw, alpha, gamma = (torch.empty(n, **f32) for _ in range(4))
    beta = torch.empty(n if track else 0, **f32)
    pcount, pbw = torch.empty((blocks, k), **f32), torch.empty((blocks, k), **f32)
    pproj = torch.empty((blocks, k) if track else 0, **f32)
    prem = torch.empty((blocks, k) if track else 0, **f32)
    ploss = torch.empty(blocks, **f32)
    csq = centroids.square().sum(-1)
    c_hi, c_lo = _split_host(centroids)
    a_hi, a_lo = _split_host(axes) if track else (c_hi, c_lo)
    caxis = (centroids * axes).sum(-1) if track else csq
    has_bias = bias is not None
    _assign[(blocks,)](flat, w, mean, c_hi, c_lo, a_hi, a_lo, csq, caxis, coef, bias.contiguous() if has_bias else csq,
                       lab, aw, bw, alpha, beta, gamma, pcount, pbw, pproj, prem, ploss,
                       n, d, k, flat.stride(0), eps * eps,
                       HAS_MASK=has_mask, TRACK=track, HAS_BIAS=has_bias, BM=bm, BD=bdk, KP=kp,
                       num_warps=warps, num_stages=2)
    counts, bw_sum = pcount.sum(0), pbw.sum(0)

    d_tiles = triton.cdiv(d, bdk)
    splits, rows_per_split = _splits(n, d_tiles, bm, dev)
    psum = torch.empty((splits, k, d), **f32)
    paxis = torch.empty((splits, k, d) if track else 0, **f32)
    pgu = torch.empty((splits, d), **f32)
    _scatter[(d_tiles, splits)](flat, mean, lab, alpha, beta, gamma, psum, paxis, pgu,
                                n, d, k, flat.stride(0), rows_per_split,
                                TRACK=track, BM=bm, BD=bdk, KP=kp,
                                num_warps=warps, num_stages=2)
    sums = psum.sum(0)
    # sum_i g_u,i = sum_i a_i w_i^2 (x_i - mean) - sum_j (sum_{i in j} b_i w_i) c_j
    mean_gu = (pgu.sum(0) - (bw_sum[:, None] * centroids).sum(0)) / n_eff

    stochastic = grad.dtype is torch.bfloat16
    seed = torch.randint(0, 2**31 - 1, (1,), generator=rounding_generator(dev), dtype=torch.int32, device=dev)
    abm, abd = 32, 128
    grid = (triton.cdiv(n, abm), triton.cdiv(d, abd))
    pgx = torch.empty(grid[0] * grid[1], **f32)
    ptask = torch.empty(grid[0] * grid[1], **f32)
    _apply[grid](flat, gflat, w, mean, mean_gu, centroids, lab, aw, bw, seed, pgx, ptask,
                 n, d, flat.stride(0), gflat.stride(0),
                 HAS_MASK=has_mask, STOCHASTIC=stochastic, BM=abm, BD=abd)

    diag = torch.stack([ploss.sum(), pgx.sum(), ptask.sum(), torch.ones((), **f32)])
    if track:
        rem = prem.sum(0)
        axis_pull = paxis.sum(0) - pproj.sum(0)[:, None] * centroids
    else:
        rem, axis_pull = torch.empty(0, **f32), torch.empty(0, **f32)
    return sums, counts, n_eff, diag, rem, axis_pull
