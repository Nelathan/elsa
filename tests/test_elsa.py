"""Tests for standalone ELSA package: analytic grad, checkpointing, accumulation,
torch.compile(fullgraph=True), revival, state_dict, and Molegrad compatibility."""

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from elsa import ENGINES, REVIVALS, Elsa, ElsaBank, ElsaLayer, center_l2


def test_center_l2_blocks_shift_and_is_rotationally_equivariant():
    torch.manual_seed(0)
    x = torch.randn(128, 32) * 0.05 + 10.0
    z = center_l2(x)
    assert abs((z @ z.T).mean().item()) < 0.05
    r = torch.linalg.qr(torch.randn(32, 32)).Q
    aniso = torch.randn(64, 32) * torch.linspace(1.0, 0.05, 32)
    torch.testing.assert_close(center_l2(aniso @ r), center_l2(aniso) @ r, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("revival", REVIVALS)
def test_analytic_backward_matches_autograd_exactly(revival):
    torch.manual_seed(42)
    b, t, d, k = 4, 16, 24, 8
    lam = 0.7
    x1 = torch.randn(b, t, d, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x1)

    bank = ElsaBank(d, k, engine="polar_sum", revival=revival, seed=3)
    bank.set_scale(lam)
    y1 = bank.tap(x1)
    y1.backward(grad_out)

    # Reference autograd loss against the same frozen centroids.
    z2 = center_l2(x2)
    with torch.no_grad():
        labels = (z2 @ bank.centroids.mT).argmax(dim=-1)
        targets = bank.centroids[labels]
    ref_loss = lam * (z2 - targets).square().sum(dim=-1).mean()
    (ref_loss + (x2 * grad_out).sum()).backward()

    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    # Also check bank.step() consumes accumulated stats cleanly.
    metrics = bank.step()
    assert metrics is not None
    assert math.isclose(metrics.loss.item(), (ref_loss / lam).item(), rel_tol=1e-5, abs_tol=1e-5)
    assert bank.step() is None  # already consumed


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointing_runs_tap_once_with_exact_gradient(use_reentrant):
    torch.manual_seed(7)
    d, k = 32, 8
    lin1 = nn.Linear(d, d, bias=False)
    lin2 = nn.Linear(d, d, bias=False)
    # Build two identical copies: eager vs checkpointed.
    lin1_c = nn.Linear(d, d, bias=False)
    lin2_c = nn.Linear(d, d, bias=False)
    lin1_c.load_state_dict(lin1.state_dict())
    lin2_c.load_state_dict(lin2.state_dict())

    bank_e = ElsaBank(d, k, engine="polar_sum", revival="cost_axis_split", seed=1)
    bank_c = ElsaBank(d, k, engine="polar_sum", revival="cost_axis_split", seed=1)
    bank_e.set_scale(0.5)
    bank_c.set_scale(0.5)

    x = torch.randn(32, d)
    # Eager
    out_e = lin2(bank_e.tap(torch.relu(lin1(x))))
    out_e.square().mean().backward()
    # Checkpointed block (x_in requires grad for use_reentrant=True)
    x_c = x.clone().requires_grad_(True)
    def block(inp):
        return lin2_c(bank_c.tap(torch.relu(lin1_c(inp))))
    out_c = checkpoint(block, x_c, use_reentrant=use_reentrant)
    out_c.square().mean().backward()

    # Exact token count (32, NOT 64!) and identical weight grads & centroid updates.
    assert bank_c._acc_n.grad.item() == 32.0
    torch.testing.assert_close(lin1.weight.grad, lin1_c.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lin2.weight.grad, lin2_c.weight.grad, atol=1e-5, rtol=1e-5)
    bank_e.step()
    bank_c.step()
    torch.testing.assert_close(bank_e.centroids, bank_c.centroids, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_gradient_accumulation_updates_centroids_once_per_step(engine):
    torch.manual_seed(11)
    d, k = 32, 8
    lin1 = nn.Linear(d, d, bias=False)
    lin2 = nn.Linear(d, d, bias=False)
    bank = ElsaBank(d, k, engine=engine, revival="cost_axis_split", seed=2)
    elsa = Elsa({"w": bank}, lam=0.4, accum_steps=4, diagnostics=True)

    c_before = bank.centroids.clone()
    for _ in range(4):
        x = torch.randn(16, d)
        y = lin2(bank.tap(torch.relu(lin1(x))))
        (y.square().mean() / 4.0).backward()
        # Centroids MUST stay frozen across micro-batches!
        torch.testing.assert_close(bank.centroids, c_before)

    assert bank._acc_n.grad.item() == 64.0
    elsa.step()
    assert not torch.allclose(bank.centroids, c_before)
    diag = elsa.pop_diagnostics()
    assert diag["elsa_loss"] > 0.0
    assert diag["grad_ratio"] > 0.0
    assert diag["effective_k"] > 1.0


@pytest.mark.parametrize("revival", REVIVALS)
def test_torch_compile_fullgraph_no_breaks_and_no_recompile_on_lam_change(revival):
    torch.manual_seed(5)
    d, k = 32, 8
    model = nn.Sequential(nn.Linear(d, d, bias=False), nn.GELU(), nn.Linear(d, d, bias=False))
    elsa = Elsa.attach(model, names=["2"], k=k, lam=0.0, revival=revival, diagnostics=True)

    compiled = torch.compile(model, fullgraph=True)
    # Run with changing lam (0.0 -> 0.2 -> 0.5): must not fail or recompile.
    for lam in (0.0, 0.2, 0.5):
        elsa.set_strength(lam)
        x = torch.randn(32, d)
        loss = compiled(x).square().mean()
        loss.backward()
        elsa.step()
        model.zero_grad()

    diag = elsa.pop_diagnostics()
    assert diag["elsa_loss"] > 0.0
    elsa.remove()


@pytest.mark.parametrize("engine", ENGINES)
def test_cost_axis_revival_recovers_dead_centroids(engine):
    torch.manual_seed(0)
    d, k = 16, 6
    centers = torch.nn.functional.normalize(torch.randn(4, d), dim=-1)
    bank = ElsaBank(d, k, engine=engine, alpha=0.2, revival="cost_axis_split", revival_every=5, seed=0)
    # Force 2 centroids far away with zero removal cost.
    bank.centroids[:4] = centers
    bank.centroids[4:] = -centers[:2]
    bank.usage[4:] = 0.0
    bank.removal_cost[4:] = 0.0

    total_rev = 0.0
    for _ in range(10):
        idx = torch.randint(0, 4, (128,))
        x = (centers[idx] + 0.05 * torch.randn(128, d)).requires_grad_(True)
        bank.set_scale(0.0)
        bank.tap(x).sum().backward()
        m = bank.step()
        total_rev += m.revivals.item()
    assert total_rev >= 2.0


def _twin_cos_after_training(push: float) -> float:
    """Cosine between two centroids that start 0.05 apart inside one of three tight clusters."""
    torch.manual_seed(0)
    d = 16
    centers = torch.nn.functional.normalize(torch.randn(3, d), dim=-1)
    bank = ElsaBank(d, 4, alpha=0.2, push=push, seed=0)
    twin = torch.nn.functional.normalize(centers[0] + 0.05 * torch.randn(d), dim=-1)
    bank.centroids[:] = torch.cat([centers, twin[None]])
    for _ in range(50):
        idx = torch.randint(0, 3, (384,))
        x = (centers[idx] + 0.05 * torch.randn(384, d)).requires_grad_(True)
        bank.set_scale(0.0)
        bank.tap(x).sum().backward()
        bank.step()
    c = bank.centroids
    assert torch.allclose(c.norm(dim=-1), torch.ones(4), atol=1e-5)
    return (c[0] @ c[3]).item()


def test_push_separates_coincident_centroids_sharing_a_cluster():
    # Without push the twins only split the cluster's spread between them (cos ~0.8); with push they are driven apart.
    assert _twin_cos_after_training(0.5) < _twin_cos_after_training(0.0) - 0.5


def _dead_usage_ratio_after_training(conscience: float) -> float:
    """Usage of a centroid that starts orthogonal to three tight clusters, relative to the bank's mean usage."""
    torch.manual_seed(0)
    d = 16
    basis = torch.linalg.qr(torch.randn(d, d)).Q
    centers = basis[:3]
    bank = ElsaBank(d, 4, alpha=0.2, conscience=conscience, seed=0)
    bank.centroids[:] = basis[:4]  # rows centered by center_l2 stay in span(basis[:3]); centroid 3 sees none
    for _ in range(100):
        idx = torch.randint(0, 3, (384,))
        x = (centers[idx] + 0.05 * torch.randn(384, d)).requires_grad_(True)
        bank.set_scale(0.0)
        bank.tap(x).sum().backward()
        bank.step()
    assert torch.allclose(bank.centroids.norm(dim=-1), torch.ones(4), atol=1e-5)
    return (bank.usage[3] / bank.usage.mean()).item()


def test_conscience_revives_a_starved_centroid():
    assert _dead_usage_ratio_after_training(0.0) < 0.01
    assert _dead_usage_ratio_after_training(0.2) > 0.1


def test_state_dict_roundtrip_and_zero_grad_warning():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False))
    elsa1 = Elsa.attach(model, names=["1"], k=4, lam=0.3, revival="cost_axis_split")
    x = torch.randn(32, 16)
    model(x).square().mean().backward()
    elsa1.step()
    sd = elsa1.state_dict()

    elsa2 = Elsa.attach(model, names=["1"], k=4, lam=0.0, revival="cost_axis_split")
    elsa2.load_state_dict(sd)
    torch.testing.assert_close(elsa1.banks["1"].centroids, elsa2.banks["1"].centroids)
    assert elsa2.lam == 0.3

    # Dropping unconsumed backward warns.
    model(x).square().mean().backward()
    with pytest.warns(UserWarning, match="dropped"):
        elsa2.zero_grad()
    elsa1.remove()
    elsa2.remove()


def test_explicit_elsa_layer():
    bank = ElsaBank(16, 4)
    layer = ElsaLayer(bank)
    x = torch.randn(8, 16, requires_grad=True)
    bank.set_scale(0.5)
    layer(x).square().mean().backward()
    assert x.grad is not None
    assert bank.step() is not None


@pytest.mark.parametrize("revival", REVIVALS)
def test_token_mask_matches_autograd_and_zeros_ignored_tokens(revival):
    torch.manual_seed(13)
    b, t, d, k = 4, 12, 20, 8
    lam = 0.6
    mask = torch.zeros(b, t, dtype=torch.bool)
    mask[:, :7] = True  # simulate right-padding on last 5 positions

    x1 = torch.randn(b, t, d)
    # Put huge constant garbage on masked-out tokens to prove total invariance.
    x1[~mask] = 50.0
    x1 = x1.requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x1)
    grad_out[~mask] = 0.0

    bank = ElsaBank(d, k, engine="polar_sum", revival=revival, seed=5)
    elsa = Elsa({"w": bank}, lam=lam, diagnostics=True)
    elsa.set_token_mask(mask)
    y1 = bank.tap(x1)
    y1.backward(grad_out)

    # Reference: run autograd ONLY on valid tokens.
    valid = x2[mask]
    z_valid = center_l2(valid)
    with torch.no_grad():
        labels = (z_valid @ bank.centroids.mT).argmax(dim=-1)
        targets = bank.centroids[labels]
    ref_loss = lam * (z_valid - targets).square().sum(dim=-1).mean()
    (ref_loss + (x2 * grad_out).sum()).backward()

    assert torch.equal(x1.grad[~mask], torch.zeros_like(x1.grad[~mask]))
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert bank._acc_n.grad.item() == float(mask.sum().item())
    m = bank.step()
    assert m is not None
    assert math.isclose(m.loss.item(), (ref_loss / lam).item(), rel_tol=1e-5, abs_tol=1e-5)


def test_set_active_skips_tap_and_preserves_centroids():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False))
    elsa = Elsa.attach(model, names=["1"], k=4, lam=0.5, diagnostics=True)
    c0 = elsa.banks["1"].centroids.clone()
    elsa.set_active(False)
    x = torch.randn(16, 16)
    model(x).square().mean().backward()
    elsa.step()
    torch.testing.assert_close(elsa.banks["1"].centroids, c0)
    assert elsa.pop_diagnostics() == {}
    elsa.set_active(True)
    model(x).square().mean().backward()
    elsa.step()
    assert not torch.allclose(elsa.banks["1"].centroids, c0)
    assert elsa.pop_diagnostics()["elsa_loss"] > 0.0
    elsa.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("revival", REVIVALS)
def test_cuda_bf16_checkpoint_compile_fullgraph(revival):
    torch.manual_seed(0)
    d, k = 64, 16

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(d, 2 * d, bias=False)
            self.out = nn.Linear(2 * d, d, bias=False)

        def forward(self, x):
            return x + self.out(torch.nn.functional.gelu(self.fc1(x)))

    blk = Block().to(device="cuda", dtype=torch.bfloat16)
    elsa = Elsa.attach(blk, names=["out"], k=k, lam=0.0, accum_steps=2, revival=revival, diagnostics=True)
    compiled_blk = torch.compile(blk, fullgraph=True)

    mask = torch.ones(4, 32, device="cuda", dtype=torch.bool)
    mask[:, 24:] = False
    elsa.set_token_mask(mask)

    for lam in (0.0, 0.2):
        elsa.set_strength(lam, accum_steps=2)
        for _ in range(2):
            x = torch.randn(4, 32, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            y = checkpoint(compiled_blk, x, use_reentrant=False)
            (y.float().square().mean() / 2.0).backward()
        elsa.step()
        blk.zero_grad()

    diag = elsa.pop_diagnostics()
    assert diag["elsa_loss"] > 0.0 and diag["grad_ratio"] > 0.0
    assert elsa.banks["out"].centroids.dtype == torch.float32
    elsa.remove()


def test_bf16_stochastic_rounding_unbiased_sub_ulp():
    from elsa.bank import _add_grad

    torch.manual_seed(0)
    y = torch.randn(512, 256, dtype=torch.bfloat16)
    assert torch.equal(_add_grad(y, torch.zeros_like(y, dtype=torch.float32)), y)

    # Sub-ULP pull (r = 2e-4, ~1/20 of bf16 half-ULP): deterministic rounding keeps ~11%, SR keeps ~100%.
    g = torch.randn_like(y, dtype=torch.float32)
    g = g * (2e-4 * y.float().norm() / g.norm())
    diff = _add_grad(y, g).float() - y.float()
    eff_scale = (diff * g).sum().item() / g.square().sum().item()
    assert 0.90 < eff_scale < 1.10, f"expected unbiased eff_scale ~ 1.0, got {eff_scale}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("n, d, k", [(300, 200, 8), (1000, 72, 100), (500, 96, 256), (64, 64, 1)])
def test_cuda_kernels_match_reference(n, d, k, masked, track, biased):
    from elsa.bank import _tap_grad_reference
    from elsa.kernels import tap_grad

    if track and k < 2:
        pytest.skip("removal tracking needs k >= 2")
    torch.manual_seed(n + d + k)
    dev = "cuda"
    # Large shared offset: the kernels must center without cancellation.
    x = (torch.randn(n, d, device=dev) * 0.5 + 20.0 * torch.randn(d, device=dev)).to(torch.bfloat16)
    grad = torch.randn(n, d, device=dev)
    c = torch.nn.functional.normalize(torch.randn(k, d, device=dev), dim=-1)
    axes = torch.nn.functional.normalize(torch.randn(k, d, device=dev), dim=-1) if track else None
    scale = torch.tensor(0.3, device=dev)
    mask = (torch.rand(n, 1, device=dev) > 0.3).float() if masked else None
    # A conscience bias large enough to change many assignments.
    bias = 0.3 * torch.randn(k, device=dev) if biased else None

    grad_got, grad_ref = grad.clone(), grad.clone()
    got = (grad_got, *tap_grad(x, grad_got, c, axes, scale, mask, bias, 1e-5))
    ref = (grad_ref, *_tap_grad_reference(x, grad_ref, c, axes, scale, mask, bias))
    names = ("grad_x", "sums", "counts", "n_eff", "diag", "rem", "axis_pull")
    for name, g, r in zip(names, got, ref):
        assert g.shape == r.shape, name
        torch.testing.assert_close(g, r, atol=2e-5, rtol=2e-5, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_kernel_bf16_stochastic_rounding_unbiased_sub_ulp():
    from elsa.kernels import tap_grad

    torch.manual_seed(0)
    n, d, k = 512, 256, 8
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    c = torch.nn.functional.normalize(torch.randn(k, d, device="cuda"), dim=-1)
    grad = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    exact = grad.float()
    tap_grad(x, exact, c, None, torch.tensor(1.0, device="cuda"), None, None, 1e-5)
    exact -= grad.float()
    # Scale the ELSA pull to ~1/20 of a bf16 half-ULP: round-to-nearest would drop almost all of it.
    s = 2e-4 * grad.float().norm() / exact.norm()
    g = exact * s
    out = grad.clone()
    tap_grad(x, out, c, None, s, None, None, 1e-5)
    diff = out.float() - grad.float()
    eff_scale = (diff * g).sum().item() / g.square().sum().item()
    assert 0.90 < eff_scale < 1.10, f"expected unbiased eff_scale ~ 1.0, got {eff_scale}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))])
def test_tap_leaves_global_rng_untouched(device):
    """Stochastic rounding draws from ELSA's own generator, so the host's random stream is the same with or without it."""
    lin = nn.Linear(32, 16, bias=False).to(device, torch.bfloat16)
    elsa = Elsa.attach(lin, names=[""], k=4, lam=0.1)
    x = torch.randn(64, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.manual_seed(7)
    before = torch.randn(4, device=device)
    torch.manual_seed(7)
    lin(x).float().square().sum().backward()
    assert x.grad is not None and lin._elsa_bank._acc_n.grad is not None
    assert torch.equal(torch.randn(4, device=device), before)
    elsa.step()
