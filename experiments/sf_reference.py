"""Reference levels for `sparse_features.py`: how far the networks are from the floor, and what structure learned
from `x` alone is worth without a network.

    python experiments/sf_reference.py --variant flat|families [--out FILE]

Every number is a test FVU of the standardized target (the networks' metric), on the networks' test set:
- `ridge_x`: linear regression from `x`, fitted on 8192 labelled rows (the networks' label budget).
- `fista_known_D`: the latents estimated from `x` with the true D (`fista`, the penalty chosen on the validation
  set), then `a_hat W`. A predictor that knows the world: the floor.
- `pipeline_true_D`: the `--repa truedict` codes, then ridge on 8192 labelled rows.
- `pipeline_dict_n*`: a dictionary learned on `x` alone from a pool of that size, as `--repa dict` fits it (its
  atoms' best |cos| to D against chance in `dict_n*_atoms_vs_D`), its codes as `--repa dict` computes them, then
  ridge on 8192 labelled rows: a teacher-free method without a network, at the networks' label budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sparse_features as S  # noqa: E402


def fvu(pred: torch.Tensor, y: torch.Tensor) -> float:
    return (pred - y).square().mean().item()


def ridge_fvu(fit_f, fit_y, ev_f, ev_y) -> float:
    mf, my = fit_f.mean(0), fit_y.mean(0)
    xf = fit_f - mf
    gram = (xf.T @ xf).double()
    gram += 1e-3 * gram.trace() / len(gram) * torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
    w = torch.linalg.solve(gram, (xf.T @ (fit_y - my)).double()).float()
    return fvu((ev_f - mf) @ w + my, ev_y)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["flat", "families"], required=True)
    p.add_argument("--out", type=Path, default=None)
    defaults = dict(world_seed=0, n_latents=2048, d_in=256, active=8.0, n_families=128, member_p=0.25, fam_cos=0.5,
                    sigma=0.3, n_out=64, atoms=2048, topk=8, alpha=0.05, resample_every=500, batch=512,
                    dict_steps=5000, seed=1, fista_lam=0.03)
    for k, v in defaults.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = p.parse_args()
    device = torch.device("cuda")
    world = S.make_world(a, device)
    eval_gen = torch.Generator(device=device).manual_seed(20_000)  # as in sparse_features.py: test, probe, val
    _, te_x, te_y = S.sample(world, 1 << 14, eval_gen)
    S.sample(world, 1 << 15, eval_gen)
    _, va_x, va_y = S.sample(world, 1 << 14, eval_gen)
    te_y, va_y = S.standardize(world, te_y), S.standardize(world, va_y)
    _, lab_x, lab_y = S.sample(world, 8192, torch.Generator(device=device).manual_seed(40_000))
    lab_y = S.standardize(world, lab_y)
    w_std, b_std = world.readout / world.y_std, world.y_mean / world.y_std

    res: dict = {"variant": a.variant, "ridge_x": ridge_fvu(lab_x, lab_y, te_x, te_y)}
    for lam in (3e-3, 1e-2, 3e-2, 1e-1):
        res[f"fista_val_lam{lam:g}"] = fvu(S.fista(va_x, world.dictionary, lam) @ w_std - b_std, va_y)
    lam = min((v, float(k.removeprefix("fista_val_lam"))) for k, v in res.items() if k.startswith("fista_val"))[1]
    res["fista_lam"] = lam
    res["fista_known_D"] = fvu(S.fista(te_x, world.dictionary, lam) @ w_std - b_std, te_y)
    res["pipeline_true_D"] = ridge_fvu(S.signed_codes(lab_x, world.dictionary, a.fista_lam), lab_y,
                                       S.signed_codes(te_x, world.dictionary, a.fista_lam), te_y)
    for n in (8192, 8192 + (1 << 17)):
        _, pool, _ = S.sample(world, n, torch.Generator(device=device).manual_seed(10_000 + a.seed))
        teacher, match = S.fit_input_dictionary(world, pool, a, torch.Generator(device=device).manual_seed(30_000),
                                                device)
        res[f"dict_n{n}_atoms_vs_D"] = match
        res[f"pipeline_dict_n{n}"] = ridge_fvu(S.signed_codes(lab_x, teacher.atoms, a.fista_lam), lab_y,
                                               S.signed_codes(te_x, teacher.atoms, a.fista_lam), te_y)
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
