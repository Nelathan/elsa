"""Weight-space reading of how a nanodit run uses its meta channels (stream channels TOKEN_DIM.., which the output
never reads): data-free, from checkpoints only, so it runs without the image sets.

For each block, the stream reads (conv_in, qkv, gate, w_gate, w_up; columns) and writes (out, w_down; rows) split
into slice and meta parts. Printed per checkpoint:
- meta share of read and write energy (squared Frobenius norm on the meta part over the whole);
- participation ratio (effective dimension) of the meta read and write subspaces, out of 640;
- the bus: participation ratio of the summed meta-write covariance over all blocks, i.e. how many meta
  directions the whole network writes into;
- communication: for each reader block, the overlap of its top-R meta read directions with the top-R meta write
  directions of each earlier block (||U_w^T V_r||_F² / R; a random pair gives R / 640). The mean over earlier
  writers, the best one and its distance in blocks; and the share of its top-R read directions inside the
  patch embed's meta fill (the raw patch, 128 directions; random .2).

    python analyze_nanodit_meta.py RUN_DIR [STEP ...]   (tiny-dit's venv: needs safetensors)
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

TOKEN_DIM = 128
R = 32
READS = ("conv_in", "qkv", "gate", "w_gate", "w_up")
WRITES = ("out", "w_down")


def pr(s: torch.Tensor) -> float:
    """Participation ratio of a spectrum of squared singular values."""
    return (s.sum().square() / s.square().sum()).item()


def main(run: Path, steps: list[str]) -> None:
    ckpts = sorted((run / "checkpoints").iterdir())
    if steps:
        ckpts = [c for c in ckpts if c.name.split("_")[-1].lstrip("0") in steps]
    for ckpt in ckpts:
        w = load_file(ckpt / "model.safetensors")
        depth = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
        print(f"## {run.name} {ckpt.name}")
        print("blk  read meta%  write meta%  read PR  write PR  in fill (.2)  overlap mean/best@dist (random .05)")
        fill = torch.linalg.svd(w["patch_embed.weight"].float(), full_matrices=False)[0]  # 640 × 128
        reads, writes, bus = [], [], 0
        for i in range(depth):
            rd = torch.cat([w[f"blocks.{i}.{n}.weight"].float() for n in READS if f"blocks.{i}.{n}.weight" in w])
            wr = torch.cat([w[f"blocks.{i}.{n}.weight"].float() for n in WRITES], dim=1)
            rm, wm = rd[:, TOKEN_DIM:], wr[TOKEN_DIM:]
            _, sr, vr = torch.linalg.svd(rm, full_matrices=False)
            uw, sw, _ = torch.linalg.svd(wm, full_matrices=False)
            reads.append(vr[:R].T)  # 640 × R
            writes.append(uw[:, :R])
            bus = bus + wm @ wm.T
            ov = [(reads[i].T @ writes[j]).square().sum().item() / R for j in range(i)]
            best = max(range(i), key=lambda j: ov[j]) if i else None
            olap = f"{sum(ov) / len(ov):.3f} / {ov[best]:.3f}@{i - best}" if i else "-"
            print(f"{i:3d}  {rm.square().sum() / rd.square().sum():9.3f}  {wm.square().sum() / wr.square().sum():11.3f}"
                  f"  {pr(sr.square()):7.1f}  {pr(sw.square()):8.1f}  {(fill.T @ reads[i]).square().sum() / R:12.3f}  {olap}")
        pe = w["patch_embed.weight"].float()
        print(f"bus PR (all meta writes) {pr(torch.linalg.eigvalsh(bus).clamp_min(0)):.1f} of {bus.shape[0]};"
              f" patch-embed meta fill PR {pr(torch.linalg.svdvals(pe).square()):.1f} of {min(pe.shape)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
