"""Read `sparse_features.py` runs: one row per arm, seed mean (and spread) of the final readouts.

    python experiments/analyze_sf.py RUN_DIR [RUN_DIR ...] [--match SUBSTRING]

Columns: seeds; test FVU at the end, and at the eval with the lowest validation FVU (with that step; runs before
the validation split fall back to test); train FVU; mean latent R^2 from the
input and from each block's output; for the banks, atoms' best |cos| to the true feature directions against chance;
`chan_max_share` and the scale-blind signal count of each block's hidden; the regularizer's gradient share.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def fmt(vals: list[float], digits: int = 3) -> str:
    if not vals:
        return "-"
    m = mean(vals)
    return f"{m:.{digits}f}" + (f"±{pstdev(vals):.{digits}f}" if len(vals) > 1 else "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--match", default="")
    a = p.parse_args()
    arms: dict[str, list[dict]] = defaultdict(list)
    for d in a.dirs:
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text())
            if a.match in r["name"]:
                arms[re.sub(r"^seed\d+-", "", r["name"])].append(r)
    for arm, rs in sorted(arms.items()):
        last = [r["log"][-1] for r in rs]
        best = [min(r["log"], key=lambda row: row.get("val_fvu", row["test_fvu"])) for r in rs]
        print(f"\n## {arm}  (seeds {len(rs)})")
        val = [l["val_fvu"] for l in last if "val_fvu" in l]
        print(f"  test {fmt([l['test_fvu'] for l in last])}  val {fmt(val)}  test at best val "
              f"{fmt([b['test_fvu'] for b in best])} @ {fmt([b['step'] for b in best], 0)}  "
              f"train {fmt([l['train_fvu'] for l in last])}")
        r2 = last[0].get("latent_r2", {})
        print("  latent R2 " + " ".join(f"{k} {fmt([l['latent_r2'][k]['mean'] for l in last])}" for k in r2))
        for b in last[0].get("hidden", {}):
            h = [l["hidden"][b] for l in last]
            parts = [f"cms {fmt([x['spectrum']['chan_max_share'] for x in h])}",
                     f"nc {fmt([x['spectrum'].get('n_signal_corr', 0) for x in h], 1)}",
                     f"pr_corr {fmt([x['spectrum'].get('participation_corr', 0) for x in h], 1)}"]
            for bank in ("elsa", "sparse"):
                if bank in h[0]:
                    parts.append(f"{bank} atoms {fmt([x[bank]['atoms']['mean_best_cos'] for x in h], 2)} "
                                 f"(chance {fmt([x[bank]['chance']['mean_best_cos'] for x in h], 2)})")
            print(f"  hidden {b}: " + "  ".join(parts))
        ratios = [l["reg_grad_ratio"] for l in last if l.get("reg_grad_ratio") is not None]
        ratios += [l["elsa"]["grad_ratio"] for l in last if "elsa" in l]
        if ratios:
            print(f"  reg/task grad {fmt(ratios)}")
        if rs[0].get("teacher"):
            t = [r["teacher"] for r in rs]
            print(f"  input dictionary vs D: {fmt([x['atoms']['mean_best_cos'] for x in t], 2)} "
                  f"(chance {fmt([x['chance']['mean_best_cos'] for x in t], 2)})")


if __name__ == "__main__":
    main()
