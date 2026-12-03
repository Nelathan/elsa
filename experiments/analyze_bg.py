"""Summarize belief-geometry runs: gap to Bayes at fixed steps, steps to geometry thresholds, final R² per site.

    python experiments/analyze_bg.py experiments/runs/bg3-code [more run dirs]
"""
import json
import sys
from pathlib import Path

STEPS = (200, 500, 1000, 3000)


def first(log, key, site, threshold):
    return next((row["step"] for row in log if row[key][site] >= threshold), None)


def main() -> None:
    for root in map(Path, sys.argv[1:]):
        print(f"## {root}")
        print(f"{'run':<44} " + " ".join(f"gap@{s:<5}" for s in STEPS)
              + "  b2 R².8  b3 R².8  R² sites (final)            forecast R² (final)        extra")
        for f in sorted(root.glob("*/*.json")):
            log = json.loads(f.read_text())["log"]
            at = {row["step"]: row for row in log}
            last = log[-1]
            gaps = " ".join(f"{at[s]['gap']:.4f}  " if s in at else "  -     " for s in STEPS)
            fc = " ".join(f"{r:.2f}" for r in last.get("r2_forecast", []))
            extra = "".join(f" {k} {last[k] - last['bayes']:.4f}" for k in ("loss_blind", "loss_teacher") if k in last)
            extra += "".join(f" {k} {last[k]:.3g}" for k in ("live_tiles", "tile_perplexity", "code_entropy") if k in last)
            name = f.parent.name + ("/s" + f.stem[4:6] if f.stem.startswith("seed") else "")
            print(f"{name:<44} {gaps} {str(first(log, 'r2', 2, .8)):>7}  {str(first(log, 'r2', 3, .8)):>7}  "
                  + " ".join(f"{r:.2f}" for r in last["r2"]) + f"   {fc:<26}{extra}")


if __name__ == "__main__":
    main()
