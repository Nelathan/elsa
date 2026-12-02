"""Read `--spectrum` runs of `grok_mod97.py`: arms averaged over seeds, at landmarks of each run's own timeline.

Landmarks per run: `fit` (first eval with train accuracy >= 99 %), `half` (first val accuracy >= 50 %), `grok`
(val >= 99 %), `end` (last eval). Usage:

    python experiments/analyze_geo.py RUN_DIR [RUN_DIR ...] [--series NAME_SUBSTRING]

Prints one table per measured quantity, arms as rows and landmarks as columns; `--series` prints the full timeline of
the matching runs instead.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

SITES = ("attention", "attn_writer_in", "mlp", "residual")
WEIGHTS = ("Wq", "Wk", "Wv", "Wo", "ffn.input", "ffn.output")


def load(dirs: list[Path]) -> list[dict]:
    runs = []
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text())
            r["arm"] = re.sub(r"^seed\d+-", "", r["name"])
            r["group"] = d.name
            runs.append(r)
    return runs


def landmarks(log: list[dict]) -> dict[str, int]:
    """Index into `log` of each landmark (first eval reaching it, else the last eval)."""
    def first(pred):
        return next((i for i, row in enumerate(log) if pred(row)), None)

    out = {"fit": first(lambda r: r["train_acc"] >= 99.0), "half": first(lambda r: r["val_acc"] >= 50.0),
           "grok": first(lambda r: r["val_acc"] >= 99.0), "end": len(log) - 1}
    return {k: v for k, v in out.items() if v is not None}


def quantities(row: dict) -> dict[str, float]:
    """Flat scalar view of one eval row's geometry."""
    g = row.get("geometry")
    if g is None:
        return {}
    q = {}
    for split in ("train", "val"):
        for name, s in g[split].items():
            site = name.split(".", 2)[2]
            block = name.split(".")[1]
            q[f"{split}.{site}.b{block}.n_signal"] = s["n_signal"]
            q[f"{split}.{site}.b{block}.stable_rank"] = s["stable_rank"]
            q[f"{split}.{site}.b{block}.participation"] = s["participation"]
            q[f"{split}.{site}.b{block}.signal_var"] = s["signal_var"]
            for k in ("n_signal_corr", "chan_max_share", "total"):
                if k in s:
                    q[f"{split}.{site}.b{block}.{k}"] = s[k]
        for name, n in g.get(f"{split}_nuance", {}).items():
            block = name.split(".")[1]
            q[f"{split}.nuance.b{block}.within"] = n["within"]
            q[f"{split}.nuance.b{block}.between"] = n["between"]
            q[f"{split}.nuance.b{block}.used"] = n["used"]
            q[f"{split}.nuance.b{block}.n_signal"] = n["nuance"]["n_signal"]
    for name, s in g["weights"].items():
        q[f"w.{name}.n_signal"] = s["n_signal"]
        q[f"w.{name}.stable_rank"] = s["stable_rank"]
        q[f"w.{name}.top_over_edge"] = s["top"][0] / s["edge"] if s["edge"] > 0 else 0.0
        if "n_signal_rows" in s:
            q[f"w.{name}.n_signal_rows"] = s["n_signal_rows"]
    if "elsa" in row:
        for k in ("mean_cos", "effective_k", "dead_frac"):
            q[f"elsa.{k}"] = row["elsa"][k]
    return q


def arm_table(runs: list[dict]) -> dict[str, dict]:
    """Per arm: grok steps, and each quantity's seed mean at each landmark."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_arm[(r["group"], r["arm"])].append(r)
    out = {}
    for key, rs in sorted(by_arm.items()):
        cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        steps: dict[str, list[int]] = defaultdict(list)
        for r in rs:
            for lm, i in landmarks(r["log"]).items():
                steps[lm].append(r["log"][i]["step"])
                for q, v in quantities(r["log"][i]).items():
                    cells[q][lm].append(v)
        out[key] = dict(n=len(rs), grok=[r["grok_step"] for r in rs], steps=steps,
                        cells={q: {lm: mean(v) for lm, v in d.items()} for q, d in cells.items()})
    return out


def print_tables(table: dict, pattern: str) -> None:
    keys = sorted({q for a in table.values() for q in a["cells"] if re.search(pattern, q)})
    for q in keys:
        print(f"\n## {q}   (seed mean at fit / half / grok / end)")
        for (group, arm), a in table.items():
            c = a["cells"].get(q)
            if not c:
                continue
            vals = " ".join(f"{c[lm]:8.3g}" if lm in c else "       -" for lm in ("fit", "half", "grok", "end"))
            print(f"{group:4s} {arm[:70]:70s} {vals}")


def print_summary(table: dict) -> None:
    print("## arms: grok steps per seed; landmark steps (seed mean)")
    for (group, arm), a in table.items():
        lm = " ".join(f"{k}={mean(v):.0f}" for k, v in a["steps"].items())
        print(f"{group:4s} {arm[:70]:70s} grok={a['grok']}  {lm}")


def print_series(runs: list[dict], needle: str, pattern: str) -> None:
    for r in runs:
        if needle not in r["name"]:
            continue
        print(f"\n# {r['group']}/{r['name']}  grok={r['grok_step']}")
        keys = None
        for row in r["log"]:
            q = quantities(row)
            keys = keys or sorted(k for k in q if re.search(pattern, k))
            vals = " ".join(f"{q.get(k, float('nan')):6.3g}" for k in keys)
            print(f"{row['step']:7d} tr={row['train_acc']:5.1f} va={row['val_acc']:5.1f} {vals}")
        print("columns:", " ".join(keys or []))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--pattern", default=r"n_signal|participation|elsa\.|nuance", help="regex over quantity names")
    p.add_argument("--series", help="print full timelines of runs whose name contains this")
    a = p.parse_args()
    runs = load(a.dirs)
    if a.series:
        print_series(runs, a.series, a.pattern)
        return
    table = arm_table(runs)
    print_summary(table)
    print_tables(table, a.pattern)


if __name__ == "__main__":
    main()
