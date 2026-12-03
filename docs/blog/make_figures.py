"""Figures for the blog post: every number is read from experiments/runs (mod 97 grok steps from the published table).

    uv run --with matplotlib python docs/blog/make_figures.py experiments/runs docs/blog/img
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"task": "#444444", "elsa": "#d1495b", "std": "#edae49", "frozen": "#00798c", "good": "#2e8540", "ctrl": "#7a7a7a"}


def load(pattern):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(RUNS / pattern)))]


# 1. mod 97 grok steps under AdamW (published table, two seeds each)
arms = [("task only", 111, 101, C["task"]), ("ELSA attention, lam 1", 35, 37.5, C["elsa"]),
        ("frozen random centroids, attention", 38, 32, C["frozen"]),
        ("ELSA attention + conscience β .1", 84, 129.5, C["elsa"]), ("ELSA MLP, lam 10", 34.5, 24.5, C["elsa"]),
        ("residual PCA pull 1", 91.5, 149, C["ctrl"]), ("residual PCA push 1", 88, 86, C["ctrl"])]
fig, ax = plt.subplots(figsize=(7, 3.2))
for i, (name, a, b, col) in enumerate(arms):
    ax.barh(i, (a + b) / 2, color=col, alpha=0.75)
    ax.plot([a, b], [i, i], "o", color="black", ms=3.5)
ax.axvline(3.7, color=C["good"], ls="--", lw=1)
ax.text(5, len(arms) - 0.4, "UsuiTrack, task only: 3.5k / 3.9k", color=C["good"], fontsize=8)
ax.set_yticks(range(len(arms)), [a[0] for a in arms])
ax.invert_yaxis()
ax.set_xlabel("grok step (thousands); bar = mean, dots = seeds 101 / 102")
ax.set_title("mod 97, AdamW: ELSA groks ~3× faster, and so do centroids that never learn", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(bbox_inches="tight", fname=OUT / "mod97-grok.png")

# 2. mod 97 collapse: block-1 MLP signal count and effective rank over training
groups = {
    "task only": (load("geo2/usui/seed10[12]-usuitrack-none-spectrum-*.json")
                  + load("elsastd1/seed103-usuitrack-none-*.json"), C["task"]),
    "ELSA (l2 rows)": (load("geo2/usui/seed10[12]-usuitrack-mlp-lam0.1-period10-spectrum-*.json")
                       + load("elsastd1/seed103-usuitrack-mlp-lam0.1-period10-spectrum-*.json"), C["elsa"]),
    "ELSA, channels standardized": (load("elsastd1/*elsanormstd*.json"), C["std"]),
}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for label, (runs, col) in groups.items():
    for k, r in enumerate(runs):
        steps = [row["step"] / 1000 for row in r["log"]]
        for ax, key in zip(axes, ["n_signal_corr", "participation_corr"]):
            ax.plot(steps, [row["geometry"]["val"]["blocks.1.mlp"][key] for row in r["log"]], color=col, lw=1.1,
                    alpha=0.85, label=label if k == 0 else None)
            ax.axvline(r["grok_step"] / 1000, color=col, lw=0.5, alpha=0.4)
axes[0].set_ylabel("scale-blind signal count")
axes[1].set_ylabel("effective rank (participation)")
for ax in axes:
    ax.set_xlabel("step (thousands); thin lines = grok steps")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("mod 97, block-1 MLP hidden (UsuiTrack, 3 seeds): signal directions keep rising after grokking "
             "without ELSA, not with it (accuracy 100 % in all)", fontsize=10)
fig.tight_layout()
fig.savefig(bbox_inches="tight", fname=OUT / "mod97-collapse.png")

# 3. toy: test FVU against labelled set size, small and large model
def final(pattern):
    rs = load(pattern)
    return sum(r["log"][-1]["test_fvu"] for r in rs) / len(rs) if rs else None


fresh = 20000 * 512
small = [(8192, final("sf2-screen/seed01-flat-n8192.json")), (32768, final("sf2-screen/seed01-flat-n32768.json")),
         (131072, final("sf2-screen/seed01-flat-n131072.json")), (fresh, final("sf2-screen/seed01-flat-n0.json"))]
large = [(8192, final("sf4-tune/seed0[12]-flat-n8192-lr0.0003-wd3.json")),
         (32768, final("sf4-tune/seed01-flat-n32768-lr0.003-wd0.1.json")),
         (131072, final("sf4-tune/seed01-flat-n131072-lr0.003-wd0.1.json")),
         (fresh, final("sf3-capacity/seed01-flat-n0-d512-hidden2048-blocks8-lr0.003-wd0.1-*.json"))]
ref = json.loads((RUNS / "sf-reference/flat.json").read_text())
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(*zip(*small), "o-", color=C["ctrl"], label="4 blocks × 256 (first baseline)")
ax.plot(*zip(*large), "o-", color=C["task"], label="8 blocks × 512 (tuned)")
ax.axhline(ref["fista_known_D"], color=C["good"], ls="--", lw=1)
ax.text(40000, ref["fista_known_D"] * 1.12, "floor: a predictor that knows the true dictionary", color=C["good"], fontsize=8)
ax.plot([8192], [ref["pipeline_dict_n8192"]], "*", ms=12, color=C["frozen"],
        label="no network: dictionary from the 8192 x, sparse codes, ridge")
ax.plot([8192], [ref["pipeline_dict_n139264"]], "*", ms=12, color=C["good"],
        label="same, dictionary from 8192 + 131k unlabelled x")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([8192, 32768, 131072, fresh], ["8k", "32k", "131k", "fresh\n(10M draws)"])
ax.set_xlabel("labelled training rows")
ax.set_ylabel("test FVU (log)")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.set_ylim(0.006, 1.6)
ax.set_title("Sparse-feature toy: the network finds the decoder only with ~131k labels", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(bbox_inches="tight", fname=OUT / "toy-ncurve.png")

# 4. toy screen: final test FVU per arm (8x512, N 8192, flat)
names = {
    "": "task only", "-dropout0.3": "dropout .3 (best capacity control)",
    "-elsalam0.01": "ELSA (1-sparse, l2 rows)",
    "-sparselam0.003-sparsenormstd-topk1": "1-sparse pull, standardized",
    "-sparselam0.003-sparsenormstd": "k-sparse pull (top-8), standardized",
    "-sparselam0.01": "k-sparse pull (top-8), l2 rows",
    "-repaoracle-repalam0.1": "REPA to true latents, labelled rows",
    "-unlabeledsize131072-repadict-repalam0.1-dictsteps0": "REPA to random dictionary + 131k unlabelled",
    "-unlabeledsize131072-repadict-repalam0.1": "REPA to learned dictionary + 131k unlabelled",
}
rows = []
for suffix, label in names.items():
    vals = [r["log"][-1]["test_fvu"] for r in load(f"sf5-screen/seed0[12]-flat-n8192{suffix}.json")]
    if vals:
        rows.append((label, vals))
task = next(v for l, v in rows if l == "task only")
ctrl = min(sum(v) / len(v) for l, v in rows if l.startswith("dropout"))
fig, ax = plt.subplots(figsize=(7, 0.26 * len(rows) + 1.2))
for i, (label, vals) in enumerate(rows):
    m = sum(vals) / len(vals)
    col = C["good"] if m < ctrl - 0.01 else C["elsa"] if m > sum(task) / len(task) + 0.01 else C["ctrl"]
    ax.barh(i, min(m, 1.05), color=col, alpha=0.75)
    ax.plot([min(v, 1.05) for v in vals], [i] * len(vals), "o", color="black", ms=3)
ax.axvline(sum(task) / len(task), color=C["task"], lw=1, ls="--")
ax.axvline(ctrl, color=C["frozen"], lw=1, ls=":")
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0.3, 1.08)
ax.set_xlabel("final test FVU (dots = seeds; dashed = task only, dotted = best dropout)")
ax.set_title("Toy, label-starved screen: 8192 labels, AdamW", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(bbox_inches="tight", fname=OUT / "toy-screen.png")

print("written", sorted(p.name for p in OUT.iterdir()))
