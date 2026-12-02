# ELSA research plan

What is running, what is next, and what each finished experiment found. Run outputs live in
`experiments/runs/<name>/` (gitignored, with the `jobs.txt` that produced them); the numbers that decide something are
copied here. Everything before `push1` ran in `/tmp`, which was wiped on 2026-12-02: those tables are the only record.

## Goal

Understand what ELSA does to the geometry at writer inputs, and find the balance of forces under which it is a
minor regularizer (about 10 % of the drive) that condenses features into archetypes without crushing their
nuance or starving the population: a galaxy of solar systems, not black holes. The target is real models
(nanodit, LFM3). mod 97 is a cheap microscope, not the scoreboard: grok step and loss only say "no harm"; the
evidence is geometric (signal directions above a shuffled null, effective K, dead fraction, within-cluster spread,
centroid separation), compared against task-only training. A tiny toy may need no condensing at all (Muon-like
steps, stochastic rounding and bounded weights may be enough); that is a finding, not a failure.

## Now

**`push1`: does a repulsion between centroids stop the collapse?** (started 2026-12-02, `experiments/runs/push1/`)
Every ELSA arm so far ends at `mean_cos` 0.995–1.0: the tapped rows fall into 2–5 centroids (black holes), whatever
`lam`. `ElsaBank(push=γ)` adds a log-energy repulsion between a bank's centroids to the polar update (`SPEC.md` §2).
Arms, seeds 101/102, eval every 100 (UsuiTrack) or 500 (AdamW):
- UsuiTrack lr 1e-2 full rank, ELSA `P = 10`, `lam = 0.1`, sites attention and MLP, `push` ∈ {0, 0.1, 0.5} ×
  revival ∈ {none, cost_axis_split}, with the moment probe. Expectation: push keeps split halves apart, so revival
  starts to work.
- AdamW (paper protocol), `P = 1`, attention `lam = 1` and MLP `lam = 10` (the best so far), `push` ∈ {0.1, 0.5}.
- UsuiTrack task-only at `rank_fraction = 0.1` (nanodit's mode) against full rank.

Read: grok step, `mean_cos`, `effective_k`, `dead_frac`, and the new `spread` (closest centroid pair, mean
nearest-neighbour cosine per bank).

Status: UsuiTrack arms done (Results, `push1`); the 8 AdamW arms are still running. Sonnet reviewed the uncommitted
change set (2026-12-02): push math, sign and test verified; open before any commit: the `_PUSH_EPS` comment and
SPEC's "fresh split driven apart" are wrong (the force vanishes at d = 0), SPEC's "empty clusters hold steady" no
longer holds with push, run names omit lr/alpha/wd (grids at different lr overwrite each other),
`pyproject.toml` `default-groups` makes `uv sync` need `../usuitrack`.

## Next

1. The maintainer's follow-up idea after the push experiment (not yet described). The candidate already on file
   is the conscience assignment (DeSieno 1988; `~/Downloads/HANDOVER.md`, Session 2, "agreed direction 1"):
   assign by `argmax_j(sim_j − β·log usage_j)` with a per-bank usage EMA. That pushes in assignment space, inside
   the rows' cap, where `push1` shows a geometric repulsion fails.
2. Pick the mod 97 headline config, then run 8 seeds (1–8) at the paper's eval cadence (1000).
3. Moment-share measurement on LFM3 and on nanodit; the target is ELSA at about 10 % of the moment, a minor
   regularizer.
4. nanodit retry (`../tiny-dit` PLAN I2): `P = 10`, `lam = 0.1`, with push if `push1` supports it.
5. LFM3 compressibility via the ComfyUI quant layouts (needs reruns that save weights).
6. Reading: usuitrack "core lanes" topic.

## Open questions

- Can the task gradient alone structure a "solar system" (tight local clusters around spread-out centroids), or
  does that need a force of its own?
- Tight centroids that could merge: does push alone fix them, or do they need a merge rule?

## Results

### mod 97 harness (`experiments/grok_mod97.py`)

Paper: Sheppard et al., arXiv 2611.11862, code `fl97inc/are-ufos-real` `e1ee009` (cloned to
`experiments/third_party/`). x/y mod 97, 2 layers, d = 128, AdamW lr 1e-3 β (0.9, 0.98), wd 0.03, batch 512,
grok = first eval with val acc ≥ 99 %. Comparison medians at wd 0.03: weight decay only 99k; UFO 13.5k (attention),
32k (MLP); ANNA 16k (attention), 37.5k (MLP).

**Harness reproduces the paper.** Weight decay only, seeds 1–8: median 109k (paper 99k, ANNA's rerun 104.5k); all
8 grok. Seed 1 matches the paper's loop at steps 1000–3000 to the printed digits.

**UsuiTrack (task only) is fast.** nanodit's setup: `step_rule="fixed"`, no weight decay, norm ceiling
`sqrt(fan_out)`, full rank. Seeds 101 / 102: lr 3e-3 15.8k / 16.2k; 1e-2 3.5k / 3.9k; 3e-2 1.2k / 2.5k; 1e-1 no grok
by 30k. Full rank is not usuitrack's normal mode; `push1` measures `rank_fraction = 0.1`. (An earlier grid used the
trust rule with weight decay 0.33; that decayed `Wo` and `ffn.input` to zero and is void.)

**ELSA under AdamW** (`P = 1`, K = 32, revival none, alpha 0.05, seeds 101 / 102; task only 111k / 101k):

| site \ lam | 0.1 | 0.3 | 1 | 3 | 10 | 30 |
|---|---|---|---|---|---|---|
| attention | 62.5k / 50.5k | 50k / 43.5k | 35k / 37.5k | 32.5k / 36k | 62.5k / 72k | 58.5k / 140.5k |
| MLP | 68.5k / 63k | 79.5k / 78.5k | 55k / 60k | 48k / 56k | 34.5k / 24.5k | none / none |

**ELSA under UsuiTrack** (lr 1e-2 fixed rule, `P = 1`, seeds 101 / 102; task only 3.5k / 3.9k): neutral at the MLP
site, 20–60 % slower at the attention site.

| site \ lam | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|
| attention | 6.1k / 4.9k | 5.6k / 5.2k | 5.6k / 4.3k | 5.9k / 5.4k |
| MLP | 3.7k / 4.8k | 4.6k / 4.4k | 4.4k / 4.2k | 3.9k / 3.8k |

**Collapse is total in every arm**: final `mean_cos` 0.995–1.0, `effective_k` 1.4–8 (AdamW), 6–19 (UsuiTrack).

**Moment probe** (UsuiTrack MLP site, `lam = 1`, seed 101, steps 500–1000): ELSA's gradient is 0.1–1.6× the task's
per matrix; the moment raises its share 1.3–3.6× (typically 2×; ceiling √((1+β)/(1−β)) = 4.4× at β = 0.9), because
ELSA's gradient is coherent across steps and the task's is not; its drive share is 5–25 %, up to 0.8 on block 1
head 2 `Wq`/`Wk`. `lam` 0.01 at `P = 1` or 0.1 at `P = 10` is the range that keeps it a minor force.

### `push1`, UsuiTrack arms (2026-12-02)

UsuiTrack lr 1e-2 full rank, ELSA `P = 10`, `lam = 0.1`, K = 32, seeds 101 / 102, final eval (= grok step). Columns:
grok step, `mean_cos` (row to its centroid), `effective_k`, `dead_frac`, `nn_cos` (mean nearest-neighbour cosine
between centroids, averaged over the two banks).

| site | push | revival | grok | mean_cos | eff. K | dead | nn_cos |
|---|---|---|---|---|---|---|---|
| attention | 0 | none | 3.6k / 4.2k | .94 / .94 | 10 / 13 | .44 / .41 | .63 / .64 |
| attention | 0.1 | none | 3.8k / 4.2k | .94 / .92 | 10 / 11 | .52 / .55 | .50 / .50 |
| attention | 0.5 | none | 3.7k / 4.1k | .93 / .92 | 8 / 11 | .58 / .55 | .35 / .38 |
| attention | 0 | split | 3.7k / 4.1k | .96 / .96 | 17 / 19 | .02 / 0 | .88 / .86 |
| attention | 0.1 | split | 3.4k / 3.7k | .96 / .95 | 18 / 20 | 0 / 0 | .87 / .86 |
| attention | 0.5 | split | 3.6k / 4.1k | .95 / .95 | 18 / 20 | 0 / 0 | .86 / .85 |
| MLP | 0 | none | 4.1k / 3.9k | .85 / .88 | 13 / 11 | .25 / .32 | .68 / .68 |
| MLP | 0.1 | none | 4.1k / 4.4k | .86 / .88 | 14 / 11 | .28 / .35 | .68 / .66 |
| MLP | 0.5 | none | 3.9k / 4.4k | .82 / .88 | 13 / 8 | .32 / .50 | .57 / .48 |
| MLP | 0 | split | 4.1k / 4.8k | .85 / .89 | 18 / 18 | 0 / 0 | .85 / .91 |
| MLP | 0.1 | split | 3.8k / 4.6k | .79 / .89 | 19 / 18 | .02 / .01 | .81 / .90 |
| MLP | 0.5 | split | 4.2k / 4.6k | .85 / .88 | 18 / 18 | .01 / .02 | .80 / .86 |

Task only: 3.5k / 3.9k. Findings:
- **`P = 10`, `lam = 0.1` ends the total collapse.** `mean_cos` .94 (attention) and .85–.89 (MLP), against
  .995–1.0 at `P = 1`; grokking is neutral (3.4k–4.8k). The moment probe's median drive share is .10–.20.
- **Revival works at this strength**: `cost_axis_split` takes dead from .25–.44 to 0 and effective K from 10–13
  to 17–20. The revived centroids crowd: nearest-neighbour cosine .85–.91. That is the "three centroids that could
  be one" picture.
- **Uniform repulsion is the wrong push.** Without revival, push spreads the centroids (nn_cos .64 → .36 at γ = 0.5)
  but kills more of them (attention dead .44 → .57): the rows sit in a narrow cap, and repulsion shoves centroids
  out of it, where they get no mass and only the push acts on them. With revival, γ ≤ 0.5 changes nothing
  measurable; the split halves stay at nn_cos .86. Push does not affect grokking either way. Part of why: the
  softened force d/(d² + ε) vanishes at d = 0 and peaks (5) at d = 0.1; a fresh split at d ≈ 2e-3 feels only
  about 0.2 γ. Dead centroids have no mass, so push alone moves them, out of the cap.
- **`rank_fraction = 0.1` is void here** (3.5k / 3.9k, identical to full rank): usuitrack rounds the rank to
  multiples of 32 and takes the full space once 4 × rank reaches the shorter side, so every matrix at d = 128 runs
  full rank. A low-rank test needs a wider model or a different rank rule.

### Related

- `../cut-harmax` branch `harmax-rewrite` (`ca7365d`, pushed 2026-12-02): harmonic loss (Baek et al., arXiv
  2502.01628) as a cut-style Triton kernel, correct sign, exponent n on the unsquared distance. Harmonic loss is the
  same idea on the outside (labelled prototypes, pull plus a push from the softmax denominator); ELSA is pull only,
  inside.
- `../tiny-dit` `docs/log/2026-12-01-elsa-writers-first-arm.md`: first nanodit arm collapsed (`mean_cos` 0.97).
