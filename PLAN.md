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

**`geo2`** (started 2026-12-02 23:50, `experiments/runs/geo2/`, code `cbfc80a`): corrected counts, 15k steps
past grok (UsuiTrack) and 60k (AdamW task only): task only, ELSA MLP β 0 / .1, the minor regime `lam = 0.01` at
`P = 10` and `P = 1`, ELSA attention β .1, PCA pull .1, PCA push 1.

**`geo1`** (started 2026-12-02 22:45, `experiments/runs/geo1/`, code snapshot `d9735de` in `src/`, branch `lab`).
Every arm logs spectra at every eval (`--spectrum`): covariance eigenvalues of the "=" rows at each site (attention
row, `Wo` input, MLP hidden, residual = block output), train and validation, against a column-shuffled null edge;
squared singular values of every weight against an entry-shuffled null; for ELSA banks, within/between-cluster
spread and the signal count of `z − c` (nuance the archetypes do not carry). 86 runs:
- G0 reference, task only: UsuiTrack seeds 101–104; AdamW seeds 101/102 (the slow-grokking window, where outliers
  should be seen leaving the bulk and, per the transient BBP picture, falling back).
- G1 conscience (UsuiTrack, ELSA `P = 10`, `lam = 0.1`, probe on): β ∈ {0, .01, .03, .1, .3} × revival {none,
  split} × sites {MLP, attention}. Question: continuous revival inside the cap; is `cost_axis_split` redundant?
- G2 residual PCA (UsuiTrack, no ELSA): pull ∈ {.1, 1, 10} alone, push ∈ {.1, 1, 10} alone, both at .1 and 1.
- G3 schedule direction (UsuiTrack MLP, β ∈ {0, .03}): (A) `--ease-out 1500` against (B) `--onset 1500`.
- G4 AdamW: ELSA MLP `lam` 10 with β ∈ {0, .03, .1}; attention `lam` 1 with β ∈ {0, .1}; residual PCA pull 1,
  push 1, both.

## Handover inventory (`docs/handover-2026-12-02.md`)

Everything the handover raised, and where it stands. Nothing leaves this list without a result or a decision.

| item | status |
|---|---|
| Conscience assignment (agreed direction 1) | built (`ElsaBank(conscience=β)`, reference + Triton, tests); `geo1` G1, G4 |
| Residual PCA pull/push (agreed direction 2) | built in the harness (`geometry.ResidualPCA`); `geo1` G2, G4 |
| Signal count above a shuffled null (activations) | built (`geometry.activation_spectrum`); all `geo1` arms |
| Weight spectrum over training, outliers emerging and reabsorbed (transient BBP) | built (`geometry.weight_spectrum`); all `geo1` arms |
| Readings: count up / count flat while stable rank falls (squeezing noise) / both fall (eating signal) | to read from `geo1` |
| Schedule direction (A) early-hard-ease-out vs (B) late onset | `geo1` G3 |
| Within-cluster collapse (level 1) vs population collapse (level 2) | measured: `nuance` (within, between, `z − c` spectrum) and dead / effective K |
| Is ~half the centroids dead acceptable? | open; G1 separates starvation from genuine archetype count |
| Does `cost_axis_split` stay alongside conscience? | answered (`geo1` G1): redundant; conscience alone revives, adding the split changes nothing |
| λ keyed to the spectrum instead of the step | open, after `geo1` |
| Other push candidates: shell hinge, centre-of-mass pull, entropy pair, Sinkhorn, LVQ2 margin | not agreed, not built |
| Uniform centroid repulsion (`push`) | built and measured: fails (`push1`) |
| nanodit: lower λ at equal K (mid/low-t damage), meta pre/post renorm, massive-activation channels | nanodit only, after mod 97 |
| SubTrack++: genuinely full-rank updates? | reading |

## Next

1. Read `geo1`: outlier dynamics around grokking (task only, both optimizers), then what conscience, PCA and the
   schedule do to them. Pick the configuration to carry to nanodit.
2. The maintainer's follow-up idea after the push experiment (not yet described).
3. Pick the mod 97 headline config, then run 8 seeds (1–8) at the paper's eval cadence (1000).
4. Moment-share measurement on LFM3 and on nanodit; the target is ELSA at about 10 % of the moment.
5. nanodit retry (`../tiny-dit` PLAN I2): `P = 10`, `lam = 0.1`, with what `geo1` supports.
6. LFM3 compressibility via the ComfyUI quant layouts (needs reruns that save weights).
7. Reading: usuitrack "core lanes" topic; SubTrack++.
8. A low-rank UsuiTrack test needs a wider model or another rank rule (`rank_fraction` 0.1 is full rank at d = 128).

## Open questions

- Can the task gradient alone structure a "solar system" (tight local clusters around spread-out centroids), or
  does that need a force of its own?
- Tight centroids that could merge: do they need a merge rule?
- Does this toy need feature condensing at all, or are Muon-like steps, stochastic rounding and bounded weights
  enough?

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

### `geo1` (running; interim, 2026-12-02 23:50)

**Measurement validated, then corrected.** On planted data the column-shuffle null recovers 5/5 and 20/20
directions (±1 false positive on pure noise; sub-BBP signals are missed, as they should be). But it keeps channel
variance, so a few massive channels inflate its edge: with 3 channels at 30× scale it finds 0 of 8 planted
directions; on standardized channels it finds 8. Likewise the entry-shuffle weight null reads 8 unstructured
high-norm rows as 8 outliers; a within-row null reads 0. `geo1` logs only the old counts, so its MLP-site counts
under ELSA and its weight-outlier counts are suspect; `geo2` (code `cbfc80a`) logs both.

**Task only, UsuiTrack (4 seeds, grok 3.3–3.9k).** Memorization by step 300–400; then the block-0 MLP
representation at "=" compresses (signal 37 → 8–12, stable rank 25 → 14) while validation accuracy climbs, and
weight outliers leave the bulk only from about step 1600, first block-0 `Wv`, then `ffn.input`, then block-1
`Wo`/`Wv`, still rising at grok. The task condenses its own representation; grokking coincides with weight
outliers forming. The runs stop at grok, so reabsorption is not visible (`geo2` trains 15k steps past it).

**Task only, AdamW (paper protocol, grok 111k / 101k).** Weight outliers form early (by 5–17k) and hold;
block-0 `Wv` creeps 1 → 11 outliers before grok. Activation counts at the MLP read 1 most of the time, the
massive-channel artifact above.

**ELSA at the MLP site inflates a few hidden units.** Under ELSA (`P = 10`, `lam = 0.1`, any β) the "=" MLP hidden
covariance has eigenvalues 46, 33, 17, … against task-only 5, 3, 3, …, with the null edge at 32–51 against 3–4:
a few channels carry 10–40× the variance. Likely cause: ELSA's loss is scale-invariant in the row (`center_l2`), and
tangent gradient steps on a scale-invariant loss grow the norm. So ELSA creates massive-activation channels at the
site it taps, the risk the handover flagged for nanodit. Grokking is unaffected here. To confirm with `geo2`'s
standardized counts and `chan_max_share`.

**Conscience revives the population inside the cap** (G1, UsuiTrack, `P = 10`, `lam = 0.1`; final eval):

| site | revival | β | grok | dead | eff. K | within | between |
|---|---|---|---|---|---|---|---|
| attention | none | 0 | 3.6k / 4.2k | .44 / .41 | 10 / 13 | .06 / .06 | .30 / .29 |
| attention | none | .03 | 3.6k / 4.5k | .05 / .11 | 16 / 19 | .04 / .05 | .16 / .17 |
| attention | none | .1 | 3.5k / 4.3k | 0 / 0 | 19 / 22 | .05 / .06 | .11 / .12 |
| attention | split | 0 | 3.7k / 4.1k | .02 / 0 | 17 / 19 | .04 / .05 | .12 / .14 |
| MLP | none | 0 | 3.9k / 4.1k | .32 / .25 | 11 / 13 | .11 / .13 | .17 / .17 |
| MLP | none | .03 | 3.7k / 4.6k | 0 / .05 | 20 / 20 | .17 / .10 | .23 / .11 |
| MLP | none | .1 | 4.1k / 4.3k | 0 / 0 | 21 / 21 | .13 / .15 | .12 / .14 |
| MLP | split | 0 | 4.1k / 4.8k | 0 / 0 | 18 / 18 | .13 / .09 | .15 / .09 |

`within` is mean 1 − cos of a validation row to its centroid; `between` is mean 1 − cos from each used centroid to
its nearest used neighbour. Conscience at β ≥ 0.1 (attention) or 0.03 (MLP) does what `cost_axis_split` does (no
dead centroids, effective K 19–22) without a split rule, and adding it on top of the split changes nothing:
**`cost_axis_split` is redundant given conscience.** The revived centroids tile one continuous cap (within ≈ half of
between): the rows form a continuum, not separated solar systems, so "centroids that could merge" is the Voronoi
tiling of a continuum, not duplicated clusters. Grokking is neutral throughout.

**Residual PCA pull ratchets** (G2, interim): pull ≥ 1 collapses block 0's residual at "=" to one direction
(stable rank 1.0), grok 2.6–3.2k; pull 0.1 leaves 7–11 signal directions (task only 15–20), grok 2.9k / 4.2k.
Squeezing the bulk moves the null edge, the signal subspace shrinks, the bulk grows: the handover's "needs an
untouched margin below the edge", observed. Note the "=" residual of block 0 can afford it here, because block 1
reads the operands from the other positions.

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

### `push1`, AdamW arms (2026-12-02)

Paper protocol, `P = 1`, seeds 101 / 102. Grok step; final `mean_cos`, effective K, dead, per-bank nn_cos.

| site, lam | push | grok | mean_cos | eff. K | dead | nn_cos |
|---|---|---|---|---|---|---|
| attention 1 | 0 (earlier) | 35k / 37.5k | | | | |
| attention 1 | 0.1 | 35.5k / 59.5k | .991 / .997 | 3.6 / 4.7 | .78 / .77 | .24, .10 / .23, .20 |
| attention 1 | 0.5 | 34k / 35k | .999 / .997 | 3.5 / 4.7 | .80 / .77 | .23, .00 / .24, .11 |
| MLP 10 | 0 (earlier) | 34.5k / 24.5k | | | | |
| MLP 10 | 0.1 | 37.5k / none (val 0.8 % at 150k) | .999 / 1.0 | 9.2 / 2.0 | .61 / .94 | .37, .10 / .01, .00 |
| MLP 10 | 0.5 | none (val 38.9 % at 150k) / 36k | .999 / .999 | 3.2 / 1.8 | .75 / .87 | .17, .00 / .03, .00 |

The rows stay collapsed onto 2–9 centroids; push only spreads the dead ones over the sphere, and at the MLP site two
of four arms never grok. Confirms the UsuiTrack reading: a geometric repulsion does not act where the data is, and
here it harms.

### Related

- `../cut-harmax` branch `harmax-rewrite` (`ca7365d`, pushed 2026-12-02): harmonic loss (Baek et al., arXiv
  2502.01628) as a cut-style Triton kernel, correct sign, exponent n on the unsquared distance. Harmonic loss is the
  same idea on the outside (labelled prototypes, pull plus a push from the softmax denominator); ELSA is pull only,
  inside.
- `../tiny-dit` `docs/log/2026-12-01-elsa-writers-first-arm.md`: first nanodit arm collapsed (`mean_cos` 0.97).
