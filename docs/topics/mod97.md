# mod 97 microscope (closed 2026-12-03)

ELSA at writer inputs on the grokking task of Sheppard et al. (2611.11862): what the hard pull does to the geometry
under AdamW and UsuiTrack. The condensed write-up is `RESULTS.md` on branch `publish`; this file keeps the run
records. Everything before `push1` ran in `/tmp`, which was wiped on 2026-12-02: those tables are the only record.

## Goal of this phase (2026-12-02)

Understand what ELSA does to the geometry at writer inputs, and find the balance of forces under which it is a
minor regularizer (about 10 % of the drive) that condenses features into archetypes without crushing their
nuance or starving the population: a galaxy of solar systems, not black holes. The target is real models
(nanodit, LFM3). mod 97 is a cheap microscope, not the scoreboard: grok step and loss only say "no harm"; the
evidence is geometric (signal directions above a shuffled null, effective K, dead fraction, within-cluster spread,
centroid separation), compared against task-only training. A tiny toy may need no condensing at all (Muon-like
steps, stochastic rounding and bounded weights may be enough); that is a finding, not a failure.

## Last runs

**Running (2026-12-03 afternoon).**
- `frozen1`: AdamW, ELSA attention `lam` 1 and MLP `lam` 10, `--freeze-centroids`, seeds 101 / 102. Same force,
  random centroids that never learn: if it still groks ~3× faster, the speedup is dynamics, not archetypes.
- `frozen1` attention done: frozen random centroids grok at 38k / 32k (learned 35k / 37.5k, task only 111k / 101k).
  The AdamW speedup does not need learned archetypes. MLP `lam` 10 seed 101: no grok, train acc 4 % at 150k,
  `mean_cos` .96, effective K 1.1: a frozen centroid keeps the pull large and overwhelms the task, so the MLP
  control is confounded (not the same force). Seed 102 the same (train 0 %, effective K 1.1).
- `elsastd1` (replaces `dict1`, which the review showed is a weaker pull than ELSA's exactly where the shortcut pays:
  the LS gain weights the tangent pull by s, ELSA by 1): the real library with `--elsa-norm std`, i.e.
  `tap(row / sigma) * sigma` with sigma the running channel std (floor 1e-2 of the mean variance, no gradient);
  verified identity forward, task gradient unchanged at lam 0, ELSA gradient = standardized-row gradient / sigma.
  Same flags as `geo2`'s MLP arm (UsuiTrack, `lam` .1, P 10, 15k past grok), seeds 101–103, plus l2 and task only
  for seed 103. Falsifier for the 1-sparse story: channel gone but block-1 scale-blind count still collapses.
- Review round 2 applied to the toy: pulls from step 0 (the reviewed onset 1000 came after memorization at ~600),
  `reg_grad_ratio` logged; std floor relative, whitening shrunk by 0.1 · mean variance; feature directions by
  ridge on all latents (co-active family members no longer leak in); `--repa truedict` (codes with the true D:
  right prior, inferred from x); dict fitting on its own generator. To judge `std` use rank, latent R² and
  signal counts, not only `chan_max_share` (a rank-1 all-channels-correlated shortcut stays open under std).

**`elsastd1` result: the row space moves the collapse, it does not prevent it** (mod 97, UsuiTrack MLP site, `lam`
.1, P 10, 15k past grok; validation rows at "="; `cms` b0 MLP end, `nc` = scale-blind count, `pr` = participation
of the correlation spectrum, b1 MLP):

| arm | seeds | grok | `cms` b0 end | `nc` b1 grok → end | `nc` b0 end | `pr` b1 end |
|---|---|---|---|---|---|---|
| task only | 101 / 102 / 103 | 4.0k / 4.2k / 3.8k | .02 / .02 / .02 | 48→79 / 51→70 / 53→63 | 35 / 30 / 36 | 62 / 57 / 66 |
| ELSA l2 | 101 / 102 / 103 | 4.4k / 4.8k / 5.4k | .36 / .32 / .26 | 44→9 / 52→6 / 47→4 | 23 / 27 / 20 | 26 / 18 / 53 |
| ELSA std | 101 / 102 / 103 | 3.8k / 4.6k / 5.6k | .09 / .04 / .02 | 36→9 / 18→3 / 17→4 | 3 / 9 / 10 | 6.9 / 3.7 / 6.0 |

Standardized channels remove the massive channel and the representation collapses anyway, at both blocks and
harder in rank (b1 participation 4–7 against 18–53 under l2 and 57–66 task only). The falsifier the review named
fired: the channel was only the cheapest route; the hard pull to one centroid flattens the representation whatever
the row space. The 1-sparse explanation survives, the row-space fix does not rescue ELSA's hard pull. (The toy
smoke readings below judged `std` by `chan_max_share` alone, which this shows is the wrong readout.)

**Stall and rerun (2026-12-03 06:53).** `ea8abfc` moved the decompositions to float64 on the CPU; every job started
after it ran a full-width BLAS pool, and 10 parallel jobs on 16 cores thrashed (load 87; a 512² `eigvalsh` took
> 15 s instead of 66 ms single-threaded). No such job finished between 00:31 and 06:46. All were killed and the
unfinished jobs requeued (`jobs-rerun.txt` in each run dir) with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, which every
parallel grid launch needs from now on. Rerun: `geo1` 14 (all of G4, including the 3 ELSA arms that hit the CUDA
`eigh` failure), `geo2` 13; 13 jobs at once.

**`geo2`** (started 2026-12-02 23:50, `experiments/runs/geo2/`, code `cbfc80a` + `ea8abfc`'s `geometry.py`):
corrected counts, 15k steps past grok (UsuiTrack) and 60k (AdamW task only): task only, ELSA MLP β 0 / .1, the minor
regime `lam = 0.01` at `P = 10` and `P = 1`, ELSA attention β .1, PCA pull .1, PCA push 1. Done: task only (UsuiTrack
101 / 102, AdamW 101), ELSA MLP β 0 / .1 both seeds, `lam` .01 P 10 seed 101, `lam` .01 P 1 seed 102. The other 8
hit CUDA OOM at 13 parallel jobs (11.6 GB card, ~0.9 GB each) and are rerunning at 4 (`jobs-rerun2.txt`).

**`geo1`** (started 2026-12-02 22:45, `experiments/runs/geo1/`, code snapshot `d9735de` in `src/`, branch `lab`;
complete 2026-12-03 08:30).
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

## Open from this phase (superseded by the belief-geometry direction)

1. Finish `geo2` (attention β .1 and PCA past grok, two `lam` .01 seeds) and `geo1` G4 (AdamW). Answered already:
   neither conscience nor `lam` .01 avoids the MLP-site channel; ease-out does. Open: does the attention site stay
   clean past grok? Then pick what to carry to nanodit (candidates: attention site only, or MLP with ease-out).
2. The maintainer's follow-up idea after the push experiment (not yet described).
3. Pick the mod 97 headline config, then run 8 seeds (1–8) at the paper's eval cadence (1000).
4. Moment-share measurement on LFM3 and on nanodit; the target is ELSA at about 10 % of the moment.
5. nanodit retry (`../tiny-dit` PLAN I2): `P = 10`, `lam = 0.1`, with what `geo1` supports.
6. LFM3 compressibility via the ComfyUI quant layouts (needs reruns that save weights).
7. Reading: usuitrack "core lanes" topic; SubTrack++.
8. A low-rank UsuiTrack test needs a wider model or another rank rule (`rank_fraction` 0.1 is full rank at d = 128).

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

### `geo2` (complete 2026-12-03 08:05; `lam` 0 observer controls running)

**No transient BBP reabsorption on mod 97.** Under UsuiTrack (seeds 101 / 102, grok 4.0k / 4.2k, 15k steps past
it) attention `Wv`/`Wo` outliers rise through grok and hold (block 0 `Wv` 14–18, `Wo` 10–15, block 1 `Wo`/`Wv` 8–13
at 19k); the one dip, block 0 `Wo` in seed 102 (3 → 1 for 5.6–6.6k, then 11–15), is two evals long. Under AdamW (grok 111k, 60k past it) block 0 forms its outliers early and holds them; block 1's attention
and `ffn.input` stay in the bulk (0–1 outliers) until grok and only then leave it (`Wo` 1 → 12, `Wv` 0 → 12,
`ffn.input` 1 → 17 by 166k). Grokking here is the onset of block 1's weight structure, not its reabsorption.

**The one transient is a row concentration, not a spectral one.** Block 0 `ffn.output` (UsuiTrack, all three runs
including ELSA): the within-row-null count goes 10–11 at val ≈ 85 % → 1 at grok → 6–10 by 8.6k. Its Frobenius mass is
pinned (total 128, the norm ceiling) and the leading squared singular values hardly move (≈ 3.4 → 3.3–4.5); what
moves is the row null's edge, 2.3 → 3.0–4.6 → 2.4, i.e. the block-0 MLP's write concentrates into a few residual
channels at grok and spreads back afterwards. The entry-null count stays at 8–10 throughout.

**Task-only residual after grok: a channel grows, structure holds.** Block 0 residual at "=": covariance count
21 → 4 by 18.6k, but the scale-blind count holds at 24–27 while `chan_max_share` rises .015 → .063. Read with the
raw count this would look like the residual losing signal; it is one channel gaining scale. Block 1 MLP hidden:
scale-blind count 48 at grok → 64–77 after it: post-grok features form in block 1.

**ELSA at the MLP site makes massive channels and eats block 1's MLP signal** (`P = 10`, `lam = 0.1`, β 0, seed
101; grok 4.4k, neutral). `chan_max_share` of the MLP hidden: block 0 .19–.36 from 2.6k on (task only .02–.06),
block 1 .14–.26 (task only .01–.04). Scale-blind counts: block 0 56 → 25 (task only 59 → 34), block 1 52 at grok →
4 at 18.6k (task only → 76). The handover's third reading, eating signal, at the block that builds its features
after grok. Block 1 `ffn.input` weights never leave the bulk under ELSA (1–2 outliers, task only 8–10).

**No ELSA MLP arm escapes it, and the minor regime does not exist post-grok** (UsuiTrack, validation rows at "=";
`cms` = `chan_max_share` of the MLP hidden, `nc` = scale-blind signal count; seeds 101 / 102):

| arm | grok | cms b0 grok → end | nc b1 grok → end | `mean_cos` end | dead end |
|---|---|---|---|---|---|
| task only | 4.0k / 4.2k | .06 → .02 / .02 → .02 | 48 → 79 / 51 → 70 | | |
| `lam` .1, P 10, β 0 | 4.4k / 4.8k | .29 → .36 / .23 → .32 | 44 → 9 / 52 → 6 | .95 / .95 | .42 / .53 |
| `lam` .1, P 10, β .1 | 4.2k / 4.6k | .40 → .48 / .34 → .48 | 47 → 6 / 49 → 12 | .97 / .98 | 0 / 0 |
| `lam` .01, P 10, β .1 | 3.6k / 5.0k | .21 → .23 / .04 → .48 | 48 → 13 / 52 → 35 | .96 / .96 | 0 / 0 |
| `lam` .01, P 1, β .1 | 4.0k / 4.4k | .43 → .60 / .46 → .98 | 42 → 2 / 35 → 1 | 1.0 / .99 | 0 / 0 |
| attention, `lam` .1, P 10, β .1 | 4.0k / 4.4k | .07 → .02 / .02 → .02 | 49 → 82 / 51 → 73 | .92 / .97 | 0 / 0 |

Conscience keeps every centroid alive but does not touch the channel (it grows, .48). Grokking is neutral in every
arm; the damage is to what the network builds after it.

*Why the minor regime fails:* ELSA's share of the gradient is not a constant of `lam`. `grad_ratio`
(‖g_ELSA‖ / ‖g_task‖ on active steps) at `lam` .01, P 10 runs 0.004 (step 400) → 0.1 (3k) → 0.23 (grok) → 0.8–1.0
(10k+): the task gradient vanishes as the loss saturates and any fixed `lam` takes over (`mean_cos` .34 → .95
alongside). But the channel does not need a large share: at `lam` .01, P 1 the ratio is 0.008 at step 2.2k and the
channel already holds 39 % of the hidden variance. Under UsuiTrack a ~1 % force applied every step is enough.

*Not norm growth:* both MLP matrices sit at their UsuiTrack norm ceiling throughout (`ffn.input` total 512,
`ffn.output` 128, ELSA and task only alike). ELSA redistributes the fixed mass: one hidden unit's variance goes
3 → 141 → 55 while it takes 99 % of the total; the block-0 MLP at "=" ends rank 1 (val 100 %). Task only also loses
~60 % of its ReLU units after grok (live 512 → 204–231), so dead units are normal; the dominant unit is ELSA's.

**Only ease-out avoids it, and the attention site does not show it** (`geo1`, hidden stable rank = total / top
eigenvalue, the proxy available there; grok, seed mean). MLP site, `lam` .1, P 10: constant 1.95 / 1.74 (b0 / b1),
β .1 1.99 / 1.91, onset at 1500 1.76–1.87 / 1.69–1.76, ease-out by 1500 15.3–15.7 / 11.4–12.0; task only 14.2 /
13.5. The channel forms at 2.2–3k, after memorization; ELSA that is off by then leaves none (and leaves no clusters
either, `mean_cos` .45). Attention site (`lam` .1, P 10, β 0 / .1): `Wo`-input signal 22.5–23 / 14–15 and stable rank
19.8–20.4 / 12.5–13.1, task only 24.2 / 15 and 19.8 / 12.2: no trace up to grok; post-grok in the `geo2` rerun.
Untested guess: the ReLU hidden gives ELSA a cheap direction (scale one unit), the linear `Wo` input does not.

**The attention site stays clean past grok, and is the one place clusters look like a galaxy** (`geo2`, β .1, both
seeds). `Wo`-input `chan_max_share` .01–.03 and scale-blind counts at task-only level to 19k steps, and block 1's
MLP still builds its post-grok features (82 / 73, task only 79 / 70). Block 0's bank: all 32 centroids used,
within .06–.08 against between .13–.19 from step 1000 to 18k, `z − c` signal 4 / 8: tight, separated clusters with
a little nuance. Block 1 shrinks (between .02–.06) and in seed 101 drops to 11 used for a while. The MLP site is the
black hole: between .008–.017 < within .03 by 10k. Caveat: the attention row at "=" is a two-parameter family
(x, y), possibly clustered on its own, and `grad_ratio` there is 2–77 after grok (the task gradient is gone, not
ELSA large). Control: `lam = 0` banks (passive k-means on task-only geometry), `jobs-control.txt`.

**Residual PCA ratchets after grok too** (`geo2`): pull .1, neutral up to grok (4.0k / 3.0k), ends with the block-0
MLP hidden at `chan_max_share` .42 / .75 and residual scale-blind count 1 / 1. Push 1 (5.0k / 6.4k) holds the
residual but block 1's MLP builds no post-grok features (20 / 23, task only 79 / 70). Fixed-weight regularizers on
this task all take over once the task gradient vanishes.

**Control: the attention-site galaxy is the task's own geometry** (`lam = 0` banks, β .1, P 10, passive k-means on
task-only training, seeds 101 / 102). Attention `Wo` input at "=": `mean_cos` .87–.95, all 32 used, block 0 within
.06–.11 / between .16–.24, nuance 4–5 / 8; ELSA at `lam` .1 is the same shape a little tighter (block 0 within
.06–.08; block 1 within .01–.03 around grok against .04–.13). MLP hidden: `mean_cos` .37–.56, within .45–.60
against between .56–.77, i.e. no cluster structure at all; ELSA forces one (within .03, between .01): a black hole
where the task has none. So on mod 97 ELSA either tracks structure that exists (attention: harmless, no effect) or
imposes it where none exists (MLP: collapse). No arm shows structure the task would not build itself.

**Under AdamW the speedup is not compression** (`geo1` G4, seed 101; task only 111k): residual PCA pull 1 compresses
as hard as ELSA (residual stable rank 1.9 / 1.0, MLP hidden 1.9 / 1.6) and groks at 91.5k; push 1 88k; both 101.5k.
ELSA: attention `lam` 1 35k with only mild compression, MLP `lam` 10 34.5k. What separates the arms is the weight
norm path (Frobenius², step 30k; task only at 30k / 60k): block 1 `Wv` 79 (task, 60k) / 166 (ELSA attention) / 205
(ELSA MLP) / 123 (pull) / 117 (push); output head 4.3k → 24.8k (task) / 0.7k / 1.8k / 9.5k / 0.9k. ELSA's tangent
gradient (scale-invariant loss) grows the block weights against weight decay and the head stays small, i.e. the
network learns inside rather than by scaling logits (the lazy → rich transition of Omnigrok). UsuiTrack pins the
norms and gets there without help, which is why ELSA adds nothing there. Hypothesis: weight norms read on seed 101
only, and push 1 keeps the head small (0.9k) yet groks at 88k / 86k, so head size alone does not explain it. The
structure-free test: ELSA with `--alpha 0` (frozen random centroids, same force, no learned archetypes).

**G4, final** (AdamW, paper protocol, seeds 101 / 102, max 150k):

| arm | grok |
|---|---|
| task only | 111k / 101k |
| ELSA attention `lam` 1, β 0 | 35k / 37.5k |
| ELSA attention `lam` 1, β .1 | 84k / 129.5k |
| ELSA MLP `lam` 10, β 0 | 34.5k / 24.5k |
| ELSA MLP `lam` 10, β .03 | 46.5k / 32.5k |
| ELSA MLP `lam` 10, β .1 | 35.5k / none |
| PCA pull 1 | 91.5k / 149k |
| PCA push 1 | 88k / 86k |
| PCA pull 1 + push 1 | 101.5k / 104.5k |

Conscience removes most of ELSA's AdamW speedup (attention 3× → 1.1×; MLP β .1 seed 102 never groks): spreading the
assignment over the bank costs the effect, another sign it is not the archetype structure that helps.

### `geo1` (complete)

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
a few channels carry 10–40× the variance. So ELSA creates massive-activation channels at the site it taps, the
risk the handover flagged for nanodit. Grokking is unaffected here. Confirmed by `geo2`'s `chan_max_share`
(above). (The norm-growth explanation first written here is wrong under UsuiTrack: `geo2` shows both MLP matrices
at their norm ceiling throughout; the channel is a redistribution of fixed mass.)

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

**Residual PCA, full G2** (UsuiTrack, seeds 101 / 102; residual signal count and stable rank at grok, block 0 / 1;
task only: grok 3.3–3.9k, signal ≈ 19 / 15, stable rank ≈ 12 / 12.6):

| pull | push | grok | residual signal | residual stable rank |
|---|---|---|---|---|
| .1 | 0 | 2.9k / 4.2k | 9, 11 / 7, 9 | 5.4, 7.0 / 4.8, 6.5 |
| 1 | 0 | 3.2k / 4.7k | 1, 9 / 1, 9 | 1.0, 6.1 / 1.0, 6.2 |
| 10 | 0 | 2.6k / 2.7k | 1, 9 / 1, 9 | 1.0, 6.2 / 1.0, 5.8 |
| 0 | .1 | 3.7k / 4.5k | 32, 23 / 33, 25 | 26.9, 21.6 / 26.5, 22.6 |
| 0 | 1 | 4.8k / 5.2k | 36, 30 / 35, 32 | 30.5, 28.6 / 30.1, 28.8 |
| .1 | .1 | 3.0k / 4.0k | 20, 16 / 20, 17 | 16.4, 12.7 / 15.9, 13.7 |
| 1 | 1 | 4.4k / 5.6k | 25, 25 / 25, 22 | 19.3, 19.3 / 20.1, 19.6 |
| 0 | 10 | 12.4k / 20.8k | 30.5, 33.5 (mean) | 25.5, 31.4 (mean) |

Both terms do what they say: the pull concentrates the residual (and ratchets to rank 1 at block 0 for pull ≥ 1),
the push spreads the signal over more directions (block 0 signal 19 → 36 at push 1). Grokking tracks it weakly:
compressing arms grok a little earlier (pull 10: 2.6–2.7k), spreading arms later (push 1: 4.8–5.2k; push 10:
12.4k / 20.8k, 3–5× slower, the one clearly harmful arm). Across all 63
grokked UsuiTrack runs of `geo1` the rank correlation between grok step and residual compression is only .25–.28,
carried by these extremes: no law, a tendency. Pull .1 with push .1 keeps the residual near task-only shape and is
neutral, the "minor regularizer" setting if one is wanted.

**Schedule direction, G3** (UsuiTrack MLP, `lam = 0.1`, `P = 10`, seeds 101 / 102): (A) ease-out by 1500: grok
3.3k / 4.1k (β 0), 3.4k / 4.1k (β .03); (B) onset at 1500: 4.0k / 4.1k (β 0), 3.9k / 4.4k (β .03). Within noise of
each other and of no schedule (3.9k / 4.1k). After the ease-out the clustering dissolves (`mean_cos` at grok
.45–.48, against .86–.87 with onset): the task does not keep the
archetypes once ELSA lets go. That is the "collapse locally, then spread again" the maintainer asked for, happening
on its own, at no cost to grokking.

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
