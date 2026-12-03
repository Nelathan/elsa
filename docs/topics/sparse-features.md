# Sparse-feature toy (`experiments/sparse_features.py`)

A label-starved regression on sparse latents seen through a random dictionary: can a teacher-free term hand the
network the dictionary that a no-network pipeline finds from x alone? Measured on AdamW in a memorizing regime, so
its results speak about the *shape* of a compression term, not about speed. Superseded as the main test bed by
[belief geometry](belief-geometry.md).

**Toy baseline and reference levels (2026-12-03 evening).**
- `sf1-tune` (2 seeds; seed spread ~.001, so 2 seeds resolve ~.01): AdamW lr 1e-2, wd 1 is best on both variants,
  test FVU .575 flat / .26 families (lr 3e-3 wd 1 .59 / .26; wd 3 no better; UsuiTrack best .62 / .28). Now the
  script's defaults. Two families UsuiTrack seed-1 runs died of OOM next to the reference runs; not rerun.
- `sf_reference.py` (`experiments/runs/sf-reference/`), test FVU at the networks' 8192 labels:

  | | flat | families |
  |---|---|---|
  | tuned network | .575 | .26 |
  | ridge on x | .91 | .77 |
  | floor: true D, box lasso (FISTA, lam .03 on val), then a W | .009 | .006 |
  | true-D FISTA codes, ridge | .009 | .009 |
  | dictionary learned on the 8192 x (atoms vs D .97 / .79, chance .22), FISTA codes, ridge | .054 | .46 |
  | same, dictionary from 8192 + 131k unlabelled x (atoms .99 / .88) | .018 | .28 |

  Valuable structure exists and is findable from x alone: on flat a teacher-free pipeline with no network beats the
  tuned network 10–30×. The network is ~60× above the floor. The question is only whether a regularizer can hand
  that structure to the network. Families is harder for the dictionary (correlated atoms), so the gain there needs
  the pool.
- The old REPA targets (top-8 codes on centered rows) threw most of it away (ridge .175 flat): teachers now use
  box-constrained FISTA codes over the atoms and their negatives, precomputed per training and unlabelled row.
- Review round 3 (Sonnet) applied: validation split (lam and stopping chosen on val, test reported once);
  controls `--dropout`, `--augment-noise` (redraw ξ, knows the noise model: the dangerous rival); N curve for task
  only; unlabelled pool in the screen. Frozen atoms read as "same force", a tie is no evidence for structure.

**Decision rule, fixed before `sf2-screen`.** A regularizer helps only if, at its validation-selected lam, its test
FVU beats task only *and* the best of dropout / noise augmentation, by more than 3× the seed spread, on both
seeds. The 1-sparse vs k-sparse question is read only from std top-1 vs std top-8 (same K, site, row space), by
latent R² per block and signal counts, not FVU. Screen claims nothing; the 5-seed grid (with frozen atoms,
`--dict-steps 0`, and the N curve for the winners) does.

**`sf2-screen` stopped after 34 runs: the baseline is underpowered.** Task only, flat, seed 1: N 8192 .576,
2^15 .358, 2^17 .288, fresh data (10M samples) .193 and still falling steeply at the end (.285 → .221 → .193 over
the last 4k steps), against the no-network pipeline's .054 at 8192 labels. No network's residual carries the
latents linearly better than the input (ridge R² ≤ .10), and oracle REPA (true latents, block 1) never helps:
best val .571 = task only, then degrades once train FVU hits 0 and Adam normalizes the REPA gradient to full steps.
A regularizer result on a model that cannot express the sparse inference confounds architecture with sample
efficiency. Kept as a record; one early signal to recheck on the capable model: sparse pull std top-8 lam .01
.501 (dropout .565, noise augmentation .560), std top-1 .576.
**`sf3-capacity`: the sandbag was weight decay 1 and size** (fresh data, flat, seed 1, test FVU):

| model | lr | wd | steps | test FVU |
|---|---|---|---|---|
| 4×256 | 1e-2 | 1 | 20k / 60k | .193 / .152 |
| 4×256 | 1e-2 | .1 | 20k | .131 |
| 8×512 | 1e-2 | 1 | 20k | .124 |
| 8×512 | 3e-3 | 1 | 20k | .112 |
| **8×512** | **3e-3** | **.1** | **20k** | **.0088** (floor .009) |

With enough data the network learns the sparse inference exactly. wd 1 was tuned for memorization at N 8192 and
blocked it. 8×512 (hidden 2048, probe 8192 rows for memory) is now the default.
**`sf4-tune` (8×512, test FVU, seeds 1 / 2).** At N 8192: lr 1e-3 wd 1 best, flat .598 / .594, families .305 /
.304 (wd .1 / .3 .65 flat, .33 families; lr 3e-3 worse at every wd). Bigger model overfits more at 8192 than the
4×256 (.576 / .26): the memorizing regime. Families on fresh data .0052 (floor .006). Flat N curve at lr 3e-3 wd
.1: 8192 (lr 1e-3 wd 1) .594, 2^15 .292, **2^17 .024**, fresh .009: a sharp transition between 32k and 131k
labels where the network finds the sparse decoder; the no-network pipeline has it at 8192 labels (.054). A useful
teacher-free prior shifts this transition left. Edge extensions (flat, seeds 1 / 2): lr 3e-4 wd 1 .583 / .586,
**lr 3e-4 wd 3 .538 / .535**, lr 1e-3 wd 3 .549 / .536, wd 10 .544 / .541 (lr 3e-4) and .549 (lr 1e-3), lr 1e-4 wd
3 .560: lr 3e-4 wd 3 is interior on both axes and now the default. Families wants less lr: lr 3e-4 wd 3 .259 /
.259, wd 10 .253 / .255 (lr 3e-4) and .252 / .251 (lr 1e-3), **lr 1e-4 wd 3 .247 / .248** (edge): tune further
(lr 3e-5, lr 1e-4 wd 10) before a families screen.

**`sf5-screen` seed 1 (flat, 8×512, final test FVU):** task only .538; dropout .1 / .3 .500 / .486; noise
augmentation .761 (robust memorization: val turns at 3.5k); REPA at λ .1 without pool: oracle .542, truedict
.545, dict .548 (λ .5: .646 / .647 / .654; random dict λ .5 .997); **REPA dict + 131k unlabelled x, λ .1: .444**
(λ .5: best .46 at 6k, then .619 as Adam hands the aux loss full steps once train FVU hits 0); ELSA λ .01 / .1
.565 / 1.00; **k-sparse pull std top-8 λ .003 / .01: .462 / .468** (atoms vs true features .73, chance .08), top-1 same λ .558 / .585: the 1-sparse hypothesis confirmed on known features (seed 1). Latents on the same 8192 rows do not help even as oracle: the decoder needs ~131k distinct inputs (N
curve); the pool arm supplies them. Queued in `jobs-ext.txt`: dropout .5, random dict + pool λ .1 (same-force
control), oracle / truedict + pool λ .1 (ceilings), dict + pool λ .03. Write-up:
`docs/blog/2026-12-03-structure-from-scratch.md` (figures from `docs/blog/make_figures.py`, regenerate
when the screen completes).

**`sf5-screen`** (flat, seeds 1 / 2, 48 runs, -P 2, ~4 h; REPA now at block 3 of 8): task only; dropout .1 /
.3; augment-noise; REPA oracle / truedict / dict / dict + 131k unlabelled at lam .1 / .5; dict at `--dict-steps 0`;
ELSA lam .01 / .1; sparse std top-8 and top-1 at lam .003 / .01 / .03; sparse l2 top-8 .01; L1 1e-3 / 1e-2.
The old model's lam 2 REPA and lam 1 ELSA always hurt, so the grids sit in the useful range.

(The planned 144-run `sf2-screen` grid is replaced by `sf5-screen` below.)

**Sparse-feature toy (`experiments/sparse_features.py`), revised after review.**
- World: n = 2048 latents ≥ 0 (U[0, 1]), x = a D + σ ξ in d_in = 256, σ = 0.3 (signal norm ≈ 1.4). *flat*
  (independent, ~8 active) and *families* (128 families of 16, cos .5 within; 1–2 families active, members p .25).
- Target y = a W, W dense random [2048, 64]: every output depends on every latent, labels name no latent. (The
  reviewed pairwise-product target was degenerate: ~0.03 nonzero outputs per sample.) Labelled N fixed; optional
  unlabelled pool that only the regularizers see.
- Model: pre-norm residual MLP, d 256, 4 blocks, RMSNorm, SwiGLU 1024, AdamW (β .9 / .95, cosine, warmup 500) or
  UsuiTrack; 20k steps, batch 512. Baseline tuned first (`sf1-tune`).
- Arms: task only; oracle REPA (cosine to the true latents from block 1's output: the ceiling); dict REPA (codes of
  a k-sparse dictionary learned on x alone, no teacher, no labels: REPA from scratch; `--dict-steps 0` = random
  dictionary control); ELSA hard (library); sparse pull top-k at hidden or residual, row space l2 / std / white,
  `--freeze-atoms` control; raw L1 control. Pulls start at step 1000 (atoms learn passively before).
- Readouts: train/test FVU (final and best); ridge R² of every latent from each block output; atoms vs true
  feature directions (best |cos|, against as many random atoms); input dictionary vs D; `chan_max_share` and
  scale-blind counts of the hidden.
- First smoke observation: at N = 8192 the network memorizes (train FVU .015, test .44 at 600 steps), and its
  residuals carry the latents linearly *worse* than the input does (R² .14–.19 against .24).

**Row-normalization shortcut (sf0 smoke, 1 seed, 600 steps; superseded by `elsastd1` above).** Every pull on `center_l2` rows
makes a massive channel within 600 steps: sparse top-8 `chan_max_share` .74–.99, ELSA hard .20–.51, task only .003.
With per-channel standardization the same pulls stay at .02 (top-8) and .05 (k = 1). Whitening: .21–.29. Reading:
after `center_l2`, inflating one shared channel makes all rows alike, which satisfies any pull; it is not the
1-sparse assignment. If `dict1` confirms on mod 97, ElsaBank needs a channel-standardized row space (a design
change to the library and the kernels).
