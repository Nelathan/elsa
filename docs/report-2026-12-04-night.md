# Night report: finding belief geometry faster

*Started 2026-12-03 late, updated at checkpoints through the night. The blog post
(`docs/blog/2026-12-03-structure-from-scratch.md`) ends where this begins. Records and tables:
`docs/topics/belief-geometry.md`.*

## The question tonight

Real language models build low-dimensional manifolds of predictive state in the residual stream, cleanest at mid
depth: a helix for character count, simplices for beliefs over hidden states. Which force, applied where, makes a
model build that geometry sooner, without a teacher? We use a toy because it is fast and because its geometry is
known exactly.

## The test bed

**Task.** Next-token prediction on a mixture of 32 sticky 3-state HMMs (vocabulary 16, context 64). The Bayes
loss and the true belief at every token are known. The beliefs form 32 simplices weighted by the posterior over
components: a galaxy of solar systems with exact ground truth.

**Model.** A modded-nanogpt block, 4 layers, d 256, with UsuiTrack on the block matrices.

**Readouts:**
- the loss gap to Bayes;
- belief R² per residual site;
- forecast R²: the next 8 tokens' Bayes distributions, to tell a coordinate embedding from a forecast embedding.

**Baseline**, tuned over 12 configs: UsuiTrack 1e-2 with AdamW 1e-3 on the rest.
- Gap .037 at step 500, .025 at 1000 and .008 at 3000.
- Block-3 belief R² reaches .8 at step 700.

**A correction on UsuiTrack's rank.** At d 256 every matrix steps in its full space unless `rank_fraction` is at
most .1, because a matrix switches to full space once its rank reaches a quarter of its shorter side. So the
earlier runs were never tracked. `.05` tracks every block matrix at rank 32, and those runs are now in the queue.

## What the reading changed

**Simplex, character counts** (read verbatim, `sources/`):
- The spiral is made of *centroids*: the analysts' mean residual per character count, which is supervised
  binning. Raw activations are "largely mixed" around it.
- SAE latents tile the curve. At L0 10 the reconstruction leaves gaps; at L0 60 it follows the helix.
- **For us:** a 1-sparse pull quantizes a manifold, and a k-sparse one interpolates along it. k ≈ 8 is the right
  regime for a DiT, and 1-sparse only fits a task like mod 97, where the answer is one of 97.

**RAD** (Representation-Augmented Diffusions):
- It does what REPA does, and also injects a noised copy of the target back into the stream, so later blocks
  learn to read it.
- On B/2 it reaches FID 7.7, against REPA's 24.4.
- The injected thing must beat the model's own state: the model's own projection gives 22.4, against 12.6.
- **For us:** your feedback loop. Forward carries the code, later blocks learn to use it, and backward enforces
  it upstream.

**OrthoSphere** (Clifford 2026):
- Unconstrained alignment heads warp a space and erase 32–64 % of its neighbourhoods.
- Rigid row-orthonormal maps keep the neighbourhoods and discard nuisance.
- **For us:** REPA's MLP head is the warping kind. A rigid head forces the residual to hold the target's geometry
  as it is.

## Results so far

**A true-belief target speeds the geometry 2.3× and the loss modestly** (2 seeds):

| arm | gap @1000 | gap @3000 | belief R² .8 at block 3 |
|---|---|---|---|
| baseline | .025 / .027 | .008 / .007 | step 700 |
| REPA to true beliefs, block 2 | .019 / .022 | .006 / .007 | step 300 |
| RAD to true beliefs, block 2 | .022 / .025 | .007 / .007 | step 300 |

The toy can see a good target, so it can judge teacher-free ones.

RAD's injection adds nothing over REPA here. Its readers get within .0045 of Bayes when fed the true beliefs;
the model's own projection is the weak link. That matches RAD's own on-policy ablation.

**Self-codes do not help, and pulling hurts** (seed 1, full rank):

| arm | gap @1000 | gap @3000 | block-2 belief R² | block-3 R² .8 at |
|---|---|---|---|---|
| baseline | .025 | .0083 | .27 | step 700 |
| pull toward k-8 code, λ .1 | .028 | .0083 | .14 | never |
| pull toward k-8 code, λ 1 | .031 | .0111 | .10 | never |
| inject k-8 code (your feedback loop) | .025 | .0087 | .32 | step 600 |

- Pulling toward a learned codebook flattens the belief geometry, at k = 8 as at k = 1. The codebook learns the
  early, unformed residual, and the pull freezes the residual to it. I had predicted k = 8 would survive; it
  did not.
- The injection loop runs, but the later blocks barely read the code: replacing it with noise costs .0003. They
  have no reason to read it, because the code is a function of the residual they already see.
- **The lesson** (hypothesis, but RAD's on-policy ablation says the same): a force built from the site's own
  state carries no new information, so it can only reshape, and the early shapes are wrong. The force has to
  bring information the site lacks: from the future, or from deeper in the model.

**All-tracked UsuiTrack (rank 32) is twice as slow** at d 256 (gap @3000 .016 against .008); lr 3e-2 helps only a
little. The oracle keeps the same relative margin there, so tracking does not make a correct push matter more.
One thing you predicted shows up: the full-rank last block drops belief R² from .84 to .71 while keeping
forecast R² at .91. It discards the parts of the belief that don't matter for the future. The rank-32 runs never
get that far.

**The verdict (`bg11`): it is the EMA.**

| | gap @2400 (before cooldown) | 1000-step budget, own cooldown |
|---|---|---|
| baseline, live weights | .0219 (3 seeds) | .0126 (2 seeds) |
| baseline, **its own EMA weights** | **.0091** | – |
| SRA 2→3 λ 2, live | .0153 | .0125 |
| SRA 2→3 λ 2, EMA weights | .0083 | – |
| oracle | .0172 | **.0097** |

- The baseline's own EMA beats SRA's live weights by far, and EMA against EMA, SRA is within noise. With an
  honest budget, base and SRA are identical, and the oracle is 23 % better.
- **So in this toy no teacher-free force gave a loss speedup** (self-codes, SRA, MTP), and all of them except
  the codes gave geometry. Only real information sped up the loss.
- **Why, as I read it:** everything here arrives through the next-token loss, so a self-target can only reroute
  gradient, not add knowledge. A teacher-free force can only help where optimization is the bottleneck, not
  information.
- **The open door:** depth. A deep net's early blocks get a weak, late signal, and that is where SRA's paper
  works (SiT-B, 3 → 8).
- **SRA's own ablation leans on the EMA:** a plain-copy teacher gives FID 35.7, worse than the 33.0
  baseline. Its cleaner-noise teacher adds real information that the toy's teacher lacks. Worth checking
  whether its baseline FID uses EMA weights.

## Running and queued

**A teacher-free target from deeper in the model works** (SRA style, one seed; seeds running). Block 2's projector
regresses the EMA copy's block 3 or block 4 on the same tokens:

| arm | gap @1000 | gap @3000 | block-2 belief R² (final) |
|---|---|---|---|
| baseline (2 seeds) | .025 / .027 | .0083 / .0074 | .59 / .54 |
| SRA 2→2 (same-layer control) | .024 | .0079 | .55 |
| **SRA 2→3** | **.021** | **.0070** | **.81** |
| **SRA 2→4** | **.022** | **.0074** | **.82** |
| oracle (true beliefs) | .019 | .0064 | .86 |

- Teacher-free, it closes about half the distance to the oracle at step 1000, and block 2 holds the beliefs
  almost as well as with the oracle. The same-layer control does nothing, as SRA's paper reports. The
  self-code lesson holds: the target has to carry information the site lacks, and two more blocks of context
  do.
- Rigid (Stiefel) heads: on the oracle they put more geometry at block 2 and form block 3's sooner (step 200
  against 300) at equal loss. On SRA they slow early training. Prediction half right.
- **Running (`bg7-sra`):** seeds 2 and 3 for 2→3 and 2→4 and a third baseline seed; λ 2, block 1→3, EMA decay
  .999.

**Mid-depth multi-token prediction builds the geometry fastest, but gains less loss** (`bg6`, seed 1). Block
2 gets a head that predicts the next H tokens:
- Block-3 belief R² reaches .8 at step 400 in every arm, against 600–700 for the baseline, and block 2 holds
  .80–.86. It is the fastest geometry of any teacher-free arm.
- The gap at step 1000 is .023–.024 against .025–.027, a small edge.
- H 1, 8 and 32 are alike. So it is the mid-depth prediction head that helps, not the far future. I predicted
  the horizon would matter, and it does not.

**SRA holds up over 3 seeds at step 1000:**

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| baseline, gap @1000 | .025 | .027 | .026 |
| SRA 2→3, gap @1000 | .021 | .023 | .021 |
| baseline, gap @3000 | .0083 | .0074 | .0085 |
| SRA 2→3, gap @3000 | .0070 | .0076 | .0077 |

- At step 1000 it is about 16 % lower on every seed. At step 3000, about 9 % lower on the mean, inside the
  seed spread.
- **SRA is the better loss force, and MTP the faster geometry force.**
- At λ 2 (one seed), SRA reaches .0195 at step 1000, the oracle's level, teacher-free. It ends no better at
  step 3000, though. A strong self-target helps early and may get in the way late, so a decaying λ is the
  natural next step. λ 1, 2 and 5 with seeds are queued as `bg9`, after bg8.
- A slower EMA (.999) is worse: the target has to move with the model.

**At λ 2, teacher-free SRA matches the true-belief oracle at step 1000 (3 seeds).** (Read with the correction below.)

| gap @1000 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| baseline | .025 | .027 | .026 |
| SRA 2→3, λ 2 | .0195 | .021 | .019 |
| oracle (true beliefs) | .019 | .022 | – |

- That is −24 % at step 1000, with no teacher and no labels.
- At step 3000 the oracle keeps its margin, while SRA at λ 2 is back at the baseline and has less block-3
  geometry.
- My reading: a self-target is a bootstrap. It pulls block 2 toward what the EMA's block 3 already knows. That
  helps while block 3 knows more, and becomes a drag once block 2 should outgrow it. If so, decaying λ keeps
  both phases.
- `bg10` tests this: λ 2 decayed to 0 by step 800, 1500 or 3000.

**Then a correction: the learning-rate cooldown hides, or explains, most of SRA's gain.** All runs hold the lr
constant and then cool it down linearly over the last 20 %. The gap plateaus during the constant phase, and the
cooldown cuts it about 3× for every arm:

| mean gap over seeds | before cooldown (step 2400) | after cooldown (step 3000) |
|---|---|---|
| baseline | .0224 | .0081 |
| oracle (true beliefs) | .0172 | .0064 (keeps −20 %) |
| SRA 2→3, λ 2 | **.0159** (−29 %, below the oracle) | .0080 (nothing left) |
| SRA 2→3, λ .5 | .0186 | .0074 |
| SRA same layer (2→2, control) | .0203 | .0079 |
| λ 2 decayed to 0 by step 1500 | .0218 (gain gone with λ) | .0079 |

- **New hypothesis:** SRA mostly imports the EMA's averaging. Distilling toward the EMA model gives a
  lower-noise solution while the lr is high. The cooldown does the same, so the two don't stack.
  - The same-layer control gaining too fits this.
  - So does the gain vanishing when λ decays.
  - The oracle brings information, so its gain survives.
- **Running now (`bg11`):**
  - every run logs the loss of its own EMA weights; if the baseline's EMA already sits near .016, the gain is
    the EMA's;
  - 1000-step budgets with their own cooldown, the honest convergence-speed test.
- The geometry gains stand regardless: SRA's block 2 holds .80 belief R² against .59.

## Running

**`bg8-deep` → `bg12-deepema`.** Depth 8. So far SRA 3→6 is at .0070 after cooldown against .0078 (2 seeds),
the oracle at .0061. bg12 repeats this with the EMA readout and 1000-step budgets, the fair test of whether
depth gives a teacher-free force something to fix.

## Notes

- Two bugs in bg3: tile revival during forward broke backward, and the soft code (k 128) ran out of memory.
  Both are fixed, and the affected runs are queued again in bg6.
- **nanodit meta channels** (weights only, because the image drive wasn't mounted;
  `docs/topics/nanodit-meta.md`). Over the a5 pass, the meta reads and writes narrow from about 390 to 165
  effective directions of 640. Block 0 reads mostly the raw patch. No block's reads line up with any earlier
  block's writes beyond chance, so the meta channels are a broadcast medium, not a wired bus. The narrowing has
  the size of UsuiTrack's frames, and may be their imprint.
- **M 128** is too hard for d 256 in 3000 steps (gap .019, belief R² .28 at best), and the oracle doesn't help
  there either. M 32 stays the test bed.
