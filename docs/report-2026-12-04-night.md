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

## Running and queued

**`bg3-code`, self-codes.** 128 learned tiles in the residual after block 2:
- pull each row toward its k-sparse reconstruction;
- inject the noised reconstruction back (RAD's loop with the model's own code);
- do both;
- each with k = 1, 8 and soft;
- plus the 128-component mixture, whose beliefs exceed d.

**`bg4-tracked`.** All-tracked UsuiTrack (rank 32): the baseline, the oracle and the k-8 self-codes.

**`bg5-self`, after bg4.** An SRA-style target: the EMA model's deeper block, 2→4 and 2→3, plus the same-layer
control 2→2. Rigid heads on SRA and on the oracle.

**Predictions** (written before the runs):
- k = 1 behaves like ELSA: flat geometry and no gain.
- k = 8 inject is the best chance among the self-codes.
- SRA 2→4 sits between the baseline and the oracle, and 2→2 does nothing.
- The rigid oracle head gives more block-2 geometry than the MLP head.

## Notes

- A bug in the first bg3 runs: tile revival during forward broke backward. Fixed, and the affected runs are
  rerun.
- Optional later: the structure UsuiTrack built in the nanodit 1-epoch runs' meta latents.
