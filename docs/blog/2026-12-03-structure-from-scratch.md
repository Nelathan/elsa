# What a teacher-free activation term can add: notes from ELSA

*December 2026.*
- **mod 97:** in [RESULTS.md](../../RESULTS.md).
- **Toy:** run data in `experiments/runs/` on `lab`; figures from those logs.
- **Paper notes:** in [reading-2026-12-03.md](../reading-2026-12-03.md). A number marked (s) there was read from a
  summary of the section, not verbatim.
- **Measured:** our own results carry their seed counts.
- **Hypothesis:** marked as such.

## The question

REPA trains diffusion transformers about 17× faster by aligning an early block to DINOv2. The teacher knows
something the DiT does not yet know. We want that kind of help without a teacher: a cheap term at a block's
*writer inputs* (the activations entering `o_proj`, `out_proj` and the MLP down projection).

**ELSA.** It keeps a bank of unit centroids per writer site, assigns each normalized row to its nearest
centroid, and pulls the row toward it.

**Why writer inputs.** A writer re-expands what it reads, so it can paint a nuanced sketch into the residual stream
from a few dozen archetypes. Collapsing the stream itself breaks the model at once. For the same reason,
collapse at a writer may not be harmful.

**The first nanodit arm.** ELSA ran every step on every writer input:
- the inputs collapsed onto their centroids (`mean_cos` .97);
- effective K was about 34 of 64;
- loss was +.02 after about 2k steps (0.3 % of the budget);
- samples were fine at high t and worse at mid and low t.

It was stopped because the pull was too strong. Two readings were open:
- ELSA squeezes noise.
- ELSA is a pull-only force, black holes eating their planets, where we wanted a galaxy of solar systems: archetypes
  that keep their nuance and a population that stays alive.

**What this post can and cannot answer.** Our two microscopes are grokking mod 97 and a sparse-feature toy with
known ground truth. Neither measures DiT convergence speed. They are useful for narrowing the design: which
forces, which shape and which source of information a term needs. That is what this post does.

## What the neighbouring work says

The activation terms near ELSA work through three mechanisms:

| mechanism | examples | evidence |
|---|---|---|
| **self-compressibility**: the layer must be cheap to describe by a small model of itself | UFO (2-d autoencoder), ANNA (k-NN pull), ELSA (1-sparse codebook) | faster grokking, more symmetric toy pictures, paid for in fit. No DiT or LM result |
| **informative target**: align to something that knows more | REPA (DINOv2); SRA (the model's own EMA) | DiT-XL/2 FID 19.5 → 12.3 at 400k (REPA); SiT-B/2 33.0 → 29.1 (SRA) |
| **dispersion**: push rows apart | Dispersive Loss | SiT-B/2 36.5 → 32.4, 80 epochs |

**Two ablations say what makes the DiT terms work.**

*SRA's teacher has to be deeper; a cleaner view of the same layer is not enough.* Its component table (SiT-B/2,
400k, baseline 33.0):

| student → teacher | teacher's noise | FID |
|---|---|---|
| 3 → 8 | same | 31.1 |
| 3 → 8 | lower | 29.1 |
| 3 → 3 | lower | **37.1**, worse than no term |

Depth carries the gain. A same-layer target hurts even when it sees a cleaner input. One possible reason, our
hypothesis: an early layer of a denoiser has to carry the noise in order to remove it, and a target that ignores
the noise asks it to drop exactly that.

*Dispersive Loss needs no positives.* In the authors' words, "the regression terms provide predefined targets".
The denoising loss already pulls rows toward what they should encode. The term that helps is pure repulsion
between the rows of a batch, on un-normalized ℓ2 distances, at one block a quarter of the way in.

**A third property is common to all three: the site.** REPA, SRA and Dispersive all act on block outputs, the
residual stream, where features persist and every later layer reads them. REPA and SRA reach it through a
projector. Without SRA's projection head, its gain mostly vanishes (34.2 against 29.1). The projector lets the
stream *contain* the structure without having to *be* clustered.

**ELSA has none of the three properties:**
- it sits on writer inputs, not the stream;
- it is a same-layer pull;
- its own pushes acted on the *centroids* or the assignment, never pairwise on rows (next section).

There is a further reason a writer-input target is weak. A writer site has the degrees of freedom to map its
input onto *any* grid of centroids, so the grid carries no information. Frozen random centroids grokking as fast
as learned ones is exactly what that predicts. This is the sharpest prediction the literature makes for us. The evidence behind it is two
papers at SiT-B scale, not a law.

## mod 97: dynamics, a collapse of unknown cost, and pushes that failed

Under AdamW, on the UFO paper's protocol, ELSA at its best `lam` (swept per site over 0.1–30) groks about 3×
faster than weight decay alone. At the attention site that is about 2× slower than ANNA.

![mod 97 grok steps under AdamW](img/mod97-grok.png)

**The speedup is not structure.**
- **Frozen random centroids**, which never learn, grok as fast at the attention site (38k / 32k against 35k /
  37.5k).
- **A residual PCA regularizer** that compresses as hard gives no speedup.
- **UsuiTrack** groks in 3.5k steps on its own, 30× faster than AdamW, and ELSA adds nothing there.

Our hypothesis is that the term's scale-invariant gradient pushes AdamW out of its lazy regime. A norm-bounded
optimizer never enters that regime. The levers on this task are the optimizer and its weight bounds.

**The collapse is measured; its cost is not.** Without ELSA, block 1's MLP hidden layer keeps building signal
directions after grokking: the count above a shuffled null rises to 63–79. With ELSA there (`lam` .1, P 10) it
ends at 4–9.

Two observations followed:
- **A shortcut.** ELSA normalizes rows but not channels, so one channel can inflate until all rows look alike.
  Across ELSA arms, one unit reached up to 98 % of the variance.
- **Closing it made things worse.** With standardized channels, the effective rank fell further: 3.7–6.9,
  against 18–53 on plain rows and 57–66 without ELSA.

![block-1 MLP signal count and effective rank over training](img/mod97-collapse.png)

Our reading: a nearest-centroid pull is a 1-sparse code, and an MLP hidden layer in superposition writes each
token as a sparse *sum* of features. Validation accuracy stays at 100 % in every arm, though. By the writer
argument above, this collapse may be harmless. We have no measurement either way.

**ELSA's own pushes failed:**
- **Uniform repulsion between centroids.** The rows sit in a narrow cap of the sphere, and repulsion only drove
  dead centroids further out of it. Two of four AdamW MLP arms never grokked.
- **Conscience**, a usage-based push on the assignment, removed most of the attention speedup (35k → 84k / 129.5k)
  and was neutral under UsuiTrack.

**A spectral push on the activations did a little.** A separate residual PCA push flattens the spectrum of the
residual itself. It gave a mild speedup, 88k / 86k against 111k / 101k, and nothing when combined with the PCA
pull (101.5k / 104.5k). Pairwise repulsion between rows, which is what Dispersive does, was never tried on
mod 97.

## The toy: shape matters, and the network does not use the structure

mod 97 cannot say which structure *would* help, so we built a world where we know:
- **Latents:** 2048 nonnegative sparse latents, about 8 active.
- **Input:** the latents through a random dictionary into 256 dimensions, plus noise. That is 8× superposition.
- **Targets:** 64 dense linear readouts of the latents. Predicting them requires sparse inference.

**The structure is findable without a teacher.** With no network at all, the pipeline reaches FVU .054 from 8192
labels: learn a dictionary on the inputs (|cos| .97 to the true atoms), sparse-code with FISTA, then fit a linear
readout. The floor, sparse inference with the true dictionary, is .009.

The baseline network is a residual MLP, 8 blocks wide 512, at each size's best tried setting. It reaches the floor
with unlimited data (.0088), but needs between 32k and 131k labels to find the decoder.

Our first baseline (4×256) never could: it reached .19 even with 10M labels. Every regularizer result on it
measured the architecture.

![test FVU against labelled set size](img/toy-ncurve.png)

At 8192 labels, on AdamW, the network memorizes. We screened terms there; two seeds each unless noted:

![screen results](img/toy-screen.png)

- **Shape.** We applied the same dictionary pull to every hidden layer, in standardized channels, and changed only
  k:
  - k = 8 gives **.459**;
  - k = 1 gives .556;
  - task-only is .536 and the best dropout .484.

  On plain rows, k = 8 gives .567 (one seed, λ .01; standardized at the same λ, .471). A k-sparse description
  costs nothing where a 1-sparse one does, and only with channels standardized. Two caveats make the margin over
  dropout provisional:
  - the best λ sits at the edge of the grid;
  - dropout .5 is queued.
- **Source of information.**
  - Aligning a block to the *true latents* of the 8192 labelled rows does nothing (.544): the network memorizes
    richer targets as readily as labels.
  - Aligning to codes from a dictionary learned on 131k extra *unlabelled* inputs gives **.443**, control
    pending.
  - The control that decides between "more inputs" and "learned structure" is still running: the same pool with a
    random dictionary.
- **The gap that matters.** The best network arm gets .443. The pipeline gets .054 from the same labels. No term
  we tried makes the network *use* the structure that is plainly findable.

  The network can learn the inference: it reaches .024 with 131k labels. So the gap is sample complexity. Our
  hypothesis is that the terms shape the representation but do not supply the examples the inference needs.

The linear probes we used to look for the mechanism overfit for every arm, the baseline included. We claim nothing
about how the representation changed.

## What this means for ELSA

Three claims, then one open counter-reading.

0. **Site first.** The geometry real models build lives in the residual stream. Character counts in Gemma-2 form
   a helix at mid depth (Michaud et al., simplex.pub). Belief states over hidden processes form simplices (Shai
   et al. 2024). These shapes are manifolds that SAEs tile with many latents, and they hold only about 1.6 % of
   the raw variance. A term that wants to speed up that geometry has to act where it lives, without collapsing
   the stream. A projector is the known way to do that.
1. **Self-compression terms can speed up a weak optimizer and can constrain a layer's shape.** If they compress,
   the shape must be k-sparse in standardized channels, not 1-sparse. None of this is evidence that they help a
   strong one.
2. **What has helped a DiT without a teacher is spread or information.** Spread is repulsion between rows.
   Information comes from a deeper layer. ELSA as built has neither:
   - its pull is same-layer;
   - its pushes acted on centroids.

   Dispersive suggests that the useful push moves activations apart. ELSA's centroid-level pushes are a different
   force. That is an inference from one paper, not a measurement of ours.

   There is a second reason push matters, specific to UsuiTrack. Its subspace filter, even with Newton-Schulz
   inside, leaves directions outside the tracked subspace without updates. Compression puts more of the
   activations and their deltas inside that subspace, so the tracker captures more. But only a push that is right
   in direction and place lets the model explore new directions for new features.
3. **Counter-reading, untested.** ELSA's centroids are not a within-batch average. They are a slow memory over the
   whole stream, fitted by a dedicated online clustering rule. That rule may find the structure faster than SGD
   finds it through the network. If so, ELSA helps early, before the network has learned the structure itself,
   and should then fade. That is the handover's schedule question (early and fading, against late), and the toy
   can test it with fresh data.

## Next: a toy with the geometry real models build

The sparse-feature toy has no residual stream and no manifold. Its successor is next-token prediction on
hidden-state processes whose belief geometry is known exactly (`experiments/belief_geometry.py`). A small
transformer runs on modded-nanogpt's tuned block with UsuiTrack.
- **Mess3 is the validation.** UsuiTrack reaches R² .997 to the true belief simplex, within .0004 nats of
  Bayes-optimal, in about 100 steps. That reproduces Shai et al.'s geometry, and it leaves no headroom.
- **The test bed is a mixture of 32 sticky HMMs,** one drawn per sequence. Its beliefs form 32 simplices weighted
  by the posterior over components: a galaxy of solar systems, with known ground truth.
  - **Headroom:** after 600 steps, R² is .81 and still climbing.
  - **Scaling:** more components raise the belief dimension past d, which forces superposition.

The order:
1. **Tune the baseline** (UsuiTrack and AdamW grids), and check that it reaches the Bayes loss and the geometry.
2. **Positive controls:** an SRA-style deeper EMA target on the residual through a projector, and the true
   beliefs as an upper bound. If neither speeds up the geometry, the toy cannot see what we are looking for.
3. **Site × shape × force.**
   - **Site:** the residual through a projector, against the writer input.
   - **Shape:** 1-sparse centroids, k-sparse, and local k-NN (ANNA).
   - **Force:** with and without row dispersion.
   - **Measure:** steps until the residual encodes the beliefs.

   ELSA early and fading runs against a passive bank as its control.
4. **nanodit (Daniel's runs):** the handover's lower-`lam` test with the shuffled-null signal count, then the
   residual-site version of whatever survives 3.

## Reproduce

- **mod 97:** `experiments/grok_mod97.py` and `experiments/analyze_geo.py`.
- **Toy:**
  - `experiments/sparse_features.py`, `sf_reference.py` and `analyze_sf.py`.
  - Run directories `sf-reference`, `sf3-capacity`, `sf4-tune` and `sf5-screen`, each with its code snapshot.
- **Figures:** `uv run --with matplotlib python docs/blog/make_figures.py experiments/runs docs/blog/img`.
