# Belief geometry: find the geometry real models build, faster

**What changed the picture:**
- **Every DiT term that works acts on the residual stream** (block output), and ELSA does not. REPA and SRA reach
  it through a projector (SRA without the head: 34.2 against 29.1). Dispersive acts on it directly. The projector
  is how they act on the stream without collapsing it: the stream must *contain* the structure, not *be*
  clustered.
- **At a writer input, any centroid grid can be fit.** The MLP has the degrees of freedom to map its input onto
  any grid, so the frozen random centroids grokking just as fast is expected (Daniel). A target the site can
  always fit carries no information.
- **UsuiTrack's subspace filter leaves directions outside the tracked subspace dead,** even with Newton-Schulz
  inside. Compressing x puts more of the activation and its delta into the tracked subspace (molegrad tracks
  both), so capture rises. But without a push that is right in direction and place, new feature directions are
  never explored.
- **The shapes real LMs build** (Michaud et al., simplex.pub/character-counts; Shai et al. 2024):
  - **What:** low-dimensional manifolds of *predictive state*:
    - a helix for character count;
    - octagons and squares for period-8 and period-4 codes;
    - a curve of remaining characters in later layers;
    - belief simplices for hidden-state processes.
  - **Where:** in the residual stream, cleanest at mid depth (layers 11–14 of 42).
  - **How much:** only 1.6 % of the raw variance.
  - **How SAEs see them:** as about 20 latents tiling the curve, with "sparsity determines tiling, not dictionary
    size".

  Not clusters, and not isolated directions. A 1-sparse pull quantizes such a curve, and a pull on raw variance
  mostly acts on everything except it.

**Toy for this question:** next-token prediction on processes whose predictive-state geometry is known exactly.
- **Processes:**
  - Mess3 (belief simplex, Shai et al. 2024);
  - later, the line-wrapping count task (helix; its repo has a generator).
- **Metric:** steps until the residual linearly encodes the belief geometry (R² per layer), and the loss gap to
  the Bayes-optimal predictor.
- **Model:** a small transformer whose block follows modded-nanogpt's tuned block (public, not my design), with
  UsuiTrack. It is checked to reach the Bayes loss and the geometry before any prior is tried.
- **Arms, from the synthesis:**
  - **site:** residual via a projector, against the writer input;
  - **shape:** 1-sparse centroids, k-sparse, local k-NN (ANNA);
  - **forces:** pull in projected space plus row push (Dispersive);
  - **information:** SRA-style deeper EMA target.

## Baseline: `bg1-tune` (mixture M 32, d 256, 4 blocks, 3000 steps, seed 1)

Metrics: gap to the Bayes loss; belief R² per site (embedding, blocks 1–4); steps until block 3's R² reaches .8.

| optimizer | gap @500 | @1000 | @3000 | R² blocks 1–4 @3000 | block 3 R² .8 at |
|---|---|---|---|---|---|
| **UsuiTrack 1e-2, AdamW 1e-3 (chosen)** | **.0365** | **.0253** | .0083 | .27 .59 .85 .71 | 700 |
| UsuiTrack 1e-2, AdamW 3e-3 | .0379 | .0267 | .0086 | .25 .59 .85 .58 | 600 |
| UsuiTrack 3e-3, AdamW 1e-3 | .0477 | .0262 | .0077 | .27 .52 .83 .72 | 1900 |
| UsuiTrack 3e-2 (any AdamW lr) | .055–.059 | .051–.059 | .013–.014 | .17 .50–.54 .83 .66–.75 | 2700–2800 |
| AdamW 3e-3 everywhere | .0472 | .0324 | .0086 | .25 .61 .84 .88 | 800 |
| AdamW 1e-3 everywhere | .0509 | .0309 | .0090 | .27 .63 .86 .87 | 1300 |

- UsuiTrack's edge here is early (gap @500 .037 against AdamW's best .047) and gone by 3000 steps. This task is
  not mod 97: there is no long plateau for UsuiTrack to skip.
- Belief R² peaks at block 3 (.85) under every optimizer; under UsuiTrack the last block sheds belief directions
  (.50–.75), under AdamW it keeps them (.87). Not yet understood.
- No run reaches Bayes (gap .008 at 3000 steps). R² .85 at the best site may be the ceiling for the full joint
  belief: directions that barely change the next-token distribution need not be kept (hypothesis; the
  `loss_teacher` readout of `bg2-oracle` and a longer run will tell).

## RAD (Representation-Augmented Diffusions, 2611.38485, 2026-12-01; read in full minus tables)

- **What it does:** REPA's projector predicts DINOv2 features from the residual after block l (2 of 12 at B/2,
  8 at L/XL). *Additionally* a noised copy of the teacher feature, u = α_t f(x₀) + β σ_t ε, is injected back into
  the residual after block l (normalized, compressed to one control token, AdaLN scale-shift, zero-initialized).
  Later blocks are trained to *read* the representation from step 0. At sampling, u comes from the model's own
  projector. The alignment term is an MSE weighted by SNR (the KL between equal-variance Gaussian policies).
- **Numbers (verified in the text, single seed, 250-step SDE, no CFG):** SiT-B/2 at 400k: REPA 24.4 → Gaussian
  policy 10.3 → flow policy 8.7 → normalization, earlier injection, weighting 7.7. RAD-XL/2 at 150k (FID 5.7)
  beats REPA-XL/2 at 4M (5.9). Training on the *model's own* projection instead of teacher samples: 22.4 against
  12.6. Noise-free teacher controls (β = 0) "heavily degrade". SRA-style internal alignment inside RAD: only
  2–3 FID at B/2.
- **What it says for our question:**
  - The largest lever past REPA is not a better loss on the stream but making the representation *causally used*
    by the later blocks. A REPA loss shapes the residual; injection makes downstream computation depend on it.
  - The injected representation must be better than the model's current state (on-policy halves the gain), and
    noised (so the reader does not over-trust it). For a teacher-free version, the self-target therefore has to
    carry information the current layer lacks: a deeper or EMA view, as SRA found for alignment.
  - Cost: precision up, recall down (diversity), stated by the authors.
- **License:** the code is CC BY-NC-SA 4.0. Implement from the paper, do not copy it.

## Positive controls: `bg2-oracle` (complete)

Chosen baseline, seeds 1 / 2, 3000 steps; REPA and RAD aligned to the *true* beliefs after block 1 or 2, λ .5.
RAD in an LM: no diffusion time, so each sequence draws a noise level s ~ U(0, 1), u = (1 − s) b + s ε, and the
model is told s; evaluation injects the model's own projection at s = .3 and also logs `loss_blind` (s = 1) and
`loss_teacher` (true beliefs at s = .3).

**Expected, written before the runs:**
- REPA oracle raises R² at its site within a few hundred steps by construction; it cuts the gap @500 only if
  building the belief representation is what limits early learning. I expect a modest cut (gap @500 .030 against
  .037), since the baseline already reaches block-3 R² .8 by step 700.
- RAD oracle cuts the gap @500 more than REPA (later blocks learn to read beliefs before the early blocks have
  built them), to perhaps .02. `loss_teacher` below Bayes + .005 would show the reader is nearly perfect, so any
  remaining gap is the projector's.
- If neither moves the gap, this toy's bottleneck is not representation discovery and it cannot judge
  teacher-free terms. Then: scale M (128, belief dimension past d, superposition) or shorten the context
  identification window until it is.

**Result** (gap to Bayes; seeds 1 / 2):

| arm | gap @200 | @1000 | @3000 | block-3 belief R² .8 at | notes |
|---|---|---|---|---|---|
| baseline | .064 / .067 | .025 / .027 | .0083 / .0074 | 700 / 700 | |
| REPA oracle, block 2 | .054 / .052 | .019 / .022 | .0063 / .0066 | 300 / 300 | |
| REPA oracle, block 1 | .060 / .059 | .023 / .024 | .0077 / .0079 | 300 / 400 | |
| RAD oracle, block 2 | .061 / .056 | .022 / .025 | .0074 / .0074 | 300 / 300 | teacher control .0045, blind .010 |
| RAD oracle, block 1 | .075 / .073 | .027 / .028 | .0111 / .0114 | 300 / 300 | teacher .0046, blind .015 |

- **The toy sees a good target:** REPA oracle at block 2 forms the geometry 2.3× sooner and cuts the gap 15–20 %
  throughout. The loss effect is modest: this mixture is only partly representation-limited.
- **My RAD prediction was wrong.** Readers fed the true beliefs reach .0045 above Bayes, but with the model's own
  projection RAD is no better than REPA, and at block 1 worse than the baseline. My LM translation (per-sequence
  s, told to the model) may be the weak part; RAD's own on-policy ablation also loses most of the gain.

## Reading: what the simplex post's spirals and centroids are (verbatim checks in `sources/simplex-character-counts/page.txt`)

- **Centroids are the analysts' tool,** not the model's: the mean residual over tokens with the same character
  count (supervised binning). The count × width centroids lie on "a sheet" at layer 8, "a cone-like shell" at
  layer 11, and "a single curve ordered by characters remaining" from layer 15.
- **Raw activations hide it:** "on synthetic prose, raw activations are loosely ordered by character count. On
  The Pile, they are largely mixed, even in this subspace." The manifold is a conditional mean under everything
  else a token carries.
- **SAE latents tile it,** decoder directions pointing at parts of the helix. L0 10: one contiguous range per
  latent, but "the reconstructed centroids sit at the decoder bias instead of following the helix" for counts
  20–40. L0 60: good reconstruction with clean tuning curves. L0 118: bimodal tuning where "the helix doubles
  back on itself". A 1-sparse code quantizes a curve; a code of moderate k interpolates along it.
- **Coordinate → forecast embedding:** early layers place predictive states by their coordinates, later layers
  by what they predict ("the sheet folds up on itself"; states with equal forecast collapse). Toy transformer
  (4 layers, d 8) and Gemma agree qualitatively.
- **For us:** the last block's belief-R² drop under UsuiTrack may be this fold (hypothesis; `r2_forecast` tests
  it). A pull toward a row's k-sparse reconstruction removes scatter off the tiled manifold and keeps the
  position along it, the unsupervised analogue of a conditional mean. UsuiTrack in `bg1`–`bg3` is never tracked: every
  block matrix steps in its full space. The rank is `rank_fraction · sqrt(m n)` in steps of 32 (at least 32), and
  a matrix goes full once that reaches a quarter of its shorter side. At d 256: `.2` is still full everywhere,
  `.1` tracks qkv and attn_out at 32, `.05` tracks all four at 32.

## Self-code screen: `bg3-code` (done except M 128; k = 128 and inject k = 1 rerun in `bg6`)

Seed 1, block 2, 128 tiles, τ .1: pull k ∈ {1, 8, 128} × λ ∈ {.1, 1}; inject k ∈ {1, 8, 128}; both (k 8, λ .1 /
1); baseline and REPA oracle re-run with `r2_forecast`; M 128 baseline and REPA oracle (beliefs of dimension 384
above d 256, superposition).

**Expected, written before the runs:**
- pull k = 1 behaves like ELSA: geometry flattens (block-2 R² below baseline), gap no better.
- pull k = 8 or soft at λ .1: geometry at block 2 at least baseline, gap at most a small gain; the oracle's .019
  @1000 is out of reach without information.
- inject: the loop either finds a useful code (gap @1000 below .025, and `loss_blind` clearly above `loss`, so the
  readers use it) or collapses to few live tiles. I give it the best chance of the three, at k = 8.
- M 128: the oracle's margin over the baseline widens; if so, it becomes the test bed.

**Result (seed 1; sites are the embedding and blocks 1–4):**

| arm | gap @200 | @500 | @1000 | @3000 | block-3 R² .8 at | belief R² final | forecast R² final |
|---|---|---|---|---|---|---|---|
| base | .064 | .037 | .025 | .0083 | 700 | .27 .59 .84 .71 | .64 .73 .88 .91 |
| REPA oracle, block 2 | .054 | .030 | .019 | .0064 | 300 | .46 .86 .92 .74 | .68 .89 .95 .93 |
| pull k 1, λ .1 | .076 | .038 | .026 | .0083 | – | .13 .35 .78 .71 | .59 .62 .82 .90 |
| pull k 1, λ 1 | .101 | .047 | .031 | .0112 | – | .11 .16 .61 .68 | .49 .52 .73 .87 |
| pull k 8, λ .1 | .075 | .039 | .028 | .0083 | – | .14 .32 .77 .72 | .60 .56 .81 .90 |
| pull k 8, λ 1 | .103 | .047 | .031 | .0111 | – | .10 .13 .58 .67 | .47 .50 .72 .86 |
| inject k 8 | .066 | .038 | .025 | .0087 | 600 | .32 .66 .87 .72 | .65 .76 .89 .91 |
| both k 8, λ .1 | .073 | .040 | .026 | .0090 | – | .15 .32 .78 .72 | .61 .56 .83 .90 |
| both k 8, λ 1 | .097 | .046 | .032 | .0119 | – | .08 .10 .59 .68 | .41 .44 .73 .86 |

- **Pull flattens the geometry, at k 8 as at k 1 (measured).** Block-2 belief R² halves (.27 → .13) at λ .1 and
  collapses at λ 1; block 3 never reaches .8; the gap is no better early and worse at λ 1. The k-sparse span
  did not save the manifold: with 128 tiles learned as a codebook on an unformed residual, the pull fixes the
  residual to the codebook's early, wrong shape. Prediction for k 1 held; for k 8 it failed.
- **Inject k 8 is neutral on the loss and slightly positive on geometry (measured, one seed).** Block-3 R² .8 at
  600 against 700, block-2 R² .32 against .27, gap identical. `loss_blind` (code replaced by noise) is only .0003
  above `loss`: the readers barely use the code. They have no reason to: the code is a function of the same
  residual they already read.
- **What this says (hypothesis, consistent with RAD's on-policy ablation and both bg2 and bg3):** a target or
  injection built from the same site's own state adds no information, so it can only reshape, and the shapes a
  codebook proposes early are worse than the ones the task finds. The useful force has to carry information the
  site lacks: from the future (the data itself), or from deeper in the model (SRA, `bg5`). That is the `bg6`
  question.
- **M 128 (measured, seed 1):** too hard for d 256 in 3000 steps. The gap @3000 is .019 for the baseline and .018
  for the oracle, belief R² at most .28 in both, and the oracle is no faster (384 belief dimensions do not fit
  linearly in 256). Dropped as a test bed; M 32 stays.

## Tracked UsuiTrack: `bg4-tracked` (done)

Seed 1, M 32: baseline at `rank_fraction` .1 and .05 × UsuiTrack lr 1e-2 / 3e-2; at .05 (all tracked at 32): REPA
oracle block 2, pull k 8 λ .1, inject k 8. Question (Daniel): the subspace filter leaves directions outside the
tracked frame dead, so a bottleneck (the 16-token head behind the last block) may starve, and a correct push may
matter more here than in full space. Expected: tracked baseline slower than full space; the oracle's and the
self-code arms' margins larger than in `bg3`.

**Result (seed 1; `.1` runs dropped, Daniel: full rank and all-tracked only):**

| arm, `rank_fraction` .05 | gap @200 | @500 | @1000 | @3000 | belief R² final | forecast R² final |
|---|---|---|---|---|---|---|
| UsuiTrack 1e-2 | .125 | .069 | .047 | .0163 | .27 .47 .66 .78 | .63 .74 .85 .92 |
| UsuiTrack 3e-2 | .101 | .060 | .045 | .0151 | .29 .65 .78 .84 | .64 .81 .87 .93 |
| REPA oracle, block 2 (1e-2) | .110 | .060 | .040 | .0133 | .34 .66 .76 .82 | .66 .84 .89 .93 |
| pull k 8, λ .1 (1e-2) | .144 | .084 | .053 | .0203 | .23 .29 .56 .78 | .62 .65 .80 .91 |
| inject k 8 (1e-2) | .125 | .075 | .050 | .0177 | .27 .50 .65 .77 | .65 .76 .85 .92 |

- **All-tracked at rank 32 is about twice as slow as full space** (gap @3000 .016 against .008); a higher lr
  recovers little. The strongest baseline at d 256 is full rank; later arms run there.
- **The oracle keeps its relative margin** (−18 % @3000, against −23 % in full space), so the tracked regime
  does not make a correct push matter more here. Self-codes stay neutral to harmful, as in full space.
- **The last-block drop is a full-space thing (measured):** tracked runs keep block-4 belief R² at .78–.84,
  full-space runs fall from .84 to .71 between blocks 3 and 4. Forecast R² at block 4 is .91–.93 in both, so the
  full-space last block keeps the part of the belief that matters for the future and discards the rest (the
  forecast is a linear, lower-rank map of the joint belief: components whose futures look alike merge). The
  rank-32 frame does not get that far in 3000 steps. Consistent with Daniel's bottleneck reading (hypothesis).

## Reading: OrthoSphere (Clifford 2026, `sources/orthosphere/`)

- **Claim (page and paper, read):** aligning frozen encoders with unconstrained contrastive heads "erase[s] 32–64%
  of each encoder's original local neighborhoods". Rigid maps onto a shared sphere keep them (intra-modal k-NN
  overlap 1.000). Wide row-orthonormal maps (d* < d) discard nuisance and stay an exact isometry inside the kept
  subspace; on VGGSound they beat converged CLIP (42.2 % against 39.3 %, 5 seeds).
- **Online form:** a local delta pull toward the shared target, then one cubic Newton–Schulz step back to the
  Stiefel manifold. Stable forever for a = η/(1 + φ) ≤ 1/9 (Theorem 1). CumNS keeps a running cross-covariance and
  retracts it by periodic Newton–Schulz polar steps, with no SVD and no replay.
- **What it says for us:** REPA's and SRA's MLP heads are the warping kind. They let the residual satisfy the
  alignment in any warped form, which is a weak constraint on geometry. A rigid head forces the residual to hold
  the target's neighbourhoods isometrically in a subspace, and leaves the rest of the stream free. That is closer
  to "contain the structure, do not become it" than either the MLP head or ELSA's direct pull. The polar
  retraction is the same operation UsuiTrack uses for its steps.

## Self-targets and rigid heads: `bg5-self` (done; seeds in `bg7-sra`)

Seed 1, M 32, full-rank UsuiTrack, block 2, λ .5: SRA 2→4 (MLP head), 2→4 (Stiefel), 2→3, 2→2 (SRA's same-layer
control); REPA oracle with a Stiefel head.

**Expected, written before the runs:**
- SRA 2→4 helps less than the oracle but beats the baseline: gap @1000 about .023 against .025–.027. 2→2 does
  nothing or hurts, as in SRA's table. A null across all SRA arms would mean the EMA's deeper layer carries
  nothing early blocks lack in this toy: 4 blocks may be too shallow for depth to add information.
- Stiefel REPA oracle: block-2 belief R² higher than with the MLP head (the beliefs must sit linearly, at their
  own scale, in a subspace). The loss gain is at least the MLP head's.
- Stiefel SRA 2→4: a stronger constraint. It helps if block 4's geometry is a rotation of what block 2 can
  already hold, and hurts if block 4 is a forecast-folded version of it.

**Result (seed 1; baseline seeds 1 / 2 from `bg2`):**

| arm | gap @200 | @500 | @1000 | @3000 | block-2 R² .8 at | block-3 R² .8 at | belief R² final | forecast R² final |
|---|---|---|---|---|---|---|---|---|
| base (s1 / s2) | .064 / .067 | .037 / .033 | .025 / .027 | .0083 / .0074 | – | 700 | .27 .59 .84 .71 | .64 .73 .88 .91 |
| SRA 2→2 (control) | .068 | .035 | .024 | .0079 | – | 1000 | .17 .55 .83 .70 | .61 .72 .86 .90 |
| **SRA 2→3** | .067 | .033 | **.021** | **.0070** | 1900 | 600 | .43 .81 .89 .72 | .68 .84 .91 .91 |
| **SRA 2→4** | .066 | .032 | **.022** | **.0074** | 1900 | 500 | .43 .82 .90 .73 | .68 .86 .92 .92 |
| SRA 2→4, Stiefel head | .079 | .037 | .024 | .0078 | – | 600 | .52 .73 .90 .75 | .70 .90 .94 .93 |
| REPA oracle, MLP head (`bg2`) | .054 | .030 | .019 | .0064 | 300 | 300 | .46 .86 .92 .74 | .68 .89 .95 .93 |
| REPA oracle, Stiefel head | .050 | .031 | .019 | .0064 | 300 | 200 | .54 .89 .91 .69 | .70 .91 .95 .92 |

- **The first teacher-free force that helps (one seed, so a claim to confirm).** SRA from a deeper EMA block lifts
  block-2 belief R² from .59 to .81–.82 and closes about half of the oracle's gap margin at step 1000 (.021–.022
  against .025–.027 and the oracle's .019). At 3000 it sits at .0070–.0074, inside the baseline's seed spread
  (.0074–.0083). The same-layer control 2→2 does nothing, exactly as SRA's table says. Predictions held.
- **Why it can work where self-codes could not (hypothesis):** the deeper EMA block holds information block 2
  lacks (two more blocks of attention over the context), so the target carries information, as the bg3 lesson
  demanded. The early gap (@200) is not helped: the target is only as good as the EMA's deep layer, which has to
  form first. SRA bootstraps; the oracle does not need to.
- **Rigid heads (measured):** on the oracle, the Stiefel head forms the block-3 geometry sooner (step 200
  against 300) and puts more of it at block 2 (.54 against .46) at the same loss. On SRA it holds more belief
  linearly at block 2 early but trains slower (gap @200 .079): a rigid map to a 256-d target that is itself
  moving is a hard constraint. The prediction held for the oracle and failed for SRA.
- **Seeds 2 and 3 and variants (λ 2, block 1→3, EMA decay .999) are running in `bg7-sra`.**

## Teacher-free future: `bg6-mtp` (done)

The self-code result says the force must carry information the site lacks. The cleanest teacher-free source is
the data's future: a predictive state *is* a sufficient statistic of the future, and here the next tokens'
distribution is linear in the joint belief over (component, state). `--align mtp` has the projector at block 2
predict the next H tokens by cross entropy (multi-token prediction moved to mid depth).

Seed 1, M 32, full-rank UsuiTrack 1e-2, λ .5: block 2 with H ∈ {1, 8, 32}; H 8 with a Stiefel head; block 1 at H
8; block 2 H 8 at λ 2. Plus the bg3 reruns: inject k 1 and k 128, pull k 128 λ .1.

**Expected, written before the runs:**
- H 8 at block 2 forms the geometry sooner than the baseline (block-3 R² .8 by step 500) and lowers the gap
  @1000 to about .022, between the baseline and the oracle: the information is real, but noisy (sampled tokens,
  not distributions).
- H 1 helps less than H 8: next-token alone is what the head already asks for, so H 1 mostly adds a shortcut
  path, while far horizons separate the components (stickiness shows only over many steps).
- H 32 helps the component part of the belief and is noisier; roughly equal to H 8.
- The Stiefel head forces the forecast logits to be a rotation of the residual: if the residual must hold the
  belief linearly, that is the right constraint, and it beats the MLP head on block-2 R².

**Result (seed 1):**

| arm | gap @200 | @500 | @1000 | @3000 | block-2 R² .8 at | block-3 R² .8 at | belief R² final | forecast R² final |
|---|---|---|---|---|---|---|---|---|
| base (s1 / s2 / s3) | .064 / .067 / .070 | .037 / .033 / .035 | .025 / .027 / .026 | .0083 / .0074 / .0085 | – | 700 / 700 / 600 | .27 .59 .84 .71 | .64 .73 .88 .91 |
| MTP block 2, H 1 | .063 | .033 | .023 | .0078 | 1300 | 400 | .46 .84 .90 .73 | .68 .89 .93 .92 |
| MTP block 2, H 8 | .060 | .034 | .024 | .0078 | 1900 | 400 | .44 .83 .90 .73 | .68 .89 .93 .92 |
| MTP block 2, H 32 | .061 | .034 | .024 | .0072 | 3000 | 400 | .41 .80 .90 .73 | .67 .87 .93 .92 |
| MTP block 2, H 8, λ 2 | .065 | .037 | .024 | .0073 | 800 | 400 | .48 .86 .90 .72 | .69 .90 .94 .92 |
| MTP block 2, H 8, Stiefel | .064 | .036 | .024 | .0077 | – | 400 | .52 .79 .91 .72 | .70 .89 .94 .92 |
| MTP block 1, H 8 | .060 | .035 | .024 | .0077 | – | 400 | .60 .75 .89 .72 | .77 .81 .92 .91 |
| reruns: inject k 1 / k 128 | .065 / .065 | .038 / .035 | .025 / .027 | .0085 / .0084 | – | 600 / 600 | ≈ base | ≈ base |
| rerun: pull k 128, λ .1 | .075 | .039 | .026 | .0087 | – | – | .15 .32 .77 .72 | .60 .55 .81 .91 |

- **Mid-depth prediction builds the geometry fast:** block-3 belief R² reaches .8 at step 400 in every MTP arm,
  against 600–700, and block 2 holds .80–.86 against .59. It is the fastest geometry of any teacher-free arm.
- **The loss gains less than the geometry:** gap @1000 .023–.024 against .025–.027, a small edge within reach of
  the seed spread. Faster geometry does not translate one to one into a lower loss here.
- **The horizon does not matter (prediction failed):** H 1, 8 and 32 are alike. What works is an auxiliary
  prediction head at mid depth (early exit), not "the future" as such. In this toy the next token already
  carries most of what separates the beliefs over a run of tokens.
- **The self-code reruns confirm bg3:** soft or 1-sparse injection is neutral, and the soft pull flattens.
- **SRA seeds so far (`bg7-sra`):** 2→3 gap @1000 .021 / .023 / .021 against the baseline's .025 / .027 / .026, and
  @500 .033 / .032 / .030 against .037 / .033 / .035. That is consistent over 3 seeds; at 3000 it is .0070 /
  .0076 / .0077 against .0083 / .0074 / .0085. **SRA is the better loss force, MTP the faster geometry force.**
- **`bg7-sra` complete (block 1→3 lost to an out-of-memory start; rerun in `bg9`):** SRA 2→4 gives .022 / .025 /
  .022 @1000 and .0074 / .0077 / .0078 @3000 (3 seeds), slightly behind 2→3. EMA decay .999 is worse (.024, block 3
  at .8 only at step 900): the target must move with the model. **λ 2 gives .0195 @1000, at the oracle's .019,
  teacher-free** (seed 1), but ends at .0078 @3000, and block-3 R² ends lower (.85). A strong self-target speeds
  the early phase and may hold back the late one, which suggests decaying λ, as REPA and SRA do in practice
  (hypothesis). `bg9` runs λ 1, 2 (seeds 2 and 3) and 5.

## Depth 8: `bg8-deep` (done; EMA-controlled repeat in `bg12-deepema`)

Does the teacher-free gain grow with depth, as SRA's own setting (deep DiTs) suggests? 8 blocks, otherwise as
before: baseline (2 seeds), SRA 3→6 (2 seeds), 3→4, 2→6, REPA oracle at block 3, MTP block 3 H 8.
**Expected:** the oracle's and SRA's margins grow, because a deeper model has more depth for its mid layers to
lag behind; SRA 3→6 beats 3→4 more clearly than at depth 4.

## SRA weight: `bg9-sralam` (done)

| SRA 2→3 | gap @500 | @1000 | @3000 | block-3 R² final |
|---|---|---|---|---|
| base (s1 / s2 / s3) | .037 / .033 / .035 | .025 / .027 / .026 | .0083 / .0074 / .0085 | .84 / .84 / .85 |
| λ .5 (s1 / s2 / s3) | .033 / .032 / .030 | .021 / .023 / .021 | .0070 / .0076 / .0077 | .89 |
| λ 1 (s1) | .031 | .020 | .0071 | .87 |
| **λ 2 (s1 / s2 / s3)** | .031 / .029 / .029 | **.0195 / .021 / .019** | .0078 / .0077 / .0085 | .84–.85 |
| λ 5 (s1) | .031 | .019 | .0085 | .81 |
| block 1→3, λ .5 (s1) | .033 | .022 | .0081 | .88 |
| REPA oracle (s1 / s2) | .030 / .030 | .019 / .022 | .0063 / .0066 | .92 |

- **At λ 2, teacher-free SRA matches the true-belief oracle at step 1000 (3 seeds):** −24 % against the baseline
  (.0198 against .026 mean), and the oracle sits at .019–.022. This is the night's headline.
- **The late phase separates them:** at 3000 the oracle keeps −20 %, and SRA at λ ≥ 2 is back at the baseline,
  with lower block-3 geometry. The self-target is a bootstrap: it pulls block 2 toward what the EMA's block 3
  knows, which helps while block 3 knows more, and becomes a drag once block 2 should grow past it (hypothesis).
  λ 1 sits in between (.020 and .0071).
- **Block 1→3** helps early (.022) and fades by 3000; block 2 is the better site at depth 4.
- `bg10-srastop` tests the bootstrap reading directly: λ 2 decayed linearly to 0 by step 800, 1500 or 3000.
  **Expected:** stop 1500 keeps the early gain (.020 @1000) and ends at λ .5's level or better (≤ .0075 @3000).

## Decay test `bg10-srastop`, and the cooldown confound (important)

**Decay (3 seeds at stop 1500):** decaying λ 2 to 0 does not keep the gain. Once λ is small the gap climbs back to
the baseline's level (.0218 at 2400 against .0224), and @3000 it is .0079. The prediction failed.

**The confound.** Every run uses a constant learning rate, then a linear cooldown over the last 20 % (from step
2400). The gap plateaus during the constant phase, and the cooldown cuts it about 3× for every arm. Comparing at
3000 therefore measures what survives the cooldown, and comparing at 1000 measures the noisy plateau.
`experiments/gap_table.py` (mean over seeds; 1800–2400 averaged over the 3 evals ending there):

| arm | n | @1000 | @2400 (end of constant lr) | @3000 (after cooldown) |
|---|---|---|---|---|
| base | 3 | .0260 | .0224 | .0081 |
| REPA oracle | 2 | .0205 | .0172 | .0064 |
| SRA 2→2 (control) | 1 | .0237 | .0203 | .0079 |
| SRA 2→3, λ .5 | 3 | .0219 | .0186 | .0074 |
| SRA 2→3, λ 2 | 3 | .0198 | **.0159** | .0080 |
| SRA 2→3, λ 2 → 0 by 1500 | 3 | .0214 | .0218 | .0079 |
| MTP block 2, H 8 | 1 | .0235 | .0211 | .0078 |
| depth 8: base | 2 | .0258 | .0224 | .0078 |
| depth 8: SRA 3→6 | 1 | .0209 | .0192 | .0072 |
| depth 8: REPA oracle | 1 | .0189 | .0182 | .0061 |

- On the plateau, SRA λ 2 sits 29 % below the baseline, below even the oracle. After the cooldown nothing is
  left. The oracle keeps a 20 % margin through the cooldown.
- **Hypothesis: SRA's gain here is mostly the EMA's averaging.** Distilling toward the EMA model's features
  imports the EMA's lower-noise solution while the lr is high. The cooldown reduces the same noise, so the two
  do not stack. The same-layer control 2→2 also gains on the plateau (.0203), which fits: it carries no deeper
  information, only the average. The oracle carries information, so it stacks.
- **What it means for the question:** "convergence speed on the strongest baseline" must include the lr
  schedule. With a cooldown, the teacher-free gain so far is at most a few percent at 3000 (λ .5: .0074 against
  .0081, inside 2σ of 3 seeds), while the oracle's is real.
- **`bg11-emactl` (running):** logs `gap_ema`, the baseline's own EMA weights' loss. If the base EMA sits near
  .016 on the plateau, the SRA gain is the EMA's. Also budget runs: 1000 steps with their own cooldown, base
  against SRA λ 2 and the oracle. That is the honest convergence-speed test.

## EMA control and budgets: `bg11-emactl` (done) — the verdict on SRA here

| | step 1000 | step 2400 (constant lr) | step 3000 (after cooldown) |
|---|---|---|---|
| base, live weights (3 seeds) | .0252 / .0269 / .0260 | .0234 / .0216 / .0208 | .0081 / .0076 / .0084 |
| **base, its own EMA weights** | .0126 / .0119 / .0121 | **.0092 / .0093 / .0089** | .0075 / .0073 / .0078 |
| SRA 2→3 λ 2, live (2 seeds) | .0195 / .0208 | .0147 / .0158 | .0078 / .0078 |
| SRA 2→3 λ 2, EMA weights | .0124 / .0128 | .0079 / .0087 | .0072 / .0076 |

| 1000-step budget, its own cooldown | gap @1000 |
|---|---|
| base (2 seeds) | .0126 / .0125 |
| SRA 2→3 λ 2 (2 seeds) | .0120 / .0130 |
| REPA oracle (1 seed) | **.0097** |

- **Confirmed: SRA's loss gain in this toy is the EMA's averaging.** The baseline's own EMA weights sit at .009
  on the plateau, far below anything SRA's live weights reach. EMA against EMA, SRA is within noise (.0083
  against .0091 at 2400, .0074 against .0075 at 3000). With an honest 1000-step budget, base and SRA are
  identical, and the oracle is 23 % better.
- **What remains of SRA is geometry:** block 2 holds .80 belief R² against .59, at no loss gain.
- **Why (reasoning, not measured):** in this toy everything there is to learn arrives through the next-token
  loss, so a self-target cannot add knowledge, only reroute gradient. The oracle helps because it hands over
  the world model: the 32 HMMs' structure, which the model otherwise extracts from data slowly. A teacher-free
  force can then only help where optimization is the bottleneck (poor conditioning, a weak signal reaching
  early blocks in deep nets), not where information is.
- **For SRA's DiT result:** its own ablation shows the EMA carries much of it there too (plain-copy teacher,
  α = 0: 35.7, worse than the 33.0 baseline; with EMA: 29.1). Its cleaner-noise teacher is real privileged
  information, which the toy's teacher lacks (31.1 → 29.1). Whether SiT's baseline FID is taken with EMA
  weights decides how much of SRA's gain is averaging. **Checked (`sources/sra-paper/paper.txt`):** the paper does not
  say which weights it samples with. Appendix F says "the EMA model is often used solely for evaluation" in
  other work, and SiT/REPA, whose code it builds on, sample with EMA weights, so its baselines are most likely
  EMA-evaluated, and its gain is on top of averaging (likely, not verified). Training runs at constant lr 1e-4
  with no cooldown. Its EMA decay is .9999 in the text and Table 6, but .999 in the settings table. A teacher
  at α = 0 is worse than the baseline (35.7 against 33.0).
- **`bg12-deepema`:** the same EMA-controlled comparison at depth 8, where conditioning could matter, plus
  1000-step budgets.

## Privileged self-target: `bg13-srashift` (done)

SRA's DiT teacher sees a *cleaner* view of the same sample, which is privileged information available only in
training. The toy's SRA teacher saw the same tokens, so it could only average. `--sra-shift k` takes the EMA's
block-3 state at position t + k as the target for block 2 at t. It has read k more tokens, a smoothed posterior
that knows more about the hidden state at t than any causal filter. Teacher-free, label-free.

The runs are 1000-step budgets with their own cooldown, against bg11's base (.0126 / .0125) and oracle (.0097):
shift 1, 4 and 16 at λ 2 (shift 4 on 2 seeds), shift 4 at λ .5, and one 3000-step run with the EMA readout.

**Expected:** if the night's reading is right (only information speeds the loss), shift > 0 beats the base budget
clearly (about .011). Shift 16 helps the component part most, but its target is the least predictable from t.
If shift 4 is still at .0125, then privileged information in this form does not transfer through a feature
target, and the oracle's advantage is that its target is the *current* belief, which the model can represent.

## Depth 8 results (`bg8-deep`, complete) and first privileged-target budgets

| depth 8 | n | @1000 | @2400 (constant lr) | @3000 (after cooldown) | belief R² final, sites 1–8 |
|---|---|---|---|---|---|
| base | 2 | .0258 | .0224 | .0078 ± .0002 | .13 .25 .40 .58 .74 .84 .91 .75 |
| SRA 3→6, λ .5 | 2 | .0222 | .0190 | **.0070 ± .0001** | .14 .45 .80 .80 .80 .84 .91 .75 |
| SRA 2→6 | 1 | .0220 | .0197 | .0071 | .40 .78 .77 .77 .78 .84 .91 .75 |
| SRA 3→4 | 1 | .0231 | .0211 | .0074 | .13 .27 .54 .54 .69 .82 .91 .74 |
| MTP block 3, H 8 | 1 | .0224 | .0210 | **.0068** | .14 .50 .84 .85 .86 .88 .91 .76 |
| REPA oracle, block 3 | 1 | .0189 | .0182 | .0061 | .35 .67 .91 .91 .91 .91 .92 .77 |

- **At depth 8 the teacher-free gains survive the cooldown** (−10 % for SRA 3→6 on 2 tight seeds, −13 % for MTP
  on 1 seed; the oracle −22 %), unlike depth 4 where they vanished. This fits the conditioning reading: in a
  deeper net the middle blocks are slow to form the geometry (base block-3 R² .40 at the end), and a mid-depth
  force fixes that. A deeper target is better (3→6 over 3→4), as in SRA's table. `bg12` checks the EMA and
  1000-step budgets.
- **Privileged target, 1000-step budgets (depth 4):** shift 1 gives .0111, and shift 4 gives .0111 / .0119,
  against base .0126 / .0125, unshifted SRA .0120 / .0130 and the oracle .0097. That is about −9 %,
  between base and oracle, as predicted. The EMA weights agree (.0109–.0113 against .0116–.0123).
  The first teacher-free loss gain at depth 4 that survives a fair budget, though small and on few seeds.

**`bg13` complete (depth 4):**

| 1000-step budget | gap @1000 (live / EMA) |
|---|---|
| base (s1 / s2) | .0126 / .0125 (EMA .0123 / .0116) |
| SRA 2→3 λ 2, no shift | .0120 / .0130 |
| shift 1, λ 2 | .0111 (EMA .0110) |
| shift 4, λ 2 (s1 / s2) | .0111 / .0119 (EMA .0113 / .0109) |
| **shift 16, λ 2** | **.0107** (EMA .0110) |
| shift 4, λ .5 | .0118 |
| REPA oracle | .0097 |

- 3000 steps, shift 4, λ 2 (seed 1): .0073 after the cooldown, and **.0068 on its EMA weights**, against the
  baseline's EMA at .0073–.0078. A gain that survives both the cooldown and the EMA: the shifted target is the
  first teacher-free force at depth 4 that does.
- The farther the teacher looks ahead, the more it helps (shift 16 best, 1 seed), though block-2 geometry is
  less linear-in-belief at 16 (.70): the target is the smoothed belief, not the filter.
- **Reading:** the night's thesis holds in both directions. A self-target speeds the loss when, and only when,
  it carries information the student lacks (here: tokens it has not read), or when depth leaves the middle
  of the net under-trained. The size is about half the oracle's.

## Fair-test budgets, seeds (`bg12-deepema` budgets, `bg14-budgets` depth 4; depth-8 jobs re-queued one at a time, 5.6 GB each)

| 1000-step budget | gap per seed (EMA) | mean |
|---|---|---|
| depth 4 base | .0126 (.0123) / .0125 (.0116) / .0123 (.0115) | .0125 (.0118) |
| depth 4 shift 1, λ 2 | .0111 (.0110) / .0117 (.0109) / .0114 (.0108) | .0114 (.0109) |
| depth 4 shift 4, λ 2 | .0111 (.0113) / .0119 (.0109) / .0108 (.0102) | .0113 (.0108) |
| depth 8 base | .0116 (.0111) / .0124 (.0108) | .0120 (.0110) |
| depth 8 SRA 3→6, λ .5 | .0105 (.0104) / .0108 (.0097) | .0107 (.0101) |

Both survivors are about −10 % live and −8 % on EMA weights, about half the oracle's −22 %.

## Depth 8, 3000 steps with the EMA readout (`bg12-deepema`, 3 seeds)

| depth 8 | @2400 live / EMA | @3000 live | @3000 EMA |
|---|---|---|---|
| base | .0241 .0225 .0219 / .0086 .0089 .0084 | .0076 .0079 .0076 (mean .0077) | .0071 .0075 .0070 (mean .0072) |
| SRA 3→6, λ .5 | .0202 .0184 .0185 / .0080 .0079 .0074 | .0072 .0069 .0073 (mean .0071) | .0068 .0067 .0066 (mean .0067) |

**At depth 8, SRA survives the cooldown and the EMA on every seed:** −8 % live, −7 % EMA. The seeds do not
overlap: SRA's worst EMA is .0068, the baseline's best .0070. With the 1000-step budget (−11 %), this is the
night's firmest teacher-free gain, and it is the one SRA's paper relies on: depth.

## Depth-8 budgets (`bg14-budgets`, 2 seeds each)

| depth 8, 1000-step budget | gap per seed (EMA) | mean (EMA) |
|---|---|---|
| base | .0116 (.0111) / .0124 (.0108) | .0120 (.0110) |
| SRA 3→6 | .0105 (.0104) / .0108 (.0097) | .0107 (.0101) |
| SRA 3→6, shift 4 | .0105 (.0099) / .0109 (.0096) | .0107 (.0098) |
| MTP block 3, H 8 | .0110 (.0103) / .0118 (.0103) | .0114 (.0103) |
| REPA oracle, block 3 | .0089 (.0089) / .0092 (.0084) | .0091 (.0087) |

- At depth 8 the look-ahead adds little on top of the deeper target (EMA .0098 against .0101): the depth gain
  and the information gain overlap rather than add, here.
- MTP gains about half of SRA's at depth 8 (−5 % live, −6 % EMA).
- The oracle's margin grows with depth: −22 % at depth 4, −24 % at depth 8 (EMA −21 %).

## Depth 12: `bg15-depth12` (done)

Does the teacher-free gain keep growing with depth (depth 4: about 0, depth 8: −8 %)? 12 blocks, SRA 4 → 9 (a third
to three quarters, as SRA's B config 3 → 8 of 12), 1000-step budgets (2 seeds, plus the oracle at block 4), and
3000 steps (3 seeds) with the EMA readout. **Expected:** the gain grows to about −12 % at 3000 on EMA weights, and
the baseline's mid-depth geometry is weaker still.

**Result:**

| depth 12 | @3000 live (per seed, mean) | @3000 EMA (per seed, mean) | 1000-step budget live (EMA) |
|---|---|---|---|
| base | .0076 .0074 .0082 → .0077 | .0071 .0071 .0075 → .0072 | .0119 / .0112 → .0116 (.0106) |
| SRA 4→9, λ .5 | .0067 .0066 .0070 → **.0068 (−12 %)** | .0060 .0063 .0062 → **.0062 (−14 %)** | .0107 / .0107 → .0107 (.0100) |
| REPA oracle, block 4 | – | – | .0089 (.0086), 1 seed |

**The teacher-free gain grows with depth** (3000 steps, EMA weights, 3 seeds each): depth 4 about 0, depth 8
−7 %, depth 12 −14 %. The seeds don't overlap at 12 either (SRA's worst .0063, the baseline's best .0071).
The prediction (−12 %) held. The 1000-step budget gain stays at about −8 % across depths: depth pays later in
training.

**The geometry tells why.** The baseline's belief R² climbs slowly through depth (.13 .21 .27 .40 .50 .59 .72 .80
.86 .90 .92 .78): no block holds the belief state cleanly until the last third. SRA installs it at block 4 and
carries it as a plateau (.53 .82 .82 .81 .82 .82 .85 .89 .92 .77): the middle of the net works *on* a formed
state instead of slowly forming it. That is the "contain the structure early" picture from the handover,
measured.

## Depth 16 and the depth-12 site sweep: `bg17-depth16`, `bg16-sites` (sites done; depth 16 rerunning)

- Depth 16 (2 seeds): base against SRA 5 → 12. **Expected:** the gain keeps growing, to about −18 % on EMA
  weights.
- Depth 12 sites (2 seeds each, all λ .5), against 4 → 9: 2 → 9 (an earlier student), 6 → 9 (a later student),
  4 → 11 (a deeper teacher), 4 → 6 (a shallow teacher). **Expected:** the gain tracks the teacher's depth more
  than the student's site (SRA's table: depth carries it). 4 → 6 is the weakest, and 4 → 11 is about equal to
  4 → 9, because the last blocks fold the belief into a forecast. This sweep tells nanodit where to put the
  student and the teacher.

**Depth 16, first try:** all 4 jobs ran out of memory on their own (10.2 GB during the eval, which follows the
training step). Rerun with `--grad-checkpoint` (block activations recomputed in backward; same math), 3 seeds per
arm.

### Site sweep results (`bg16-sites`, 2 seeds; 4 → 9 and base from `bg15`, 3 seeds)

| depth 12, SRA λ .5 | gap_ema @3000 | live @3000 | gap_ema @2400 (plateau) | R² plateau (blocks after the student) |
|---|---|---|---|---|
| base | .0072 (.0071–.0075) | .0077 | .0088 | none, slow climb .13 → .86 |
| 2 → 9 (early student) | .0068 (.0065, .0071) | .0072 | .0081 | .79 from block 2 |
| **4 → 9** | **.0062** (.0060–.0063) | .0068 | .0077 | .82 from block 4 |
| 6 → 9 (later student) | .0063 (.0064, .0062) | .0067 | .0081 | .79 from block 6 |
| 4 → 11 (deeper teacher) | .0062 (.0060, .0065) | .0067 | .0078 | .85 from block 4 |
| 4 → 6 (shallow teacher) | .0070 (.0069, .0071) | .0073 | .0086 | .60 from block 4 |

- **Predictions:** 4 → 6 weakest, confirmed (within noise of base). 4 → 11 ≈ 4 → 9, confirmed. The gain tracks
  the teacher's depth more than the student's site: half right. Moving the student later (6) costs nothing, but
  moving it to block 2 loses about half the gain, which I didn't predict.
- **Mechanism, and the nicest thing in the sweep:** the student's plateau takes the teacher's own geometry. In the
  baseline at 3000, block 6 holds R² .60, block 9 .86 and block 11 .92. The SRA plateaus are .60, .79–.82 and .85:
  SRA *copies* the deeper block's state down to the student, slightly lossily, and the blocks in between carry it. So the teacher
  must already hold the formed state, which means the last quarter of the net, and the gain is how much earlier
  that state becomes available.
- **Why block 2 loses:** at block 2 the copy is slightly worse (.79), and it leaves only 2 blocks to build it from
  the tokens. A third to a half of the way in is the range that works.
- **For nanodit (24 blocks):** student at 8–12, teacher at about 18 (three quarters), not 16. A teacher at half
  depth (the 4 → 6 analogue) buys nothing.


## Is the depth gain a speedup or an end-point? `bg18-long12` (queued after depth 16)

Depth 12 at 6000 steps (twice the budget, own cooldown), base against SRA 4 → 9, 2 seeds. **Expected:** a
speedup, not a better end-point. The baseline closes part of the gap (SRA's EMA gain shrinks from −14 % to about
−7 %), and the baseline at 6000 sits near SRA at 3000, i.e. SRA is worth about 1.5–2× steps at this depth. If the
gain holds at −14 %, SRA's copied state is a better solution the baseline doesn't find, which is the stronger claim.

### Depth 16 results (`bg17-depth16`, 3 seeds, `--grad-checkpoint`)

| depth 16 | @3000 EMA (per seed → mean) | @3000 live | @1000 EMA |
|---|---|---|---|
| base | .0078 .0072 .0074 → .0075 | .0081 | .0112 |
| SRA 5 → 12 | .0064 .0062 .0068 → **.0065 (−13 %)** | .0070 (−14 %) | .0101 (−10 %) |

- **The prediction (−18 %) missed:** the gain levels off between depth 12 (−14 %) and 16 (−13 %). The seeds
  don't overlap (SRA's worst .0068 against the baseline's best .0072).
- **The depth-16 baseline is worse than depth 12's** (.0075 against .0072 on EMA weights). Extra depth hurts at
  the depth-4 lr. This supports the review's point that the deep baselines are under-tuned, and part of SRA's
  gain may be repairing that. The depth-12 lr sweep has to come before any further depth claim.
- Geometry: the same picture. The baseline climbs .13 → .92 over 15 blocks, while SRA plateaus at .83 from
  block 5 to 11.

## Where the steps land in the weight spectrum: `bg19-edge` (done)

Prompted by Kallel et al. (arXiv 2611.38717; `docs/reading-2026-12-04-spectral-edge.md`). Depth 4, tuned
UsuiTrack against AdamW 3e-3, 2 seeds each, with weights and the task-loss gradient saved at 11 steps
(`--snapshots`). `experiments/spectral_edge.py` fits the MP bulk per matrix at each snapshot and splits each window's
gradient (at its start), the gradient's polar factor and the actual step into the part involving the upper
edge. Output: `experiments/runs/bg19-edge/spectral_edge.txt`. Means over matrices with an edge, 2 seeds.

| random-init matrices (qkv, mlp_in), window | edge modes | entries | grad | msign(grad) | step | step / grad |
|---|---|---|---|---|---|---|
| UsuiTrack 100 → 200 | 13 | .07 | .39 | .08 | .13 | .35 |
| UsuiTrack 500 → 1000 | 31 | .15 | .63 | .17 | .26 | .41 |
| UsuiTrack 2400 → 3000 | 35 | .17 | .68 | .20 | .32 | .47 |
| AdamW 100 → 200 | 18 | .09 | .86 | .11 | .69 | .80 |
| AdamW 500 → 1000 | 37 | .18 | .89 | .21 | .79 | .89 |
| AdamW 2400 → 3000 | 64 | .30 | .92 | .35 | .90 | .97 |

The zero-init matrices (attn_out, mlp_out) show the same split: UsuiTrack steps .30–.33 at conversion about .5;
AdamW .92–.94 at .95.

- **The prediction held.** AdamW passes the edge concentration through almost one to one (conversion .8 → .97),
  so its steps sit 80–90 % in the edge, the paper's picture. UsuiTrack halves it (conversion .35–.47), and its
  steps sit only about 2× above the edge's share of entries. Most of Usui's step goes to the bulk.
- **It compounds: the rich-get-richer loop runs under AdamW and is damped under Usui.**
  - AdamW's edge keeps growing (18 → 64 modes per matrix), and its gradient concentrates ever more there
    (.86 → .92).
  - Usui's edge stops at about 35, and its gradient stays at .63–.68 in the edge.
  - Same task, same loss at 3000 (gap_ema Usui .0076/.0072, AdamW .0084/.0073); different weights.
- **The step is not just msign of the gradient.** Its share (.26–.32) sits between the one-shot polar factor
  (.17–.20) and the gradient (.63–.68). Over a window, the coherent edge directions add up while the bulk part
  varies, and the frame and momentum play in too (hypothesis).
- **Speed:** Usui is faster early here (gap @500 .035 against .047; bg1). Whether the bulk steps *cause* that is
  not shown. **The test:** project the edge, or as many bulk directions, out of Usui's steps (Eq. 5 of the
  paper, without accumulation) and compare loss curves.

### `bg18-long12` results (depth 12, 6000 steps with its own cooldown, 2 seeds)

| depth 12 | EMA @6000 (per seed → mean) | live @6000 | for reference: EMA @3000 in the 3000-step runs |
|---|---|---|---|
| base | .0059 .0058 → .0058 | .0064 | .0072 |
| SRA 4 → 9 | .0052 .0053 → **.0052 (−10 %)** | .0057 (−11 %) | .0062 |

- **Prediction half right.** The gain shrinks with twice the steps (−14 % → −10 %) but does not halve, and the
  seeds still don't overlap. The baseline at 6000 (.0058) passes SRA at 3000 (.0062). So SRA is worth less than
  2× steps at this depth, roughly 1.5× by the end-points (estimate).
- **The baseline's geometry stays a slow climb even at 6000** (.14 .22 .28 .42 .45 .58 .72 .77 .84 .88 .91),
  while SRA keeps its plateau (.80–.83 from block 4). Twice the steps don't make the baseline form the state early.
- This still doesn't settle the lr question: both arms used depth 4's lr.
