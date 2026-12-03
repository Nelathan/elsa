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

## Positive controls: `bg2-oracle` (running, launched 2026-12-03 late)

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
