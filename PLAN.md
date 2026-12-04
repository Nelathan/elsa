# ELSA research plan

Short index of the active question, fixed baseline, topic files, and ordered next experiments. Detailed run tables live in `docs/topics/<topic>.md`; run outputs live in `experiments/runs/<name>/` (gitignored, with `jobs.txt`).

## The question

Can a cheap, **teacher-free** geometric force on writer linears (or a non-collapsing residual force) speed up structure formation on a strong baseline—REPA's effect without REPA's teacher—before porting winners to `nanodit` and LFM3?

- **What counts as evidence:** convergence speed with ample data on UsuiTrack + warmup-stable-anneal (WSD, live weights after cooldown, no EMA criterion), plus geometry (belief R², effective rank, dead centroids, assignment entropy).
- **Hard constraints** ([docs/handover-2026-12-04.md](docs/handover-2026-12-04.md)):
  - Hold architecture and baseline steady (no switching depth/width without retuning).
  - No disguised L2 weight decay (every new loss must have substantial non-radial gradient under fixed weight norms).
  - No centroid repulsion (push *activations*, never centroids).
  - Top-$k$ superposition (e.g., $k=8$), not 1-sparse hard VQ.
  - Keep rulers (Oracle REPA, SRA) separate from the project.

## Now

**Fixed baseline (`experiments/belief_geometry.py`):** mixture $M=32$ sticky HMMs, $d=256$, 4 blocks, full-rank UsuiTrack `1e-2`, AdamW `1e-3`, warmup 50, linear cooldown `0.2`. Live weights after cooldown; no EMA criterion.

| Reference (live weights post-cooldown) | Baseline | True-belief oracle (ruler) |
|---|---|---|
| 1000-step WSD budget | `.0126 / .0125 / .0123` | `.0097` (1 seed) |
| 3000-step WSD budget | `.0083 / .0074 / .0085` | `.0064 / .0066` |

- **Screening protocol:** 1000-step WSD on seeds 1–2. A **win** requires every seed to reach `gap <= .0118`. Winners advance to seed 3 and 3000 steps. Write the prediction into `docs/topics/belief-geometry.md` before launching.
- **GPU status:** idle; ready for Step 0 once the `main` release is cut.
- **Parked:** SRA depth/site sweeps, further SRA variants, and `nanodit`/LFM3 launches until a teacher-free force wins here.

## Step 0: instrumentation (prerequisite)

Expose writer inputs (`attn_out` and `mlp_out` inputs) in `Block.forward`, rerun baseline on 3 seeds to confirm table parity, and log **Metric Set M** on every experiment:
- **Loss gap:** `loss - Bayes`
- **Belief geometry:** `r2` and `r2_forecast` per site, plus steps to block-3 `r2 >= 0.8`
- **Effective rank:** participation ratio of centered covariance at each writer input and residual site
- **Codebook health** (bank arms): dead-centroid fraction (top-$k$ and top-1), usage entropy `/ log K`, per-row code entropy
- **Scale guards:** activation RMS and largest single-channel variance share per writer input

## Next, ranked by information value

*(Fetch and read the corresponding paper into `sources/<name>/` before implementing any term not yet in `sources/`.)*

1. **Writer-input Top-8 E-means × Dispersive Loss**
   - *Hypothesis:* Un-normalized pairwise $\ell_2$ activation push prevents the rank/nuance collapse that pull causes, and pull + push builds structure neither builds alone (centroids stay passive anchors, zero centroid repulsion).
   - *Change:* `--code-site writer` (128 tiles, $k=8$, RMS-normalized rows), `--codebook emeans`, `--disp-lam`, `--disp-tau`. Arms: pull, push, both at $\lambda \in \{0.1, 1.0\}$. Any winning pull arm gets a frozen-random-centroid control.
   - *Falsifier:* Drop the family if no arm beats `.0118`. Kill an arm if block-2 belief $R^2$ drops $>0.1$ below base, dead centroids $>25\%$, or RMS/top-channel share runs away. If frozen centroids match a winner, it is not learned archetypes.

2. **Spectral-edge causal test on UsuiTrack**
   - *Hypothesis:* UsuiTrack's bulk updates (~70% of step energy in `bg19-edge`) drive its early speedup.
   - *Change:* `--freeze-spectrum none|edge|bulk` — project chosen Marchenko–Pastur directions out of $\Delta W$ on both sides (Kallel et al. Eq. 5, without accumulation), refreshing MP fit every 100 steps, rank-matched bulk control. Test all block matrices, then writers only.
   - *Falsifier:* Fails if bulk removal hurts gap no more than edge removal, or neither moves gap beyond base seed spread. Only if spectrum matters, follow up with a writer spectral-decay / entropy-bound target.

3. **Annealed noisy codebook scaffold after block 1**
   - *Hypothesis:* Injecting a blurry top-8 stencil after block 1 (block-1 output, since token embeddings have only 16 vectors) lets later blocks depend on it so backprop forces block 1 to build it natively, and the gain survives annealing the gate to zero.
   - *Change:* `--code inject --code-layer 1 --inject-off 0.6` (gate decays linearly `1 -> 0` from 30% to 60% of steps), plus a scalar context-gate variant. Log `loss_blind - loss` before and during anneal.
   - *Falsifier:* Stop if `loss_blind - loss < .001` before anneal (scaffold unused). Fails if block-1 $R^2$ isn't above base at gate 0 or the run doesn't win.

4. **Internal Harmax & Lorentz hyperbolic prototypes**
   - *Hypothesis:* Lorentz hyperboloid prototypes win if the component → state hierarchy matters; fixed-$L_2$ internal Harmax wins if archetypes are flat and symmetric.
   - *Change:* `--code-metric euclid|harmonic|lorentz` on Experiment 1's writer banks (fp32 Lorentz with `arccosh` clamped $\ge 1 + 10^{-5}$; UsuiTrack stays on weights). Also log component-marginal $R^2$ and Lorentz radius vs. posterior entropy correlation.
   - *Falsifier:* Drop a geometry if it does not beat both base and Euclidean on gap or block-2 $R^2$ at equal-or-better gap. Stop on non-finite distances or radius saturation.

5. **$SE(n)$ layer-to-layer bridge (placement exception: residual)**
   - *Hypothesis:* A rigid Cayley-parametrized rotation + translation bridge (scale fixed at 1) transfers geometry cleanly without the shearing of linear/MLP heads.
   - *Change:* `--align layer --align-layer 2 --align-target 3 --proj linear|se|mlp` against the live detached block-3 output (no EMA). Log alignment error and head singular-value spread.
   - *Falsifier:* Close the line if `se` does not beat `linear` on block-2 $R^2$ at equal-or-better gap on both seeds.

## Topics

| topic | gist |
|---|---|
| [Belief geometry](docs/topics/belief-geometry.md) | **Active.** 32 sticky HMMs with exact belief simplices and Bayes floor. Oracle REPA cuts gap ~20% and forms geometry 2.3× sooner; same-site self-codes flatten/ignore; depth-4 SRA was EMA averaging; `bg19-edge` confirmed UsuiTrack puts ~70% of step energy in the bulk vs AdamW's ~90% in the edge. |
| [Blog post](docs/blog/structure-from-scratch.md) | Single public write-up linked from `README.md`: what worked, what broke, and why. |
| [nanodit meta channels](docs/topics/nanodit-meta.md) | Weight-only side reading of a5 1-epoch checkpoint: meta reads/writes narrow (PR 390 → 165/640), acting as a broadcast medium; activation probes await the image drive. |
| [Sparse-feature toy](docs/topics/sparse-features.md) | Closed. 8× superposition on AdamW: $k=8$ standardized dictionary pull beats $k=1$ (`.459` vs `.556`). Statement about shape, not speed. |
| [mod 97 microscope](docs/topics/mod97.md) | Closed. AdamW 3× ELSA speedup is matched by frozen centroids; UsuiTrack groks 30× faster with ELSA neutral; ELSA collapses block-1 MLP rank; centroid repulsion broke training. |

## Open questions

- Does a same-site geometric force help when it adds no external information?
- Is a null at depth 4 about the force, or about a toy whose headroom is mostly information rather than shape?
