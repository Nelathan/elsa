# Trying to Build REPA Without a Teacher: What Worked, What Broke, and Why

REPA showed that a diffusion transformer trains an order of magnitude faster once an early layer is shown what good internal geometry looks like (via a frozen DINOv2 teacher). That raises an obvious, greedy question: **can a model find that structure itself—from its own activations, with no external teacher—and get faster pretraining for free?**

**ELSA** (*E-means Local Spherical Alignment*) started as our first concrete attempt: keep $K$ persistent spherical centroids at every residual **writer input** (`o_proj`, `out_proj`, `w_down`), assign each normalized token activation to its nearest centroid, and pull it in. Forward is identity; backward is one opaque Triton op that costs ~0.6% step time and +23 MB transient VRAM on a 1.7B model.

What followed was a week of microscopes, killed hypotheses, and four surprisingly sharp lessons about activation geometry, optimizers, and what a regularizer can—and cannot—actually add.

---

## 1. The First Reality Check: Black Holes vs. Solar Systems

Our first real test was a 240M-parameter DiT (`nanodit`) with ELSA pulling every step on every writer input. After ~2k steps (0.3% of a full run) we stopped it because the pull was too strong:
- Writer activations tightened sharply onto their centroids (`mean_cos` 0.97), with effective $K \approx 34$ of 64 (not codebook collapse—touching the residual stream directly collapses, which is why ELSA stays on writers—just over-compression at too high a $\lambda$).
- Loss was `+0.02` worse than baseline.
- Yet generated samples *didn't break*: high-$t$ global structure looked fine, while mid- and low-$t$ fine detail degraded.

That split gave us our core mental model. Pull-only clustering turns centroids into **black holes** that squeeze within-cluster nuance and starve unused centroids. What we actually want is a **galaxy of solar systems**: tight local neighborhoods around archetypes that still preserve compositional nuance inside each system, with empty space between unrelated systems.

---

## 2. Plot Twist #1 (mod 97): The Optimizer Ate Our Regularizer

ELSA originally looked great on `mod 97` grokking: under AdamW, it grokked **~3× faster** than weight decay alone (35k vs. 101–111k steps at the attention site). Then we ran the controls.

![mod 97 grokking under AdamW](img/mod97-grok.png)

1. **Frozen random centroids grokked just as fast** (32k / 38k vs. 35k / 37.5k). The speedup wasn't learned archetypes—it was optimization dynamics, nudging AdamW out of its lazy regime.
2. **[UsuiTrack](https://github.com/Nelathan/usuitrack) grokked in 3.5k steps on its own—30× faster than AdamW**—because its hyperspherical weight norms eliminate radial weight drift on step 1. On top of UsuiTrack, ELSA added nothing.
3. **Every ELSA MLP arm quietly collapsed block-1's feature spectrum.** Without ELSA, block-1's MLP hidden layer keeps building signal directions above a shuffled random-matrix null (63–79 directions). With ELSA (`lam` 0.1, `P` 10), it collapsed to **4–9**—and because ELSA normalizes rows but not channels, a single hidden unit inflated to carry up to **98%** of the variance. Standardizing channels closed that shortcut, but drove effective rank even lower (3.7–6.9 vs. 57–66).

![block-1 MLP signal count and effective rank](img/mod97-collapse.png)

4. **Repelling centroids broke training.** Our first instinct to fix "black holes" was log-energy repulsion between centroids. Because activations live in a narrow cap on the sphere, repulsion shoved unused centroids into empty off-manifold space, dragging activations away from the data manifold. Two of four AdamW MLP arms never grokked at all. **Lesson:** centroids must stay passive empirical anchors; if you want push, you have to push *activations*, never centroids.

---

## 3. Plot Twist #2: 1-Sparse Kills Superposition, Top-$k$ Preserves It

`mod 97` couldn't tell us *which* shape helps when features live in superposition, so we built a synthetic world with known ground truth: 2048 sparse latents (~8 active) projected into 256 dimensions (8× superposition) plus noise.

Holding everything fixed and changing only the sparsity $k$ of the dictionary pull on standardized channels:
- **$k = 1$ (hard VQ, ELSA's original shape):** `0.556` FVU — *worse* than task-only (`0.536`).
- **$k = 8$ (top-$k$ superposition):** **`0.459` FVU** — beating both task-only and dropout (`0.484`, two seeds each).

![sparse-feature screen](img/toy-screen.png)

The geometry matches the intuition: hard 1-sparse assignment forces a superposed hidden layer to pick one archetype and erase the rest. Pulling toward a small **top-$k$ local simplex** preserves compositional superposition inside each solar system while still carving out empty space between them.

---

## 4. Plot Twist #3: The Information Rule (Belief Geometry)

Real transformers don't just store sparse dictionaries—their residual streams build continuous predictive-state manifolds (simplices, helices). So we built a fast next-token microscope on a mixture of **32 sticky HMMs** (`experiments/belief_geometry.py`), trained with UsuiTrack, where both the Bayes-optimal loss and the exact belief simplex at every token are known.

Three sharp results fell out:
- **Real information pays off immediately.** Aligning block 2 to the *true* beliefs through a projector (an oracle REPA upper bound) forms the belief geometry **2.3× sooner** and cuts the loss gap by **~20%** (`.0097` vs `.0125` on a 1000-step budget), surviving every schedule control.
- **Same-site self-codes add no information.** Pulling the residual toward a codebook learned from that same site flattened the belief simplex (`R²` `.27 → .14` for both $k=1$ and $k=8$). Injecting the code back into the residual as a feedback loop was neutral—later blocks ignored it (swapping it for noise cost `.0003` loss).
- **Averaging can masquerade as structure.** Distilling block 2 toward a deeper block of an EMA copy (SRA-style) looked like it matched the oracle on the constant-lr plateau—until the lr cooldown and the baseline's own EMA weights erased the entire depth-4 gain. A self-target only beat the fair budget when it carried genuinely new information the student didn't have yet (e.g., reading tokens ahead: `-10%` loss gap, 3 seeds).

---

## 5. Plot Twist #4: Why UsuiTrack Is So Hard to Beat

Prompted by Kallel et al.'s spectral-edge analysis (*A Spectral Perspective on Catastrophic Forgetting*, arXiv 2611.38717), we measured where AdamW and UsuiTrack actually put their weight updates relative to each matrix's Marchenko–Pastur bulk:

| Random-init matrices (late window, 2 seeds) | Edge modes | Gradient in edge | Step in edge | Step / Grad |
|---|---:|---:|---:|---:|
| **AdamW** | 64 | 92% | **90%** | **0.97** |
| **UsuiTrack** | 35 | 68% | **32%** | **0.47** |

AdamW feeds a rich-get-richer loop: gradients concentrate in the spectral edge, AdamW passes ~97% of that concentration straight into the weight step, and the edge keeps growing. UsuiTrack's Newton–Schulz orthogonalization cuts that conversion in half, sending **~70% of each update into the bulk** and capping edge growth.

That reframes the whole regularizer problem: on top of a norm-bounded, bulk-exploring optimizer like UsuiTrack, a naive compression force fights the very mechanism that makes the optimizer fast.

---

## 6. Where We Go Next

Everything that broke narrowed the search space dramatically. We now know what *not* to build (same-layer 1-sparse pull, centroid repulsion, disguised weight decay, or wins over AdamW) and what actually deserves testing next on our UsuiTrack baseline:

1. **Activation push (Dispersive Loss) + Top-$k$ E-means:** push *activations* apart with un-normalized $\ell_2$ pairwise repulsion (*Diffuse and Disperse*, Wang & He 2025) while keeping centroids as passive anchors.
2. **Internal Harmax & Lorentz hyperbolic prototypes:** fixed-$L_2$ distance prototypes inside writer layers (moving Harmonic Loss crystal nucleation inside the network), plus hyperboloid/Lorentz geometry for hierarchical features.
3. **Annealed noisy codebook scaffolding:** content-addressed noisy injection after Layer 0 that anneals to zero—the inverse of DeepSeek's Engram, forcing early layers to internalize features downstream layers learn to depend on.
4. **Rigid $SE(n)$ / OrthoSphere alignment bridges:** replacing warping MLP alignment heads with orthogonal projections so geometry transfers without shearing local neighborhoods.

The library (`elsa/`) stays tiny, zero-VRAM, and compile-clean; the experiments (`experiments/`) stay fast and honest. If you're working on teacher-free representation geometry, we'd love to compare notes.
