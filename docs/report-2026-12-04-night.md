# Night report: what makes a model find its geometry faster

*2026-12-03 late → 12-04 morning. It picks up where the blog post (`docs/blog/2026-12-03-structure-from-scratch.md`)
ends. Full tables and run lists: `docs/topics/belief-geometry.md`. Everything below is from runs, not recall; seeds
are stated.*

## In one breath

A teacher-free force speeds up learning only when it carries **information the model's current state lacks**,
or when **depth** leaves the middle of the network under-trained. Anything else buys geometry but not loss:
- a code built from the site's own state, which was your feedback loop;
- an EMA target on the same input, SRA as transplanted;
- a mid-depth prediction head.

The SRA result looked like it matched the true-belief oracle until two controls (the lr cooldown and the
baseline's own EMA) showed it was averaging. Two variants survive the fair test, each about half the oracle's
gain:
- an EMA target that has **read further ahead**;
- SRA in a **deeper** net. This gain grows with depth: about 0 at 4 blocks, −7 % at 8 and −14 % at 12 (EMA
  weights, 3 seeds each).

**Caveats from an independent review (2026-12-04):**
- **The deep baselines reuse depth 4's tuned lr,** so part of the depth gain may be repairing an under-tuned
  deep baseline. A depth-12 lr sweep and the 6000-step run (`bg18`) decide this.
- **The 1000-step budget gain is flat** at about −8 % across depths. "Grows with depth" holds only at the
  3000-step end-point.
- **The site sweep has 2 seeds,** and "copies the state down" is read from R² profiles, not from an
  intervention.
- **SRA is distillation from an EMA teacher, not ELSA's self-organizing force.** The handover parked it as
  consolidating structure rather than creating it, and that still stands.

With those caveats, it maps onto SRA's own DiT recipe, which has both a cleaner-noise teacher and depth, and says what to
try in nanodit.

## The test bed

- **Task:** next-token prediction on a mixture of 32 sticky 3-state HMMs (vocabulary 16, context 64). The Bayes
  loss and the true belief at every token are known exactly, so geometry is measurable: belief R² per residual
  site, and forecast R² for the next 8 tokens.
- **Model:** a modded-nanogpt block at d 256, depth 4 (some runs at 8), with UsuiTrack 1e-2 plus AdamW 1e-3,
  tuned over 12 configs.
- **Schedule:** constant lr, then a linear cooldown over the last 20 %. This turned out to matter a lot.
- **The fair test,** which I learned to use halfway through the night: a 1000-step budget with its own cooldown,
  and the loss of the run's EMA weights logged next to the live ones.

## The story

**1. The toy rewards real information.** REPA toward the *true* beliefs at block 2 (the oracle):
- forms the geometry 2.3× sooner;
- cuts the gap by about 20 %, and the gain survives everything: the cooldown, the EMA readout and the 1000-step
  budget (.0097 against .0125).

RAD's extra injection of the target adds nothing here.

**2. Self-codes don't work** (your feedback loop, k = 1 / 8 / soft):
- Pulling the residual toward a learned codebook *flattens* the belief geometry (block-2 R² .27 → .14).
- Injecting the code back is neutral. Later blocks barely read it (replacing it with noise costs .0003), and
  why would they? It is a function of the residual they already see. RAD's own on-policy ablation says the
  same.

**3. SRA looked like the night's headline, then the controls landed.** Block 2 regresses the EMA model's
block 3:
- On the constant-lr plateau, at λ 2 it beat even the oracle (gap .0159 against .0172 and the baseline's
  .0224, 3 seeds).
- Then:
  - The **cooldown** erases the gain completely, and decaying λ erases it too.
  - The **baseline's own EMA weights** sit at .0091 on that plateau, far below anything SRA's live weights
    reach. EMA against EMA, SRA is within noise.
  - In the **1000-step budget**, base and SRA are identical (.0125 against .0125).

So SRA, transplanted naively, imports the EMA's averaging, which the cooldown also gives.

What it does leave is geometry: block 2 holds belief R² .81 against .59. Mid-depth multi-token prediction is the
same story. It builds the geometry fastest (block 3 at .8 by step 400 against 700), gains no loss at depth 4, and
the horizon doesn't matter.

**4. What survives the fair test.**

| 1000-step budget | gap (mean) | EMA weights | seeds |
|---|---|---|---|
| depth 4: baseline | .0125 | .0118 | 3 |
| depth 4: SRA 2→3, same position | .0125 | .0126 | 2 |
| depth 4: **SRA target 4 tokens ahead** | **.0113 (−10 %)** | **.0108** | 3 |
| depth 4: SRA target 1 token ahead | .0114 | .0109 | 3 |
| depth 4: SRA target 16 tokens ahead | .0107 | .0110 | 1 |
| depth 4: oracle | .0097 | .0097 | 1 |
| depth 8: baseline | .0120 | .0110 | 2 |
| depth 8: **SRA 3→6** | **.0107 (−11 %)** | **.0101** | 2 |

- **Look-ahead target.** The EMA's block 3 *at position t + k* is the target for block 2 at t. It has read k more
  tokens, so it holds a smoothed posterior: information that exists only at training time, with no teacher
  and no labels. This is the toy's version of SRA's *cleaner-noise* teacher in a DiT. Over 3000 steps (1 seed)
  its EMA weights end at .0068, against the baseline's .0073–.0078.
- **Depth.** At depth 8 the baseline's middle blocks form the geometry slowly (block 3 ends at R² .40), and SRA
  3→6 lifts them to .80. **Its gain survives everything, on 3 seeds that don't overlap:** at 3000, .0071
  against .0077 on live weights and .0067 against .0072 on EMA weights. This is the night's firmest
  teacher-free result.

## What it means for nanodit (proposal, not run)

SRA's DiT recipe already combines both survivors: a **deeper** EMA layer at a **lower** noise level. Its own
ablation agrees with the toy:
- the cleaner view is worth 31.1 → 29.1 FID;
- a plain copy as teacher (no averaging) is worse than the baseline.

**For nanodit, I'd make the first teacher-free arm:**
- **student:** a block a third of the way in (8 of 24);
- **teacher:** the EMA model's block three quarters of the way in (18 of 24), on the same image at a lower t. The
  depth-12 site sweep below says why 18 and not 16;
- **projector:** the MLP head, with the loss on the meta channels, which the output never reads and which
  exist to carry state;
- **evaluation:** with EMA weights, as the baseline is, so averaging can't pass as a gain.

The toy says the information (lower t) is what pays at small depth, and depth is what pays at large depth;
nanodit has both. That is my recommendation; the design is yours to veto.

## Side results

- **All-tracked UsuiTrack** (rank 32, `rank_fraction` .05) is twice as slow at d 256 (gap .016 against .008);
  full rank stays the baseline. Your bottleneck point shows up in full rank: the last block drops belief R²
  (.84 → .71) while keeping forecast R² at .91, discarding what doesn't matter for the future.
- **Rigid (Stiefel) heads:** they help the oracle's geometry (block 3 at .8 by step 200 against 300), slow SRA's
  early phase, and give no loss difference.
- **nanodit meta channels** (weights only, because the image drive wasn't mounted; `docs/topics/nanodit-meta.md`):
  - Over the a5 pass, meta reads and writes narrow from about 390 to 165 effective directions out of 640.
  - Block 0 reads mostly the raw patch.
  - Reads line up with earlier blocks' writes only at chance: a broadcast medium, not a wired bus.
  - The narrowing has the size of UsuiTrack's frames.
- **M 128** (128 components) is too hard for d 256 in 3000 steps, so M 32 stays the test bed.

## Predictions I got wrong

- k = 8 pull keeps the geometry: no, it flattens it like k = 1.
- MTP's horizon matters: no, H 1 = H 8 = H 32.
- Decaying SRA's λ keeps the early gain: no, the gain was the EMA's and goes with λ.
- The rigid head helps SRA: no.

## Done since the first draft of this report

**Depth 12 (`bg15`, 3 seeds): the gain grows with depth.**

| SRA (depth 4: 2→3, 8: 3→6, 12: 4→9), gap at 3000 on EMA weights | gain |
|---|---|
| depth 4 | about 0 (it was all EMA averaging) |
| depth 8 | −7 % |
| depth 12 | **−14 %** (.0062 against .0072; seeds don't overlap) |
| depth 16 (5→12) | −13 % (.0065 against .0075): levels off, and this baseline is *worse* than depth 12's, a sign it is under-tuned |

- **Why, from the geometry:** in the depth-12 baseline the belief R² climbs slowly through the blocks (.13 .21 .27
  .40 .50 .59 .72 .80 …), so no block holds the state cleanly until the last third. With SRA it is installed at
  block 4 and carried as a plateau (.53 .82 .82 .81 .82 …). The middle of the network works *on* a formed state
  instead of slowly forming it.
- That is the handover's "contain the structure early", now measured. It is also why SRA works in deep DiTs
  and why nanodit (24 blocks) is the right place to try it.

**Where to put the student and the teacher (`bg16`, depth 12, 2 seeds per site):**

| SRA site | gap at 3000, EMA weights | belief R² plateau after the student |
|---|---|---|
| baseline | .0072 | none (slow climb) |
| 2 → 9 (early student) | .0068 | .79 |
| **4 → 9** | **.0062** | .82 |
| 6 → 9 (later student) | .0063 | .79 |
| 4 → 11 (deeper teacher) | .0062 | .85 |
| 4 → 6 (teacher at half depth) | .0070 (no gain) | .60 |

- **SRA copies the teacher's state down.** The student's plateau takes the geometry the baseline holds at the
  teacher's block (block 6 .60, block 9 .86, block 11 .92), slightly lossily. So the teacher has to sit where
  the state is already formed, the last quarter, and the gain is how much earlier that state becomes available.
  A half-depth teacher passes down a half-formed state and buys nothing.
- **The student can sit anywhere from a third to a half of the way in.** At one sixth (block 2) it loses about
  half the gain: two blocks are too few to build the copy from the tokens.
- Predictions: the weak shallow teacher and 4 → 11 ≈ 4 → 9 were right; the early-student loss I didn't expect.

Depth-8 budgets came in. Adding the look-ahead to the deeper target adds little (EMA .0098 against .0101),
MTP gets about half of SRA's gain, and the oracle reaches .0091 against the baseline's .0120.

