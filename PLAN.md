# ELSA research plan

The question, what is running, and what comes next. Each line of work has a topic file in `docs/topics/` with its
runs, tables and decisions; this page links them with a gist. Run outputs live in `experiments/runs/<name>/`
(gitignored, with the `jobs.txt` that produced them).

## The question (restated 2026-12-03; check every experiment and write-up against it)

Can a cheap, teacher-free term give a model structure it would not otherwise build, so that it learns faster on
the same data? That is REPA's effect without REPA's teacher, for a DiT or a language model.
- **What counts as evidence:**
  - convergence speed with ample data, on the strongest baseline (UsuiTrack, and Daniel's architecture choices);
  - geometry: does the representation real models build (predictive-state manifolds in the residual) appear
    sooner?

  Loss on a label-starved set does not count, and neither does a win over a weak optimizer.
- **Settled in the handover:**
  - no external teacher, because nothing supplies targets for meta or intermediate layers at noisy t;
  - the only teacher present at every layer is the model itself;
  - pull-only is black holes; the goal is a galaxy of solar systems, which needs push;
  - collapse at a writer may be acceptable, because the writer re-expands.
- **Reopened (Daniel, 2026-12-03): the site.** The handover said writers only, never the stream. But REPA works
  on the residual and ELSA does not, and any centroid grid can be fit at a writer input, so a writer target
  carries no information. Where to apply the force is now a measured variable.
- **Neighbouring work and what it implies:** `docs/reading-2026-12-03.md`, plus RAD in
  [belief geometry](docs/topics/belief-geometry.md).

## Now

**Overnight 2026-12-03 → 04 (Daniel asleep, released to work through the night): after every compaction, make
this one count.** Tracked UsuiTrack: full rank and all-tracked (`.05`) only.

- **`bg3-code` / `bg4-tracked` (done):** self-codes neutral (inject) to harmful (pull flattens the geometry);
  all-tracked UsuiTrack is 2× slower at d 256, so full rank stays the baseline.
- **Overnight verdict (report: `docs/report-2026-12-04-night.md`):** a teacher-free force speeds the loss only when it
  carries information the student lacks (an EMA target that read k tokens further: −10 % at a 1000-step budget,
  3 seeds) or when depth leaves the middle under-trained: SRA's gain on EMA weights grows with depth, about 0 / −7 % / −14 % at 4 / 8 / 12 blocks (3 seeds each). Plain SRA at depth 4
  was the EMA's averaging (fair test: base = SRA); self-codes and mid-depth MTP give geometry only.
- **SRA is a comparison arm, not the project:** it is distillation from an EMA teacher. The ELSA arms (Next 2) are still
  unrun in the toy, and the deep baselines are not yet retuned (review 2026-12-04).
- **Running:** `bg17-depth16` (base against SRA 5 → 12, 3 seeds, `--grad-checkpoint`). The depth-12 site sweep
  (`bg16`) is done: the teacher must sit in the last quarter (SRA copies its state down); the student can sit a third to a half in.
- **Proposed for nanodit (Daniel to decide):** SRA with a lower-t EMA teacher, block 8 → 18, on the meta channels,
  EMA-evaluated baseline.
- **Lab commits:** experiment code is committed on `lab` as it stabilizes; `main` stays clean and is Daniel's.
- **`sf5-screen` / `jobs-ext`:** the last sparse-feature runs; their numbers go into the blog's toy section.

## Topics

| topic | gist |
|---|---|
| [Belief geometry](docs/topics/belief-geometry.md) | **Active.** Next-token toy with exact belief geometry and Bayes loss (mixture of sticky HMMs). REPA to the true beliefs forms the geometry 2.3× sooner and cuts the loss gap 15–20 %; RAD-style injection adds nothing over it here. Self-codes from the site's own state add no information: pull flattens the geometry, inject is neutral. SRA from a deeper EMA block is the first teacher-free force that helps (one seed, seeds running); mid-depth multi-token prediction running. |
| [nanodit meta channels](docs/topics/nanodit-meta.md) | Side reading, weights only. Over one pass the meta reads and writes concentrate (PR 390 → 165 of 640), early blocks read the raw patch, and reads match earlier writes only at chance: a broadcast medium, not a bus. Possibly UsuiTrack's frame imprint; activations need the image drive. |
| [Sparse-feature toy](docs/topics/sparse-features.md) | Label-starved regression through a random dictionary. k-sparse beats 1-sparse pulls on known features (.459 against .556); REPA to a self-learned dictionary with an unlabelled pool .443. A statement about shape, measured on AdamW, not about speed. |
| [mod 97 microscope](docs/topics/mod97.md) | Closed. Under AdamW, ELSA groks ~3× faster and frozen random centroids do the same (dynamics, not archetypes). Under UsuiTrack ELSA is neutral and collapses block 1's MLP (signal count 63–79 → 4–9), whatever the row space. |
| [Blog post and audit](docs/topics/blog.md) | `docs/blog/2026-12-03-structure-from-scratch.md`, rewritten after Daniel's review; the list of claims checked against the logs. |
| [Publishing mod 97](docs/topics/publish.md) | Branch `publish` in `../elsa-publish` awaits Daniel's review and merge; then rebase `lab` onto `main`. |
| [Handover inventory](docs/topics/handover-inventory.md) | Every item `docs/handover-2026-12-02.md` raised, with its status. |

## Next

1. Read `bg3-code`: does any self-code arm approach the REPA oracle? Does M 128 widen the oracle's margin?
2. Teacher-free arms at the residual, through a projector, each as REPA-style alignment and as RAD-style
   injection: SRA-style deeper EMA target; the model's own k-sparse code (ELSA's bank, read at the residual);
   with and without row dispersion (Dispersive Loss). Writer-input ELSA as the comparison site.
3. Carry what wins to nanodit (Daniel runs it) and LFM3.

## Open questions

- Can the task gradient alone structure a "solar system" (tight local clusters around spread-out centroids), or
  does that need a force of its own?
- What makes a self-target informative without a teacher: depth (SRA), EMA, cleaner noise, or a pool of other
  samples?
- Does RAD's injection need the target to be better than the model, or does injecting the model's own
  compressed code already help by making later blocks depend on it?
