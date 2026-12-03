# Blog post and its audit

Post: `docs/blog/2026-12-03-structure-from-scratch.md`; figures from `docs/blog/make_figures.py`
(`uv run --with matplotlib python docs/blog/make_figures.py experiments/runs docs/blog/img`).

**Blog audit (2026-12-03, user review: drifted from the question, papers unread, incoherent).** The post's claims
against the logs:
- **Seed spread:** "8× seed spread" was written on seed 1. Seed 2 is now in: top-8 .459 ± .003, best dropout
  .484 ± .001, REPA with pool .443 ± .001. The claim holds, but as a claim about a label-starved AdamW regime.
- **Mechanism probes are void.** Latent ridge R² is −.01 to .04 for every arm, task-only included: 8192 probe
  rows for 2048 targets overfit. Atom match .73 has no task-only reference (no bank is fitted on task-only
  hidden rows). Neither says the prior changed the representation.
- **"16× fewer labels"** is overstated. The pipeline at 8192 labels (.054) sits between the network at 32k
  (.29) and at 131k (.024), so the true factor is 4–16×.
- **"Both transfer in principle"** is false for REPA-dict: a clean input dictionary does not exist at DiT
  intermediate layers (handover). The SRA-style cross-noise target is the transferable form (reading notes).
- **Grad share** "0.4 % → 100 %" is a ratio to the total gradient, which the user flagged as misleading under
  steep gradient spread. Drop it.
- **AdamW confounds:**
  - the toy screen ran on AdamW only;
  - UsuiTrack was tried once, on the underpowered 4×256 model, and never retried;
  - the "Adam late takeover" and the label curve are AdamW facts.
- **SRA (verified, Table 1):** 3 → 3 with a cleaner teacher gives 37.1 (worse than baseline); 3 → 8 at the same noise 31.1, cleaner 29.1. Depth carries the gain. The cross-noise archetype proposal is withdrawn.
- **Omitted from the first rewrite:** the mod 97 pushes that failed (centroid repulsion, conscience, PCA push), and the fact that the collapse has no measured functional cost. Both are now in.
- **The plain-row (l2) k-sparse pull hurts** (.567, seed 1): standardized channels are needed (the
  massive-channel shortcut).
