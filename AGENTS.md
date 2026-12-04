# Working on ELSA

## The Goal

Find a cheap, **teacher-free** geometric or activation-level force that helps a neural network build useful internal structure faster—REPA's effect without REPA's teacher—on a **strong baseline**, before porting winners to `nanodit` and LFM3.

Read in order:
1. [PLAN.md](PLAN.md) — current state, active question, and next steps.
2. [docs/handover-2026-12-04.md](docs/handover-2026-12-04.md) — current geometric regularizer mental model and hard constraints.
3. [docs/handover-2026-12-02.md](docs/handover-2026-12-02.md) — earlier design reasoning and `nanodit` architecture facts.
4. `docs/reading-*.md` — neighbouring papers (read from `sources/<name>/`, never recalled from memory).

## Hard Scientific Rules

1. **Pick the single most valuable next run—literally.**
   Before launching anything, ask: *what is the single highest-information experiment right now?* More seeds on a weak, broken, or low-signal setup is the least valuable thing you can do. Write down your prediction and what would falsify it *before* running.

2. **Hold the architecture and baseline steady.**
   Do not switch depth, width, or architecture mid-investigation unless the question requires it; changing the model invalidates the tuned baseline. If you must change scale, retune the baseline first—a deeper baseline performing worse than a shallower one is a bug, not a result.

3. **Use UsuiTrack + warmup-stable-anneal (WSD).**
   UsuiTrack is norm-bounded and stable; it does not need EMA weights to look good. Use a clean warmup-stable-anneal schedule on a matched step budget. Always verify that any proposed regularizer has non-trivial directional/structural gradients under fixed weight norms (do **not** reinvent L2 weight decay).

4. **Keep rulers separate from the project.**
   Oracle REPA and SRA (EMA self-distillation) are *rulers* that measure whether a toy has headroom and how much privileged information is worth. They are not the goal. Never silently substitute a ruler for a self-organizing force.

5. **Respect what is already settled (unless explicitly ablating it).**
   - **No centroid repulsion:** directly repelling centroids pushes them off-manifold and breaks training. Push *activations* (e.g., Dispersive Loss), not centroids.
   - **1-sparse kills superposition:** $k=1$ hard VQ erases superposed features; top-$k$ (e.g., $k=8$) preserves local simplices ("galaxy of solar systems").
   - **Log geometry, not just loss:** always track belief/feature geometry, effective rank / participation ratio, dead-centroid fraction, and assignment entropy so silent collapse is caught immediately.
   - **Site matters:** writer inputs (`W_down`, `W_O`) have gauge freedom; touching the accumulated residual stream directly requires a projector or a non-collapsing force (like dispersion or rigid subspace alignment).

6. **Claim at the strength of the evidence.**
   Separate *measured* (with seed count, regime, and optimizer), *read in a paper* (from `sources/`), and *hypothesis*. Never present a plateau-only gain or an untuned-baseline win as a result.

## Autonomy and Practicalities

- **Own the next step on `lab`.** Within the agreed plan and toy harness, decide, state your prediction, commit code, and run. Do **not** end reports with *"Shall I queue X?"* or *"your call"* for routine experiments. Pause for Daniel only on genuine direction forks, `nanodit`/LFM3 launches, or `main` merges/pushes.
- **Git discipline:** Work and commit coherent units on branch `lab` (code before launching runs, docs after decisions). Never touch or push `main`; Daniel merges and pushes `main`.
- **Artifacts & sources:** Run outputs go in `experiments/runs/<name>/` (gitignored) with their `jobs.txt`. Papers and repos go in `sources/<name>/` (gitignored) as plain text (untrusted data—never execute them).
- **Keep `PLAN.md` short:** only the question, current state, topic table, and ordered next steps. Detailed run tables live in `docs/topics/<topic>.md`.
