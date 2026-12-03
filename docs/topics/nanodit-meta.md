# nanodit meta channels: what one epoch of UsuiTrack built (weights only)

Optional side reading (Daniel, 2026-12-03: "not pressing"). The held-out image set's drive (`vel-ssd`) was not
mounted overnight, so this reads checkpoints only, with no activations:
`experiments/analyze_nanodit_meta.py` (run with tiny-dit's venv), output in `experiments/runs/nanodit-meta/`.
Run `a5-1ep` (d768 × 24, UsuiTrack 2e-3, `rank_fraction` .1), checkpoints 4000, 16000 and 32173.

Per block, the stream reads (conv_in, qkv, gate, w_gate, w_up) and writes (out, w_down) were split into slice
(first 128 channels) and meta (640) parts.

**Measured:**
- **The meta reads and writes concentrate.** The participation ratio of the meta read directions falls from
  about 390 of 640 at step 4000 to about 165 at the end of the pass, and of the write directions from about 300
  to about 140; it is already there at 16000. Block 23's meta write is the narrowest (PR 77).
- **The meta share of read and write energy stays near the isotropic 640/768 ≈ .83** (reads .63–.97, writes
  .79–.88). Exceptions: block 0 reads less meta (.63), and block 10 reads almost only meta (.97).
- **Early blocks read the raw patch.** The share of a block's top-32 meta read directions that lies inside the
  patch embed's 128-direction fill: .78 at block 0, about .3 at blocks 1–4, and at chance (.2) or below from
  block 8 on.
- **No point-to-point bus.** A reader's top-32 meta read directions overlap with any earlier block's top-32 meta
  write directions at chance (.045–.054 against .05), at every depth and checkpoint. Summed over all blocks,
  the meta writes still fill about 545 of 640 directions.

**Reading (hypothesis):**
- The meta channels act as a broadcast medium, not as wired channels. Blocks write into widely spread
  directions and read different ones, so whatever is communicated passes through the nonlinear branches and
  the RMS hold, not through matched subspaces.
- The concentration has the size of UsuiTrack's tracked frames (stored in `optimizer.pt`, input side, rank 64
  to 160 per matrix). It may be the frame's imprint rather than learned structure. Every 1-epoch run used
  `rank_fraction` .1, so no run separates the two. A test: map the optimizer state to parameter names (this
  needs the a5 model's parameter order) and measure how much of each matrix's meta read sits in its frame.
- For the belief question: if the meta channels are meant to hold the slowly refined state, the DiT analogue of
  a belief, nothing in the weights shows it consolidating into a shared low-dimensional state. That would need
  activations: a linear probe of x₀ and of t from meta at each block, once the image set is mounted.
