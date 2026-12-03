# Handover inventory (`docs/handover-2026-12-02.md`)

Everything the handover raised, and where it stands. Nothing leaves this list without a result or a decision.

| item | status |
|---|---|
| Conscience assignment (agreed direction 1) | built (`ElsaBank(conscience=β)`, reference + Triton, tests); `geo1` G1, G4 |
| Residual PCA pull/push (agreed direction 2) | built in the harness (`geometry.ResidualPCA`); `geo1` G2, G4 |
| Signal count above a shuffled null (activations) | built (`geometry.activation_spectrum`); all `geo1` arms |
| Weight spectrum over training, outliers emerging and reabsorbed (transient BBP) | measured (`geo2`, 15k / 60k past grok): no reabsorption; attention outliers hold, block-0 `ffn.output` has a transient row concentration at grok; under AdamW block 1 forms outliers only after grok |
| Readings: count up / count flat while stable rank falls (squeezing noise) / both fall (eating signal) | read (`geo2`): every ELSA MLP arm eats signal at block 1's MLP after grok (scale-blind count → 1–13; task only → 70–79) |
| ELSA creates massive channels at its site (nanodit risk) | confirmed (`geo2`, all MLP arms incl. conscience and `lam` .01): one hidden unit carries 21–98 % of the variance (task only 2–6 %); a redistribution under pinned norms |
| Schedule direction (A) early-hard-ease-out vs (B) late onset | `geo1` G3: no difference in grok speed on mod 97; after ease-out the clusters dissolve |
| Within-cluster collapse (level 1) vs population collapse (level 2) | measured: `nuance` (within, between, `z − c` spectrum) and dead / effective K |
| Is ~half the centroids dead acceptable? | open; G1 separates starvation from genuine archetype count |
| Does `cost_axis_split` stay alongside conscience? | answered (`geo1` G1): redundant; conscience alone revives, adding the split changes nothing |
| λ keyed to the spectrum instead of the step | open; `geo2`: a fixed `lam` takes over post-grok (`grad_ratio` .004 → 1), but keying it to the task gradient alone would not stop the channel (it forms at ratio .008) |
| Other push candidates: shell hinge, centre-of-mass pull, entropy pair, Sinkhorn, LVQ2 margin | not agreed, not built |
| Uniform centroid repulsion (`push`) | built and measured: fails (`push1`) |
| nanodit: lower λ at equal K (mid/low-t damage), meta pre/post renorm, massive-activation channels | nanodit only, after mod 97 |
| SubTrack++: genuinely full-rank updates? | reading |
