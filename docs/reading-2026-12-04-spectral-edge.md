# Reading: A Spectral Perspective on Catastrophic Forgetting (arXiv 2611.38717)

Kallel, Jamoussi, Tölle, Kountouris, D'Eramo, 28 Nov 2026. Full text: `sources/arxiv-2611.38717/paper.txt`
(main body and Tables 1–2 read; appendix figures only as captions).

## What they measured

Per hidden weight matrix, they fit the Marchenko–Pastur bulk with the Gavish–Donoho median estimator. Singular
modes above the bulk form the **upper edge**, modes below it (rectangular matrices only) the **lower edge**.
The settings are four sequential tasks, five seeds each: an MLP (SGD), ResNet-18 (SGD) and GPT-2 small from
scratch on English, math, code and German (AdamW, β2 .95). A fourth experiment fine-tunes pretrained GPT-2.

- **Learning goes through the edge.** Undoing the edge-involving part of a stage's weight change (both sides
  projected, Eq. 1) damages that stage's task 10× or more than undoing a rank-matched bulk part. It also partly
  restores earlier tasks (16 of 18 cases). At equal energy the result still holds, in 11 of 12 stages.
- **The edge persists and accumulates.** The upper edge keeps .77–.89 of its subspace across a task (chance
  ≤ .20). After T4, 97 % of T1's edge modes are still in the edge for the MLP and ResNet, and 81 % for GPT-2.
- **New learning lands in the old edge, before any update.** On the next task's data, inputs project 6.3–7.3×
  more strongly onto upper-edge input directions than onto bulk ones. Inputs and errors both favour the edge
  in ≥ 90 % of matrices. Displacement per entry is highest within the edge (∆EE), at least 2× any other
  block.
- **Learning does not need the edge.** If the edge directions are frozen (gradient and optimizer update both
  projected out, Eq. 5), new tasks cost only .00–.02 of the learning gain (Table 2). Forgetting falls: ResNet
  .54 → .28, MLP 1.46 → 1.02, GPT-2 .65 → .59. Freezing as many bulk directions changes nothing, and on
  pretrained GPT-2 it *speeds* the erosion of WebText.

## What it means for us

- **Edge-first is the default, not a need.** Their two results together say that gradients flow into the
  inherited edge because the inputs already live there: the rich get richer. Yet the same loss is reachable
  through the bulk and the null directions at no measured end-point cost. The paper reports end-of-stage loss,
  not speed; the trajectories are in D.8, which I have only as a caption.
- **Usui (hypothesis, Daniel's point).** Newton–Schulz sets every singular value of the update to one, so a
  gradient concentrated on a few edge-aligned directions cannot turn into a displacement concentrated there.
  The paper's gradient-side measurement (Fig. 8–9) holds for any optimizer, because it is taken before any
  update. What NS changes is the step from gradient to displacement (Fig. 7), which they only measure under
  SGD and AdamW. **Prediction:** under UsuiTrack, the displacement share inside the weight edge is much closer to
  its share of entries than under AdamW, at the same gradient concentration. This is cheap to test on the
  belief toy (both optimizers exist there).
- **ELSA's residual squeeze (handover, agreed direction 2).** Two facts pair the weight edge with the activation
  spectrum: edge input vectors align with the top principal components of the input activations (Staats et al.,
  cited), and the next task's inputs load on the edge. So squeezing activation variance outside the signal
  subspace removes the *inputs* that bulk weight directions would learn from. That forces new learning further
  into the inherited edge, which is where this paper places interference. It is a second argument, after BBP
  birth from the bulk, for keeping the bulk alive in a young model (hypothesis).
- **Grain of salt, as Daniel says.** GPT-2 small, AdamW, with no NS optimizer and no modern block, and the
  setting is task-sequential forgetting, not single-distribution pretraining speed. GPT-2's effects are the
  smallest of the three (forgetting −10 %). Whether a diffusion model's noise levels act like interleaved
  tasks in this sense is my speculation.

## Measured in the belief toy (`bg19-edge`, see belief-geometry.md)

The Usui prediction held. AdamW turns the gradient's edge concentration into steps at a ratio of .8–.97 (steps
80–90 % in the edge), and its edge keeps growing. UsuiTrack's ratio is .35–.47 (steps 13–32 % in the edge,
about 2× the edge's share of entries), and its edge stops at about half AdamW's size. 2 seeds, depth 4, one
task. The causal speed test, projecting the edge out of Usui's steps, is still open.
