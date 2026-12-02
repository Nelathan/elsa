# ELSA specification

Current design and invariants for **ELSA** (*E-means Local Spherical Alignment*),
an $O(NK)$ spherical centroid formulation of Matteo's
[ANNA](https://the-puzzler.github.io/blog/beautiful-on-the-inside/) using
[e-means](https://arxiv.org/abs/2611.09501) revival and
[UsuiTrack](https://github.com/Nelathan/usuitrack)'s anchored polar pull.

## 1. Objective and normalization

For an activation matrix $X \in \mathbb{R}^{N \times d}$ (tokens flattened
across batch and sequence) at a residual writer's input:

$$u_i = x_i - \frac{1}{N}\sum_{j=1}^N x_j, \qquad
r_i = \sqrt{\|u_i\|_2^2 + \epsilon^2}, \qquad
\hat{z}_i = \frac{u_i}{r_i}, \qquad \epsilon = 10^{-5}.$$

`center_l2` removes any shared token offset (blocking constant-shift collapse)
without dividing coordinates by per-channel std `1/sigma_j` (keeping the map
strictly rotationally equivariant under $X \mapsto X R$).

Each site maintains $K$ unit centroids $C \in \mathbb{R}^{K \times d}$ in fp32,
frozen across all micro-batches of a step. With nearest assignment
$a(i) = \arg\max_j \langle \hat{z}_i, c_j \rangle$, the loss is

$$\mathcal{L}_{\text{ELSA}}(X) = \frac{\lambda}{N}\sum_{i=1}^N \|\hat{z}_i - \operatorname{sg}(c_{a(i)})\|_2^2$$

With `conscience` $\beta > 0$ (DeSieno 1988), the assignment is instead
$a(i) = \arg\max_j \big(\langle \hat{z}_i, c_j \rangle - \beta \log \max(N_j / \bar{N}, 10^{-6})\big)$,
with $N_j$ the usage EMA of §2 and $\bar{N}$ its mean over the bank: over-used centroids
lose attraction and starved ones gain it, up to $\beta \log 10^6$, so revival is continuous.
The bias is refreshed after every centroid update; the loss and its gradient below are
unchanged, given $a(i)$. The default $\beta = 0$ assigns to the nearest centroid.

ELSA adds its gradient
directly to the incoming upstream gradient $\nabla_X \mathcal{L}_{\text{task}}$
in backward (using unbiased stochastic rounding whenever the upstream gradient
is `bfloat16`, so sub-ULP pulls at low $\lambda$ do not vanish into a
round-to-nearest dead-zone), using the exact analytic Jacobian:

$$g_{\hat{z},i} = \frac{2\lambda}{N}(\hat{z}_i - c_{a(i)}), \qquad
g_{u,i} = \frac{g_{\hat{z},i} - \langle g_{\hat{z},i}, \hat{z}_i \rangle \hat{z}_i}{r_i}, \qquad
g_{x,i} = g_{u,i} - \frac{1}{N}\sum_{j=1}^N g_{u,j}.$$

With $A$ gradient-accumulation micro-batches, pass `accum_steps=A` so each
micro-batch scales $g_x$ by $\lambda / A$ while cluster sums $s_j$ and counts
$n_j$ sum across all $A$ micro-batches before one centroid update in `elsa.step()`.

When a per-token validity mask $w_i \in \{0, 1\}$ is set via
`elsa.set_token_mask(mask)` (e.g. `labels != -100` for padded or prompt-masked
LM batches), the mean, effective token count $N_{\text{eff}} = \sum_i w_i$,
centroid sums/counts/revival stats, and `grad_ratio` restrict strictly to
$w_i = 1$, and $g_{x,i} = 0$ identically wherever $w_i = 0$.

Every attached site uses a constant centroid count `k` (default `64`). Calling
`elsa.set_active(False)` skips the tap on off-steps for periodic every-$P$-step
schedules.

## 2. Centroid pull integration

Centroids are updated **once per optimizer step** in fp32 at a **fixed**
integration rate $\alpha \in (0, 1]$ (default `0.05`; never cosine-decayed to 0
because neural representations evolve continuously).

- **`polar_sum` (default)** — rank-1 anchored spherical polar pull:
  $$y_j \leftarrow (1 - \alpha)\,y_j + \alpha\,\frac{s_j}{\bar{n}}, \qquad
  c_{j,+} = \frac{\rho\, c_j + y_j}{\|\rho\, c_j + y_j\|_2}, \qquad \bar{n} = \frac{N_{\text{step}}}{K},\ \rho = 1.$$
  Empty clusters ($n_j = 0$) decay $y_j \to 0$ and, without push, hold steady at $c_j$. The
  anchor $\rho$ scales each cluster's angular step by $1/(\rho + R_j)$ instead
  of $1/R_j$, damping noisy/dispersed clusters without slowing tight ones.
  With `push` $\gamma > 0$, a log-energy repulsion between the bank's centroids
  joins the polar argument,
  $c_{j,+} \propto \rho\, c_j + y_j + \gamma\, P_{c_j}\, \frac{1}{K-1}\sum_{i \ne j} \frac{c_j - c_i}{\|c_j - c_i\|^2 + \epsilon}$
  with $P_{c_j}$ the projection off $c_j$ and $\epsilon = 10^{-2}$. A pair's force
  $d / (d^2 + \epsilon)$ peaks at $d = \sqrt{\epsilon}$ and vanishes as $d \to 0$, so it
  separates close centroids but barely moves the two halves of a fresh split. An empty
  cluster moves under the push alone. The default $\gamma = 0$ has no repulsion.
- **`emeans_fixed`** — fixed-$\alpha$ spherical e-means (control):
  $N_j \leftarrow (1-\alpha)N_j + \alpha n_j$,
  $m_j \leftarrow m_j + \frac{\alpha n_j}{N_j}(\bar{x}_j - m_j)$,
  $c_j = m_j / \|m_j\|_2$.

## 3. Dead-cluster revival

Checked every `revival_every` (default `5`) steps:
- **`"none"` (default):** no splitting.
- **`"cost_axis_split"`** (adapted from Faiss `contrib/e_means`): tracks each
  cluster's EMA removal cost $R_j = \text{EMA}(\sum_{i \in j} 2(\text{sim}_1 - \text{sim}_2))$
  and 1D Oja principal axis $U_j = \text{EMA}(\sum_{i \in j}\langle \hat{z}_i - c_j, u_j\rangle(\hat{z}_i - c_j))$.
  Moves candidates with $R_j \le 0$ or $R_j < 0.3\operatorname{median}(R)$ to
  split the longest-axis donors whenever $\frac{2}{\pi}\|U_{\text{donor}}\| > R_j$
  (or $R_j \le 0$), placing the pair at $c \pm \sqrt{\frac{2\|U\|}{\pi N}}\,u_\perp$
  on $S^{d-1}$ and halving mass, removal cost, and axis moment.

## 4. Site rule and execution contract

- **Attach on residual writers' inputs** (attention/mixer `out` / `o_proj` /
  `out_proj`, or MLP `w_down` / `fc2` hidden units) — **never** on the
  accumulated residual stream (`qkv`, `w_up`, `fc1`).
- **Checkpointing & `torch.compile`:** `_ElsaTap.forward` returns `x`
  unchanged and `_ElsaTap.backward` is one opaque custom op, `elsa::tap_grad`,
  that adds $g_x$ onto the upstream gradient in place and returns micro-batch
  sums into storage-free anchor leaves (`_anchor`), so checkpointing
  (`use_reentrant=True` and `False`) runs ELSA once per micro-batch on
  recomputed `x` with zero extra activation VRAM and zero Dynamo graph breaks.
  The op consumes the upstream gradient, so AOTAutograd cannot hoist the
  statistics pass into the forward graph, where checkpointing would run it
  twice. On CUDA it is four Triton passes over `x` (`elsa/kernels.py`) that
  never materialize an fp32 $[N, d]$ tensor; on CPU it is the defining torch
  implementation, which the CUDA kernels are tested against.
- **Telemetry:** `diagnostics=True` accumulates 0-dim fp32 tensors on device in
  `elsa.step()` and performs one device-to-host transfer in `pop_diagnostics()`:
  `elsa_loss`, `mean_cos`, `effective_k`, `dead_frac`, `centroid_step_rad`,
  `grad_ratio` (`||g_elsa|| / ||grad_task||`), and `revivals`.
