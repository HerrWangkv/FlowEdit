# Annealed MV-FlowEdit: Theory and Derivation

## 1. Scope

This document derives three related training-free editing constructions:

1. **FlowEdit**, a few-step direct ODE from a source image toward a target-text distribution;
2. **ChordEdit**, a single-step chord approximation to a differential-velocity edit;
3. **Annealed MV-FlowEdit**, the proposed method, which applies warp-based weighted least-squares (WLS) consensus to the **per-step latent FlowEdit editing field**.

Annealed MV-FlowEdit is an extension of FlowEdit, not a post-processing method and not a repeated application of ChordEdit. ChordEdit is useful as a conceptual one-step limiting case and as a source of reusable geometric and numerical machinery.

## 2. Notation and flow-matching preliminaries

Let

- $x_0\in\mathbb{R}^{C\times H\times W}$ be a clean latent image;
- $t\in[0,1]$ be flow time, with $t=0$ the data endpoint and $t=1$ the noise endpoint;
- $y_{\mathrm{src}}$ and $y_{\mathrm{tgt}}$ be source and target text conditions;
- $v_\theta(x,t,y)$ be the pretrained conditional velocity field;
- $m\in\{1,\ldots,M\}$ index calibrated views.

For the rectified-flow interpolation used by FlowEdit,

$$
x_t=(1-t)x_0+t\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

Sampling under condition $y$ solves

$$
d x_t=v_\theta(x_t,t,y)\,dt
$$

backward from high to low noise. For decreasing discrete times
$t_k>t_{k+1}$, explicit Euler gives

$$
x_{k+1}=x_k+(t_{k+1}-t_k)v_\theta(x_k,t_k,y).
$$

The signed step $\Delta t_k=t_{k+1}-t_k<0$ must be preserved. FlowEdit is an ODE discretization; its update is not a gradient-descent step with an arbitrary learning rate.

## 3. FlowEdit

### 3.1 Editing by inversion as a direct differential-velocity ODE

Let source and target trajectories satisfy

$$
d z_t^{\mathrm{src}}
=v_\theta(z_t^{\mathrm{src}},t,y_{\mathrm{src}})\,dt,
\qquad
d z_t^{\mathrm{tgt}}
=v_\theta(z_t^{\mathrm{tgt}},t,y_{\mathrm{tgt}})\,dt.
$$

Editing by inversion can be rewritten as the direct path

$$
z_t^{\mathrm{inv}}
=z_0^{\mathrm{src}}+z_t^{\mathrm{tgt}}-z_t^{\mathrm{src}}.
$$

Differentiation yields

$$
d z_t^{\mathrm{inv}}
=v_t^\Delta(z_t^{\mathrm{src}},z_t^{\mathrm{tgt}})\,dt,
$$

where the differential velocity is

$$
v_t^\Delta(a,b)
:=v_\theta(b,t,y_{\mathrm{tgt}})
-v_\theta(a,t,y_{\mathrm{src}}).
$$

Because

$$
z_t^{\mathrm{tgt}}
=z_t^{\mathrm{inv}}+z_t^{\mathrm{src}}-z_0^{\mathrm{src}},
$$

the direct ODE is

$$
d z_t^{\mathrm{inv}}
=v_t^\Delta\!\left(
z_t^{\mathrm{src}},
z_t^{\mathrm{inv}}+z_t^{\mathrm{src}}-z_0^{\mathrm{src}}
\right)dt.
$$

This difference cancels much of the common noise-removal component of the two conditional velocities. The remaining direction primarily represents the source-to-target edit.

### 3.2 FlowEdit random coupling

FlowEdit replaces the single inversion-induced source trajectory by random samples having the appropriate noisy source marginal:

$$
\hat z_t^{\mathrm{src}}
=(1-t)z_0^{\mathrm{src}}+t\epsilon_t,
\qquad \epsilon_t\sim\mathcal N(0,I).
$$

Given the current clean edit trajectory $z_t^{\mathrm{FE}}$, the paired target state is

$$
\hat z_t^{\mathrm{tgt}}
=z_t^{\mathrm{FE}}+\hat z_t^{\mathrm{src}}-z_0^{\mathrm{src}}.
$$

The FlowEdit ODE is

$$
d z_t^{\mathrm{FE}}
=c_t\,dt,
$$

with conditional expected editing field

$$
c_t
=\mathbb E_{\epsilon_t}\!\left[
v_\theta(\hat z_t^{\mathrm{tgt}},t,y_{\mathrm{tgt}})
-v_\theta(\hat z_t^{\mathrm{src}},t,y_{\mathrm{src}})
\mid z_0^{\mathrm{src}}
\right].
$$

With $N_{\mathrm{avg}}$ Monte Carlo samples, the field at step $k$ is

$$
c_k
\approx
\frac{1}{N_{\mathrm{avg}}}
\sum_{j=1}^{N_{\mathrm{avg}}}
\left[
v_\theta(\hat z_{k,j}^{\mathrm{tgt}},t_k,y_{\mathrm{tgt}})
-v_\theta(\hat z_{k,j}^{\mathrm{src}},t_k,y_{\mathrm{src}})
\right].
$$

The discrete FlowEdit update is therefore

$$
z_{k+1}^{\mathrm{FE}}
=z_k^{\mathrm{FE}}+\Delta t_k c_k.
$$

The target and source velocities are generally evaluated at different, coupled latent states. Writing both as $v_\theta(x_k,t_k,y)$ is a useful shorthand but is not the exact FlowEdit computation.

### 3.3 Coarse-to-fine behavior

At large $t$, noisy states expose mainly coarse structure, so early differential velocities primarily change low- and mid-frequency content. As $t$ decreases, progressively finer details become identifiable. This motivates strong multi-view coupling early and weak or zero coupling late.

## 4. ChordEdit

ChordEdit estimates a single transport direction rather than integrating the full FlowEdit ODE. Let

$$
\Delta v(x_t,t)
=v_\theta(x_t,t,y_{\mathrm{tgt}})
-v_\theta(x_t,t,y_{\mathrm{src}}).
$$

After translating the model output to a common edit domain, define

$$
R(x,t)
=\mathbb E_{z\sim K_t(\cdot\mid x)}
\left[B_t\,\Delta Q(z,t)\right],
$$

where $K_t$ is the noising kernel, $\Delta Q$ is the target-minus-source model output, and $B_t$ is the backbone-dependent linear map from that output to the chosen edit field.

Over a window $[t-\delta,t]$, ChordEdit uses the strictly convex surrogate

$$
\Phi_t(u)
=t\lVert u-\hat u_{t-\delta}\rVert_2^2
+\int_{t-\delta}^{t}\lVert u-R(x,\xi)\rVert_2^2\,d\xi.
$$

Using the endpoint approximation in ChordEdit gives

$$
\hat u
=\frac{tR(x,t-\delta)+\delta R(x,t)}{t+\delta}.
$$

The clean anchor is then updated in one large step,

$$
x' = x+\eta\hat u,
$$

optionally followed by one target-conditioned cleanup pass.

### 4.1 Relationship to FlowEdit

Both methods use a target-minus-source conditional field. Their temporal constructions differ:

- FlowEdit evaluates a fresh coupled field $c_k$ and advances a trajectory at every timestep.
- ChordEdit compresses a time window into one chord field $\hat u$ and applies one main transport update.

Consequently, ChordEdit can be viewed as a one-step temporal approximation to differential-velocity editing, but it is not the trajectory that Annealed MV-FlowEdit must implement.

## 5. Multi-view setting

For view $m$, let

$$
z_{0}^{(m)},\qquad
z_k^{(m)},\qquad
c_k^{(m)}
$$

denote the source latent, current FlowEdit trajectory state, and Monte Carlo editing field. Explicitly,

$$
c_k^{(m)}
=\frac{1}{N_{\mathrm{avg}}}
\sum_j
\left[
v_\theta(\hat z_{k,j}^{\mathrm{tgt},(m)},t_k,y_{\mathrm{tgt}})
-v_\theta(\hat z_{k,j}^{\mathrm{src},(m)},t_k,y_{\mathrm{src}})
\right].
$$

For corresponding Monte Carlo sample $j$, the default construction uses common random numbers across views:

$$
\epsilon_{k,j}^{(1)}=\cdots=\epsilon_{k,j}^{(M)}.
$$

This reduces stochastic disagreement without changing the marginal Gaussian distribution of any view. It is complementary to geometric projection.

Let

- $W_{m\leftarrow n}$ resample a latent field from view $n$ into view $m$;
- $S_{m\leftarrow n}=\operatorname{diag}(s_{m\leftarrow n})\succeq0$ be a confidence/visibility operator;
- $\mathcal E$ be a directed sparse graph of view pairs.

Warps and confidence maps are computed entirely from a joint VGGT prediction on the source views and then evaluated at latent-field resolution. For each target-view pixel, VGGT depth and camera parameters back-project its surface point into 3D and reproject it into the source view. The trust weight combines in-frustum visibility, positive projected depth, VGGT confidence in both views, a projected-depth occlusion test, and forward--backward projective-cycle consistency. The method does not use optical flow or ground-truth camera parameters. The implementation stores the resulting projective sampling displacement in a tensor named `flow`; this is a resampling grid derived from VGGT geometry, not an estimated optical-flow field.

For $M$ views, the default `all` graph contains every ordered pair $m\ne n$, hence $M(M-1)$ directed projective edges. The nine-view bear example therefore has $9\cdot8=72$ edges. These are not 72 independent undirected correspondences: the two directions for an unordered pair have separately constructed warps and visibility weights. The symmetric objective includes both because visibility, occlusion, and resampling are direction-dependent. The alternative `adjacent` graph contains the two directions between consecutive views only; it is cheaper, but its constraints propagate through longer graph paths and are consequently weaker and more sensitive to failed intermediate edges.

## 6. Per-step warp-based WLS projection

Stack the raw fields as

$$
C_k=(c_k^{(1)},\ldots,c_k^{(M)}).
$$

At every active FlowEdit step, solve

$$
U_k^\star
=\arg\min_{U_k}
\frac12\sum_m\lVert u_k^{(m)}-c_k^{(m)}\rVert_2^2
+\frac{\gamma_k}{2}
\sum_{(m,n)\in\mathcal E}
\left\lVert
S_{m\leftarrow n}^{1/2}
\left(u_k^{(m)}-W_{m\leftarrow n}u_k^{(n)}\right)
\right\rVert_2^2.
$$

The first term preserves the single-view FlowEdit direction. The second penalizes disagreement only on trusted cross-view support.

### 6.1 Operator form and normal equations

Define an edge residual operator

$$
(A_{mn}U)
=S_{m\leftarrow n}^{1/2}
\left(u^{(m)}-W_{m\leftarrow n}u^{(n)}\right),
$$

and stack all edge operators into $A$. The objective becomes

$$
J_k(U)
=\frac12\lVert U-C_k\rVert_2^2
+\frac{\gamma_k}{2}\lVert AU\rVert_2^2.
$$

Setting its gradient to zero gives

$$
\left(I+\gamma_kA^\top A\right)U_k^\star=C_k.
$$

For one directed edge $(m,n)$, let

$$
r_{mn}
=S_{m\leftarrow n}
\left(u^{(m)}-W_{m\leftarrow n}u^{(n)}\right).
$$

Its contribution to $A^\top AU$ is

$$
(A^\top AU)^{(m)} \mathrel{+}= r_{mn},
\qquad
(A^\top AU)^{(n)} \mathrel{-}= W_{m\leftarrow n}^{\top}r_{mn}.
$$

The adjoint $W^\top$ is essential. It is not generally the reverse geometric warp $W_{n\leftarrow m}$. For bilinear `grid_sample`, it can be evaluated exactly as the vector--Jacobian product of the fixed linear resampling operation.

### 6.2 Existence, uniqueness, and solution

For any tensor $q$,

$$
q^\top\left(I+\gamma_kA^\top A\right)q
=\lVert q\rVert_2^2+\gamma_k\lVert Aq\rVert_2^2>0
$$

whenever $q\ne0$ and $\gamma_k\ge0$. Hence the Hessian is symmetric positive definite, the minimizer is unique, and matrix-free conjugate gradients are applicable. A diagonal/Jacobi preconditioner is useful for large $\gamma_k$.

## 7. Residual mixing and annealing

Full projection may suppress valid view-dependent appearance. Annealed MV-FlowEdit therefore mixes only the projection residual:

$$
\widetilde U_k
=C_k+\alpha_k(U_k^\star-C_k)
=(1-\alpha_k)C_k+\alpha_kU_k^\star.
$$

The trajectory update becomes

$$
z_{k+1}^{(m)}
=z_k^{(m)}+\Delta t_k\widetilde u_k^{(m)}.
$$

The default four-knot schedules are

```python
gamma_schedule = [20.0, 10.0, 3.0, 0.0]
alpha_schedule = [1.0, 0.7, 0.3, 0.0]
```

They are evaluated from early to late over the **active direct-FlowEdit steps**, after any `n_max` skipping and before any optional `n_min` target-only sampling phase. Until experiments establish a better rule, the four values are interpreted as evenly spaced normalized-progress knots with linear interpolation.

The two schedules have distinct roles:

- $\gamma_k$ changes the WLS solution itself, controlling the stiffness of geometric consensus.
- $\alpha_k$ controls how much of that solution is injected into the FlowEdit field.

Early steps use strong consensus because they establish coarse shared geometry. Late steps release consensus so that the pretrained single-view flow can recover fine texture, view-dependent lighting, and details that should not be identical after warping.

No explicit Fourier decomposition is required by this argument: the frequency selectivity arises from FlowEdit's coarse-to-fine temporal evolution combined with time-dependent coupling.

### 7.1 Optional low-frequency residual WLS

Temporal annealing can optionally be complemented by an explicit frequency restriction on the WLS correction. WLS estimates a correction to the per-step FlowEdit field; it never replaces that field wholesale. Let

$$
R_k=U_k^\star-C_k.
$$

Instead of injecting the full residual, the low-frequency variant forms

$$
\widetilde U_k
=C_k+\alpha_k\operatorname{LP}_{r_k}(R_k)
=C_k+\alpha_k\operatorname{LP}_{r_k}(U_k^\star-C_k),
$$

where $\operatorname{LP}_{r_k}$ is an FFT low-pass operator with cutoff radius $r_k$. Thus only the correction is low-pass filtered; the raw FlowEdit field $C_k$, including all of its spatial frequencies, remains present. For complementary low- and high-pass operators,

$$
\operatorname{HP}_{r_k}(\widetilde U_k)
\approx \operatorname{HP}_{r_k}(C_k).
$$

With ideal complementary binary FFT masks, $\operatorname{HP}\operatorname{LP}=0$, so this equality is exact up to floating-point and FFT numerical error. Smooth or overlapping masks make the relation approximate but may reduce ringing.

Restricting geometric consensus to the low-frequency residual protects high-frequency texture, lighting variation, and view-dependent details from being averaged away. It complements temporal annealing: annealing weakens consensus as the trajectory progresses, while residual low-pass filtering prevents WLS from modifying high frequencies even at an active step. Used together, they provide a stronger anti-degeneration mechanism than either control alone.

FFT filtering introduces design constraints. A hard cutoff can produce spatial ringing, particularly near latent boundaries or sharp masks; padding, apodization, or a smooth radial transition may be preferable. The radius should be defined in normalized frequency coordinates rather than raw FFT bins when latent height and width, aspect ratio, or model resolution can vary. The normalization convention (for example, radius relative to the Nyquist frequency), treatment of rectangular grids, FFT shifting, and boundary assumptions must be fixed and tested explicitly. A radius schedule $r_k$ may broaden, narrow, or disable the admissible correction band over normalized FlowEdit progress, independently of $\gamma_k$ and $\alpha_k$.

### 7.2 Experimental target-only Anchor K/V

VGGT-WLS couples fields through source-domain geometry but does not force independent target evaluations to select the same semantic instance. For FLUX, an optional target-only mechanism evaluates one automatically selected anchor view first and caches image-attention keys and values in selected double blocks. Other target views retain their normal joint text/image attention and additionally attend to this anchor cache:

$$
O_{k,\mathrm{img}}^{(m)}
=(1-\beta_k)O_{k,\mathrm{self}}^{(m)}
+\beta_k O_{k,\mathrm{anchor}}^{(m)}.
$$

Source-conditioned velocities, text-token outputs, and the subsequent VGGT-WLS projection are unchanged. The cache is reset for every timestep and Monte Carlo sample, is active only during direct-FlowEdit target evaluations, and is disabled late through $\beta_k\to0$. Setting $\beta_k=0$ exactly recovers the stock FLUX attention processor.

This mechanism is experimental rather than part of the recommended baseline. On the current bear-to-lion example it modestly increased foreground embedding agreement but reduced CLIP directional fidelity, indicating that sharing an anchor mode cannot overcome a target mode that remains source-like under strong source-geometry constraints.

### 7.3 Experimental frozen-parent causal projection

An alternative to the symmetric normal equations orders the views and freezes every field once processed. For order $\pi_0,\ldots,\pi_{M-1}$, the root is unchanged and each later field solves

$$
u_{\pi_j}^\star=
\frac{c_{\pi_j}+\gamma_k\sum_{i<j}S_{\pi_j\leftarrow\pi_i}
W_{\pi_j\leftarrow\pi_i}\widetilde u_{\pi_i}}
{1+\gamma_k\sum_{i<j}S_{\pi_j\leftarrow\pi_i}}.
$$

The finalized field applies the same residual mix or low-frequency residual mix as the symmetric method. Parents are treated as constants: no $W^\top$ term is evaluated and later views cannot modify earlier views. Thus one direction is retained for every unordered pair even though VGGT supplies both projective warps.

The unnormalized formula makes the effective consensus ratio depend on the accumulated parent weight

$$
d_j(x)=\sum_{i<j}S_{\pi_j\leftarrow\pi_i}(x),
\qquad
\eta_{j,\mathrm{eff}}(x)=\frac{\gamma_kd_j(x)}{1+\gamma_kd_j(x)}.
$$

Consequently, later views can receive much stronger coupling merely because they have more parents. The optional confidence-normalized variant instead defines

$$
\bar u_{\pi_j}(x)=
\frac{\sum_{i<j}S_{\pi_j\leftarrow\pi_i}(x)
W_{\pi_j\leftarrow\pi_i}\widetilde u_{\pi_i}(x)}
{d_j(x)+\varepsilon},
\qquad
\rho_j(x)=\operatorname{clip}\!\left(\frac{d_j(x)}{\tau},0,1\right),
$$

and

$$
u_{\pi_j}^\star(x)=
\frac{c_{\pi_j}(x)+\gamma_k\rho_j(x)\bar u_{\pi_j}(x)}
{1+\gamma_k\rho_j(x)}.
$$

Here $\tau>0$ is the total confidence required to reach the scheduled coupling. This removes parent-count scaling while preserving weak coupling in low-confidence regions. At full reliability, $\gamma_k$ can be chosen through an interpretable consensus fraction $\eta_k\in[0,1)$: $\gamma_k=\eta_k/(1-\eta_k)$.

With an all-pairs geometry graph, this construction consumes exactly one direction for every unordered view pair: the earlier view is the frozen source and the later view is the target. It therefore evaluates $M(M-1)/2$ parent-to-child constraints (36 for nine views), rather than the 72 directed residuals in symmetric WLS. This is not a directed global optimization: it is one forward triangular pass whose result depends on the chosen root and order.

This triangular construction avoids global mutual averaging but is order-dependent. In the fixed `[0,...,8]` bear experiment it improved target directional alignment and global photometric loss, while foreground mode agreement and edit-region photometric consistency degraded. It should therefore remain an ablation until root/order selection is made geometry-aware or shown robust across scenes.


### 7.4 Experimental Semantic-Gated Annealed MV-FlowEdit

The preceding failures show that geometry support and target semantic compatibility are different quantities. A VGGT edge can be reliable for the source bear while the two prompt-conditioned fields propose incompatible lion morphologies. Semantic-Gated Annealed MV-FlowEdit therefore keeps VGGT as geometric support but makes its per-step WLS weight conditional on field-space compatibility.

For a fixed directed edge, the first implementation low-pass filters the child's field and the warped parent field, normalizes them over channels, and computes

$$
d_{m\leftarrow n,k}^{\mathrm{sem}}(x)
=1-\cos\!\left(
\operatorname{LP}(c_k^{(m)})(x),
\operatorname{LP}(W_{m\leftarrow n}c_k^{(n)})(x)
\right),
$$

$$
g_{m\leftarrow n,k}^{\mathrm{sem}}(x)
=\max\!\left(g_{\min},
\exp\!\left[-d_{m\leftarrow n,k}^{\mathrm{sem}}(x)/\tau_{\mathrm{sem}}\right]
\right).
$$

The gate is computed exactly once from the raw averaged FlowEdit field at each active step and detached. The resulting edge weights remain fixed throughout PCG. Thus the per-step objective is still a quadratic with a fixed positive-semidefinite $A_k^\top A_k$, and the PCG system remains symmetric positive definite. Recomputing gates from intermediate CG iterates would instead create a nonlinear, iteration-dependent operator and is explicitly excluded.

Field-space cosine compatibility is deliberately cheap and introduces no CLIP or DINO dependency. It is only a proxy: two fields can have similar low-frequency directions while representing the wrong object, and incompatible but valid view-dependent edits can have low cosine similarity. A high gate therefore does not prove prompt correctness or target identity.

#### Edit-region-aware source geometry

Let the edit-strength mask be a robust per-view normalization of field magnitude,

$$
M_k^{(m)}(x)=\operatorname{clip}\!\left(
\frac{\lVert c_k^{(m)}(x)\rVert_2-Q_{q_l}}
{Q_{q_h}-Q_{q_l}+\varepsilon},0,1
\right),
$$

where the quantiles are computed independently per view. The dynamic edge weight is

$$
\widetilde S_{m\leftarrow n,k}(x)
=S_{m\leftarrow n}^{\mathrm{geo}}(x)
\left[(1-M_k^{(m)}(x))
+\lambda_{\mathrm{edit}}M_k^{(m)}(x)
 g_{m\leftarrow n,k}^{\mathrm{sem}}(x)\right].
$$

Background and weakly edited pixels retain source-geometry coupling. Strongly edited pixels require semantic compatibility and are capped by $\lambda_{\mathrm{edit}}<1$, reducing the ability of source correspondences to lock target morphology. Degenerate constant-magnitude fields produce a zero edit mask rather than NaNs.

#### Degree-normalized symmetric WLS

To prevent all-pairs graph degree from changing the meaning of gamma, an optional normalization divides every incoming target weight by its total incoming mass:

$$
\bar S_{m\leftarrow n,k}(x)=
\frac{\widetilde S_{m\leftarrow n,k}(x)}
{\varepsilon+\sum_{j:(m,j)\in\mathcal E}
 \widetilde S_{m\leftarrow j,k}(x)}.
$$

Duplicating an identical incoming edge then divides its individual weight accordingly instead of proportionally increasing total coupling. This normalization changes the objective and is therefore opt-in; disabling it reproduces the original weights.

#### Delayed geometry and diagnostics

The experimental schedule

```python
gamma_schedule = [0.0, 3.0, 10.0, 6.0, 1.0, 0.0]
alpha_schedule = [0.0, 0.4, 0.8, 0.6, 0.2, 0.0]
```

creates an early semantic warm-up, middle geometry synchronization, and late detail release. `legacy`, `delayed`, `bell`, and `manual` modes coexist; the reference schedule is not replaced. Each projected step reports mean source-geometry weight, mean detached semantic gate, rejected pixel fraction, and mean weighted field disagreement before and after WLS.

#### Global shared-index mode selection

The per-view medoid objective can choose a different candidate index in every view and can match each edge to a different neighbor candidate. This does not define one global mode. The next experimental variant exploits the fact that Monte Carlo noise sample (j) is shared across views and selects one index for the entire view set:

\[
D_j=\frac{1}{|\mathcal E|}\sum_{(m,n)\in\mathcal E}
d_{m\leftarrow n}^{\mathrm{sem}}
\left(c_{k,j}^{(m)},W_{m\leftarrow n}c_{k,j}^{(n)}\right),
\qquad
j^\star=\arg\min_{j\in\mathcal A}D_j.
\]

To avoid the degenerate geometrically consistent but nearly unedited source mode, admissible candidates satisfy

\[
A_j=\frac{1}{M}\sum_m\lVert c_{k,j}^{(m)}\rVert,
\qquad
\mathcal A=\{j:A_j\ge \rho\,\operatorname{median}_l A_l\}.
\]

All views then use (c_{k,j^\star}^{(m)}). This enforces a shared stochastic mode index but still lacks a target-prompt score; a strong incorrect edit can remain admissible.

The semantic-gate temperature may additionally be calibrated per step from the disagreement distribution,

\[
\tau_k=\max\left(Q_q\left(\{d_{m\leftarrow n,k}^{\mathrm{sem}}(x)\}\right),\tau_{\min}\right).
\]

This makes gate selectivity relative to the current step instead of assuming that a fixed cosine-disagreement scale is valid throughout FlowEdit.

#### Temporal field prototype

Candidate indices are labels of newly sampled noise at each FlowEdit step and have no persistent identity across time. Temporal stability must therefore compare fields rather than penalize numerical index changes. Let (P_{k-1}) be an exponential moving average of previously selected fields. The temporal candidate objective is

\[
E_{k,j}=\lambda_{\mathrm{pair}}D_{k,j}
+\lambda_{\mathrm{temp}}d_{\mathrm{temp}}(c_{k,j},P_{k-1}),
\]

subject to the same edit-strength floor. After selection,

\[
P_k=\mu P_{k-1}+(1-\mu)c_{k,j^\star}.
\]

The comparison uses low-pass channel-cosine disagreement, making it insensitive to field magnitude changes but not to direction changes. Candidate selection is disabled after a configured trajectory progress, at which point FlowEdit returns to its Monte Carlo mean field so late detail generation is not repeatedly discretized. This prototype encourages trajectory continuity but remains prompt-agnostic: it can stabilize the wrong semantic mode.


#### Experimental holdout self-validation

The edit-strength floor can prefer candidates merely because they change more pixels. A lower-complexity alternative borrows the propose--validate separation used in self-validation: split the independently sampled Monte Carlo fields into a proposal set $\mathcal P$ and a disjoint held-out validator set $\mathcal V$. The validator consensus is

$$
\bar c_k^{\mathrm{val}}=|\mathcal V|^{-1}\sum_{j\in\mathcal V}c_{k,j}.
$$

Each proposal is scored by low-frequency local directional disagreement with this held-out consensus, and the minimum-cost proposal is selected. Its detached validation confidence is

$$
q_k(p)=\left[\max\left(0,\cos\left(\operatorname{LP}(c_{k,j^*})(p),\operatorname{LP}(\bar c_k^{\mathrm{val}})(p)\right)\right)\right]^\rho.
$$

Only the multi-view correction is gated:

$$
\widetilde U_k=C_k+\alpha_k q_k\odot\operatorname{LP}(U_k^{\mathrm{WLS}}-C_k).
$$

Thus an unsupported validator decision cannot erase the raw FlowEdit field, and no edit-strength floor is required. The proposal and validator samples are disjoint, but this first ablation evaluates them at the same FlowEdit state. It is therefore holdout validation rather than full look-ahead validation; candidate-specific latent look-ahead would require additional target/source transformer evaluations. Stable systematic background changes may still pass this test, so the method does not constitute a strict source-preservation guarantee.


The nine-view bear-to-lion holdout run showed that this distinction matters empirically. During the active validation window, mean confidence rose from approximately `0.58` to `0.76` and the below-`0.5` fraction fell from `35.5%` to `13.0%`. The result selected lion-like morphology in more views than the temporal-prototype run. Nevertheless, body pose, scale, support contact, and pedestal geometry changed substantially and inconsistently. These changes were stable across held-out Monte Carlo samples and therefore passed the validator. Same-state self-validation measures epistemic repeatability of the model field; it does not determine whether a repeatable change is permitted by the edit instruction. It should not be treated as a source-preservation mechanism. A stricter validator must test an invariant or counterfactual consequence, such as source reconstruction outside target-specific change, rather than agreement alone.

#### Optional Monte Carlo candidate medoid

When explicitly enabled and $J>1$, individual fields $c_{k,j}^{(m)}$ are retained until projection. The current low-cost medoid path selects one candidate per view by minimizing cross-view low-pass field disagreement, including a minimum over each neighbor's candidates. No candidate tensor is retained when the option is disabled. Prompt scoring is intentionally absent, so this mechanism can select a mutually consistent mode but cannot establish that the mode is the requested target. Target-feature correspondence remains a future extension if field-space gating is insufficient.

## 8. Limiting cases and relation among the methods

### 8.1 Recovery of FlowEdit

If there is one view, no graph edge, $\gamma_k=0$, or $\alpha_k=0$, then

$$
\widetilde U_k=C_k,
$$

and the method exactly reduces to the original discrete FlowEdit update, subject only to numerical precision.

### 8.2 Hard-consensus limit

As $\gamma_k\to\infty$, $U_k^\star$ approaches the least-change projection of $C_k$ onto the trusted warp-consistent subspace

$$
u^{(m)}=W_{m\leftarrow n}u^{(n)}
\quad\text{where }s_{m\leftarrow n}>0.
$$

Finite confidence support prevents unobserved or occluded regions from being forced into false agreement.

### 8.3 ChordEdit as a one-step special case

If the full FlowEdit temporal sequence is replaced by one chord estimate $C=\hat U$, and WLS is applied once before a single clean-latent update, the construction becomes the multi-view ChordEdit-style special case. Annealed MV-FlowEdit instead retains all FlowEdit steps and solves a distinct WLS problem for every $C_k$.

### 8.4 Why post-decoding projection is different

Projecting decoded images would alter rendered pixels after the generative trajectory has already selected structure and detail. Projecting $C_k$ changes the instantaneous vector field that generates the trajectory. The latter can coordinate early geometric decisions and remains faithful to the differential-velocity interpretation.

## 9. Discrete algorithm

Given source latents $z_0^{(1:M)}$, fixed latent warps and trust maps, initialize

$$
z_{k_0}^{(m)}\leftarrow z_0^{(m)}.
$$

For every active decreasing timestep $t_k$:

1. For each Monte Carlo sample $j$, draw one Gaussian tensor and share it across views.
2. Construct $\hat z_{k,j}^{\mathrm{src},(m)}$ and the coupled $\hat z_{k,j}^{\mathrm{tgt},(m)}$.
3. Evaluate target and source conditional velocities for every view.
4. Average their differences to obtain $C_k$.
5. Evaluate $\gamma_k$ and $\alpha_k$.
6. Solve $(I+\gamma_kA^\top A)U_k^\star=C_k$ by matrix-free PCG.
7. Form $\widetilde U_k=C_k+\alpha_k(U_k^\star-C_k)$, or optionally low-pass only the residual as defined in Section 7.1.
8. Apply the Euler update $Z_{k+1}=Z_k+\Delta t_k\widetilde U_k$.

Any optional final target-only sampling steps are not differential-velocity FlowEdit steps. The baseline design therefore sets their multi-view projection strength to zero.

### 9.1 Frequency-filtering module

The implemented optional module `mvflow/frequency.py` exposes:

```python
lowpass_fft(x, radius)
highpass_fft(x, radius)
apply_lowfreq_residual(c, u_wls, alpha, radius)
```

The last function implements

$$
u_{\mathrm{final}}
=c+\alpha\,\operatorname{lowpass\_fft}(u_{\mathrm{wls}}-c,\mathrm{radius}).
$$

The implemented command-line controls are:

```text
--mv-lowfreq-residual
--mv-lowfreq-radius
--mv-lowfreq-radius-schedule
```

The first enables the optional path, the second sets a fixed normalized cutoff, and the third supplies its progress-dependent schedule. The schedule takes precedence over the fixed radius when both are provided.

### 9.2 Current configurations

The current experiment files map to the theory as follows:

- `MV_FLUX_exp.yaml`: reproducible VGGT-only symmetric WLS reference with all 72 directed edges and low-frequency residual mixing;
- `MV_FLUX_anchor_exp.yaml`: baseline plus moderate target-only Anchor K/V;
- `MV_FLUX_anchor_strong_exp.yaml`: stronger Anchor K/V and target guidance ablation;
- `MV_FLUX_causal_exp.yaml`: fixed-order frozen-parent causal projection with 36 effective parent-to-child constraints;
- `MV_FLUX_causal_norm_exp.yaml`: the same fixed order with confidence-normalized parent aggregation and an interpretable moderate consensus schedule.
- `MV_FLUX_semantic_gate_exp.yaml`: symmetric degree-normalized PCG with detached field-space semantic gates, edit-region-aware geometry, and a delayed manual schedule.
- `MV_FLUX_semantic_global_exp.yaml`: four-candidate global shared-index selection with an edit-strength floor and quantile-calibrated semantic gates.
- `MV_FLUX_semantic_temporal_exp.yaml`: global selection augmented with an EMA field prototype until progress `0.6`, followed by ordinary Monte Carlo averaging.

The five earlier configurations use the same FlowEdit field construction, shared cross-view noise, VGGT geometry, annealed $\gamma_k$ and $\alpha_k$, and normalized-radius low-frequency residual filtering. They differ only in projection directionality, gamma parameterization, and optional semantic coupling.

## 10. Current empirical evidence

The first complete comparison is a single nine-view IN2N bear-to-stone-lion scene. It is diagnostic rather than a statistically sufficient benchmark:

| Variant | Ph loss $\downarrow$ | Edit-region Ph $\downarrow$ | CLIP-Dir $\uparrow$ | FG mode consistency $\uparrow$ |
|---|---:|---:|---:|---:|
| Symmetric VGGT-WLS | 0.1512 | **0.0861** | 0.0223 | 0.8472 |
| Anchor K/V | 0.1540 | 0.0877 | 0.0044 | **0.8592** |
| Strong Anchor K/V | 0.1531 | 0.0885 | -0.0187 | 0.8451 |
| Frozen-parent causal | **0.1460** | 0.0978 | **0.0733** | 0.7922 |
| Confidence-normalized causal | pending | pending | pending | pending |
| Semantic-gated symmetric | pending | pending | pending | pending |

The confidence-normalized causal run used full-reliability consensus fractions $[0.75,0.50,0.25,0]$, corresponding to gamma knots $[3,1,1/3,0]$, with $\tau=1$. Its metrics have not yet been recorded. Visual inspection shows stronger lion editing than the over-constrained symmetric result, but also a clear split between lion-like, bear-like, and generic large-cat views. It therefore fixes the parent-count/gamma confound without fixing semantic mode coherence.

The first Semantic-Gated smoke run completed with the manual delayed schedule, target-degree normalization, edit masking, `temperature=0.2`, and `lambda_edit=0.25`. Across projected steps, mean semantic gates were approximately `0.09--0.22` and the fraction below the `0.5` rejection threshold was approximately `81%--96%`. Visually, more views acquired lion morphology than under the source-locked symmetric reference, but bear-like and lion-like modes still coexisted. This confirms that the implementation releases target morphology, while also showing that the initial field-space gate is highly selective and does not yet solve target identity selection. Quantitative metrics remain pending.

A subsequent four-candidate global shared-index run used an edit-strength floor and per-step median-disagreement temperature. Quantile calibration raised the mean semantic gate from approximately `0.09--0.22` to approximately `0.40--0.42` and reduced the below-`0.5` fraction to approximately `62%--67%`. The edit produced substantially more lion morphology, but the nine views still mixed maned lions, unmaned large cats, and bear-like forms. Moreover, the selected global candidate index changed on most consecutive FlowEdit steps. A shared index within one step therefore does not guarantee a temporally persistent semantic mode; independent per-step selection introduces mode hopping into the ODE field. Future selection must include temporal hysteresis or trajectory-level commitment, and still requires a target-aware score to distinguish a coherent lion from a coherent source-like mode.

The temporal-prototype ablation retained four candidates until normalized progress `0.6`, used prototype momentum `0.8`, and then returned to the Monte Carlo mean. During the selection window, the selected candidate's temporal disagreement generally decreased from roughly `0.51` to `0.23`, despite arbitrary numerical candidate-index changes. Visually, a larger majority of views became lion-like than in the global-only run, supporting field-level temporal continuity rather than index hysteresis. However, mane presence, head proportions, pose, and identity remained inconsistent, and at least one view remained bear/puma-like. The prototype reduces trajectory mode variation but cannot determine whether the stabilized direction is the prompt-correct target mode.

The Anchor K/V result answers a narrow question: sharing an anchor target mode can slightly increase foreground embedding agreement, but in this run it does not improve prompt coherence and stronger sharing makes CLIP direction worse. The causal result exposes the opposite tradeoff: removing backward averaging improves edit direction but weakens cross-view foreground agreement. Thus prompt coherence and geometric consistency are not currently aligned by one coupling term. The symmetric VGGT-WLS configuration remains the reproducible reference, not a satisfactory final method; Anchor K/V and both causal variants remain failed or incomplete ablations.

### 10.1 Method-by-method failure analysis

| Construction | What it controls | Observed or structural problem |
|---|---|---|
| Independent FlowEdit | Per-view prompt editing | Each view samples its own target mode. Similar prompts and shared source content do not imply the same lion identity, anatomy, or style. |
| Shared-noise FlowEdit | Stochastic coupling | Common random numbers reduce noise-induced variation but do not couple deterministic target-conditioned features. Views can still resolve the bear-to-lion ambiguity differently. |
| Adjacent-edge WLS | Local geometric propagation | Information reaches distant views only through a chain. Weak or incorrect intermediate correspondences attenuate or corrupt propagation, so global consistency is weak. |
| Symmetric 72-edge VGGT-WLS | Global source-geometry agreement | Every view influences every other view through both directions. Conflicting edit fields are mutually averaged, and high graph degree amplifies effective regularization. The result can be a geometrically consistent source-like bear rather than a coherent lion. |
| Temporal annealing | Early/late coupling strength | Flow time is only a coarse proxy for semantic decision time. A wrong source-like mode selected under strong early coupling may not be reversible when gamma is released later. |
| Low-frequency residual WLS | Frequency range of the correction | It protects texture and lighting, but bear-to-lion morphology is itself low frequency. Restricting consensus to low frequencies can still suppress precisely the shape change required by the prompt. It cannot select a semantic mode. |
| Anchor K/V | Target-attention mode sharing | The anchor is not guaranteed to contain the correct edit. It can broadcast a source-like or view-specific mode, while attention K/V sharing has no explicit 3D correspondence. Increasing beta made prompt direction worse. |
| Unnormalized causal projection | Removal of backward averaging | It is order-dependent, freezes an uncorrected root, accumulates parent errors, and makes effective gamma grow with parent count and confidence mass. Later views can be over-constrained. |
| Confidence-normalized causal | Parent-count-independent coupling | It fixes gamma scaling only. It still propagates whichever modes earlier views selected, and the weighted parent mean can mix mutually incompatible lion/bear fields. The latest 3x3 result remains semantically inconsistent. |
| ChordEdit-style one-step projection | Cheap single-field coordination | Compressing time removes FlowEdit's iterative correction opportunities. A wrong projected chord is applied as one large update and is difficult to recover from. |

### 10.2 Why the failures share one cause

The current system treats source-geometry agreement as a surrogate for target semantic agreement, but these are different constraints. VGGT answers where a source surface point projects; it does not answer what target object that point should become. For a near-appearance edit this approximation may be adequate. For bear-to-lion, the target changes silhouette, head structure, mane, paws, and part correspondences, so source-domain warps can be confidently correct for the bear while being semantically wrong for the lion.

The tested mechanisms operate on only one side of this mismatch:

- WLS, graph topology, gamma normalization, annealing, and low-pass residuals regulate **how strongly geometry is propagated**;
- shared noise and Anchor K/V regulate **how target generation is statistically or attentively coupled**;
- none establishes a target-domain correspondence or verifies that the propagated field represents the requested target mode.

Therefore gamma tuning has a Pareto effect rather than a complete solution. Large gamma preserves source-view agreement but suppresses target morphology; small gamma releases the edit but exposes independent semantic modes. Normalizing gamma is necessary for a controlled experiment, yet no scalar schedule can make an incorrect correspondence semantically valid.

### 10.3 Implications for the next method

A successful extension needs a target-aware acceptance mechanism in addition to VGGT source geometry. At minimum, a propagated correction should be applied only when it satisfies both:

1. source-domain geometric support from VGGT; and
2. target-domain semantic compatibility between the proposed parent field and the child's own prompt-conditioned field.

This suggests testing edge-wise semantic gating, robust mode selection, or target-feature correspondence before adding more global coupling strength. Root/order optimization alone is insufficient: choosing the view with best CLIP direction does not guarantee content preservation, geometric reliability, or suitability as the identity source for every other view.

## 11. Assumptions and limitations

- Source-view geometry is treated as fixed. Large target shape changes can invalidate its correspondences.
- WLS enforces geometric agreement but cannot guarantee that independently evaluated views choose the same semantic target mode.
- Shared noise reduces stochastic mode disagreement but does not remove semantic ambiguity.
- Incorrect depth, distortion handling, occlusion masks, or warp direction can create biased consensus and oversmoothing.
- Directed edges are counted exactly as supplied. Supplying both $(m,n)$ and $(n,m)$ adds two residuals; this is intentional but must be documented in configurations.
- Full connectivity improves direct constraint propagation but does not guarantee better semantic editing: symmetric use of all 72 directed edges can over-average incompatible per-view target modes.
- Causal projection removes backward influence but replaces permutation invariance with root/order dependence; its 36 constraints must not be interpreted as half of the same symmetric objective.
- FLUX velocities are spatially unpacked before WLS and repacked afterward. Warping packed token sequences directly does not preserve a transparent camera-grid interpretation.

## 12. Canonical state-space consensus

Sections 6--10 regulate *how strongly* a source-geometry penalty is propagated
(gamma, degree normalization, causal $\rho/\tau$, root/order). Section 10.2
identifies the common failure: those knobs act on a soft penalty graph and cannot
turn an incorrect correspondence into a valid one. This section derives a
structural alternative that removes the gamma family entirely.

### 12.1 From soft penalty to subspace parametrization

Section 8.2 shows that as $\gamma_k\to\infty$ the symmetric WLS solution collapses
onto the trusted warp-consistent subspace $\{u:u^{(m)}=W_{m\leftarrow n}u^{(n)}\ \text{where}\ s_{m\leftarrow n}>0\}$.
Rather than approaching that subspace with an ever larger penalty, we
*parametrize* it. Fix a canonical grid $c$ and a single canonical field $e$ on it;
every view is then the warped canonical field,

$$
u^{(m)}=W_{m\leftarrow c}\,e .
$$

Any field of this form is warp-consistent by construction (up to the trust
support), so there is no penalty weight to tune: gamma, degree normalization, and
causal $\rho/\tau$ all disappear. The only surviving knobs are the residual mix
$\alpha_k$ and the low-pass radius $r_k$.

### 12.2 Constraining the accumulated state, not the instantaneous field

Sections 6--9 project the per-step field $C_k$. Here we instead constrain the
*accumulated* edit displacement, using the fact that FlowEdit's $z_k$ is a clean
latent:

$$
D_k^{(m)}=z_k^{(m)}-z_0^{(m)} .
$$

The canonical field is the trust-weighted least-squares fit of the current
displacement,

$$
e_k^\star=\arg\min_e\sum_{m}\big\|S_m^{1/2}\,(W_{m\leftarrow c}\,e-D_k^{(m)})\big\|^2 ,
$$

with the diagonal trust $S_m=\operatorname{diag}(s_{m\leftarrow c})$ on view $m$'s
grid and the canonical view contributing an identity warp with full trust. The
normal equations are

$$
\Big(\varepsilon I+\sum_{m}W_{m\leftarrow c}^\top S_m\,W_{m\leftarrow c}\Big)\,e_k^\star
=\sum_{m}W_{m\leftarrow c}^\top S_m\,D_k^{(m)} ,
$$

a single SPD system in one field with $M$ warp terms, in contrast to the $M(M-1)$
directed edges of Section 6. The regularizer $\varepsilon\approx10^{-4}$ keeps the
operator positive definite where a canonical pixel is unobserved
($\sum_m W^\top S_m W\approx0$). It is solved matrix-free by Jacobi-preconditioned
PCG reusing the exact $\texttt{\_warp}/\texttt{\_warp\_adjoint}$ pair from
`mvflow/wls.py`, with $\operatorname{diag}\approx\varepsilon+\sum_m W_{m\leftarrow c}^\top s_{m\leftarrow c}$.

The displacement is then pulled toward its warped canonical estimate, low-pass
filtered and mixed by $\alpha_k$, and only where the view is covered:

$$
D_k^{(m)}\leftarrow D_k^{(m)}
+\alpha_k\,\operatorname{lowpass\_fft}\!\big(g_m\odot(W_{m\leftarrow c}\,e_k^\star-D_k^{(m)}),\,r_k\big),
\qquad z_k^{(m)}=z_0^{(m)}+D_k^{(m)} ,
$$

where $g_m=\mathbb{1}[s_{m\leftarrow c}>0]$ gates uncovered pixels so they fall back
to plain FlowEdit. The correction is applied *after* the Euler update, not to the
velocity field.

### 12.3 Properties and limiting cases

- **FlowEdit recovery.** With $\alpha_k=0$, a single view, or zero trust support,
  $D_k^{(m)}$ is unchanged and the update is exactly Section 8.1's FlowEdit step
  (numerical precision). The gate makes uncovered regions no-ops.
- **No gamma family.** There is no penalty weight, degree, order, or root; the WLS
  parameter space of Sections 6--7.4 collapses to $(\alpha_k,r_k)$. The
  $\gamma_k\to\infty$ hard-consensus limit of Section 8.2 is now the *definition*
  of the parametrization rather than an asymptote.
- **Persistent state and correctability.** Because the constrained object is the
  accumulated displacement, cross-view consistency is enforced on a persistent
  state: temporal consistency is automatic and an early mode error is a
  perturbation that later steps re-project, unlike the per-step field projection
  which cannot revise a committed trajectory once $\alpha$ has annealed. The
  temporal-prototype/EMA/hysteresis machinery of Sections 7.4 and 10 is therefore
  unnecessary.
- **High-frequency protection.** Under full coverage the gate is one and the added
  correction is a pure low-pass residual, so the high-frequency content of
  $D_k^{(m)}$ is preserved exactly, by the same LP/HP complementarity as
  Section 7.1.

### 12.4 Scope and configuration

The first implementation (`mvflow/canonical.py`, `CanonicalStateProjector`) takes
the canonical grid to be one source view, chosen automatically as the view with
the largest incoming trust mass $\sum_m s_{c\leftarrow m}$ (or set explicitly).
Pixels of the canonical grid unobserved by a view have $S_m=0$ and are left to
plain FlowEdit. Natural extensions are a VGGT point-cloud canonical domain or a
multi-chart union of view grids. The configuration `MV_FLUX_canonical_exp.yaml`
and the switches `--mv-canonical-state`, `--mv-canonical-view`,
`--mv-canonical-alpha-schedule`, and `--mv-canonical-radius-schedule` select this
path; it is orthogonal to and disables the Section 6--7.4 field-space projector.
This construction addresses only the propagation structure (Section 10.2's source
side); target-domain geometry refresh and trajectory-level mode commitment are the
subject of subsequent stages.

## 13. References

1. Kulikov, V., Kleiner, M., Huberman-Spiegelglas, I., and Michaeli, T. *FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models*. ICCV 2025. [arXiv:2412.08629](https://arxiv.org/abs/2412.08629).
2. ChordEdit local theory manuscript: `../ChordEdit/paper/sections/method.tex`.
3. FlowEdit reference implementation in this repository: `FlowEdit_utils.py`.
