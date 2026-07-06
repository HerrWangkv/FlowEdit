# Geometry-Consistent Warped Noise for Multi-View FlowEdit

_Theory note for the N0 research arc (plan §3i). Standalone; not merged into
`mv_flowedit_theory.md`. Written 2026-07-03._

## Motivation and scope

Every mechanism in the six-fold falsification (symmetric-average, Anchor-K/V-broadcast,
trajectory-selection, basin-init-transport, conditioning, sequential-warp-completion)
operates **after** trajectories have formed — it exchanges information between views once
each view has already committed to a semantic basin. None of them touches the **random
input** that seeds those basins. This note develops the theory for the one untried lever
that acts *before* basin formation: replacing the shared common-random-number (CRN) noise
with **geometry-consistent warped noise**, so that the same 3-D surface point receives
correlated noise across all views.

The claim to be tested is narrow and pre-registered (§6): *if* the multi-view basin
divergence is seeded by geometrically-inconsistent input noise, then making the noise
geometry-consistent should correlate the basin choices of the stubborn views with the
frontal views and raise Lion-count / DINO-Inst. If it does not move them, the basin
commitment is dominated by the deterministic conditional drift, which is itself a valuable
(seventh) falsification. Both outcomes are informative.

---

## 1. Problem setting: shared CRN noise is surface-point-independent sampling

### 1.1 The current mechanism

The multi-view FlowEdit loop stacks the $V=9$ views on the batch axis. At every active
step $i$ and every Monte-Carlo sample $k \in \{1,\dots,n_\text{avg}\}$, the forward noising
uses a single noise tensor broadcast to all views (`_randn_like_views(x, shared=True)` in
`FlowEdit_utils.py`):

$$
\varepsilon \sim \mathcal N(0, I_{C\times H\times W}),
\qquad
\varepsilon_v := \varepsilon \ \ \text{for all } v = 1,\dots,V ,
$$

so view $v$'s latent pixel at grid index $p$ receives the value $\varepsilon[p]$ — the
**same tensor index** across all views. This is CRN across views: it removes the
sampling variance *between views at a fixed pixel index*, which is what a single-image
editor would want.

### 1.2 Why shared-index CRN is geometrically inconsistent

Multi-view coherence is not a statement about pixel *indices*; it is a statement about
3-D **surface points**. Let $\pi_v : \mathbb R^3 \to \Omega$ be the projection of view
$v$ (with $\Omega$ the latent pixel grid). A surface point $X$ appears in view $v$ at
pixel $\pi_v(X)$ and in view $w$ at pixel $\pi_w(X)$. For any two distinct views with
non-degenerate relative pose,

$$
\pi_v(X) \neq \pi_w(X) \quad\text{for almost every visible } X .
$$

Under shared-index CRN the noise attached to $X$ in the two views is
$\varepsilon[\pi_v(X)]$ versus $\varepsilon[\pi_w(X)]$. Because $\varepsilon$ is white
(its entries at distinct indices are i.i.d. $\mathcal N(0,1)$) and
$\pi_v(X)\neq\pi_w(X)$, these two values are **independent**. Formally, define the
surface-anchored noise field $N_v(X) := \varepsilon[\pi_v(X)]$. Then for $X$ not on the
measure-zero set where two projections coincide,

$$
\operatorname{Cov}\big(N_v(X),\, N_w(X)\big)
= \operatorname{Cov}\big(\varepsilon[\pi_v(X)],\, \varepsilon[\pi_w(X)]\big) = 0,
\qquad v \neq w .
$$

Hence **as seen by any surface-anchored quantity**, shared-index CRN is
statistically identical to drawing the noise **independently per view per surface
point**. The "sharing" only aligns the accidental pixel-grid indexing, which is
geometrically meaningless once the cameras differ. This is the precise sense in which the
current noise is inconsistent: it couples pixels that are different surface points and
decouples pixels that are the same surface point.

### 1.3 Why this seeds independent basins (coarse-to-fine)

`mv_flowedit_theory.md` §3.3: at large $t$ the noisy state exposes mainly coarse
structure, so the early differential velocities set the low/mid-frequency layout — the
*basin* — while late steps only refine detail. FlowEdit's clean-latent state at step $i$
is a deterministic drift plus the injected noise through
$z^\text{src}_t = (1-t)x_\text{src} + t\,\varepsilon_v$, and the target-minus-source
velocity $\Delta v = v_\theta(\cdot\,;y_\text{tgt}) - v_\theta(\cdot\,;y_\text{src})$ that
drives the edit is evaluated at that noised state. At large $t$ the $t\,\varepsilon_v$ term
dominates the high-frequency content and materially perturbs which coarse mode $\Delta v$
selects.

Because §1.2 shows each view's early noise is independent at the surface-point level, each
view makes an **independent coarse-mode (basin) selection** — one view's noise happens to
favour a lion muzzle, another a bear snout. The divergence is therefore present in the
*input* before any coupling operator runs. This is exactly why post-hoc exchange
(six-fold falsification) cannot repair it: averaging or transporting *after* commitment
mixes incompatible basins; it cannot un-commit them. Geometry-consistent noise attacks the
seed instead: give the same surface point correlated early noise in every view, and the
coarse-mode selection becomes correlated across views *before* the drift locks it in.

---

## 2. Distribution requirement and measure-preserving construction

### 2.1 Requirement

The diffusion/flow prior is trained on $\varepsilon \sim \mathcal N(0,I)$. Any noise we
inject must keep the **per-view marginal** exactly standard Gaussian and white:

$$
\mathbb E[\varepsilon_v(p)] = 0,\quad
\operatorname{Var}[\varepsilon_v(p)] = 1,\quad
\operatorname{Cov}[\varepsilon_v(p),\varepsilon_v(q)] = 0 \ (p\neq q).
$$

Violating this pushes the noised state off the training manifold and degrades the sample.
Cross-view correlation is the *goal*; within-view whiteness is the *constraint*.

### 2.2 Naive bilinear warp destroys the marginal

Suppose we warp a canonical white field $\varepsilon_\text{c}$ to view $v$ by bilinear
sampling at the (sub-pixel) source location of each output pixel $p$:

$$
\varepsilon_v(p) = \sum_{k} w_k(p)\, \varepsilon_\text{c}(q_k), \qquad \sum_k w_k = 1,\ w_k\ge0 .
$$

The mean stays $0$, but with $\varepsilon_\text{c}$ white,

$$
\operatorname{Var}[\varepsilon_v(p)] = \sum_k w_k(p)^2 \;\le\; 1,
$$

with equality **iff** one weight is $1$ (an exact grid hit). For any genuine sub-pixel
sample $\sum_k w_k^2 < 1$: **variance is lost** (the field is smoothed toward zero). Worse,
two nearby output pixels $p,p'$ whose bilinear stencils share a source node $q_k$ acquire

$$
\operatorname{Cov}[\varepsilon_v(p),\varepsilon_v(p')] = \sum_{k \in \text{shared}} w_k(p)\,w_k(p') \;>\; 0,
$$

so the warped field is **spatially correlated** (upsampling regions, where one source
node feeds many outputs, are strongly correlated; downsampling regions, where many sources
are averaged into one output, lose variance as $\sim 1/(\text{fan-in})$). A bilinearly
warped white field is neither unit-variance nor white — it is exactly the off-manifold
input we must avoid.

### 2.3 Measure-preserving (integral) noise warping

The fix, following *How I Warped Your Noise* (Chang et al., ICLR 2024) and
Go-with-the-Flow (Burgert et al., 2024), is to treat the noise as a **white-noise
measure** rather than a grid of samples. Let $W$ be an underlying continuous white-noise
field on the canonical domain with

$$
\mathbb E[W(u)] = 0, \qquad \mathbb E[W(u)W(u')] = \delta(u-u') .
$$

A discrete standard-normal pixel is the unit-area integral $\varepsilon_\text{c}(q) =
\int_{C_q} W(u)\,du$ over that pixel's unit cell $C_q$ (variance $=|C_q|=1$). To warp to
view $v$, transport the **measure**, not the samples: let $\Omega_p \subset$ (canonical
domain) be the region that maps into output pixel $p$ under the warp, and set

$$
\boxed{\;\varepsilon_v(p) = \frac{1}{\sqrt{|\Omega_p|}} \int_{\Omega_p} W(u)\, du \;}
$$

Then

$$
\operatorname{Var}[\varepsilon_v(p)]
= \frac{1}{|\Omega_p|}\iint_{\Omega_p\times\Omega_p}\!\! \delta(u-u')\,du\,du'
= \frac{|\Omega_p|}{|\Omega_p|} = 1,
$$

and for disjoint regions $\Omega_p \cap \Omega_{p'} = \varnothing$,

$$
\operatorname{Cov}[\varepsilon_v(p),\varepsilon_v(p')]
= \frac{1}{\sqrt{|\Omega_p||\Omega_{p'}|}}\iint_{\Omega_p\times\Omega_{p'}}\!\!\delta(u-u')\,du\,du' = 0 .
$$

So a warp whose preimages $\{\Omega_p\}$ **partition** the source domain (each source
measure element assigned to exactly one output pixel) yields an exactly standard, exactly
white $\varepsilon_v$ — regardless of local stretch or shrink. The $1/\sqrt{|\Omega_p|}$
renormalization is what a plain average lacks; it restores the unit variance the
fan-in would otherwise destroy. HIWYN realizes the integral by super-sampling the white
field and area-aggregating; in practice we implement §7 with a high-resolution sample of
$W$ and a scatter-add of source cells into the output cell they warp into, dividing each
output by $\sqrt{\text{count}}$ (its discretized $|\Omega_p|$).

---

## 3. Canonical noise domain, RoMa-gated warp, and disocclusion

### 3.1 Canonical domain

Define one **canonical noise domain** $\mathcal D$ and draw the white-noise measure there
once per (step, MC sample). Three admissible constructions; §3.2 budgets their per-view
coverage and selects the primary:

- **reference view**: $\mathcal D$ = the pixel grid of a chosen frontal view (e.g. view 1,
  a chart source with high coverage). Warps to other views are 2-D correspondence maps.
- **RoMa adjacent chaining**: $\mathcal D$ = a reference grid, but transport to a far view
  is the composition of adjacent correspondences $1\to2\to\cdots\to v$ rather than a direct
  far-pair match.
- **VGGT point cloud**: $\mathcal D$ = the fused 3-D surface; each view's noise is the
  measure pushed forward by that view's projection $\pi_v$. This is the geometrically
  purest choice (the canonical domain *is* the surface), at the cost of depending on the
  point-cloud density.

### 3.2 Per-view correlated-noise coverage analysis

The choice of canonical domain is not cosmetic: it decides **which views actually receive
correlated noise**, and a wrong choice makes the whole probe uninterpretable. Define the
per-view **correlated coverage** $c_v$ = the fraction of view $v$'s foreground whose noise
is transported from $\mathcal D$ (as opposed to filled fresh, §3.4). Correlated coverage is
the causal pathway of H1: a view can only be pulled into a shared basin on the pixels where
it *received* correlated noise.

The danger is a confound specific to the stubborn views. W1 established that far pairs have
zero RoMa overlap (region px for (0,8) = 0; (2,5) mid already down to 20k). A
**reference-view** canonical (say view 1) therefore degrades to large fresh-noise areas
exactly on the far views — and the stubborn set {0,3,6,8} are the farthest from any single
frontal reference. Under a reference-view domain the stubborn views would receive the
*least* correlated noise, so a negative Lion-count could not distinguish H0 (basin is
drift-dominated) from the trivial "the correlated noise never reached the stubborn views."
That is a non-experiment. We must budget $c_v$ per scheme and pick the one that actually
delivers correlated noise to {0,3,6,8}.

| scheme | how $c_v$ is set | frontal | stubborn {0,3,6,8} | failure mode |
|---|---|---:|---:|---|
| reference view (v1) | direct RoMa v1→v | high (0.5–0.8) | **≈0** on far members (W1: v8 overlap ≈0) | stubborn = all fresh → confounded null |
| RoMa adjacent chaining | product of per-hop coverage along the chain | high | **low** (7-hop chain to v8: $\prod\!\sim\!0.5^{7}\!\approx\!10^{-2}$) + compounding warp drift | attrition + error accumulation over hops |
| **VGGT point-cloud canonical** | $\pi_v$ of the fused surface (every point seen by ≥1 view is in $\mathcal D$) | high | **high & uniform** (stubborn foreground is seen by ≥1 neighbour → in the cloud) | depends on cloud density + VGGT depth error |

Only the **point-cloud** canonical gives non-collapsing coverage on the stubborn views: the
fused surface aggregates *all* nine views, so a stubborn view's foreground surface point is
almost always seen by at least one neighbour and is therefore present in $\mathcal D$ and
transported rather than freshly filled. The cost is that transport is the VGGT projection
$\pi_v$, carrying the 6–10px reprojection error (W1) — but §4 shows this perturbs only the
fine noise band, not the coarse/basin band or the marginal, so it is the right trade for
coverage. Where RoMa correspondence is confident it can refine the per-view sample
*location* (§3.3), but the **coverage** — which surface points reach which views — is set by
the point cloud.

**Primary = VGGT point-cloud canonical.** RoMa adjacent chaining is the secondary/bounded
variant (§6); reference-view is retained only as an ablation that should *exhibit* the
confound (low stubborn coverage, and — if the mechanism is real — a smaller effect).

**Interpretability gate (pre-registered).** The probe run must log $c_v$ for every view.
Each stubborn view {0,3,6,8} must reach $c_v \ge 0.60$ for the run to count as a valid test
of H1. If any stubborn view falls below 0.60, the coverage is fixed first (denser cloud /
better gating) and the run repeated — we do **not** report an uninterpretable negative
obtained on views that never received correlated noise.

### 3.3 RoMa-gated warp

The canonical-to-view transport uses **RoMa-gated correspondence**, validated in W3
(ledger 2026-07-03): on all 8 adjacent source pairs, RoMa dense flow reduced RGB-L1 by
39.8–66.0% and edge-gradient error on 8/8 versus the VGGT projective warp, so it is the
approved operator **when the warp is load-bearing** — which it is here, since the noise is
placed pixel-exactly rather than low-pass filtered. Transport is applied only where RoMa
certainty exceeds the gate ($>0.5$, matching W1/W3) **and** the pair passes the coverage /
quality gate; elsewhere the pixel is treated as uncovered (§3.4).

Note this is a *different* robustness regime from the frozen consensus. The low-pass
consensus (LP radius 0.25, wavelength $\sim 8$ latent px) filters the 6–10px warp error and
is empirically invariant to it (W2). Broadband white noise has no such filter, so warped
noise genuinely needs the accurate operator — this is the first place in the project where
RoMa's accuracy is load-bearing rather than an audit tool.

### 3.4 Disocclusion / uncovered regions

A surface point visible in view $v$ but absent from $\mathcal D$ (occluded in the reference
view, or below the RoMa gate) has no canonical noise to transport. Fill such pixels with
**fresh independent** white noise. The marginal is preserved provided the assignment is a
**hard partition**: each output pixel draws from *exactly one* source — either a disjoint
canonical region $\Omega_p$ (§2.3, unit variance, white) or an independent fresh draw
(unit variance, white, independent of the warped part by construction). The disjoint union
of a standard-Gaussian warped field and an independent standard-Gaussian fresh field is
standard Gaussian on each pixel, so $\varepsilon_v \sim \mathcal N(0,I)$ exactly.

The only subtlety is the seam. A *soft* blend $\varepsilon_v(p) = a\,\varepsilon^\text{warp}
+ b\,\varepsilon^\text{fresh}$ with $a+b=1$ over independent unit-variance fields gives
$\operatorname{Var} = a^2 + b^2 < 1$ — the same variance-loss failure as §2.2. We therefore
either (i) use a hard gate ($a,b\in\{0,1\}$), which is exact, or (ii) renormalize any soft
seam by $1/\sqrt{a^2+b^2}$. The implementation (§7) uses the hard gate for exactness and
lets the diffusion prior smooth the seam, which is where a fresh disoccluded region *should*
be free to pick its own detail anyway.

---

## 4. Latent-resolution handling

FLUX injects noise at **latent** resolution: $x_\text{src}$ is a $16\times H_\ell\times
W_\ell$ tensor with $H_\ell=736/8=92$, $W_\ell=992/8=124$ (VAE downsample $8\times$; FLUX
further packs $2\times2$ patches into 64-dim tokens on a $46\times62$ grid, but the
Gaussian input lives on the $16\times92\times124$ latent grid). RoMa correspondence is
computed at **eval** resolution $736\times992$. Two things must be done correctly:

1. **Flow scaling.** A correspondence measured in eval pixels must be divided by 8 to index
   the latent grid; a displacement of $d$ eval px is $d/8$ latent px.
2. **Area aggregation, not point sampling.** One latent pixel corresponds to an $8\times8$
   eval block, so the correct latent-domain warp is the §2.3 *integral* over the union of
   the eval cells that map into that latent pixel — **not** a pointwise bilinear sample of a
   downsampled flow (which would reintroduce §2.2's variance loss). We sample $W$ at (a
   multiple of) eval resolution, warp with the RoMa flow, and area-aggregate down to the
   $92\times124$ latent grid with the $1/\sqrt{\text{count}}$ renormalization.

**Error budget.** W1's dense audit measured the VGGT-vs-RoMa deviation at 6–10px median
(P90 up to $\sim$24px) at eval resolution. RoMa itself, used here as the operator, carries
the residual correspondence error of a SoTA matcher — well under a latent pixel
($<8$ eval px $= 1$ latent px) in the confident, high-coverage core, growing toward depth
edges. The consequence differs by frequency band: the **coarse** component of the noise —
the part that §1.3/§3.3 says drives basin selection — is displaced by
$\ll 1$ latent px and is effectively unaffected; the **fine** component may be misplaced by
$\sim 1$ latent px, which slightly decorrelates high-frequency noise between views but does
not touch the marginal (§2–3 guarantee it stays $\mathcal N(0,I)$) and does not touch the
basin-relevant coarse correlation. In short: warp error costs us a little fine-noise
alignment, not the mechanism we are testing.

---

## 5. Combination with FlowEdit and early-consensus

The warped noise replaces the shared forward noise at the single call site
`fwd_noise = _randn_like_views(x_src, shared_noise)` inside the $n_\text{avg}$ loop
(`FlowEdit_utils.py`). Per active step $i$, per MC sample $k$:

$$
\varepsilon_\text{c}^{(i,k)} \sim \text{white measure on } \mathcal D,
\qquad
\varepsilon_v^{(i,k)} = \operatorname{Warp}_{\mathcal D\to v}\big(\varepsilon_\text{c}^{(i,k)}\big)
\ \ (\text{measure-preserving, RoMa-gated}),
$$

$$
z^\text{src}_{t_i,v} = (1-t_i)\,x_{\text{src},v} + t_i\,\varepsilon_v^{(i,k)},
\qquad
z^\text{tar}_{t_i,v} = z^\text{edit}_v + z^\text{src}_{t_i,v} - x_{\text{src},v},
$$

with the rest of the FlowEdit update (the $\Delta v$ evaluation and the Euler step)
unchanged.

**Temporal scope of the draw.** This design fixes a **fresh canonical draw per (step, MC
sample)**, matching the current CRN protocol so N0 stays single-variable against the frozen
method. Cross-step noise *persistence* (the original HIWYN setting, where one warped noise
sequence is carried through the trajectory) is an explicit second knob held out of this
round; it is reserved for a follow-up and not touched here.

**Orthogonality to early-consensus.** Early-consensus acts on the *accumulated
displacement* $D = z^\text{edit} - z_0$ **after** the Euler step, via the multi-chart
canonical projector (a deterministic low-pass consistency operator on the state). Warped
noise acts on the *stochastic input* to the velocity estimate **before** the step. They are
different operators on different objects and compose without interference: warped noise
correlates the basin *seed*; early-consensus keeps the low-frequency layout consistent as
the trajectory *unfolds*. The N0 config is exactly frozen early-consensus plus the
`--mv-warped-noise` switch, so any measured change is attributable to the noise geometry
alone (single-variable discipline, as in W2).

Two implementation notes carried into §7: (i) with $n_\text{avg}=1$ there is one warped
draw per active step, so the extra cost is one RoMa-gated warp per step (correspondence is
cached, edit-invariant); (ii) the switch-off path must reproduce `_randn_like_views(...,
shared=True)` **bit-for-bit** (same RNG draw, same broadcast), so N0 is a strict superset of
the frozen method.

---

## 6. Hypotheses and pre-registered falsifiable predictions

**Mechanistic hypothesis (H1).** Basin commitment is dominated by the structure of the
early (large-$t$) noise (coarse-to-fine, §1.3). Under H1, giving the same surface point
correlated noise across views correlates their coarse-mode selection, so the stubborn views
$\{0,3,6,8\}$ (extreme side/rear/top angles, locally under-determined, currently at
per-view escape CLIP-Dir $\approx 0.01$) should follow the frontal views into the lion
basin.

**Null hypothesis (H0).** Basin commitment is dominated by the **deterministic conditional
drift** — the target-minus-source velocity under target guidance (scale 5.5) — and the
noise only dithers detail. Under H0, changing the noise geometry moves nothing.

**Pre-registered readout (single run, seed 10, no tuning loop):**

- **Effective (supports H1):** Lion-count $\ge 7/9$ **or** DINO-Inst $\ge 0.845$
  (i.e. $\ge +0.01$ over the frozen early-consensus 0.8346). Interpretation: the multi-view
  divergence was input-seeded; noise geometry is the lever. Action: confirm with seeds
  $\{20,30\}$ and one bounded variant (primary point-cloud canonical vs. the RoMa
  adjacent-chaining domain, §3.2), then return to the Conductor. If confirmed, the paper forms: warped noise + temporal
  reversal is the method, the falsification chain becomes the motivation chapter, and
  bear→lion becomes the hero figure.
- **Ineffective (supports H0 → seventh falsification):** neither threshold met. Interpretation:
  basin commitment is dominated by the deterministic conditional component; noise structure
  is not the lever. This **localizes** the mechanism to the drift and closes the
  input-vs-exchange question that the six-fold falsification left open (all six acted on the
  exchange; N0 is the one that acts on the input). Action: write the mechanistic reading to
  the ledger and return to the Conductor for the strategic fork (Video-DiT joint prior /
  analysis paper / archive).

**Both directions are worth the run.** A positive result is a method; a negative result is
the missing corner of the falsification lattice — it proves the divergence is not in the
random input, which no experiment so far has isolated. There is no "wasted" outcome, which
is the precondition for spending a single clean run on it.

---

## 7. Implementation contract (Part 2 — deferred to the code delivery)

Recorded here so the theory and the code stay in lockstep; built and unit-tested in Part 2.

- `mvflow/noise.py`: canonical white-noise domain (primary = VGGT point cloud, §3.2) +
  measure-preserving RoMa-gated warp to each view, hard-gated disocclusion fill, latent-res
  area aggregation (§2–4), and a per-view correlated-coverage $c_v$ readout.
- Mandatory unit tests: (a) per-view warped marginal $\approx\mathcal N(0,1)$
  (mean/variance/normality); (b) high correlation on covered corresponding pixels,
  independence off-coverage; (c) **switch off $\Rightarrow$ bit-identical** to the existing
  shared-noise path (strict superset of the frozen method); (d) correctness of the per-view
  correlated-coverage computation on a toy warp with known coverage.
- `MV_FLUX_canonical_n0_exp.yaml` = frozen early-consensus + `--mv-warped-noise`, seed 10,
  bear→lion, one run + six metrics + grid. The run **logs $c_v$ per view**; the §3.2
  interpretability gate (stubborn {0,3,6,8} each $\ge 0.60$) must pass before the §6
  pre-registered branch is read.

---

## References

- Chang, Zhang, Waechter, et al. *How I Warped Your Noise: A Temporally-Correlated Noise
  Prior for Diffusion Models.* ICLR 2024. (Integral/measure-preserving noise warping.)
- Burgert et al. *Go-with-the-Flow: Motion-Controllable Video Diffusion Models Using
  Real-Time Warped Noise.* 2024. (Warped-noise conditioning at scale.)
- Internal: `mv_flowedit_theory.md` §3.3 (coarse-to-fine), ledger W1 (dense warp-error
  budget), ledger W3 (RoMa-gated warp validation), ledger W2 (low-pass consensus warp
  robustness / single-variable protocol).
