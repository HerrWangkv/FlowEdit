# Correspondence Probe Results — Is good cross-view correspondence inside the model's own attention?

_Run 2026-07-06, `diagnose_correspondence_batch.py`, VGGT-1B, bear 9-view, RoMa dense GT._
_Metric: endpoint error normalized by image size; PCK@τ = fraction under τ. Feature grid 37×37 → quantization floor 0.0278._

## VGGT: explicit warp vs own patch-feature NN (per aggregator block)

| pair (m←n) | method | med-EE | mean-EE | PCK@.05 | PCK@.10 |
|---|---|---:|---:|---:|---:|
| 4←3 adjacent | explicit warp | **0.0093** | 0.0106 | **1.000** | 1.000 |
| | feat L4 | 0.0465 | 0.0989 | 0.514 | 0.637 |
| | feat L11 | 0.0430 | 0.0984 | 0.534 | 0.647 |
| | feat L17 | 0.0552 | 0.0791 | 0.466 | 0.668 |
| | feat L23 | 0.0489 | 0.0679 | 0.505 | 0.752 |
| 0←4 medium | explicit warp | **0.0096** | 0.0106 | **1.000** | 1.000 |
| | feat L17 | 0.0601 | 0.0723 | 0.420 | 0.740 |
| | feat L23 | 0.0635 | 0.0725 | 0.363 | 0.770 |
| 0←6 wide | explicit warp | **0.0278** | 0.0262 | **1.000** | 1.000 |
| | feat L23 | 0.0698 | 0.0860 | 0.333 | 0.667 |

(0←6 has only 9 high-certainty RoMa points; treat as indicative.)

## Conclusions

1. **VGGT explicit warp is accurate, not the weak link.** It matches RoMa GT to ~1–3% normalized (PCK@.05 = 1.00 on every pair). The project's earlier "6–10px imprecise" note is true in pixels but only ~1% of image size — geometrically sound.
2. **VGGT's own patch features are a *worse* correspondence source** (5–10× larger median EE, PCK@.05 ≈ 0.3–0.53), limited by both the 37² grid quantization floor (0.0278) and genuine feature ambiguity. Middle blocks (L11/L17) are marginally better than the last (L23), consistent with DIFT.
3. **Therefore "use the model's own features instead of its explicit output" does NOT hold for VGGT** — for VGGT one should just use the (accurate) explicit warp.

## VGGT GLOBAL-ATTENTION as correspondence, per block (attention argmax → frame n, vs RoMa GT)

_`diagnose_attention_correspondence.py` (all 24 global blocks) + `visualize_vggt_attention.py` (heatmaps in `.pipeline/docs/vggt_attn/`)._

| global block | PCK@.05 (4←3 / 0←4 / 0←6) | verdict |
|---|---|---|
| 0–9 | ~0.00–0.15 | useless for point matching |
| **13–15** | **0.84–0.93 / 0.88–0.93 / 0.78–0.89** | **strong correspondence** (medEE ≈ 0.02, at patch-grid floor) |
| 16–22 | 0.0–0.42 | degrading |
| 23 (last) | 0.002 / 0.103 / 0.000 | diffuse **instance/foreground** attention — worst tier |
| explicit warp | 1.00 / 1.00 / 1.00 | reference |

**Key correction to the feature-NN result above:** cross-view correspondence in VGGT is concentrated in a **narrow mid-depth global-attention band (blocks 13–15)**, NOT the last cached layer (L23) I first probed. That is exactly why feature-NN@L23 looked weak. Attention argmax at block 14 reaches PCK@.05 ≈ 0.9 — far above feature-NN@L23 (≈0.33–0.53), though still below the (near-perfect) explicit warp.

**Visual confirmation (`vggt_gattn_v0_block14.png`):** a head-box query in view 0 lands tightly on the head/snout in all 9 views despite large viewpoint change. Block 23 (`..._block23.png`) instead spreads over the whole near-side silhouette — a blob that *looks* head-ish frontally but does not match point-to-point (confirmed by its ≈0 PCK). Lesson: eyeballing a diffuse map is unreliable; the RoMa-referenced argmax settles which layer carries correspondence.

## FLUX joint-attention as correspondence (the linchpin) — POSITIVE

_`visualize_flux_attention.py`: hooks double-stream blocks' attention processor, replicates q/k
with RoPE (reusing `image_rotary_emb`), captures the head-box query's image→image attention over
the 3x3 grid. Figures in `.pipeline/docs/flux_attn/`. Probe latent = source grid noised to sigma=0.3,
source prompt, guidance 3.5._

- **FLUX's own joint-attention carries clean cross-view part correspondence.** In `flux_attn_v0_block18.png`,
  a head-box query in cell 0 lands on a tight hotspot exactly on the **head/snout in all 9 cells** despite
  large viewpoint change — no explicit geometry head, no external matcher, just the frozen editor's attention.
- **Layer-dependent, opposite depth from VGGT:** correspondence is sharpest in the **late double-stream
  block 18** (self-cell mass 0.21 → most attention goes cross-cell and lands on the head). Mid block 9 is
  noisy (leaks to background foliage, faint head response). VGGT was the reverse (mid global blocks 13–15).
  Interpretation: VGGT (geometry encoder) resolves correspondence mid-network before task heads; FLUX
  (generative denoiser) consolidates structure/semantics late.
- This is the empirical grounding the whole thesis needed: the grid + FLUX joint-attention that produces
  emergent identity consistency ALSO contains an extractable cross-view correspondence field — available
  inside the editor, for free, in a single forward pass.

### FLUX attention is SEMANTIC, not GEOMETRIC (decisive) — `diagnose_flux_attention_correspondence.py`

FLUX attention argmax (cell m→cell n) vs RoMa **geometric** GT, best double block (18):

| pair | FLUX b18 PCK@.05 | PCK@.10 | gross (EE>0.15) | VGGT b14 PCK@.05 (ref) |
|---|---|---|---|---|
| 4←3 adjacent | 0.25 | 0.42 | **44%** | 0.84 |
| 0←4 medium | 0.09 | 0.25 | **55%** | 0.88 |
| 0←6 wide | 0.00 | 0.44 | **44%** | 0.78 |

- **~45–55% GROSS errors** = symmetric-part aliasing: FLUX maps left cheek → right cheek on the
  bilaterally-symmetric bear because it matches *appearance*, not 3D position.
- **Bimodal** (PCK@.10 ≈ gross rate): one mode geometrically correct (near-side), one mode grossly off
  (opposite side). Not mere low-resolution imprecision — it's the left↔right split.
- The block-18 heatmap "lands on the head in all 9 views" because the head is the right SEMANTIC region;
  but WITHIN the head it does not respect geometry (VGGT attention PCK@.05 ≈ 0.85 vs FLUX ≈ 0.25).

**Consequence for the method (important):** the editor's own attention CANNOT serve as a geometric
pose-lock — using it would lock to mirror-aliased points and could *cause* the 180°/left-right flips.
This explains the project's central dissociation: grid+FLUX attention gives IDENTITY consistency
(semantic correspondence suffices to make every cell the same lion) but NOT POSE consistency (needs
geometric correspondence, which FLUX attention lacks). Geometric correspondence must come from a
geometry source (VGGT explicit warp ≈ RoMa-accurate; or RoMa) — or be enforced structurally, which is
exactly what the wavelet phase-lock does (locks per-cell orientation/position without needing matches).

### TODO to harden
- Optional: confirm the gross errors sit at the mirror location specifically (per-view symmetry axis).
- Part-specificity (leg query) and sigma-robustness — secondary now that the semantic verdict is clear.

## What this means for the research claim

- The meaningful, still-open test is **FLUX joint-attention**, not VGGT. FLUX has **no explicit depth/camera head** — its cross-view correspondence is *only* implicit in the grid joint-attention that already produces emergent identity consistency. There is no "explicit warp" baseline; the attention IS the only correspondence available inside the frozen editor.
- Next linchpin experiment: extract FLUX grid joint-attention between the 9 cells during a forward pass and measure its correspondence vs RoMa GT (same EE/PCK protocol). If FLUX attention approaches RoMa, the pose-lock-from-own-attention claim is empirically grounded; if not, fall back to the wavelet phase-lock framing.
- Caveat for a fair FLUX test: use a soft/argsoftmax multi-scale readout (DIFT-style), not hard argmax on a coarse grid, so the readout floor doesn't dominate.
