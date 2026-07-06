# Gap Matrix: Multi-View Editing Without Explicit Warp

| Direction | Existing evidence | What it solves | Known limitation | Project gap |
|---|---|---|---|---|
| Correspondence-guided attention | FLATTEN | Local temporal appearance consistency | Fails dramatic structure edits; depends on source flow | Rejected as primary direction; retain only as negative control |
| Attention control | RealCraft | Shape injection while preserving temporal context | Cross-attention maps can be inaccurate | Build cross-view semantic token/mask consensus without spatial warp |
| Shared structured noise | DNAEdit, MirrorDiffusion | Stable source reconstruction and editable initialization | Single-image; no shared target identity | Optimize one scene-level identity/noise code plus view-specific residuals |
| Native spatiotemporal model | DFVEdit | Joint latent evolution without explicit correspondence | Requires Video DiT; large layout changes still fail | Treat ordered views as a pseudo-video and test whether native attention handles viewpoint change |
| Inference-time particle search | Flow-model inference-time scaling | Escapes deterministic basin; reward-guided selection | Expensive and only as good as reward | Use late decoded multi-view identity/semantic reward, not early CLIP/FG proxy |
| Shared 3D representation | GaussCtrl, EditSplat | Consolidates all views into one editable scene | Requires 3DGS reconstruction/optimization; depends on 2D editor | Use VGGT-initialized Gaussian/point representation as the shared editable state, not a warp operator |

## Confirmed research gaps

1. No reviewed method combines training-free rectified-flow editing with a single scene-level identity variable shared across unordered views.
2. Video methods obtain consistency from native spatiotemporal priors, but their robustness to large-baseline unordered multi-view images is unverified.
3. Existing inference-time scaling optimizes per-sample rewards; a set-level reward for one coherent edited instance across views is missing.
4. Attention-control methods preserve or relax source features, but lack an explicit cross-view target-identity consensus signal.
5. 3DGS methods avoid hard image warping but require representation optimization; a lightweight VGGT-initialized shared feature/identity field remains open.

## Recommended ideation scope

Prioritize three warp-free families: (A) pseudo-video joint editing with a pretrained Video DiT, (B) scene-level shared structured noise/identity optimization with set-level reward, and (C) a shared 3D feature representation used as conditioning rather than pixel transport. Do not spend another round on optical-flow or projective-warp refinement.

---

# Gap Matrix v2 (2026-07-06) — Editor's Own Attention as Cross-View Correspondence

_Corpus: `.pipeline/literature/attn-corr-mv-edit` (28 PDFs OCR'd) + legacy bank (8). Threads surveyed: (1) emergent/implicit correspondence in generative & geometry models; (2) training-free multi-view/multi-image consistent editing via attention sharing; (3) inversion-free flow editing + frequency/wavelet velocity decomposition._

## Core question

> Has anyone used a **frozen editor's OWN attention/features** as the **cross-view correspondence field** to enforce **geometric (pose) consistency** in **training-free multi-view editing** — in a **single forward ODE, parameter-free, no external matcher, no backprop guidance, no per-scene optimization**?

**Answer: No — the intersection is empty. That is our gap.**

## Constraint axes

| # | Axis | Our requirement |
|---|------|-----------------|
| A | Training-free (frozen model) | required |
| B | Multi-view **pose** consistency (not just identity) | the open problem — grid gives identity, NOT source-pose |
| C | Correspondence = model's OWN attention (no external RoMa/DUSt3R/depth) | the theoretical novelty |
| D | Single forward pass, no guidance backprop, no per-scene optimization | "parameter-free" |
| E | Survives strong semantic reshaping (bear→lion; corr. points *change* appearance) | our regime |

## Prior art vs axes

| Method | A | B | C | D | E | Limitation vs us |
|---|:-:|:-:|:-:|:-:|:-:|---|
| **2511.22228** Correspondence Guidance | ✅ | ✅ | ❌ RoMa external | ❌ backprop loss | ❌ enforces corr. pts *similar* | **Closest prior art;** external matcher + gradient guidance; appearance-similarity loss forbids cross-species reshape |
| **2402.14792** Consolidating Attn (QNeRF) | ✅ | ✅ | ⚠️ own queries | ❌ per-edit NeRF + cameras | ❌ skeleton control | own features but needs cameras + optimization, not reshape |
| **2405.16823** Disentangled Self-Attn Injection | ✅ | ⚠️ | ⚠️ shared attn | ✅ | ❌ | reference-frame sharing → identity, not pose-lock |
| **2512.00677** Dynamic-eDiTor (4D MM-DiT) | ✅ | ✅ | ⚠️ attn-based | ✅ | ❌ | training-free DiT baseline; not correspondence-as-pose-lock |
| **2306.03881** DIFT | ✅ | — | ✅ proves corr in feats | ✅ | — | proves the ingredient, never applied to MV-editing pose-lock |
| **FLATTEN/RealCraft/FreeMask** | ✅ | ⚠️ temporal | ⚠️ flow/mask | ✅ | ❌ | video temporal; fail dramatic structure edits |
| **2510.25970** SplitFlow | ✅ | ❌ | ❌ | ✅ | ⚠️ | decomposes the *prompt* into sub-velocities; single-view |
| **2509.05342/2508.02363/2411.04746** RF editing | ✅ | ❌ | ❌ | ⚠️ | ⚠️ | single-view V_delta / inversion-free flow; no MV, no corr |
| **2606.06228** SAM-Flow | ✅ | ❌ | ❌ | ✅ | ⚠️ | masked edit localization; single-view |

## The empty cell (C ∧ D ∧ E under A,B)

- **C** touched only by DIFT (no editing) and QNeRF (¬D: cameras+optimization).
- **D** violated by the one training-free MV-editing-by-correspondence paper (2511.22228: RoMa + guidance backprop).
- **E** violated by *all* correspondence-guided methods — they assume corresponding points stay photometrically *similar*, which cross-species reshape breaks. **No one locks geometry while releasing appearance.**

## Positioning (gap → claim)

> Grid + FLUX global joint-attention already computes cross-view correspondence internally (the same mechanism behind emergent identity consistency). We read that correspondence *out of the frozen editor* and use it as a **pose-lock field** in a single forward ODE — projecting the editing velocity onto the geometry-consistent (transport) subspace while leaving appearance (modulation) and creation subspaces free. No external matcher (vs 2511.22228), no guidance backprop, no per-scene NeRF (vs 2402.14792), and — unlike every correspondence-similarity loss — it locks *geometry* while *permitting* cross-species appearance change.

**Fallback framing:** WaveLock J=5 (SOTA 0.9040) is a *frequency-domain* velocity decomposition, orthogonal to SplitFlow's *prompt-domain* decomposition and the V_delta line. Survey confirms it is novel but (per user) thinner in theory than the attention-correspondence claim.

## Verification tasks (gap → contribution)

- [ ] Fix `diagnose_correspondence.py` reshape bug; measure whether FLUX/VGGT own-attention correspondence beats VGGT explicit warp and approaches RoMa GT (EE/PCK) — empirical linchpin of axis C.
- [ ] Full read of `2511.22228 §3.2` + `2402.14792` QNeRF method to lock Related-Work differentiation.
- [ ] inno-deep-research supplemental pass: confirm no 2026 venue paper already reads FLUX joint-attention as a correspondence field.

## Excluded as off-topic (downloaded, off-axis)
1805.08841, 2303.09295, 2404.09692, 2407.17379, 2410.19288, 2502.02196, 2508.10716, 2605.19656, 2511.20646.
