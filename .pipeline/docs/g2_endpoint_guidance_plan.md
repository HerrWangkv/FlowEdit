# G2 Plan — Full-Resolution Per-View Refinement with Per-Step Endpoint Guidance

## Objective
Lift G1's seed-stable shared lion identity from the 3×3 grid to the original per-view resolution while preserving each source camera viewpoint and object pose. Use frozen single-view FlowEdit only. No model training, multi-view diffusion, hard warp, or grid-space final output.

## Inputs
- Source views: the nine paths in `mv_edits_bear.yaml`.
- G1 identity references: the corresponding nine crops from the best valid gutter-locked G1 grid.
- Ground-truth cameras: `mv_data/in2n/bear/transforms.json`; intrinsics and camera-to-world matrices must be matched by frame filename and adjusted for every resize/crop.
- Frozen editor: current FLUX FlowEdit path.

## Core method
At each active FlowEdit step, form the per-view clean endpoint predictions `X1_FE`. Apply one bounded proximal reward step:

```
X1_guided = argmin_X 0.5 ||X - X1_FE||^2 - lambda_t R(X)
```

and convert the endpoint correction back to the step velocity/state update. Reward computation uses low-resolution decoded endpoints; the edited latent and final decode remain at original per-view resolution.

## Reward terms
1. **Target gate**: per-view lion-vs-bear margin / CLIP direction. Consistency rewards are disabled for views that have not crossed the target gate.
2. **G1 identity**: DINO instance agreement to the G1 reference set, evaluated only after the target gate.
3. **GT-camera reward**: relative camera rotation and translation-direction predicted from edited endpoints should match the source GT camera graph.
4. **Epipolar soft-feature reward**: frozen DINO/VAE features should find high-similarity matches inside GT-camera epipolar bands. This is a soft set-to-line constraint, not one-to-one transport.
5. **Per-view pose/layout reward**: preserve source object centroid, scale, principal axis, and pedestal relation using frozen segmentation/dense features; G2.0 must choose a robust measurable implementation.
6. **Background preservation**: penalize changes outside the source/edit foreground mask.
7. **Degeneracy defense**: penalize identical-view collapse and camera-order violations.

**G2.0 evidence update:** GT-camera signature and same-view spatial preservation are the primary G2.1 rewards. Epipolar soft-feature consistency is auxiliary only because G1 achieved a high epipolar score despite severe camera drift.

## Resolution strategy
- Run FlowEdit at each source image's native/cropped resolution.
- Decode endpoints only at a fixed reward resolution (initially 368×496 or lower).
- Extract reward features at their native backbone resolution.
- Backpropagate reward to the full-resolution latent endpoint.
- Never upscale a G1 tile as the final result.

## Tasks

### G2.0 — Reward separability and camera audit
- Parse and validate GT intrinsics/extrinsics for the selected nine filenames.
- Implement resize/crop-aware intrinsic adjustment and fundamental matrices.
- Assemble positives: source set and valid G1 set.
- Assemble negatives: shuffled camera labels, synthetic crop/scale/rotation drift, known G0/G1 pose-drift examples, and independent edits.
- Test each reward term independently.
- Gate: camera/epipolar and pose rewards must rank correct sets above at least 90% of controlled negatives; target-gated identity must not prefer nine source bears.
- No diffusion rerun in this task.

### G2.1 — Camera/pose endpoint guidance probe
- Expose per-step clean endpoints from FlowEdit.
- Add one differentiable proximal step using only GT-camera, epipolar, pose/layout, and background rewards.
- Run a reduced-step/low-resolution probe.
- Gate: measurable camera/pose improvement without reducing Lion-count or CLIP direction relative to unguided per-view FlowEdit.

### G2.2 — Identity-preserving full-resolution refinement
- Add target-gated G1 identity reward.
- Run all nine views at original resolution.
- Compare against unguided per-view FlowEdit, G1 crops, and frozen early-consensus.
- Gate: Lion-count 9/9, DINO-Inst ≥0.845, and camera/pose metrics inside the source-calibrated tolerance band.

### G2.3 — Ablation and robustness
- Seeds {10,20,30}.
- Ablate camera, epipolar, pose, identity, and background terms.
- Report output sharpness/native resolution, runtime, reward-gradient norms, and failure cases.
- Stop if G2.0 fails; do not tune a non-separable reward.

## Engineering constraints
- New modules/configs only; do not alter frozen experiment YAMLs.
- `lambda_t=0` must recover stock FlowEdit exactly.
- Reward gradients must be clipped/normalized and logged per term.
- Cache camera matrices and static source features.
- Unit tests: camera convention, resize/crop intrinsics, epipolar incidence, zero-guidance identity, target-gate anti-bear collapse, and endpoint-to-velocity conversion.

## Success criteria
- Native per-view output resolution, not tile upsampling.
- Lion-count 9/9.
- DINO-Inst ≥0.845.
- Relative camera error no worse than the source VGGT-to-GT calibration band.
- Object centroid/scale/principal-axis drift materially below G1 and unguided full-resolution baselines.
- Background preservation no worse than G1.
