# RoMa-Gated Warp Validation Plan

## Objective

Determine whether RoMa correspondence with certainty gating is reliable enough to replace VGGT projective flow in any load-bearing explicit-warp path. This experiment evaluates warping itself, not bear-to-lion generation, so denoiser basin and instance-identity failures cannot confound the result.

## Dataset

The nine fixed source views in `mv_edits_bear.yaml`, evaluated at 736x992. Use all eight forward adjacent pairs `(target, source) = (0,1)..(7,8)`. Existing cached RoMa fields may be reused only after validating pair metadata and resolution.

## Baselines and variants

1. **Identity/no transport**: source image compared directly with the target.
2. **VGGT**: current projective flow and current confidence/depth/cycle trust gate.
3. **RoMa-0.5**: RoMa sampling flow where certainty > 0.5.
4. **RoMa quality-gated**: RoMa-0.5 additionally rejected per pair when its overlap coverage or reconstruction improvement fails the pre-registered gate.

No diffusion edit is run in this round.

## Implementation

Add a diagnostic under `experiments/warp_validation/` that:

- loads or validates RoMa caches using the stored ordered pair and eval size;
- reconstructs each target from its adjacent source with both VGGT and RoMa;
- uses a common comparison region: valid image bounds intersected with VGGT trust and RoMa certainty > 0.5;
- reports per-pair coverage, RGB L1, PSNR, and edge-gradient L1;
- writes target/source/VGGT/RoMa/masks/residual panels plus a machine-readable JSON summary;
- implements a pair-level quality gate without changing the production editing path.

Run the existing warp unit tests first, then execute the diagnostic. Any implementation change requires tests for pair-direction validation, cache-resolution validation, common-mask construction, and gate behavior.

## Evaluation and success criteria

RoMa is accepted for a load-bearing warp path only if all conditions hold:

- common-region coverage is at least 10% for at least 6/8 adjacent pairs;
- RoMa RGB L1 improves over VGGT by at least 10% on at least 6/8 pairs;
- RoMa edge-gradient L1 improves over VGGT on at least 6/8 pairs;
- no accepted pair is worse than VGGT by more than 5% RGB L1;
- visual panels show reduced double edges/dragging on object structure, not merely a smaller mask.

If these criteria fail, RoMa remains an audit-only tool. If they pass, the next separately confirmed round may wire the quality-gated flow into explicit propagation and run one generation comparison.

## Outputs

- `experiments/warp_validation/` implementation
- `.pipeline/warp_validation/summary.json`
- `.pipeline/warp_validation/*.png`
- appended result and verdict in `.pipeline/memory/experiment_ledger.md`
