# Holdout Self-Validation Experiment Plan

## Objective
Test whether independent Monte Carlo validation can suppress unsupported multi-view corrections and reduce changes outside the intended bear-to-lion edit, without adding segmentation or target-feature models.

## Dataset
Nine fixed IN2N bear views from `mv_edits_bear.yaml`; target prompt is a stone lion statue in a park.

## Baseline
`MV_FLUX_semantic_temporal_exp.yaml`: four MC fields, temporal-prototype global selection, semantic-gated degree-normalized 72-edge WLS.

## Method
Split four independently sampled MC fields into two proposal fields and two held-out validator fields. Select the proposal with minimum low-frequency cosine disagreement against the held-out validator consensus. Construct a detached pixelwise validation confidence from proposal/validator cosine agreement and multiply only the low-frequency WLS residual by this confidence. Remove the edit-strength floor and temporal prototype from this ablation. This first implementation validates at the same FlowEdit state; latent look-ahead is deferred because it requires candidate-specific extra transformer evaluations and would confound the minimal test.

## Implementation
- Add holdout scoring/gating utilities and diagnostics in `mvflow/semantic_gate.py`.
- Integrate `method: holdout_validate` in `run_script.py`.
- Add `MV_FLUX_self_validate_exp.yaml`; do not modify the temporal baseline.
- Add unit tests for independent split, compatible/incompatible confidence, detach, zero fields, and residual gating.
- Document the method and same-state limitation in `docs/mv_flowedit_theory.md`.

## Evaluation
Run unit tests and a configuration smoke check, then run the full nine-view bear-to-lion experiment on GPU 1. Generate source 3x3 left / edit 3x3 right visualization. Compare visually with the temporal baseline, focusing on background, ground, lighting, statue pedestal/body, and lion morphology. Existing foreground metrics may be computed afterward but are not sufficient to measure preservation.

## Success criterion
Unintended background/scene changes are visibly reduced relative to the temporal baseline while retaining recognizable lion morphology in most views. This is an exploratory visual criterion because the repository lacks a validated edit-region preservation metric.
