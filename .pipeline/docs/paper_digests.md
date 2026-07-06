# Paper Digests: Warp-Free Multi-View Editing

## FLATTEN — arXiv:2310.05922
Uses RAFT trajectories to restrict temporal attention to corresponding patches. It improves style, color, and texture consistency, but its limitation explicitly states that dramatic structure editing fails. This is the closest negative control: better correspondence cannot create target geometry absent from the source.

## RealCraft — arXiv:2312.12635
Uses localized cross-attention swapping to inject the target concept and relaxes source spatiotemporal attention in feature-heavy edit regions. It supports shape-wise video edits without optical flow or structural guidance. Its key limitation is dependence on accurate cross-attention maps. The opportunity is to replace brittle word maps with multi-view-agreed semantic masks or token consensus.

## MirrorDiffusion — arXiv:2401.03221
Optimizes/redescribes prompts so latent codes and text remain aligned throughout inversion, reducing reconstruction displacement. It is single-image and does not establish cross-view identity. Its useful component is view-independent source-preserving initialization, not a consistency mechanism by itself.

## GaussCtrl — arXiv:2403.08733
Edits all rendered views jointly using depth-conditioned diffusion and reference-view self/cross-view attention, then updates one shared 3DGS. The shared 3D representation removes the need to copy pixels across views. It still uses source depth and selected reference views, and final prompt faithfulness is not guaranteed.

## EditSplat — arXiv:2412.11520
Uses Multi-view Fusion Guidance inside diffusion and Attention-Guided Trimming of the shared 3DGS. It treats inconsistent 2D edits as noisy supervision and consolidates them in one editable 3D representation. Its limitation is dependence on 2D diffusion quality and reprojection discrepancies; it also requires 3DGS optimization rather than pure image-batch inference.

## Inference-Time Scaling for Flow Models — arXiv:2503.19385
Converts deterministic flow sampling to an SDE, searches multiple particles, and reallocates compute with Rollover Budget Forcing. It is not an editing or multi-view method, but provides the missing exploration mechanism for escaping per-view basin commitment. A multi-view identity reward is required; the current project’s Stage-C failure used weak early rewards and independent image trajectories.

## DNAEdit — arXiv:2506.01430
Directly aligns Gaussian noise to a source image in rectified-flow models and uses Mobile Velocity Guidance to preserve unedited areas while allowing local changes. It avoids inversion drift and spatial correspondence. It remains single-image and cannot exceed the pretrained model prior; independent per-view noise alignment would still permit identity splits.

## DFVEdit — arXiv:2506.20967
Runs a pretrained Video DiT on a clean video latent and estimates a Conditional Delta Flow Vector for direct source-to-target refinement. Temporal consistency comes from the model’s native spatiotemporal latent and full attention, not external optical flow. Its limitations explicitly include loss of non-edited detail and failure on large layout changes, so pseudo-video multi-view use must be tested rather than assumed.
