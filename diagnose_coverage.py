"""Coverage-split FG-Mode diagnostic for the Stage A canonical consensus failure.

Hypothesis under test: the FG-Mode shortfall of canonical consensus is caused by
the ~64% of pixels the single canonical view cannot see (they fall back to
independent FlowEdit), not by the covered-region consensus being too weak.

Method: rebuild the exact canonical trust gates (S_m > 0 for W_{m<-canon}) at
evaluation resolution, split each view's edit mask into FG∩covered and
FG∩uncovered, embed each region with CLIP separately, and compare pairwise
cosine consistency per group.  The symmetric/causal baselines are evaluated
under the *same* split as controls for masking artifacts: if the hypothesis is
right, canonical-covered ≈ baseline levels while canonical-uncovered is clearly
lower, and the baselines show no comparable covered/uncovered gap.

Views whose region occupies < --min_region_frac of the frame are excluded from
that group's embedding set (a near-empty crop embeds as a black frame, not a
region); per-group view counts are reported so exclusions are visible.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from mvflow.evaluation import edit_masks, foreground_mode_consistency, image_batch
from mvflow.geometry import estimate_vggt_geometry


def load_edited_views(exp_dir, num_views):
    tar = sorted(glob.glob(str(Path(exp_dir) / "**" / "tar_0"), recursive=True))
    if not tar:
        raise FileNotFoundError(f"no tar_0 directory under {exp_dir}")
    pngs = sorted(glob.glob(str(Path(tar[0]) / "output_*view*.png")))
    if len(pngs) != num_views:
        raise ValueError(f"{exp_dir}: found {len(pngs)} views, expected {num_views}")
    return [Image.open(p).convert("RGB") for p in pngs]


def masked_embeddings(clip, processor, images, region_masks, device, min_region_frac):
    """CLIP-embed each view restricted to its region mask; drop near-empty regions."""
    kept, fractions = [], []
    for view, image in enumerate(images):
        mask = region_masks[view, 0]
        fraction = float(mask.mean())
        fractions.append(fraction)
        if fraction < min_region_frac:
            continue
        array = torch.from_numpy(np.array(image, copy=True)).float() / 255.0
        resized = F.interpolate(mask[None, None], size=array.shape[:2], mode="nearest")[0, 0]
        masked = (array * resized[..., None]).clamp(0, 1)
        kept.append(Image.fromarray((masked.numpy() * 255).astype("uint8")))
    if len(kept) < 2:
        return None, len(kept), fractions
    with torch.no_grad():
        inputs = processor(images=kept, return_tensors="pt").to(device)
        features = clip.get_image_features(**inputs)
    return features, len(kept), fractions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--exp_dirs", nargs="+", required=True)
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--eval_size", type=int, nargs=2, default=(736, 992))
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--edit_threshold", type=float, default=0.08)
    parser.add_argument("--edit_dilation", type=int, default=15)
    parser.add_argument("--canon_view", type=int, default=2)
    parser.add_argument("--charts", default=None,
                        help="comma-separated chart view indices; builds the UNION gate "
                             "(Σ_c S_{m<-c} > 0). Overrides --canon_view when set.")
    parser.add_argument("--min_region_frac", type=float, default=0.005)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    with open(args.dataset_yaml) as file:
        data = yaml.load(file, Loader=yaml.FullLoader)[0]
    source_images = [Image.open(p).convert("RGB") for p in data["input_imgs"]]
    num_views = len(source_images)
    field_size = (int(args.eval_size[0]), int(args.eval_size[1]))

    # Exact canonical gates at eval resolution: same (m, canon) edges as
    # CanonicalStateProjector.from_geometry, same edge kwargs as the runs/eval.
    geometry = estimate_vggt_geometry(source_images, device, image_size=518)
    charts = ([int(v) for v in args.charts.split(",") if v.strip() != ""]
              if args.charts else [args.canon_view])
    # Union total trust T_m = Σ_c S_{m<-c}; gate = (T_m > 0). For a single chart this
    # is exactly the Stage A gate.
    total = torch.zeros((num_views, 1, *field_size), device=device)
    for canon in charts:
        pairs = [(m, canon) for m in range(num_views) if m != canon]
        edges = geometry.build_edges(field_size, device, edge_mode=pairs,
                                     cycle_threshold=2.0, depth_relative_tolerance=0.08)
        total[canon] += 1.0  # chart sees its own view with full trust
        for edge in edges:  # edge.target == m, edge.source == canon
            total[edge.target] += edge.weight[0]
    gates = (total > 0).float()
    coverage = [float(gates[m].mean()) for m in range(num_views)]
    print(f"charts={charts}  per-view coverage: "
          + " ".join(f"{c:.2f}" for c in coverage))

    source_batch = image_batch(source_images, field_size, device)

    from transformers import CLIPModel, CLIPProcessor

    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)

    header = (f"{'Variant':<48} {'FG-all':>7} {'FG-cov':>7} {'FG-unc':>7} "
              f"{'n_cov':>5} {'n_unc':>5} {'covFGfrac':>9}")
    print(header)
    print("-" * len(header))
    for exp_dir in args.exp_dirs:
        edited_images = load_edited_views(exp_dir, num_views)
        edited_batch = image_batch(edited_images, field_size, device)
        fg = edit_masks(source_batch, edited_batch,
                        threshold=args.edit_threshold, dilation=args.edit_dilation)
        covered = fg * gates
        uncovered = fg * (1.0 - gates)

        results = {}
        counts = {}
        for name, region in (("all", fg), ("cov", covered), ("unc", uncovered)):
            features, n, _ = masked_embeddings(
                clip, processor, edited_images, region.cpu(), device, args.min_region_frac
            )
            results[name] = foreground_mode_consistency(features) if features is not None else float("nan")
            counts[name] = n
        # Fraction of FG pixels that are covered (mean over views, excl. canon).
        fg_sum = fg.sum(dim=(1, 2, 3))
        cov_frac = (covered.sum(dim=(1, 2, 3)) / fg_sum.clamp_min(1)).cpu()
        keep = [m for m in range(num_views) if m not in charts]
        mean_cov_frac = float(cov_frac[keep].mean())

        print(f"{Path(exp_dir).name[:48]:<48} {results['all']:>7.4f} {results['cov']:>7.4f} "
              f"{results['unc']:>7.4f} {counts['cov']:>5} {counts['unc']:>5} {mean_cov_frac:>9.3f}")


if __name__ == "__main__":
    main()
