"""Four-metric evaluation for multi-view edits: Ph, Edit-Ph, CLIP-Dir, FG ModeCons.

This driver is built entirely on the committed primitives in ``mvflow/evaluation.py``
(``edit_masks``, ``edit_region_ph_loss``, ``foreground_mode_consistency``) plus VGGT
source geometry and a CLIP backbone for the two semantic metrics.  It is run
identically on every experiment's output directory so numbers are comparable
across variants regardless of any (unrecorded) original evaluator.

Usage:
    python evaluate_edits.py --dataset_yaml mv_edits_bear.yaml \
        --exp_dirs outputs/Annealed_MV_FlowEdit_VGGT_FLUX \
                   outputs/Canonical_State_Consensus_MV_FlowEdit_FLUX
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
import yaml
from PIL import Image

from mvflow.evaluation import (
    edit_masks,
    edit_region_ph_loss,
    foreground_mode_consistency,
    image_batch,
)
from mvflow.geometry import estimate_vggt_geometry, warp_tensor


def global_ph_loss(source, edited, edges):
    """Weighted photometric disagreement over all edges with no region restriction."""
    numerator = edited.new_tensor(0.0)
    denominator = edited.new_tensor(0.0)
    for edge in edges:
        warped = warp_tensor(edited[edge.source : edge.source + 1], edge.flow)
        weight = edge.weight.to(edited.device, edited.dtype)
        residual = (edited[edge.target : edge.target + 1] - warped).abs().mean(1, keepdim=True)
        numerator += (weight * residual).sum()
        denominator += weight.sum()
    return float(numerator / denominator.clamp_min(1e-8))


def load_edited_views(exp_dir, num_views):
    tar = sorted(glob.glob(str(Path(exp_dir) / "**" / "tar_0"), recursive=True))
    if not tar:
        raise FileNotFoundError(f"no tar_0 directory under {exp_dir}")
    pngs = sorted(glob.glob(str(Path(tar[0]) / "output_*view*.png")))
    if len(pngs) != num_views:
        raise ValueError(f"{exp_dir}: found {len(pngs)} views, expected {num_views}")
    return [Image.open(p).convert("RGB") for p in pngs]


def clip_metrics(clip, processor, source_images, edited_images, masks, src_prompt, tar_prompt, device):
    """CLIP-Dir (directional similarity) and per-view foreground embeddings."""
    with torch.no_grad():
        text = processor(text=[src_prompt, tar_prompt], return_tensors="pt", padding=True).to(device)
        text_features = clip.get_text_features(**text)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
        text_direction = torch.nn.functional.normalize(text_features[1] - text_features[0], dim=-1)

        source_input = processor(images=source_images, return_tensors="pt").to(device)
        edited_input = processor(images=edited_images, return_tensors="pt").to(device)
        source_features = clip.get_image_features(**source_input)
        edited_features = clip.get_image_features(**edited_input)

        # Foreground: mask edited views to their per-view edit region before embedding.
        foreground = []
        for view, image in enumerate(edited_images):
            mask = masks[view, 0]
            array = torch.from_numpy(
                __import__("numpy").array(image, copy=True)
            ).float() / 255.0  # (H,W,3)
            resized_mask = torch.nn.functional.interpolate(
                mask[None, None], size=array.shape[:2], mode="nearest"
            )[0, 0]
            masked = (array * resized_mask[..., None]).clamp(0, 1)
            foreground.append(Image.fromarray((masked.numpy() * 255).astype("uint8")))
        foreground_input = processor(images=foreground, return_tensors="pt").to(device)
        foreground_features = clip.get_image_features(**foreground_input)

    image_direction = torch.nn.functional.normalize(edited_features - source_features, dim=-1)
    clip_dir = float((image_direction * text_direction[None]).sum(-1).mean())
    mode_consistency = foreground_mode_consistency(foreground_features)
    return clip_dir, mode_consistency


def dino_instance_consistency(dino, dino_processor, edited_images, masks, device):
    """Instance-level consistency: pairwise cosine of DINOv2 foreground patch means.

    Same pairwise-cosine protocol as FG-Mode, but a DINOv2 backbone (far more sensitive
    to instance detail than CLIP) aggregated over the *foreground patch tokens* (mask-
    weighted mean of patch tokens, CLS dropped) instead of a pooled CLS/image embedding.
    """
    embeddings = []
    with torch.no_grad():
        for view, image in enumerate(edited_images):
            inputs = dino_processor(images=image, return_tensors="pt").to(device)
            tokens = dino(**inputs).last_hidden_state[0, 1:]  # (N, D), drop CLS
            grid = int(round(tokens.shape[0] ** 0.5))
            mask = masks[view, 0]
            patch_mask = torch.nn.functional.interpolate(
                mask[None, None], size=(grid, grid), mode="area"
            ).reshape(-1).to(tokens.device, tokens.dtype)
            if float(patch_mask.sum()) < 1e-6:
                embeddings.append(tokens.mean(0))
            else:
                embeddings.append((tokens * patch_mask[:, None]).sum(0) / patch_mask.sum())
    return foreground_mode_consistency(torch.stack(embeddings))


def lion_count(clip, processor, edited_images, device, bear_prompt, lion_prompt):
    """Per-view CLIP zero-shot lion-vs-bear statue classification; returns (#lions, flags)."""
    with torch.no_grad():
        text = processor(text=[bear_prompt, lion_prompt], return_tensors="pt", padding=True).to(device)
        text_features = torch.nn.functional.normalize(clip.get_text_features(**text), dim=-1)
        image_input = processor(images=edited_images, return_tensors="pt").to(device)
        image_features = torch.nn.functional.normalize(clip.get_image_features(**image_input), dim=-1)
        logits = image_features @ text_features.T  # (V, 2): col 0 = bear, col 1 = lion
        is_lion = logits[:, 1] > logits[:, 0]
    return int(is_lion.sum()), [bool(v) for v in is_lion.tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--exp_dirs", nargs="+", required=True)
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--eval_size", type=int, nargs=2, default=(736, 992), help="H W for Ph geometry")
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--dino_model", default="facebook/dinov2-base")
    parser.add_argument("--edit_threshold", type=float, default=0.08)
    parser.add_argument("--edit_dilation", type=int, default=15)
    parser.add_argument("--include_source", action="store_true",
                        help="prepend a SOURCE row (sanity: Lion-count must be 0/9)")
    parser.add_argument("--lion_prompt", default="a photo of a lion statue")
    parser.add_argument("--bear_prompt", default="a photo of a bear statue")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    with open(args.dataset_yaml) as file:
        data = yaml.load(file, Loader=yaml.FullLoader)[0]
    source_images = [Image.open(p).convert("RGB") for p in data["input_imgs"]]
    num_views = len(source_images)
    src_prompt = data["source_prompt"]
    tar_prompt = data["target_prompts"][0]

    field_size = (int(args.eval_size[0]), int(args.eval_size[1]))
    print(f"Evaluating {num_views} views at field size {field_size}")

    geometry = estimate_vggt_geometry(source_images, device, image_size=518)
    edges = geometry.build_edges(field_size, device, edge_mode="all",
                                 cycle_threshold=2.0, depth_relative_tolerance=0.08)
    source_batch = image_batch(source_images, field_size, device)

    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    dino = AutoModel.from_pretrained(args.dino_model).to(device).eval()
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_model)

    header = (f"{'Variant':<48} {'Ph':>7} {'Edit-Ph':>7} {'CLIP-Dir':>8} {'FG-Mode':>7} "
              f"{'DINO-Inst':>9} {'Lion/9':>7}")
    print(header)
    print("-" * len(header))

    def evaluate(name, edited_images):
        edited_batch = image_batch(edited_images, field_size, device)
        masks = edit_masks(source_batch, edited_batch, threshold=args.edit_threshold, dilation=args.edit_dilation)
        ph = global_ph_loss(source_batch, edited_batch, edges)
        edit_ph = edit_region_ph_loss(source_batch, edited_batch, edges,
                                      threshold=args.edit_threshold, dilation=args.edit_dilation)
        clip_dir, mode = clip_metrics(
            clip, processor, source_images, edited_images, masks.cpu(), src_prompt, tar_prompt, device
        )
        dino_inst = dino_instance_consistency(dino, dino_processor, edited_images, masks.cpu(), device)
        lions, flags = lion_count(clip, processor, edited_images, device, args.bear_prompt, args.lion_prompt)
        print(f"{name[:48]:<48} {ph:>7.4f} {edit_ph:>7.4f} {clip_dir:>8.4f} {mode:>7.4f} "
              f"{dino_inst:>9.4f} {lions:>5}/9")
        print(f"    per-view lion: " + " ".join("L" if f else "b" for f in flags))

    if args.include_source:
        # Sanity: on the source images CLIP-Dir/Edit-Ph are degenerate (0) but Lion-count
        # must read 0/9 (all bears) or the metric implementation is broken.
        evaluate("SOURCE (sanity)", source_images)
    for exp_dir in args.exp_dirs:
        evaluate(Path(exp_dir).name, load_edited_views(exp_dir, num_views))


if __name__ == "__main__":
    main()
