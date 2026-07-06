"""G0 (plan §3j) evaluation: cut a 3x3 grid edit into 9 crops, upsample to eval res,
and measure CLIP-Dir / FG-Mode / DINO-Inst / Lion-count (Ph/Edit-Ph skipped: floor-
dominated + resolution mismatch). Reuses the exact metric primitives from
evaluate_edits.py so numbers sit on the same scale as every other variant.

Scale anchor: the 9 source crops' DINO-Inst must land near the full-resolution source
value (0.8876); a mismatch means cross-resolution DINO-Inst is not comparable and the
table must say so.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
import yaml
from PIL import Image

from mvflow.evaluation import edit_masks, foreground_mode_consistency, image_batch
from evaluate_edits import clip_metrics, dino_instance_consistency, lion_count

GRID_W, GRID_H = 1488, 1104  # G0 canvas (FlowEdit preserves it)
# G1 gutter grid geometry (img px)
GUT_CELL_W, GUT_CELL_H, GUT = 496, 368, 16


def crops_from_grid(path, rows=3, cols=3):
    """Cut a plain grid PNG into rows*cols equal cells (G0). Seeds that re-tile to 4x4
    must be cropped 4x4 or the crops straddle tiles."""
    grid = Image.open(path).convert("RGB")
    cw, ch = grid.width // cols, grid.height // rows
    crops = []
    for i in range(rows * cols):
        r, c = i // cols, i % cols
        crops.append(grid.crop((c * cw, r * ch, c * cw + cw, r * ch + ch)))
    return crops


def crops_from_gutter_grid(path, rows=3, cols=3):
    """Cut the G1 gutter grid into cells, skipping the 16px frame+separators."""
    grid = Image.open(path).convert("RGB")
    crops = []
    for i in range(rows * cols):
        r, c = i // cols, i % cols
        x = GUT + c * (GUT_CELL_W + GUT)
        y = GUT + r * (GUT_CELL_H + GUT)
        crops.append(grid.crop((x, y, x + GUT_CELL_W, y + GUT_CELL_H)))
    return crops


def gutter_integrity(source_grid_path, edited_grid_path, rows=3, cols=3):
    """Mean L1 over gutter pixels (frame+separators) between edited and source grids.
    RePaint pins those to source, so this should be ~0 if the freeze held."""
    import numpy as np
    src = np.asarray(Image.open(source_grid_path).convert("RGB"), dtype=np.float32) / 255.0
    ed = np.asarray(Image.open(edited_grid_path).convert("RGB"), dtype=np.float32) / 255.0
    if src.shape != ed.shape:
        return None
    H, W, _ = src.shape
    # gutter = pixels not inside any cell box
    inside = np.zeros((H, W), dtype=bool)
    for i in range(rows * cols):
        r, c = i // cols, i % cols
        y = GUT + r * (GUT_CELL_H + GUT); x = GUT + c * (GUT_CELL_W + GUT)
        inside[y:y + GUT_CELL_H, x:x + GUT_CELL_W] = True
    gutter = ~inside
    return float(np.abs(src[gutter] - ed[gutter]).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_grid", default="G0_grid_source/grid_bear_3x3.png")
    parser.add_argument("--edited_grid", required=True, help="edited grid PNG (or its exp dir)")
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--eval_size", type=int, nargs=2, default=(736, 992))
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--dino_model", default="facebook/dinov2-base")
    parser.add_argument("--edit_threshold", type=float, default=0.08)
    parser.add_argument("--edit_dilation", type=int, default=15)
    parser.add_argument("--lion_prompt", default="a photo of a lion statue")
    parser.add_argument("--bear_prompt", default="a photo of a bear statue")
    parser.add_argument("--edit_rows", type=int, default=3, help="tile rows in the EDITED grid (seeds 20/30 re-tile to 4)")
    parser.add_argument("--edit_cols", type=int, default=3)
    parser.add_argument("--gutter", action="store_true", help="G1: gutter grid (crop cells past the 16px borders + report gutter integrity)")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    # resolve edited grid path (accept a dir)
    edited_path = args.edited_grid
    if Path(edited_path).is_dir():
        hits = sorted(glob.glob(str(Path(edited_path) / "**" / "tar_0" / "output_*.png"), recursive=True))
        if not hits:
            raise FileNotFoundError(f"no output_*.png under {edited_path}")
        edited_path = hits[0]
    print(f"edited grid: {edited_path}")

    dataset = yaml.load(open(args.dataset_yaml), Loader=yaml.FullLoader)[0]
    src_prompt = dataset["source_prompt"]
    tar_prompt = dataset["target_prompts"][0]

    if args.gutter:
        source_crops = crops_from_gutter_grid(args.source_grid, 3, 3)
        edited_crops = crops_from_gutter_grid(edited_path, args.edit_rows, args.edit_cols)
        gi = gutter_integrity(args.source_grid, edited_path)
        print(f"G1 gutter integrity (mean L1 over gutter px, edited vs source): "
              f"{gi if gi is None else round(gi, 5)} "
              f"{'(canvas mismatch)' if gi is None else ('LOCKED≈0' if gi is not None and gi < 0.02 else 'DRIFTED')}")
    else:
        source_crops = crops_from_grid(args.source_grid, 3, 3)
        edited_crops = crops_from_grid(edited_path, args.edit_rows, args.edit_cols)
    field_size = (int(args.eval_size[0]), int(args.eval_size[1]))
    print(f"source 3x3, edited {args.edit_rows}x{args.edit_cols} "
          f"({len(edited_crops)} tiles) upsampled to {field_size}; anchor DINO-Inst(source)≈0.8876")

    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    dino = AutoModel.from_pretrained(args.dino_model).to(device).eval()
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_model)

    source_batch = image_batch(source_crops, field_size, device)

    header = f"{'Variant':<40} {'CLIP-Dir':>8} {'FG-Mode':>7} {'DINO-Inst':>9} {'Lion/9':>7}"
    print(header)
    print("-" * len(header))

    def evaluate(name, edited_images, src_prompt_use=src_prompt, tar_prompt_use=tar_prompt):
        n = len(edited_images)
        edited_batch = image_batch(edited_images, field_size, device)
        if n == len(source_crops):
            masks = edit_masks(source_batch, edited_batch, threshold=args.edit_threshold, dilation=args.edit_dilation)
            clip_dir, mode = clip_metrics(
                clip, processor, source_crops, edited_images, masks.cpu(), src_prompt_use, tar_prompt_use, device
            )
            cd, fg = f"{clip_dir:>8.4f}", f"{mode:>7.4f}"
        else:
            # re-tiled edit: tile count != 9 source crops -> CLIP-Dir/FG-Mode unpaired.
            # Report DINO-Inst (whole-tile) + Lion-count only, which answer the instance
            # coherence + all-lions questions without source alignment.
            masks = torch.zeros(n, 1, field_size[0], field_size[1])
            cd, fg = f"{'--':>8}", f"{'--':>7}"
        dino_inst = dino_instance_consistency(dino, dino_processor, edited_images, masks.cpu(), device)
        lions, flags = lion_count(clip, processor, edited_images, device, args.bear_prompt, args.lion_prompt)
        print(f"{name[:40]:<40} {cd} {fg} {dino_inst:>9.4f} {lions:>4}/{n}")
        print("    per-tile lion: " + " ".join("L" if f else "b" for f in flags))
        return dino_inst

    # scale anchor: source crops (all-zero masks -> whole-image DINO patch mean, same as
    # the SOURCE row in evaluate_edits) should reproduce the full-res 0.8876.
    anchor = evaluate("SOURCE crops (scale anchor)", source_crops)
    print(f"    scale-anchor DINO-Inst(source crops)={anchor:.4f} vs full-res 0.8876; "
          f"{'COMPARABLE' if abs(anchor - 0.8876) < 0.02 else 'MISMATCH -> cross-resolution not comparable'}")
    evaluate("G0 grid edit (9 crops)", edited_crops)


if __name__ == "__main__":
    main()
