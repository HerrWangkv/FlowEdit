"""G5 — Multi-view 3D Consensus Mask Filtering via VGGT.

Segments the 9 bear views with CLIPSeg, warps and aggregates them using VGGT Scene Geometry
to filter out dynamic/geometric inconsistencies, and saves the comparison montages.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from mvflow.geometry import estimate_vggt_geometry, warp_tensor
from scratch.visualize_9views_masks import largest_cc, dilate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--prompt", default="a stone statue on a pedestal")
    parser.add_argument("--sig_thr", type=float, default=0.4)
    parser.add_argument("--dilation", type=int, default=15)
    parser.add_argument("--consensus_thr", type=float, default=0.5, help="majority vote threshold")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load dataset views
    with open(args.dataset_yaml) as file:
        data = yaml.load(file, Loader=yaml.FullLoader)[0]
    paths = data["input_imgs"]
    source_images = [Image.open(p).convert("RGB") for p in paths]
    num_views = len(source_images)
    print(f"Loaded {num_views} views.")

    # Get cropped size (aligned to 16 for MVS/geometry warp)
    w = min(img.width for img in source_images) - min(img.width for img in source_images) % 16
    h = min(img.height for img in source_images) - min(img.height for img in source_images) % 16
    source_images = [img.crop((0, 0, w, h)) for img in source_images]

    # 2. Extract initial per-view masks using CLIPSeg
    print(f"Loading CLIPSeg and extracting masks for prompt: '{args.prompt}'")
    model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
    proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")

    logits = []
    for im in source_images:
        inp = proc(text=[args.prompt], images=[im], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp).logits
        logits.append(out.reshape(1, 1, *out.shape[-2:]).float())

    prob = torch.sigmoid(torch.cat(logits, 0))  # (V,1,352,352)
    binary = (prob >= args.sig_thr).float()
    binary = largest_cc(binary)
    binary = F.interpolate(binary, size=(h, w), mode="nearest")
    initial_masks = dilate(binary, args.dilation).to(device)  # (V,1,h,w)
    
    del model; torch.cuda.empty_cache()

    # 3. Estimate VGGT geometry
    print("Estimating VGGT geometry (depth, poses, confidence)...")
    geom = estimate_vggt_geometry(source_images, device)
    
    # Build edges for warping. Resolution matching mask: (h, w)
    print("Building warp edges across all pairs...")
    edges = geom.build_edges((h, w), device, edge_mode="all")

    # 4. Multi-view 3D Consensus Mask Filtering
    print("Running Multi-view 3D Consensus Mask Filtering...")
    consensus_masks = []
    for target in range(num_views):
        # Accumulators
        sum_weighted_masks = initial_masks[target:target+1].clone()
        sum_weights = torch.ones(1, 1, h, w, device=device)

        # Warp and aggregate from other views
        for edge in edges:
            if edge.target == target:
                src = edge.source
                flow = edge.flow.to(device)
                weight = edge.weight.to(device) # VGGT confidence/consistency weight
                
                # Warp source mask to target
                warped_mask = warp_tensor(initial_masks[src:src+1], flow)
                
                sum_weighted_masks += weight * warped_mask
                sum_weights += weight
        
        # Weighted probability map
        prob_map = sum_weighted_masks / sum_weights.clamp_min(1e-6)
        
        # Hard thresholding for majority consensus
        cons_mask = (prob_map >= args.consensus_thr).float()
        consensus_masks.append(cons_mask)

    consensus_masks = torch.cat(consensus_masks, dim=0) # (V,1,h,w)

    # 5. Statistics
    print("\n--- Statistics per View ---")
    header = f"{'View':<6} {'Initial Area':<14} {'Consensus Area':<16} {'IoU Alignment':<14}"
    print(header)
    print("-" * len(header))
    for v in range(num_views):
        init_area = float(initial_masks[v].mean())
        cons_area = float(consensus_masks[v].mean())
        
        # IoU between initial and consensus mask
        inter = (initial_masks[v] * consensus_masks[v]).sum()
        union = ((initial_masks[v] + consensus_masks[v]) > 0.5).float().sum()
        iou = float(inter / union.clamp_min(1.0))
        print(f"{v:<6} {init_area:>12.4f} {cons_area:>14.4f} {iou:>14.4f}")

    # 6. Save visualizations
    print("\nGenerating montages...")
    overlays_init = []
    overlays_cons = []
    
    for i, img in enumerate(source_images):
        img_np = np.array(img)
        
        # Overlay initial mask (Red, alpha=0.4)
        mask_init_np = initial_masks[i, 0].cpu().numpy()
        overlay_init = img_np.copy()
        overlay_init[mask_init_np > 0.5] = (overlay_init[mask_init_np > 0.5] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
        overlays_init.append(Image.fromarray(overlay_init))

        # Overlay consensus mask (Green, alpha=0.4)
        mask_cons_np = consensus_masks[i, 0].cpu().numpy()
        overlay_cons = img_np.copy()
        overlay_cons[mask_cons_np > 0.5] = (overlay_cons[mask_cons_np > 0.5] * 0.6 + np.array([0, 255, 0]) * 0.4).astype(np.uint8)
        overlays_cons.append(Image.fromarray(overlay_cons))

    # Paste into 3x3 grids
    grid_init = Image.new("RGB", (w * 3, h * 3))
    grid_cons = Image.new("RGB", (w * 3, h * 3))
    for i in range(num_views):
        r, c = i // 3, i % 3
        grid_init.paste(overlays_init[i], (c * w, r * h))
        grid_cons.paste(overlays_cons[i], (c * w, r * h))

    init_out = Path("outputs") / "bear_9views_initial_masks.png"
    cons_out = Path("outputs") / "bear_9views_consensus_masks.png"
    
    grid_init.save(init_out)
    grid_cons.save(cons_out)

    print(f"Saved initial masks montage to: {init_out}")
    print(f"Saved consensus masks (filtered) montage to: {cons_out}")

if __name__ == "__main__":
    main()
