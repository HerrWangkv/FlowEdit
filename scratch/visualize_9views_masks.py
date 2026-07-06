"""Visualize the 9 views of the bear statue with their semantic editing masks (CLIPSeg).

Saves a 3x3 grid comparison of original images with masks overlaid, and a 3x3 grid of masks only.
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

# Reuse the exact largest_cc and dilate post-processing from the pipeline
def largest_cc(mask):
    V, _, H, W = mask.shape
    out = torch.zeros_like(mask)
    idx = (torch.arange(H * W, device=mask.device, dtype=torch.float32).reshape(1, 1, H, W) + 1)
    for v in range(V):
        m = (mask[v:v + 1] > 0.5).float()
        if m.sum() == 0:
            continue
        lab = idx * m
        for _ in range(H + W):
            new = F.max_pool2d(lab, 3, stride=1, padding=1) * m
            if torch.equal(new, lab):
                break
            lab = new
        vals, counts = lab[m > 0].unique(return_counts=True)
        top = vals[counts.argmax()]
        out[v:v + 1] = (lab == top).float()
    return out

def dilate(mask, k=15):
    if k <= 1:
        return mask
    return F.max_pool2d(mask, k, stride=1, padding=k // 2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--prompt", default="a stone statue on a pedestal")
    parser.add_argument("--sig_thr", type=float, default=0.4)
    parser.add_argument("--dilation", type=int, default=15)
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
    print(f"Loaded {num_views} views from {args.dataset_yaml}")

    # Get minimal dimensions cropped to multiples of 16
    w = min(img.width for img in source_images) - min(img.width for img in source_images) % 16
    h = min(img.height for img in source_images) - min(img.height for img in source_images) % 16
    source_images = [img.crop((0, 0, w, h)) for img in source_images]

    # 2. Run CLIPSeg to extract masks
    print(f"Loading CLIPSeg and segmenting prompt: '{args.prompt}'")
    model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
    proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")

    logits = []
    for im in source_images:
        inp = proc(text=[args.prompt], images=[im], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp).logits  # (352, 352)
        logits.append(out.reshape(1, 1, *out.shape[-2:]).float())

    prob = torch.sigmoid(torch.cat(logits, 0))  # (V,1,352,352)
    binary = (prob >= args.sig_thr).float()
    binary = largest_cc(binary)
    binary = F.interpolate(binary, size=(h, w), mode="nearest")
    masks_tensor = dilate(binary, args.dilation)  # (V,1,h,w)

    # 3. Create overlays
    print("Generating overlays and grids...")
    overlays = []
    masks_pils = []
    for i, img in enumerate(source_images):
        mask_np = masks_tensor[i, 0].cpu().numpy()  # (H,W)
        img_np = np.array(img)

        # Create red mask overlay (alpha=0.4)
        overlay_np = img_np.copy()
        mask_region = mask_np > 0.5
        overlay_np[mask_region] = (overlay_np[mask_region] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
        
        # Save as PIL
        overlays.append(Image.fromarray(overlay_np))
        masks_pils.append(Image.fromarray((mask_np * 255).astype(np.uint8)))

    # 4. Save 3x3 grids
    Path("outputs").mkdir(parents=True, exist_ok=True)
    
    grid_overlay = Image.new("RGB", (w * 3, h * 3))
    grid_mask = Image.new("L", (w * 3, h * 3))

    for i in range(num_views):
        r, c = i // 3, i % 3
        grid_overlay.paste(overlays[i], (c * w, r * h))
        grid_mask.paste(masks_pils[i], (c * w, r * h))

    overlay_out = Path("outputs") / "bear_9views_with_masks.png"
    mask_out = Path("outputs") / "bear_9views_masks_only.png"

    grid_overlay.save(overlay_out)
    grid_mask.save(mask_out)

    print(f"Saved overlay visualization to: {overlay_out}")
    print(f"Saved mask-only visualization to: {mask_out}")

if __name__ == "__main__":
    main()
