"""G3.1 mask inspection (CPU, no FLUX): compute the pixel-aligned composite mask
M_src = edit_masks(source, early_consensus) and candidate G1-lion footprints, dump
overlays, print per-view areas + candidate IoUs. Decide the IoU method on evidence."""
import glob
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import yaml
from mvflow.evaluation import edit_masks
from evaluate_g0 import crops_from_gutter_grid

cfg = yaml.safe_load(Path("MV_FLUX_g3_composite_exp.yaml").read_text())
data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
image_paths = data["input_imgs"]

# source: native, cropped to multiple of 16 (match the driver exactly)
source = [Image.open(pp).convert("RGB") for pp in image_paths]
w = min(im.width for im in source) - min(im.width for im in source) % 16
h = min(im.height for im in source) - min(im.height for im in source) % 16
source = [im.crop((0, 0, w, h)) for im in source]
print(f"source {w}x{h}, {len(source)} views")

# early-consensus outputs (pixel-aligned to source, 992x736)
ec_files = sorted(glob.glob("outputs/Canonical_B21_EarlyConsensus_MV_FlowEdit_FLUX/"
                            "FLUX/src_bear_9view/tar_0/output_*view_*.png"))
early = [Image.open(f).convert("RGB").crop((0, 0, w, h)) for f in ec_files]
assert len(early) == 9, len(early)
print(f"early-consensus {early[0].size}, {len(early)} views")

# up(G1) cells
g1_crops = crops_from_gutter_grid(cfg["g1_image_path"])
up_g1 = [c.resize((w, h), Image.Resampling.BICUBIC) for c in g1_crops]


def to_t(imgs):
    return torch.stack([torch.from_numpy(np.asarray(im, np.float32).copy()).permute(2, 0, 1) / 255.0
                        for im in imgs])


src_t, early_t, g1_t = to_t(source), to_t(early), to_t(up_g1)
thr, dil = float(cfg["edit_threshold"]), int(cfg["edit_dilation"])

# --- composite mask (THE first sanity gate): source vs its own pixel-aligned lion edit ---
M_src = edit_masks(src_t, early_t, threshold=thr, dilation=dil)  # (V,1,H,W)
a_src = M_src.mean(dim=(1, 2, 3))
print("\n[M_src] edit_masks(source, early_consensus) area/view:",
      " ".join(f"{v:.3f}" for v in a_src.tolist()))
print(f"  median={a_src.median():.3f}  gate 0.15-0.45  in_range={[0.15 <= v <= 0.45 for v in a_src.tolist()]}")

# --- candidate G1-lion footprints for the IoU diagnostic ---
# candA: edit_masks(early_consensus, up(G1))  -- both lions, same park; diff = lion moved + bg
M_g1_A = edit_masks(early_t, g1_t, threshold=thr, dilation=dil)
# candB: edit_masks(source, up(G1))  -- the G3 saturated one, for reference
M_g1_B = edit_masks(src_t, g1_t, threshold=thr, dilation=dil)
a_A = M_g1_A.mean(dim=(1, 2, 3)); a_B = M_g1_B.mean(dim=(1, 2, 3))
print("\n[candA] edit_masks(early, up_g1) area/view:", " ".join(f"{v:.3f}" for v in a_A.tolist()))
print("[candB] edit_masks(source, up_g1) area/view:", " ".join(f"{v:.3f}" for v in a_B.tolist()))


def iou(a, b):
    a = (a > 0.5).float(); b = (b > 0.5).float()
    inter = (a * b).sum(dim=(1, 2, 3)); union = ((a + b) > 0.5).float().sum(dim=(1, 2, 3))
    return inter / union.clamp_min(1.0)


print("\n[IoU cand A vs M_src]:", " ".join(f"{v:.3f}" for v in iou(M_g1_A, M_src).tolist()),
      f" median={iou(M_g1_A, M_src).median():.3f}")

# characterize the raw photometric diff (source vs early-consensus): global or localized?
raw = (early_t - src_t).abs().mean(1, keepdim=True)  # (V,1,H,W) pre-threshold
print("\n[raw diff source vs early-consensus] mean per view:",
      " ".join(f"{v:.3f}" for v in raw.mean(dim=(1,2,3)).tolist()))
for thr_probe in [0.08, 0.15, 0.25, 0.40]:
    frac = (raw >= thr_probe).float().mean(dim=(1,2,3))
    print(f"  frac(diff>={thr_probe:.2f}): median={frac.median():.3f}  "
          f"per-view={' '.join(f'{v:.2f}' for v in frac.tolist())}")

# dump overlays for view 0,4,8: source | early | up_g1 | M_src | candA | rawdiff
Path("scratch/g3_1_masks").mkdir(parents=True, exist_ok=True)
for vi in [0, 4, 8]:
    tiles = []
    for t in [src_t[vi], early_t[vi], g1_t[vi]]:
        tiles.append((t.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    for m in [M_src[vi, 0], M_g1_A[vi, 0], raw[vi, 0].clamp(0, 1)]:
        tiles.append((m.numpy()[..., None].repeat(3, -1) * 255).astype(np.uint8))
    tiles = [np.asarray(Image.fromarray(x).resize((248, 184))) for x in tiles]
    Image.fromarray(np.concatenate(tiles, axis=1)).save(f"scratch/g3_1_masks/view_{vi}.png")
print("\nwrote overlays to scratch/g3_1_masks/ (src|early|g1|M_src|candA|rawdiff)")
