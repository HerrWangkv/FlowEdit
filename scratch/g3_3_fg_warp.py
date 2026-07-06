"""G3.3 Part 2: FG-restricted cross-view warp consistency (inference only, no generation).

Uses SOURCE VGGT geometry (statue is static on its pedestal -> source warp is valid for the
FG) to warp view n's FG into view m, then measures residual inside M = M_bear u M_lion via
(a) photometric L1 and (b) DINO patch cosine. Controls: source-on-source (noise floor) and
early-consensus outputs ("pose-correct, identity-inconsistent" reference). An orientation flip
makes the composite FG residual blow far past both controls.
"""
import glob, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from mvflow.geometry import estimate_vggt_geometry, warp_tensor
from run_g3_2_composite import clipseg_mask
from run_g2_refinement import dino_grids

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
cfg = yaml.safe_load(Path("MV_FLUX_g3_composite_exp.yaml").read_text())
data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
paths = data["input_imgs"]

# ---- image sets (all 992x736, pixel-aligned) ----
source = [Image.open(p).convert("RGB") for p in paths]
w = min(i.width for i in source) - min(i.width for i in source) % 16
h = min(i.height for i in source) - min(i.height for i in source) % 16
source = [i.crop((0, 0, w, h)) for i in source]

def load(glb):
    fs = sorted(glob.glob(glb))
    return [Image.open(f).convert("RGB").crop((0, 0, w, h)) for f in fs]

early = load("outputs/Canonical_B21_EarlyConsensus_MV_FlowEdit_FLUX/FLUX/src_bear_9view/tar_0/output_*view_*.png")
composite = load(".pipeline/g3_2_composite/composite_view_*.png")
h035 = load(".pipeline/g3_2_composite/harmonized_0.35_view_*.png")
h055 = load(".pipeline/g3_2_composite/harmonized_0.55_view_*.png")
for nm, s in [("early", early), ("composite", composite), ("h035", h035), ("h055", h055)]:
    assert len(s) == 9, (nm, len(s))

# ---- CLIPSeg union mask M (deterministic; same as the G3.2 run) ----
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
seg = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
seg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
up_g1 = None
m_bear = clipseg_mask(seg, seg_proc, source, "a stone statue on a pedestal", device)
# lion mask from the composite itself (its FG lion), to define the union region on the edited content
m_lion = clipseg_mask(seg, seg_proc, composite, "a stone lion statue", device)
M = ((m_bear + m_lion) > 0.5).float()  # (V,1,h,w)
del seg; torch.cuda.empty_cache()
print("union M area/view:", " ".join(f"{v:.3f}" for v in M.mean(dim=(1,2,3)).tolist()))

# ---- source VGGT geometry (built ONCE; reused for every set) ----
geom = estimate_vggt_geometry(source, device)

def to_t(imgs, size):
    arr = [torch.from_numpy(np.asarray(im.resize((size[1], size[0]), Image.BILINEAR), np.float32).copy())
           .permute(2, 0, 1) / 255.0 for im in imgs]
    return torch.stack(arr).to(device)

# adjacent directed edges along the camera arc
PHOTO = (h // 4, w // 4)                       # 184x248
GH, GW = (h - h % 14) // 14, (w - w % 14) // 14  # dino patch grid 52x70
edges_photo = geom.build_edges(PHOTO, device, edge_mode="adjacent")
edges_dino = geom.build_edges((GH, GW), device, edge_mode="adjacent")
M_photo = F.interpolate(M, size=PHOTO, mode="area").to(device)
M_dino = F.interpolate(M, size=(GH, GW), mode="area").to(device)

def photo_residual(imgs):
    x = to_t(imgs, PHOTO)
    num = den = 0.0
    per = []
    for e in edges_photo:
        warped = warp_tensor(x[e.source:e.source+1], e.flow)
        wmask = warp_tensor(M_photo[e.source:e.source+1], e.flow)
        region = torch.maximum(M_photo[e.target:e.target+1], wmask)
        weight = e.weight.to(device) * region
        r = (x[e.target:e.target+1] - warped).abs().mean(1, keepdim=True)
        num += float((weight * r).sum()); den += float(weight.sum())
        per.append(((e.target, e.source), float((weight * r).sum() / weight.sum().clamp_min(1e-6))))
    return num / max(den, 1e-6), per

def dino_residual(imgs, dino):
    feat = dino_grids(dino, imgs, (GH * 14, GW * 14), device).permute(0, 3, 1, 2)  # (V,C,GH,GW)
    num = den = 0.0
    per = []
    for e in edges_dino:
        fs = warp_tensor(feat[e.source:e.source+1], e.flow)
        fs = F.normalize(fs, dim=1)
        ft = F.normalize(feat[e.target:e.target+1], dim=1)
        cos = (ft * fs).sum(1, keepdim=True)  # (1,1,GH,GW)
        wmask = warp_tensor(M_dino[e.source:e.source+1], e.flow)
        region = torch.maximum(M_dino[e.target:e.target+1], wmask)
        weight = e.weight.to(device) * region
        num += float((weight * cos).sum()); den += float(weight.sum())
        per.append(((e.target, e.source), float((weight * cos).sum() / weight.sum().clamp_min(1e-6))))
    return num / max(den, 1e-6), per

from transformers import AutoModel
dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

sets = {"source_CONTROL_floor": source, "early_consensus_CONTROL_posecorrect": early,
        "composite": composite, "harmonized_0.35": h035, "harmonized_0.55": h055}
result = {"union_mask_area": [round(v, 4) for v in M.mean(dim=(1,2,3)).tolist()],
          "protocol": {"photo_field": list(PHOTO), "dino_grid": [GH, GW], "edges": "adjacent (16 directed)",
                       "L1": "lower=more consistent", "DINO_cos": "higher=more consistent"}}
for nm, imgs in sets.items():
    l1, l1_per = photo_residual(imgs)
    dc, dc_per = dino_residual(imgs, dino)
    result[nm] = {"photo_L1": round(l1, 4), "dino_cos": round(dc, 4),
                  "adjacent_L1_per_edge": {f"{t}<-{s}": round(v, 4) for (t, s), v in l1_per},
                  "adjacent_cos_per_edge": {f"{t}<-{s}": round(v, 4) for (t, s), v in dc_per}}
    print(f"{nm:42s} photo_L1={l1:.4f}  dino_cos={dc:.4f}")

Path(".pipeline/g3_2_composite").mkdir(parents=True, exist_ok=True)
Path(".pipeline/g3_2_composite/g3_3_fg_warp.json").write_text(json.dumps(result, indent=2) + "\n")
print("\nwrote .pipeline/g3_2_composite/g3_3_fg_warp.json")
