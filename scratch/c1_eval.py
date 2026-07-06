"""C1 evaluation (mv-flowedit docker): score ChordEdit outputs with the G3.3 instruments.

--mode a1 : Lion count (+ DINO-Inst, rot for context) for nstep1 & nstep2 -> pick working point.
--mode a2 : per-view DINO-nearest-to-G1 SELECTION over the 8 candidates, then the full
            "one coherent lion" certificate:
              orientation violations <=1 (visual, montage emitted) AND
              FG-warp photo L1 <= 0.08 AND DINO-Inst >= 0.845 AND Lion 9/9 AND
              dG1-anchor > +0.052 (vs source anchor). rot/spatial reported (bg ~ source).
Controls (reference rows): source floor + early-consensus (pose-correct/identity-inconsistent).
Outputs squished 512^2 -> resized to native 992x736 (recorded deviation).
"""
import argparse, glob, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from mvflow.geometry import estimate_vggt_geometry, warp_tensor
from evaluate_g0 import crops_from_gutter_grid
from run_g3_2_composite import clipseg_mask
from run_g2_refinement import dino_grids, spatial_preservation, camera_error
from evaluate_edits import lion_count, dino_instance_consistency
from evaluate_g2_identity import dino_embeddings
from experiments.g2_reward.camera import load_cameras

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
cfg = yaml.safe_load(Path("MV_FLUX_g3_composite_exp.yaml").read_text())
data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
paths = data["input_imgs"]
BEAR, LION = "a photo of a bear statue", "a photo of a lion statue"

source = [Image.open(p).convert("RGB") for p in paths]
w = min(i.width for i in source) - min(i.width for i in source) % 16
h = min(i.height for i in source) - min(i.height for i in source) % 16
source = [i.crop((0, 0, w, h)) for i in source]
up_g1 = [c.resize((w, h), Image.BICUBIC) for c in crops_from_gutter_grid(".pipeline/g1_seed10_edit.png")]

def load_dir(d):
    fs = sorted(glob.glob(f"{d}/view_*.png"), key=lambda p: int(p.split("view_")[1].split(".")[0]))
    return [Image.open(f).convert("RGB").resize((w, h), Image.BICUBIC) for f in fs]

def load_early():
    fs = sorted(glob.glob("outputs/Canonical_B21_EarlyConsensus_MV_FlowEdit_FLUX/FLUX/src_bear_9view/tar_0/output_*view_*.png"))
    return [Image.open(f).convert("RGB").crop((0, 0, w, h)) for f in fs]

# ---- models ----
from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor, CLIPSegProcessor, CLIPSegForImageSegmentation
dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

def to_t(imgs, size):
    a = [torch.from_numpy(np.asarray(im.resize((size[1], size[0]), Image.BILINEAR), np.float32).copy())
         .permute(2, 0, 1) / 255.0 for im in imgs]
    return torch.stack(a).to(device)

# source anchor + geometry, built once
src_g1a = float((dino_embeddings(dino, dino_proc, source, device) * dino_embeddings(dino, dino_proc, up_g1, device)).sum(-1).mean())
gt_c2ws = load_cameras(cfg["transforms"], paths, out_size=None)[1].to(device)
reward_size = (h - h % 14, w - w % 14)

def basic(ims):
    lc, flags = lion_count(clip, clip_proc, ims, device, BEAR, LION)
    di = float(dino_instance_consistency(dino, dino_proc, ims, torch.zeros(len(ims), 1, 16, 16), device))
    emb = dino_embeddings(dino, dino_proc, ims, device)
    g1a = float((emb * dino_embeddings(dino, dino_proc, up_g1, device)).sum(-1).mean())
    return {"lion": lc, "lion_flags": flags, "dino_inst": round(di, 4),
            "g1_anchor": round(g1a, 4), "dG1_anchor": round(g1a - src_g1a, 4)}

def cam_sp(ims, src_feat):
    cam = camera_error(ims, device, gt_c2ws)
    feat = dino_grids(dino, ims, reward_size, device)
    return {"rot": round(cam["rotation_rad"], 4), "dist": round(cam["distance_rel"], 4),
            "spatial": round(float(spatial_preservation(src_feat, feat)), 4)}

# ---- FG-warp instrument (source geometry built ONCE; M = M_bear u M_lion) ----
_PHOTO = (h // 4, w // 4)
_geom = None
_edges = None
def _ensure_geom():
    global _geom, _edges
    if _edges is None:
        _geom = estimate_vggt_geometry(source, device)
        _edges = _geom.build_edges(_PHOTO, device, edge_mode="adjacent")
    return _edges

def fg_warp(imgs, M):
    edges = _ensure_geom()
    PHOTO = _PHOTO
    Mp = F.interpolate(M, size=PHOTO, mode="area").to(device)
    x = to_t(imgs, PHOTO)
    num = den = 0.0
    for e in edges:
        warped = warp_tensor(x[e.source:e.source+1], e.flow)
        wm = warp_tensor(Mp[e.source:e.source+1], e.flow)
        region = torch.maximum(Mp[e.target:e.target+1], wm)
        weight = e.weight.to(device) * region
        r = (x[e.target:e.target+1] - warped).abs().mean(1, keepdim=True)
        num += float((weight * r).sum()); den += float(weight.sum())
    return num / max(den, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["a1", "a2"], required=True)
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    src_feat = dino_grids(dino, source, reward_size, device)
    print(f"[ctx] source g1_anchor baseline = {src_g1a:.4f}; eval size {w}x{h}")

    if args.mode == "a1":
        out = {"src_g1_anchor": round(src_g1a, 4)}
        for n in (1, 2):
            ims = load_dir(f"{args.dir}/nstep{n}")
            b = basic(ims); c = cam_sp(ims, src_feat)
            out[f"nstep{n}"] = {**b, **c}
            print(f"n_steps={n}: Lion {b['lion']}/9  DINO-Inst {b['dino_inst']}  dG1 {b['dG1_anchor']:+.4f}  rot {c['rot']}  spatial {c['spatial']}")
        Path(".pipeline/c1").mkdir(parents=True, exist_ok=True)
        Path(".pipeline/c1/a1_eval.json").write_text(json.dumps(out, indent=2) + "\n")
        return

    # ---- A2: DINO-nearest-to-G1 per-view selection over candidates ----
    cand_dirs = sorted(glob.glob(f"{args.dir}/cand*"), key=lambda p: int(p.split("cand")[1]))
    cands = [load_dir(d) for d in cand_dirs]          # [K][9]
    K = len(cands)
    g1_emb = dino_embeddings(dino, dino_proc, up_g1, device)   # (9,D)
    cand_emb = [dino_embeddings(dino, dino_proc, c, device) for c in cands]  # [K](9,D)
    sel_idx, selected = [], []
    for m in range(9):
        cos = torch.stack([cand_emb[k][m] for k in range(K)]) @ g1_emb[m]   # (K,)
        k = int(cos.argmax()); sel_idx.append(k); selected.append(cands[k][m])
    print(f"[A2] per-view selected candidate idx: {sel_idx}")

    seldir = Path(".pipeline/c1/a2_selected"); seldir.mkdir(parents=True, exist_ok=True)
    for m, im in enumerate(selected):
        im.save(seldir / f"view_{m}.png")

    # FG mask on source (bear) u selected output (lion)
    seg = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
    seg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    m_bear = clipseg_mask(seg, seg_proc, source, "a stone statue on a pedestal", device)
    m_lion = clipseg_mask(seg, seg_proc, selected, "a stone lion statue", device)
    M = ((m_bear + m_lion) > 0.5).float()
    del seg; torch.cuda.empty_cache()

    sel = {**basic(selected), **cam_sp(selected, src_feat)}
    sel["fg_warp_L1"] = round(fg_warp(selected, M), 4)
    early = load_early()
    ctrl = {"source_floor_L1": round(fg_warp(source, M), 4),
            "early_consensus_L1": round(fg_warp(early, M), 4)}

    # A2 - A1 attribution: A1 at the same working point (single CRN noise) = cand0
    a1_ref = {**basic(cands[0]), "fg_warp_L1": round(fg_warp(cands[0], M), 4)}

    GATE = {"orientation_violations": "<=1 (visual, see montage)", "fg_warp_L1": 0.08,
            "dino_inst": 0.845, "lion_frac": 1.0, "dG1": 0.052}
    cert = {"fg_warp_L1_pass": sel["fg_warp_L1"] <= 0.08,
            "dino_inst_pass": sel["dino_inst"] >= 0.845,
            "lion_pass": sel["lion"] >= 9,
            "dG1_pass": sel["dG1_anchor"] > 0.052}
    out = {"src_g1_anchor": round(src_g1a, 4), "selected_candidate_idx": sel_idx,
           "gate": GATE, "selected_certificate": sel, "certificate_bool_pre_orientation": cert,
           "A1_ref_cand0": a1_ref, "A2_minus_A1_dino_inst": round(sel["dino_inst"] - a1_ref["dino_inst"], 4),
           "A2_minus_A1_fg_warp_L1": round(sel["fg_warp_L1"] - a1_ref["fg_warp_L1"], 4),
           "controls": ctrl, "mask_area": [round(v, 4) for v in M.mean(dim=(1,2,3)).tolist()]}
    Path(".pipeline/c1/a2_eval.json").write_text(json.dumps(out, indent=2) + "\n")

    # orientation montage: source | selected
    cw, ch = 380, 282
    canvas = Image.new("RGB", (2 * cw, 9 * ch + 20), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(canvas)
    for m in range(9):
        canvas.paste(source[m].resize((cw, ch - 18)), (0, m * ch + 20))
        canvas.paste(selected[m].resize((cw, ch - 18)), (cw, m * ch + 20))
        d.text((4, m * ch + 4), f"v{m} SRC", fill="red")
        d.text((cw + 4, m * ch + 4), f"v{m} C1-A2", fill="red")
    canvas.save(".pipeline/c1/a2_orient_montage.png")
    canvas.crop((0, 0, 2 * cw, 5 * ch + 20)).save(".pipeline/c1/a2_orient_top.png")
    canvas.crop((0, 5 * ch + 20, 2 * cw, 9 * ch + 20)).save(".pipeline/c1/a2_orient_bot.png")

    print(json.dumps(out, indent=2))
    print("\ncertificate (pre-orientation):", cert, "| controls:", ctrl)


if __name__ == "__main__":
    main()
