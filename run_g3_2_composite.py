"""G3.2 composite-&-harmonize (Stage 2, non-guidance route) — CLIPSeg semantic mask.

Identical to G3/G3.1 EXCEPT the foreground mask source: instead of the photometric-diff
`edit_masks` (which saturates on a whole-frame generative edit, G3.1), the foreground is a
CLIPSeg semantic segmentation, per Conductor ruling option (a):

  M_bear = CLIPSeg(source,  "a stone statue on a pedestal")  | sigmoid>=0.4, largest CC, dilate 15
  M_lion = CLIPSeg(up(G1),  "a stone lion statue")           | same post-processing
  M      = M_bear ∪ M_lion
  composite C = source*(1-M) + up(G1)*M

Everything downstream is unchanged from G3: two pre-registered strength arms {0.35, 0.55},
background (1-M) RePaint-pinned bit-exact to source every step, same pre-registered gate.
Pre-registered post-proc params (NO threshold sweep): sigmoid 0.4, largest connected component,
dilation 15. Sanity gate: per-view M area in 0.15-0.45. Semantic IoU(M_bear, M_lion) diagnostic.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from diffusers import FluxPipeline

from FlowEdit_utils import calc_v_flux, calculate_shift, retrieve_timesteps
from evaluate_g0 import crops_from_gutter_grid
from experiments.g2_reward.camera import load_cameras
from evaluate_edits import lion_count, dino_instance_consistency
from evaluate_g2_identity import dino_embeddings
from run_g2_refinement import dino_grids, spatial_preservation, epipolar_set_score, camera_error
from run_g3_composite import to_tensor, to_pil, repaint_pin, encode, decode, harmonize, save_grid


# ----- pure mask post-processing (unit-tested) --------------------------------------
def largest_cc(mask):
    """Keep only the largest 8-connected component per view.
    mask: (V,1,H,W) float in {0,1} -> same shape/dtype. Empty views stay empty."""
    V, _, H, W = mask.shape
    out = torch.zeros_like(mask)
    idx = (torch.arange(H * W, device=mask.device, dtype=torch.float32).reshape(1, 1, H, W) + 1)
    for v in range(V):
        m = (mask[v:v + 1] > 0.5).float()
        if m.sum() == 0:
            continue
        lab = idx * m
        for _ in range(H + W):  # 8-conn propagation reaches +1px/iter; early-breaks at convergence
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
    if k % 2 == 0:
        raise ValueError("dilation kernel must be odd")
    return F.max_pool2d(mask, k, stride=1, padding=k // 2)


def compose(src_t, g1_t, mask):
    """C = source*(1-M) + up(G1)*M."""
    return src_t * (1 - mask) + g1_t * mask


def mask_iou(a, b):
    """Per-view IoU of two binary masks (V,1,H,W) -> (V,) tensor."""
    a = (a > 0.5).float(); b = (b > 0.5).float()
    inter = (a * b).sum(dim=(1, 2, 3))
    union = ((a + b) > 0.5).float().sum(dim=(1, 2, 3))
    return inter / union.clamp_min(1.0)


# ----- CLIPSeg semantic mask --------------------------------------------------------
def clipseg_mask(model, proc, imgs, prompt, device, sig_thr=0.4, dilation=15):
    """Semantic FG mask for each image: CLIPSeg(prompt) -> sigmoid>=thr -> largest CC -> dilate.
    Returns (V,1,H,W) float at each image's native (H,W)."""
    w, h = imgs[0].size
    logits = []
    for im in imgs:
        inp = proc(text=[prompt], images=[im], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp).logits  # (H_c, W_c) at CLIPSeg resolution (352)
        logits.append(out.reshape(1, 1, *out.shape[-2:]).float())
    prob = torch.sigmoid(torch.cat(logits, 0))  # (V,1,Hc,Wc)
    binary = (prob >= sig_thr).float()
    binary = largest_cc(binary)                                    # at CLIPSeg res (compact)
    binary = F.interpolate(binary, size=(h, w), mode="nearest")    # up to native
    return dilate(binary, dilation)


def build_composite_clipseg(source_imgs, g1_path, model, proc, device, sig_thr=0.4, dilation=15):
    """Return composite PIL, M, M_bear, M_lion (V,1,H,W), and (frac, frac_bear, frac_lion) lists."""
    w, h = source_imgs[0].size
    up_g1 = [c.resize((w, h), Image.Resampling.BICUBIC) for c in crops_from_gutter_grid(g1_path)]
    src_t = to_tensor(source_imgs, device)
    g1_t = to_tensor(up_g1, device)
    m_bear = clipseg_mask(model, proc, source_imgs, "a stone statue on a pedestal", device, sig_thr, dilation)
    m_lion = clipseg_mask(model, proc, up_g1, "a stone lion statue", device, sig_thr, dilation)
    M = ((m_bear + m_lion) > 0.5).float()
    composite = compose(src_t, g1_t, M)
    fr = lambda m: m.mean(dim=(1, 2, 3)).tolist()
    return to_pil(composite), M, m_bear, m_lion, up_g1, fr(M), fr(m_bear), fr(m_lion)


def dump_overlays(source, up_g1, composite, M, m_bear, m_lion, out_dir, views=(0, 4, 8)):
    out_dir.mkdir(parents=True, exist_ok=True)
    src_t = to_tensor(source, torch.device("cpu"))
    g1_t = to_tensor(up_g1, torch.device("cpu"))
    comp_t = to_tensor(composite, torch.device("cpu"))
    for vi in views:
        tiles = []
        for t in [src_t[vi], g1_t[vi], comp_t[vi]]:
            tiles.append((t.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        for m in [m_bear[vi, 0].cpu(), m_lion[vi, 0].cpu(), M[vi, 0].cpu()]:
            tiles.append((m.numpy()[..., None].repeat(3, -1) * 255).astype(np.uint8))
        tiles = [np.asarray(Image.fromarray(x).resize((248, 184))) for x in tiles]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out_dir / f"overlay_view_{vi}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="MV_FLUX_g3_composite_exp.yaml")
    p.add_argument("--device_number", type=int, default=0)
    p.add_argument("--out", default=".pipeline/g3_2_composite")
    p.add_argument("--mask_only", action="store_true", help="stop after masks + sanity + IoU gates")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
    image_paths = data["input_imgs"]
    tar_prompt = data["target_prompts"][0]

    source = [Image.open(pp).convert("RGB") for pp in image_paths]
    w = min(im.width for im in source) - min(im.width for im in source) % 16
    h = min(im.height for im in source) - min(im.height for im in source) % 16
    source = [im.crop((0, 0, w, h)) for im in source]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"G3.2 CLIPSeg composite: {w}x{h}, {len(source)} views, strengths {cfg['strengths']}")

    # ---- CLIPSeg masks (cheap; runs before any FLUX load) ----
    from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
    seg = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
    seg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    composite_imgs, M, m_bear, m_lion, up_g1, fr, fr_b, fr_l = build_composite_clipseg(
        source, cfg["g1_image_path"], seg, seg_proc, device)
    del seg; torch.cuda.empty_cache()

    iou = mask_iou(m_bear, m_lion)
    iou_med = float(iou.median())
    print("M      area/view: " + " ".join(f"{v:.3f}" for v in fr))
    print("M_bear area/view: " + " ".join(f"{v:.3f}" for v in fr_b))
    print("M_lion area/view: " + " ".join(f"{v:.3f}" for v in fr_l))
    print("IoU(bear,lion)/view: " + " ".join(f"{v:.3f}" for v in iou.tolist()) + f"  median={iou_med:.3f}")
    dump_overlays(source, up_g1, composite_imgs, M, m_bear, m_lion, out)

    # Conductor ruling (option i): the COMPONENT masks keep the 0.15-0.45 mechanism gate;
    # the UNION area is downgraded to a diagnostic; geometric admission is governed by IoU alone.
    bear_ok = [0.15 <= v <= 0.45 for v in fr_b]
    lion_ok = [0.15 <= v <= 0.45 for v in fr_l]
    union_in_range = [0.15 <= v <= 0.45 for v in fr]  # diagnostic only now
    gate = {"mask_area_union_DIAGNOSTIC": [round(v, 4) for v in fr],
            "union_in_range_diagnostic": union_in_range,
            "mask_area_bear": [round(v, 4) for v in fr_b], "bear_in_range": bear_ok,
            "mask_area_lion": [round(v, 4) for v in fr_l], "lion_in_range": lion_ok,
            "iou": [round(v, 4) for v in iou.tolist()], "iou_median": round(iou_med, 4)}
    (out / "mask_summary.json").write_text(json.dumps(gate, indent=2) + "\n")

    if not (all(bear_ok) and all(lion_ok)):
        bad = [i for i, ok in enumerate(bear_ok) if not ok] + [i for i, ok in enumerate(lion_ok) if not ok]
        print(f"\n[STOP] component-mask MECHANISM gate FAILED (M_bear/M_lion out of 0.15-0.45) "
              f"on views {sorted(set(bad))}. No arms run (INVALID = mechanism).")
        return
    if iou_med < 0.3:
        print(f"\n[STOP] IoU median {iou_med:.3f} < 0.3 -> composite geometrically infeasible "
              f"(G1 camera drift; bear/lion do not overlap) = valid geometric FAIL. No arms run.")
        return
    band = "0.30-0.50 (run + non-overlap note)" if iou_med < 0.5 else ">=0.50 (composite valid)"
    print(f"\n[GATES PASS] component masks in range; IoU median {iou_med:.3f} band {band}. "
          f"(union area is a diagnostic; overflow views {[i for i, ok in enumerate(union_in_range) if not ok]}.) "
          f"Proceeding to arms.")
    if args.mask_only:
        print("[mask_only] stopping before FLUX.")
        return

    # ---- FLUX harmonization (only reached if both gates pass) ----
    for vi, im in enumerate(composite_imgs):
        im.save(out / f"composite_view_{vi:02d}.png")
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    scheduler = pipe.scheduler
    z0_src = encode(pipe, source, device)
    z0_comp = encode(pipe, composite_imgs, device)
    arms = {}
    for s in cfg["strengths"]:
        print(f"\n=== HARMONIZE strength={s} ===")
        t0 = time.time()
        lat = harmonize(pipe, scheduler, z0_comp, z0_src, M, tar_prompt, float(s),
                        int(cfg["T_steps"]), float(cfg["tar_guidance_scale"]), int(cfg["seed"]), device)
        arms[f"harmonized_{s}"] = {"images": decode(pipe, lat), "runtime": time.time() - t0}

    print("\n=== EVAL ===")
    del pipe; torch.cuda.empty_cache()
    from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    gt_c2ws = load_cameras(cfg["transforms"], image_paths, out_size=None)[1].to(device)
    reward_h, reward_w = h - h % 14, w - w % 14
    reward_size = (reward_h, reward_w)
    Ks = load_cameras(cfg["transforms"], image_paths, out_size=reward_size)[0].to(device)
    g1_emb = dino_embeddings(dino, dino_proc, up_g1, device)

    sets = {"source": source, "composite": composite_imgs}
    for k, v in arms.items():
        sets[k] = v["images"]
    feats = {name: dino_grids(dino, ims, reward_size, device) for name, ims in sets.items()}
    src_feat = feats["source"]
    sl, sf = lion_count(clip, clip_proc, source, device, "a photo of a bear statue", "a photo of a lion statue")
    print(f"[SANITY] source lion_count = {sl}/9 (expect 0/9); flags={sf}")

    # IoU-based view groups (required report): healthy = IoU>=0.5; weak = the union-overflow views 5,6,7.
    iou_list = iou.tolist()
    healthy_idx = [i for i, v in enumerate(iou_list) if v >= 0.5]
    weak_idx = [5, 6, 7]
    GATE = {"dino_inst": 0.80, "rotation_rad": 0.7908, "spatial": 0.5267, "lion_frac": 1.0, "dG1": 0.052}
    src_g1a_view = None  # per-view G1-anchor cosine for source (baseline of ΔG1-anchor)

    def eval_group(name, ims, idx):
        """Pre-registered gate metrics restricted to view indices `idx`."""
        sub = [ims[i] for i in idx]
        c2w_sub = gt_c2ws[torch.tensor(idx, device=gt_c2ws.device)]
        cam = camera_error(sub, device, c2w_sub)
        spatial = 1.0 if name == "source" else spatial_preservation(
            src_feat[torch.tensor(idx, device=src_feat.device)], feats[name][torch.tensor(idx, device=src_feat.device)])
        lions, flags = lion_count(clip, clip_proc, sub, device, "a photo of a bear statue", "a photo of a lion statue")
        dinst = float(dino_instance_consistency(dino, dino_proc, sub, torch.zeros(len(sub), 1, 16, 16), device))
        emb = dino_embeddings(dino, dino_proc, sub, device)
        g1a_view = (emb * g1_emb[torch.tensor(idx, device=emb.device)]).sum(-1)
        return {"views": idx, "n": len(idx), "rotation_rad": round(cam["rotation_rad"], 4),
                "distance_rel": round(cam["distance_rel"], 4), "spatial": round(float(spatial), 4),
                "lion": lions, "lion_frac": round(lions / len(idx), 4),
                "dino_inst": round(dinst, 4), "g1_anchor_dino": round(float(g1a_view.mean()), 4),
                "g1_anchor_per_view": [round(float(x), 4) for x in g1a_view.tolist()]}

    def evaluate(name, ims):
        nonlocal src_g1a_view
        cam = camera_error(ims, device, gt_c2ws)
        spatial = spatial_preservation(src_feat, feats[name]) if name != "source" else 1.0
        lions, flags = lion_count(clip, clip_proc, ims, device, "a photo of a bear statue", "a photo of a lion statue")
        epi = epipolar_set_score(feats[name], Ks, gt_c2ws, reward_size)
        dinst = float(dino_instance_consistency(dino, dino_proc, ims, torch.zeros(len(ims), 1, 16, 16), device))
        emb = dino_embeddings(dino, dino_proc, ims, device)
        g1a_view = (emb * g1_emb).sum(-1)
        if name == "source":
            src_g1a_view = g1a_view
        rec = {"rotation_rad": cam["rotation_rad"], "distance_rel": cam["distance_rel"],
               "spatial": spatial, "lion": lions, "lion_flags": flags, "epipolar_diag": epi,
               "dino_inst": round(dinst, 4), "g1_anchor_dino": round(float(g1a_view.mean()), 4)}
        if name != "source":
            rec["groups"] = {"all": eval_group(name, ims, list(range(len(ims)))),
                             "healthy_iou_ge_0.5": eval_group(name, ims, healthy_idx),
                             "weak_5_6_7": eval_group(name, ims, weak_idx)}
        return rec

    result = {"resolution": [w, h], "reward_size": list(reward_size), **gate,
              "view_groups": {"healthy_iou_ge_0.5": healthy_idx, "weak_5_6_7": weak_idx},
              "union_vs_iou_diagnostic": [{"view": i, "union_area": round(fr[i], 4), "iou": round(iou_list[i], 4)}
                                          for i in range(len(fr))],
              "pre_registered_gate": GATE,
              "config": {k: cfg[k] for k in cfg if k != "transforms"},
              "runtime_sec": {k: round(v["runtime"], 1) for k, v in arms.items()},
              "source_lion_sanity": {"count": sl, "flags": sf}}
    for name, ims in sets.items():
        result[name] = evaluate(name, ims)

    # ---- pre-registered verdict + attribution branch (decision_log rule 3) ----
    src_g1a = result["source"]["g1_anchor_dino"]

    def gate_pass(g):
        return (g["dino_inst"] >= GATE["dino_inst"] and g["rotation_rad"] <= GATE["rotation_rad"]
                and g["spatial"] >= GATE["spatial"] and g["lion_frac"] >= GATE["lion_frac"]
                and (g["g1_anchor_dino"] - src_g1a) > GATE["dG1"])

    arm_names = [k for k in sets if k not in ("source",)]
    verdict = {"source_g1_anchor": src_g1a, "arms_all9_pass": {}, "arms_healthy_pass": {}}
    any_all9 = False
    for name in arm_names:
        gall = result[name]["groups"]["all"]
        ghealthy = result[name]["groups"]["healthy_iou_ge_0.5"]
        pa, ph = gate_pass(gall), gate_pass(ghealthy)
        verdict["arms_all9_pass"][name] = pa
        verdict["arms_healthy_pass"][name] = ph
        any_all9 = any_all9 or pa
    if any_all9:
        verdict["conclusion"] = "PASS (an arm clears the pre-registered gate on all 9 views); await Conductor on seed robustness."
    elif any(verdict["arms_healthy_pass"].values()):
        verdict["conclusion"] = ("LOCALIZED (not paradigm FAIL): no arm passes on all 9, but the healthy IoU>=0.5 group "
                                 "passes -> composite works where overlap is sufficient; G1 camera drift is the binding "
                                 "constraint; fix = G1 pose-locked regeneration.")
    else:
        verdict["conclusion"] = ("PARADIGM FAIL: even the healthy IoU>=0.5 group fails the gate -> composite route is a "
                                 "valid negative; archive G line, pivot to paper.")
    result["verdict"] = verdict
    print("\n[VERDICT] " + verdict["conclusion"])
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, ims in sets.items():
        if name == "source":
            continue
        for vi, im in enumerate(ims):
            im.save(out / f"{name}_view_{vi:02d}.png")
    cols = [("source", source), ("composite", composite_imgs)] + [(k, arms[k]["images"]) for k in arms]
    save_grid(cols, out / "source_composite_arms.jpg", [c[0] for c in cols])
    brief = {"iou_median": result["iou_median"], "source_lion_sanity": result["source_lion_sanity"],
             "verdict": result["verdict"]}
    for name in arm_names:
        brief[name] = {"all9": result[name]["groups"]["all"],
                       "healthy": result[name]["groups"]["healthy_iou_ge_0.5"],
                       "weak": result[name]["groups"]["weak_5_6_7"]}
    print(json.dumps(brief, indent=2))
    print(f"\nWrote {out}/summary.json")


if __name__ == "__main__":
    main()
