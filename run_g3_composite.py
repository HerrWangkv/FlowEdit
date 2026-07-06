"""G3 composite-&-harmonize probe (Stage 2, non-guidance route).

Principle: the three fighting objectives are assigned to three sources --
  * geometry  : guaranteed by the SOURCE image (background RePaint-frozen every step),
  * identity  : provided by G1 (its per-cell lion, upsampled),
  * harmony   : the generative model only harmonizes the foreground seam.

Per view m:
  1. crop cell m from the G1 gutter grid, upsample to the source native resolution;
  2. FG mask M = edit_masks(source_m, up(G1_m))  (reuse existing dilation params);
  3. pixel composite C_m = source_m*(1-M) + up(G1_m)*M   (a zero-cost arm on its own);
  4. harmonize: SDEdit img2img from C_m under the target prompt, with the background
     (1-M) RePaint-pinned to the source latent along the whole trajectory.

Two pre-registered strength arms {0.35, 0.55}; no third arm. Evaluation reuses the G2
audit metrics + camera; the un-harmonized composite is evaluated as its own arm.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from diffusers import FluxPipeline

from FlowEdit_utils import calc_v_flux, calculate_shift, retrieve_timesteps
from mvflow.evaluation import edit_masks
from evaluate_g0 import crops_from_gutter_grid
from experiments.g2_reward.camera import extrinsics_to_c2w, fundamental, load_cameras, camera_signature_error
from mvflow.geometry import estimate_vggt_geometry
from evaluate_edits import lion_count, dino_instance_consistency
from evaluate_g2_identity import dino_embeddings

# eval helpers shared with the G2 driver
from run_g2_refinement import dino_grids, spatial_preservation, epipolar_set_score, camera_error


# ----- composite construction (pure, unit-tested) -----------------------------------
def to_tensor(imgs, device):
    """List[PIL] -> (V,3,H,W) float in [0,1] on device (images must share a size)."""
    arrs = [torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
            for im in imgs]
    return torch.stack(arrs).to(device)


def to_pil(t):
    """(V,3,H,W) in [0,1] -> List[PIL]."""
    arr = (t.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(a) for a in arr]


def build_composite(source_imgs, g1_path, device, threshold=0.08, dilation=15):
    """Return (composite PIL list, FG mask (V,1,H,W), up-G1 PIL list, mask area fractions)."""
    w, h = source_imgs[0].size
    g1_crops = crops_from_gutter_grid(g1_path)
    up_g1 = [c.resize((w, h), Image.Resampling.BICUBIC) for c in g1_crops]
    src_t = to_tensor(source_imgs, device)
    g1_t = to_tensor(up_g1, device)
    mask = edit_masks(src_t, g1_t, threshold=threshold, dilation=dilation)  # (V,1,H,W)
    composite = src_t * (1 - mask) + g1_t * mask
    fracs = mask.mean(dim=(1, 2, 3)).tolist()
    return to_pil(composite), mask, up_g1, fracs


def repaint_pin(x, reference, bg_keep):
    """Pin the background: where bg_keep==1 use reference, else keep x. Elementwise, exact
    (an all-zero bg_keep is an exact no-op). Works in packed or unpacked latent space."""
    bg_keep = bg_keep.to(x.dtype)
    return bg_keep * reference.to(x.dtype) + (1 - bg_keep) * x


# ----- FLUX SDEdit harmonization ----------------------------------------------------
def encode(pipe, imgs, device):
    lat = []
    for im in imgs:
        t = pipe.image_processor.preprocess([im]).to(device).half()
        with torch.autocast("cuda"), torch.no_grad():
            lat.append(pipe.vae.encode(t).latent_dist.mode())
    lat = torch.cat(lat, 0)
    return ((lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(device)


def decode(pipe, latents):
    # per-view decode: a batched native-resolution VAE decode OOMs alongside the resident pipe.
    imgs = []
    denorm = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    with torch.autocast("cuda"), torch.inference_mode():
        for s in range(latents.shape[0]):
            dec = pipe.vae.decode(denorm[s:s + 1], return_dict=False)[0]
            imgs.extend(pipe.image_processor.postprocess(dec))
    return imgs


@torch.no_grad()
def harmonize(pipe, scheduler, z0_comp, z0_src, mask_fg, tar_prompt, strength,
             T_steps, guidance_scale, seed, device):
    """SDEdit from the composite latent, target prompt, background frozen to source."""
    V, _, h_lat, w_lat = z0_comp.shape
    orig_h = h_lat * pipe.vae_scale_factor // 2
    orig_w = w_lat * pipe.vae_scale_factor // 2
    num_ch = pipe.transformer.config.in_channels // 4

    z_prep, latent_ids = pipe.prepare_latents(
        batch_size=V, num_channels_latents=num_ch, height=orig_h, width=orig_w,
        dtype=z0_comp.dtype, device=device, generator=None, latents=z0_comp,
    )
    comp_packed = pipe._pack_latents(z_prep, V, num_ch, h_lat, w_lat)
    src_packed = pipe._pack_latents(z0_src, V, num_ch, h_lat, w_lat)
    # FG mask at latent res -> packed. bg_keep = 1 - FG (freeze background).
    mask_lat = F.interpolate(mask_fg, size=(h_lat, w_lat), mode="area")  # (V,1,h,w) soft
    bg_keep = pipe._pack_latents((1.0 - mask_lat).expand(V, num_ch, h_lat, w_lat).contiguous(),
                                 V, num_ch, h_lat, w_lat)

    pipe._guidance_scale = guidance_scale
    tar_embeds, tar_pooled, tar_text_ids = pipe.encode_prompt(prompt=tar_prompt, prompt_2=None, device=device)
    guid = (torch.full((1,), float(guidance_scale), device=device)
            if pipe.transformer.config.guidance_embeds else None)

    sigmas = np.linspace(1.0, 1 / T_steps, T_steps)
    mu = calculate_shift(comp_packed.shape[1], scheduler.config.base_image_seq_len,
                         scheduler.config.max_image_seq_len, scheduler.config.base_shift,
                         scheduler.config.max_shift)
    timesteps, T_steps = retrieve_timesteps(scheduler, T_steps, device, timesteps=None, sigmas=sigmas, mu=mu)

    g = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(comp_packed.shape, generator=g, device=device, dtype=comp_packed.dtype)

    # SDEdit start: first step whose sigma <= strength.
    def sigma_at(t):
        scheduler._init_step_index(t)
        return float(scheduler.sigmas[scheduler.step_index]), scheduler.step_index

    start_idx = next((i for i, t in enumerate(timesteps) if sigma_at(t)[0] <= strength), len(timesteps) - 1)
    sig0, _ = sigma_at(timesteps[start_idx])
    x = (1 - sig0) * comp_packed + sig0 * eps
    print(f"  strength={strength}: start step {start_idx}/{len(timesteps)} at sigma={sig0:.3f}")

    for i in range(start_idx, len(timesteps)):
        t = timesteps[i]
        _, si = sigma_at(t)
        sig = float(scheduler.sigmas[si])
        sig_next = float(scheduler.sigmas[si + 1]) if si + 1 < len(scheduler.sigmas) else 0.0
        v = torch.empty_like(x)
        for vw in range(V):
            v[vw:vw + 1] = calc_v_flux(
                pipe, latents=x[vw:vw + 1], prompt_embeds=tar_embeds, pooled_prompt_embeds=tar_pooled,
                guidance=guid, text_ids=tar_text_ids,
                latent_image_ids=(latent_ids[vw:vw + 1] if latent_ids.ndim == 3 else latent_ids),
                t=t,
            )
        x = x + (sig_next - sig) * v
        # RePaint: pin background to the source noised to the current level (same eps).
        noised_src = (1 - sig_next) * src_packed + sig_next * eps
        x = repaint_pin(x, noised_src, bg_keep)
    # final clean pin: background exactly the source clean latent.
    x = repaint_pin(x, src_packed, bg_keep)
    return pipe._unpack_latents(x, orig_h, orig_w, pipe.vae_scale_factor)


# ----- eval + grids -----------------------------------------------------------------
def save_grid(columns, out_path, cols_titles, cell=(224, 166)):
    """columns: list of (title, List[PIL]); stack views as rows, arms as columns."""
    V = len(columns[0][1])
    ncol = len(columns)
    W = ncol * cell[0]
    H = V * cell[1]
    canvas = Image.new("RGB", (W, H), "white")
    for ci, (_, imgs) in enumerate(columns):
        for vi, im in enumerate(imgs):
            canvas.paste(im.convert("RGB").resize(cell), (ci * cell[0], vi * cell[1]))
    canvas.save(out_path, quality=92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="MV_FLUX_g3_composite_exp.yaml")
    p.add_argument("--device_number", type=int, default=0)
    p.add_argument("--out", default=".pipeline/g3_composite")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
    image_paths = data["input_imgs"]
    tar_prompt = data["target_prompts"][0]

    # source images: native, cropped to multiple of 16 (match encoder).
    source = [Image.open(pp).convert("RGB") for pp in image_paths]
    w = min(im.width for im in source) - min(im.width for im in source) % 16
    h = min(im.height for im in source) - min(im.height for im in source) % 16
    source = [im.crop((0, 0, w, h)) for im in source]
    print(f"G3 composite-harmonize: {w}x{h}, {len(source)} views, strengths {cfg['strengths']}")

    composite_imgs, mask_fg, up_g1, fracs = build_composite(
        source, cfg["g1_image_path"], device,
        threshold=float(cfg.get("edit_threshold", 0.08)), dilation=int(cfg.get("edit_dilation", 15)))
    print("FG mask area fraction per view: " + " ".join(f"{f:.3f}" for f in fracs))

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    scheduler = pipe.scheduler
    z0_src = encode(pipe, source, device)
    z0_comp = encode(pipe, composite_imgs, device)

    arms = {}
    for s in cfg["strengths"]:
        print(f"\n=== HARMONIZE strength={s} ===")
        t0 = time.time()
        lat = harmonize(pipe, scheduler, z0_comp, z0_src, mask_fg, tar_prompt, float(s),
                        int(cfg["T_steps"]), float(cfg["tar_guidance_scale"]), int(cfg["seed"]), device)
        arms[f"harmonized_{s}"] = {"images": decode(pipe, lat), "runtime": time.time() - t0}

    # ---- evaluation ----
    print("\n=== EVAL ===")
    del pipe
    torch.cuda.empty_cache()
    from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    gt_c2ws = load_cameras(cfg["transforms"], image_paths, out_size=None)[1].to(device)
    reward_h, reward_w = h - h % 14, w - w % 14
    reward_size = (reward_h, reward_w)
    Ks = load_cameras(cfg["transforms"], image_paths, out_size=reward_size)[0].to(device)
    g1_emb = dino_embeddings(dino, dino_proc, up_g1, device)  # anchor = the upsampled G1 cells

    sets = {"source": source, "composite": composite_imgs}
    for k, v in arms.items():
        sets[k] = v["images"]
    feats = {name: dino_grids(dino, ims, reward_size, device) for name, ims in sets.items()}
    src_feat = feats["source"]

    # source sanity FIRST
    sl, sf = lion_count(clip, clip_proc, source, device, "a photo of a bear statue", "a photo of a lion statue")
    print(f"[SANITY] source lion_count = {sl}/9 (expect 0/9); flags={sf}")

    def evaluate(name, ims):
        cam = camera_error(ims, device, gt_c2ws)
        spatial = spatial_preservation(src_feat, feats[name]) if name != "source" else 1.0
        lions, flags = lion_count(clip, clip_proc, ims, device, "a photo of a bear statue", "a photo of a lion statue")
        epi = epipolar_set_score(feats[name], Ks, gt_c2ws, reward_size)
        dinst = float(dino_instance_consistency(dino, dino_proc, ims, torch.zeros(len(ims), 1, 16, 16), device))
        emb = dino_embeddings(dino, dino_proc, ims, device)
        g1a = round(float((emb * g1_emb).sum(-1).mean()), 4)
        return {"rotation_rad": cam["rotation_rad"], "distance_rel": cam["distance_rel"],
                "spatial": spatial, "lion": lions, "lion_flags": flags, "epipolar_diag": epi,
                "dino_inst": round(dinst, 4), "g1_anchor_dino": g1a}

    result = {"resolution": [w, h], "reward_size": list(reward_size),
              "mask_area_fraction": [round(f, 4) for f in fracs],
              "config": {k: cfg[k] for k in cfg if k != "transforms"},
              "runtime_sec": {k: round(v["runtime"], 1) for k, v in arms.items()},
              "source_lion_sanity": {"count": sl, "flags": sf}}
    for name, ims in sets.items():
        result[name] = evaluate(name, ims)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, ims in sets.items():
        if name == "source":
            continue
        for vi, im in enumerate(ims):
            im.save(out / f"{name}_view_{vi:02d}.png")
    cols = [("source", source), ("composite", composite_imgs)] + \
           [(k, arms[k]["images"]) for k in arms]
    save_grid(cols, out / "source_composite_arms.jpg", [c[0] for c in cols])

    print(json.dumps({k: result[k] for k in list(sets) + ["mask_area_fraction", "source_lion_sanity"]}, indent=2))
    print(f"\nWrote {out}/summary.json")


if __name__ == "__main__":
    main()
