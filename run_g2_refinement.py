"""G2.2 identity-preserving native-resolution refinement driver.

Runs two trajectories at native resolution (downscale x1) with T=28:
  * baseline : stock per-view FlowEdit (guidance off)
  * guided   : EndpointGuidance with camera pose + spatial + G1 identity rewards

Outputs are evaluated and compared.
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

from FlowEdit_utils import FlowEditFLUX
from mvflow.geometry import estimate_vggt_geometry
from mvflow.guidance import EndpointGuidance
from experiments.g2_reward.camera import (
    camera_signature_error,
    extrinsics_to_c2w,
    fundamental,
    load_cameras,
)
from evaluate_edits import lion_count, dino_instance_consistency
from evaluate_g0 import crops_from_gutter_grid
from evaluate_g2_identity import dino_embeddings


# ----- eval helpers -----------------------------------------------------------------
def dino_grids(model, images, size, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    vals = []
    for im in images:
        arr = torch.from_numpy(
            np.asarray(im.resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32).copy()
        ).permute(2, 0, 1) / 255.0
        vals.append(arr)
    x = (torch.stack(vals).to(device) - mean) / std
    with torch.no_grad():
        out = model(pixel_values=x).last_hidden_state[:, 1:]
    gh, gw = size[0] // 14, size[1] // 14
    return F.normalize(out.reshape(len(images), gh, gw, -1), dim=-1)


def spatial_preservation(source, candidate):
    return float((source * candidate).sum(-1).mean())


def epipolar_pair_score(ft, fs, Fmat, image_size, band_px=18.0):
    ht, wt, c = ft.shape
    hs, ws, _ = fs.shape
    yt, xt = torch.meshgrid(torch.arange(ht, device=ft.device), torch.arange(wt, device=ft.device), indexing="ij")
    ys, xs = torch.meshgrid(torch.arange(hs, device=ft.device), torch.arange(ws, device=ft.device), indexing="ij")
    qt = torch.stack(((xt + 0.5) * image_size[1] / wt, (yt + 0.5) * image_size[0] / ht, torch.ones_like(xt)), dim=-1).reshape(-1, 3).float()
    ps = torch.stack(((xs + 0.5) * image_size[1] / ws, (ys + 0.5) * image_size[0] / hs, torch.ones_like(xs)), dim=-1).reshape(-1, 3).float()
    lines = qt @ Fmat.to(ft).float()
    dist = (ps[:, None, :] * lines[None, :, :]).sum(-1).abs() / lines[None, :, 0:2].norm(dim=-1).clamp_min(1e-6)
    valid = dist <= band_px
    sim = fs.reshape(-1, c) @ ft.reshape(-1, c).T
    best = sim.masked_fill(~valid, -2).max(0).values
    return float(best[best > -1.5].mean())


def epipolar_set_score(features, Ks, c2ws, size):
    vals = []
    for m in range(len(features) - 1):
        n = m + 1
        vals.append(epipolar_pair_score(features[m], features[n], fundamental(Ks[m], Ks[n], c2ws[m], c2ws[n]), size))
        vals.append(epipolar_pair_score(features[n], features[m], fundamental(Ks[n], Ks[m], c2ws[n], c2ws[m]), size))
    return float(np.mean(vals))


def camera_error(images, device, gt_c2ws):
    geom = estimate_vggt_geometry(images, device)
    pred = extrinsics_to_c2w(geom.extrinsics.to(device))
    return camera_signature_error(pred, gt_c2ws)


def save_pair_grid(source, edit, out_path, cols=3, cell=(248, 184)):
    rows = math.ceil(len(source) / cols)
    cs = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    ce = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    for i, im in enumerate(source):
        cs.paste(im.convert("RGB").resize(cell), ((i % cols) * cell[0], (i // cols) * cell[1]))
    for i, im in enumerate(edit):
        ce.paste(im.convert("RGB").resize(cell), ((i % cols) * cell[0], (i // cols) * cell[1]))
    combined = Image.new("RGB", (cs.width + ce.width + 16, cs.height), "white")
    combined.paste(cs, (0, 0))
    combined.paste(ce, (cs.width + 16, 0))
    combined.save(out_path, quality=95)


# ----- refinement driver ------------------------------------------------------------
def load_refinement_images(paths, downscale):
    images = [Image.open(p).convert("RGB") for p in paths]
    if downscale != 1:
        images = [im.resize((im.width // downscale, im.height // downscale), Image.Resampling.BILINEAR) for im in images]
    w = min(im.width for im in images)
    h = min(im.height for im in images)
    w -= w % 16
    h -= h % 16
    return [im.crop((0, 0, w, h)) for im in images]


def encode(pipe, images, device):
    latents = []
    for im in images:
        tensor = pipe.image_processor.preprocess([im]).to(device).half()
        with torch.autocast("cuda"), torch.no_grad():
            latent = pipe.vae.encode(tensor).latent_dist.mode()
        latents.append(latent)
    latents = torch.cat(latents, dim=0)
    return ((latents - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(device)


def decode(pipe, latents):
    vae_device = next(pipe.vae.parameters()).device
    denorm = (latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor).to(vae_device)
    chunks = []
    with torch.autocast("cuda"), torch.inference_mode():
        for s in range(latents.shape[0]):
            dec = pipe.vae.decode(denorm[s : s + 1], return_dict=False)[0]
            chunks.append(dec.to(latents.device))
    decoded = torch.cat(chunks, dim=0)
    return pipe.image_processor.postprocess(decoded)


def freeze_text_encoders(pipe, prompts, device):
    cache = {}
    for pr in prompts:
        e, pe, tid = pipe.encode_prompt(prompt=pr, prompt_2=None, device=device)
        cache[pr] = (e.detach(), pe.detach(), tid.detach())
    
    # Freeze VAE parameters since they are not trained, saving graph building memory
    if pipe.vae is not None:
        for p in pipe.vae.parameters():
            p.requires_grad = False

    # Move text encoders to CPU to free VRAM immediately (bypasses any Python reference leaks)
    if pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu")
        print("[Memory Diagnostic] text_encoder moved to CPU. Active device:", next(pipe.text_encoder.parameters()).device)
    if pipe.text_encoder_2 is not None:
        pipe.text_encoder_2.to("cpu")
        print("[Memory Diagnostic] text_encoder_2 moved to CPU. Active device:", next(pipe.text_encoder_2.parameters()).device)

    # Safely clear references from both pipe attributes and _components dictionary
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    if hasattr(pipe, "_components"):
        if "text_encoder" in pipe._components:
            pipe._components["text_encoder"] = None
        if "text_encoder_2" in pipe._components:
            pipe._components["text_encoder_2"] = None
            
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    def cached_encode(prompt, prompt_2=None, device=None, **kw):
        e, pe, tid = cache[prompt]
        return e.to(device), pe.to(device), tid.to(device)

    pipe.encode_prompt = cached_encode


def run_trajectory(pipe, scheduler, source_latents, src_prompt, tar_prompt, exp, seed, guidance_fn):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return FlowEditFLUX(
        pipe=pipe,
        scheduler=scheduler,
        x_src=source_latents,
        src_prompt=src_prompt,
        tar_prompt=tar_prompt,
        negative_prompt="",
        T_steps=exp["T_steps"],
        n_avg=exp["n_avg"],
        src_guidance_scale=exp["src_guidance_scale"],
        tar_guidance_scale=exp["tar_guidance_scale"],
        n_min=exp["n_min"],
        n_max=exp["n_max"],
        shared_noise=False,
        view_batch_size=1,
        endpoint_guidance_fn=guidance_fn,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="MV_FLUX_g2_p2_exp.yaml")
    p.add_argument("--device_number", type=int, default=0)
    p.add_argument("--out", default=".pipeline/g2_refinement")
    p.add_argument("--reuse_baseline_dir", default=None,
                   help="load baseline_view_*.png from this dir instead of re-running the "
                        "baseline trajectory (baseline is guidance-independent at a fixed seed)")
    args = p.parse_args()

    # Use specified GPU (default gpu2 = cuda:0 in our container if device numbers mapped,
    # but docker run with device=2 means nvidia-smi shows cuda:0 inside container).
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = yaml.safe_load(Path(cfg["dataset_yaml"]).read_text())[0]
    image_paths = data["input_imgs"]
    src_prompt = data["source_prompt"]
    tar_prompt = data["target_prompts"][0]

    downscale = int(cfg.get("probe_downscale", 1))
    images = load_refinement_images(image_paths, downscale)
    print(f"Refinement resolution: {images[0].width}x{images[0].height} (downscale x{downscale}), "
          f"T_steps={cfg['T_steps']}, n_max={cfg['n_max']}, {len(images)} views")

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    scheduler = pipe.scheduler
    source_latents = encode(pipe, images, device)
    orig_h = source_latents.shape[2] * pipe.vae_scale_factor // 2
    orig_w = source_latents.shape[3] * pipe.vae_scale_factor // 2

    gt_c2ws = load_cameras(cfg["transforms"], image_paths, out_size=None)[1].to(device)

    # Free text encoders to save ~10GB VRAM
    freeze_text_encoders(pipe, [src_prompt, tar_prompt], device)

    exp = {k: cfg[k] for k in ("T_steps", "n_avg", "src_guidance_scale", "tar_guidance_scale", "n_min", "n_max")}
    seed = int(cfg["seed"])

    # ---- baseline (lambda=0 = genuine stock FlowEdit) --------------------------------
    print("[Memory Diagnostic] CUDA memory summary before BASELINE:")
    print(torch.cuda.memory_summary(device=device, abbreviated=True))
    if args.reuse_baseline_dir:
        # Baseline is guidance-off => identical trajectory at a fixed seed regardless of
        # guidance_image_size, so it can be reused across the 224/378 discrimination.
        bdir = Path(args.reuse_baseline_dir)
        out_base = [Image.open(p).convert("RGB") for p in sorted(bdir.glob("baseline_view_*.png"))]
        assert len(out_base) == len(images), f"reuse baseline count {len(out_base)} != {len(images)}"
        base_time = None
        print(f"\n=== BASELINE (reused from {bdir}, {len(out_base)} views) ===")
    else:
        print("\n=== BASELINE (stock FlowEdit, no guidance) ===")
        t0 = time.time()
        edited_base = run_trajectory(pipe, scheduler, source_latents, src_prompt, tar_prompt, exp, seed, None)
        base_time = time.time() - t0
        out_base = decode(pipe, edited_base)

    # Free baseline caching memory before guided trajectory
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("[Memory Diagnostic] CUDA memory summary before GUIDED:")
    print(torch.cuda.memory_summary(device=device, abbreviated=True))

    # ---- guided ----------------------------------------------------------------------
    print("\n=== GUIDED (G2.2 endpoint guidance) ===")
    if torch.cuda.device_count() > 1:
        # If FLUX runs on cuda:1 (GPU 2), run guidance models on cuda:0 (GPU 1).
        guidance_device = torch.device("cuda:0" if device.index == 1 else "cuda:1")
    else:
        guidance_device = device
    # VAE stays on the FLUX device (G2.1 split): the guidance decodes the tiny downsampled
    # latent on the FLUX card and moves only the decoded images to the reward GPU, leaving
    # the reward GPU free for the 9-view VGGT graph (which OOMs at 378 if the VAE co-resides).
    print(f"FLUX + VAE on {device}, reward models on {guidance_device}")

    guidance = EndpointGuidance(
        device=device,
        guidance_device=guidance_device,
        gt_c2ws=gt_c2ws,
        source_images=images,
        orig_height=orig_h,
        orig_width=orig_w,
        lambda_cam=float(cfg["lambda_cam"]),
        lambda_spatial=float(cfg["lambda_spatial"]),
        lambda_identity=float(cfg["lambda_identity"]),
        g1_image_path=cfg.get("g1_image_path", None),
        lr=float(cfg["lr"]),
        image_size=int(cfg.get("guidance_image_size", 378)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        decode_chunk=int(cfg.get("decode_chunk", 1)),
        aspect_preserving=bool(cfg.get("aspect_preserving", False)),
        latent_downscale=int(cfg.get("latent_downscale", 1)),
        bounded_step=bool(cfg.get("bounded_step", False)),
        source_text=cfg.get("source_text", "a photo of a stone bear statue"),
        target_text=cfg.get("target_text", "a photo of a stone lion statue"),
    )
    t0 = time.time()
    edited_guided = run_trajectory(pipe, scheduler, source_latents, src_prompt, tar_prompt, exp, seed, guidance)
    guided_time = time.time() - t0
    out_guided = decode(pipe, edited_guided)

    # ---- evaluation ------------------------------------------------------------------
    print("\n=== EVAL ===")
    del pipe
    torch.cuda.empty_cache()
    from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor

    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    # Identity references (G2.2's actual objective): G1 anchor crops for per-view DINO
    # cosine, plus cross-view DINO-Inst via the evaluate_edits protocol (zero mask).
    g1_crops = crops_from_gutter_grid(cfg["g1_image_path"]) if cfg.get("g1_image_path") else None
    g1_emb = dino_embeddings(dino, dino_proc, g1_crops, device) if g1_crops else None

    reward_h = out_base[0].height - out_base[0].height % 14
    reward_w = out_base[0].width - out_base[0].width % 14
    reward_size = (reward_h, reward_w)
    Ks = load_cameras(cfg["transforms"], image_paths, out_size=reward_size)[0].to(device)

    feats = {name: dino_grids(dino, ims, reward_size, device)
             for name, ims in (("source", images), ("baseline", out_base), ("guided", out_guided))}
    src_feat = feats["source"]

    def evaluate(name, ims):
        cam = camera_error(ims, device, gt_c2ws)
        spatial = spatial_preservation(src_feat, feats[name]) if name != "source" else 1.0
        lions, flags = lion_count(clip, clip_proc, ims, device, "a photo of a bear statue", "a photo of a lion statue")
        epi = epipolar_set_score(feats[name], Ks, gt_c2ws, reward_size)
        # identity: cross-view instance consistency + similarity to the G1 anchor
        dino_inst = float(dino_instance_consistency(dino, dino_proc, ims, torch.zeros(len(ims), 1, 16, 16), device))
        g1_anchor = None
        if g1_emb is not None:
            emb = dino_embeddings(dino, dino_proc, ims, device)
            g1_anchor = round(float((emb * g1_emb).sum(-1).mean()), 4)
        return {"rotation_rad": cam["rotation_rad"], "distance_rel": cam["distance_rel"],
                "spatial": spatial, "lion": lions, "lion_flags": flags, "epipolar_diag": epi,
                "dino_inst": round(dino_inst, 4), "g1_anchor_dino": g1_anchor}

    result = {
        "refinement_resolution": [images[0].width, images[0].height],
        "reward_size": list(reward_size),
        "downscale": downscale,
        "config": {k: cfg[k] for k in cfg if k not in ("transforms",)},
        "runtime_sec": {"baseline": base_time, "guided": guided_time},
        "source": evaluate("source", images),
        "baseline": evaluate("baseline", out_base),
        "guided": evaluate("guided", out_guided),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, ims in (("baseline", out_base), ("guided", out_guided)):
        for v, im in enumerate(ims):
            im.save(out / f"{name}_view_{v:02d}.png")
    save_pair_grid(images, out_base, out / "source_vs_baseline.jpg")
    save_pair_grid(images, out_guided, out / "source_vs_guided.jpg")
    save_pair_grid(out_base, out_guided, out / "baseline_vs_guided.jpg")

    print(json.dumps({k: result[k] for k in ("source", "baseline", "guided", "runtime_sec")}, indent=2))
    print(f"\nWrote {out}/summary.json")


if __name__ == "__main__":
    main()
