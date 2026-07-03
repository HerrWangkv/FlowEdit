"""B5 — sequential warp conditional completion (plan §3e).

Paradigm shift from joint FlowEdit to IN2N-style training-free propagation: keep the
already-consistent lion views (from early-consensus, stage 1) fixed, and *complete* each
stubborn view by regenerating it alone under a RePaint-style hard condition — the covered
region is pinned to the completed lions warped in via source geometry (valid because B2
showed the warp is edit-invariant, ~1%), the uncovered region evolves freely under the
effective per-view lion prompt (from A0).  Seams use a dilated soft mask (low-freq blend).

Stubborn views are completed one at a time, ordered by coverage gain; each finished view
joins the completed set and enlarges the conditioning for the rest.

Run:
    python run_sequential_completion.py --exp_yaml MV_FLUX_canonical_b5_exp.yaml \
        --source_edits_dir outputs/Canonical_B21_EarlyConsensus_MV_FlowEdit_FLUX
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from diffusers import FluxPipeline

from FlowEdit_utils import FlowEditFLUX
from mvflow.geometry import estimate_vggt_geometry, warp_tensor
from run_script import _build_view_prompts, decode_latents, encode_images, load_images


def load_edit_views(exp_dir, num_views):
    tar = sorted(glob.glob(str(Path(exp_dir) / "**" / "tar_0"), recursive=True))
    if not tar:
        raise FileNotFoundError(f"no tar_0 under {exp_dir}")
    pngs = sorted(glob.glob(str(Path(tar[0]) / "output_*view*.png")))
    if len(pngs) != num_views:
        raise ValueError(f"{exp_dir}: found {len(pngs)} views, expected {num_views}")
    return [Image.open(p).convert("RGB") for p in pngs]


def resample_roma_to_latent(flow_eval, cert_eval, latent_size, eval_size, device):
    """RoMa eval-res flow/certainty -> latent res, scaling the displacement to latent px."""
    Hl, Wl = latent_size
    He, We = eval_size
    flow = F.interpolate(flow_eval[None], size=latent_size, mode="bilinear", align_corners=False)[0].clone()
    flow[0] *= Wl / We
    flow[1] *= Hl / He
    cert = F.interpolate(cert_eval[None, None], size=latent_size, mode="bilinear", align_corners=False)[0, 0]
    return flow.to(device), cert.to(device)


def build_roma_condition(edit_latents, warps, completed, latent_size, cert_thr):
    """Certainty-weighted RoMa condition + coverage for one target view.

    ``warps``: ``{c: (flow_latent (2,Hl,Wl), cert_latent (Hl,Wl))}``. Certainty is the blend
    weight; below-threshold certainty contributes zero (zero fallback — the low-confidence
    region is left free rather than filled with the inaccurate VGGT warp).  With all-zero
    certainty this returns zero coverage, so the RePaint mask is all-zero (exact no-op).
    """
    channels = edit_latents.shape[1]
    blended = torch.zeros(1, channels, *latent_size, device=edit_latents.device)
    coverage = torch.zeros(1, 1, *latent_size, device=edit_latents.device)
    for c in completed:
        flow, cert = warps[c]
        weight = (cert * (cert > cert_thr).float())[None, None]
        warped = warp_tensor(edit_latents[c : c + 1].float(), flow[None])
        blended = blended + weight * warped
        coverage = coverage + weight
    condition = blended / coverage.clamp_min(1e-6)
    return condition, coverage


def classify_lions(clip, processor, images, device, bear_prompt, lion_prompt):
    with torch.no_grad():
        text = processor(text=[bear_prompt, lion_prompt], return_tensors="pt", padding=True).to(device)
        text_features = F.normalize(clip.get_text_features(**text), dim=-1)
        image_features = F.normalize(
            clip.get_image_features(**processor(images=images, return_tensors="pt").to(device)), dim=-1
        )
        logits = image_features @ text_features.T
    return [bool(v) for v in (logits[:, 1] > logits[:, 0]).tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_yaml", required=True)
    parser.add_argument("--source_edits_dir", required=True,
                        help="stage-1 completed edits (early-consensus output)")
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--roma_dir", default=None,
                        help="W1.3: if set, build the RePaint condition from RoMa dense "
                             "correspondence (from this cache) instead of the VGGT warp")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    exp = yaml.load(open(args.exp_yaml), Loader=yaml.FullLoader)[0]
    completion = exp.get("mv_completion") or {}
    coverage_lo = float(completion.get("mask_lo", 0.05))
    coverage_hi = float(completion.get("mask_hi", 0.35))
    roma_cert_thr = float(completion.get("roma_cert_thr", 0.5))
    bear_prompt = completion.get("bear_prompt", "a photo of a bear statue")
    lion_prompt = completion.get("lion_prompt", "a photo of a lion statue")

    data = yaml.load(open(exp["dataset_yaml"]), Loader=yaml.FullLoader)[0]
    image_paths, images = load_images(data)
    num_views = len(images)
    seed = int(exp["seed"])

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    scheduler = pipe.scheduler

    source_latents = encode_images(pipe, images, device, 1).to(device)
    edit_images = load_edit_views(args.source_edits_dir, num_views)
    edit_latents = encode_images(pipe, edit_images, device, 1).to(device)
    field_size = source_latents.shape[-2:]

    from transformers import CLIPModel, CLIPProcessor

    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    is_lion = classify_lions(clip, processor, edit_images, device, bear_prompt, lion_prompt)
    completed = {m for m in range(num_views) if is_lion[m]}
    stubborn = [m for m in range(num_views) if not is_lion[m]]
    print(f"Stage 1 completed lion set (CLIP): {sorted(completed)}; stubborn: {stubborn}")

    geometry = estimate_vggt_geometry(images, device, image_size=int(exp.get("mv_vggt_image_size", 518)))
    edge_kwargs = dict(
        cycle_threshold=float(exp.get("mv_cycle_threshold", 2.0)),
        depth_relative_tolerance=float(exp.get("mv_depth_relative_tolerance", 0.08)),
    )
    num_channels = pipe.transformer.config.in_channels // 4

    # output latents start as the stage-1 edits; stubborn views get overwritten.
    output_latents = edit_latents.clone()

    roma_cache = {}

    def roma_warp(view, c):
        key = (view, c)
        if key not in roma_cache:
            blob = torch.load(Path(args.roma_dir) / f"roma_{view}_{c}.pt", map_location="cpu")
            roma_cache[key] = resample_roma_to_latent(
                blob["flow"], blob["certainty"], field_size, blob["eval_size"], device
            )
        return roma_cache[key]

    def condition_for(view, completed_set):
        """Blend of completed edits warped into ``view`` + coverage (latent grid).

        W1.3: with --roma_dir, the warp is RoMa dense correspondence (certainty-weighted,
        zero fallback below threshold); otherwise the original VGGT trust-blended warp.
        """
        if args.roma_dir:
            warps = {c: roma_warp(view, c) for c in completed_set}
            return build_roma_condition(output_latents, warps, sorted(completed_set),
                                        field_size, roma_cert_thr)
        pairs = [(view, c) for c in sorted(completed_set)]
        edges = geometry.build_edges(field_size, device, edge_mode=pairs, **edge_kwargs)
        edge_by_source = {e.source: e for e in edges}
        blended = torch.zeros(1, num_channels, *field_size, device=device)
        coverage = torch.zeros(1, 1, *field_size, device=device)
        for c in completed_set:
            edge = edge_by_source[c]
            weight = edge.weight.to(device, torch.float32)  # (1,1,H,W) trust S_{view<-c}
            warped = warp_tensor(output_latents[c : c + 1].float(), edge.flow.to(device))
            blended = blended + weight * warped
            coverage = coverage + weight
        blended = blended / coverage.clamp_min(1e-6)
        return blended, coverage

    def coverage_scalar(view, completed_set):
        _, coverage = condition_for(view, completed_set)
        return float(coverage.clamp(max=1.0).mean())

    view_prompts = _build_view_prompts(data["target_prompts"][0], exp, num_views, True)

    while stubborn:
        # process the stubborn view best conditioned by the current completed set.
        view = max(stubborn, key=lambda m: coverage_scalar(m, completed))
        stubborn.remove(view)
        condition_latent, coverage = condition_for(view, completed)
        soft = ((coverage - coverage_lo) / (coverage_hi - coverage_lo)).clamp(0.0, 1.0)  # (1,1,H,W)
        cov_frac = float((coverage > coverage_lo).float().mean())
        print(f"Completing view {view}: coverage_frac={cov_frac:.3f} "
              f"mean_soft_mask={float(soft.mean()):.3f} completed={sorted(completed)}")

        mask_packed = pipe._pack_latents(
            soft.expand(1, num_channels, *field_size).contiguous(),
            1, num_channels, field_size[0], field_size[1],
        )
        ref_packed = pipe._pack_latents(
            condition_latent.to(source_latents.dtype), 1, num_channels, field_size[0], field_size[1]
        )

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        edited = FlowEditFLUX(
            pipe=pipe, scheduler=scheduler, x_src=source_latents[view : view + 1],
            src_prompt=data["source_prompt"], tar_prompt=view_prompts[view] if isinstance(view_prompts, list) else view_prompts,
            negative_prompt="",
            T_steps=int(exp["T_steps"]), n_avg=int(exp["n_avg"]),
            src_guidance_scale=float(exp["src_guidance_scale"]),
            tar_guidance_scale=float(exp["tar_guidance_scale"]),
            n_min=int(exp["n_min"]), n_max=int(exp["n_max"]),
            shared_noise=False, view_batch_size=1,
            repaint={"latent": ref_packed, "mask": mask_packed},
        )
        output_latents[view : view + 1] = edited.to(output_latents.dtype)
        completed.add(view)

    save_dir = Path("outputs") / exp["exp_name"] / "FLUX" / f"src_{data.get('name', Path(image_paths[0]).stem)}" / "tar_0"
    save_dir.mkdir(parents=True, exist_ok=True)
    outputs = decode_latents(pipe, output_latents, 1)
    suffix = (f"T_steps_{exp['T_steps']}_n_avg_{exp['n_avg']}_cfg_enc_{exp['src_guidance_scale']}_"
              f"cfg_dec{exp['tar_guidance_scale']}_n_min_{exp['n_min']}_n_max_{exp['n_max']}_seed{seed}")
    for view, image in enumerate(outputs):
        image.save(save_dir / f"output_{suffix}_view_{view:02d}.png")
    print(f"Saved {len(outputs)} completed views to {save_dir}")
    print("Done")


if __name__ == "__main__":
    main()
