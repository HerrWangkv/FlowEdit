"""Is FLUX grid joint-attention GEOMETRIC or SEMANTIC correspondence?

Hypothesis (user): VGGT attention respects geometry (left cheek -> left cheek); FLUX attention
is semantic and aliases symmetric parts (left cheek -> right cheek) on a bilaterally-symmetric
bear. Test: FLUX attention argmax (cell m -> cell n) vs RoMa GEOMETRIC GT, per double block.

A semantic matcher shows a decent median but a heavy error tail (the mirror-aliased matches)
and a bump of errors near the mirror distance. We report PCK plus the fraction of gross errors
(EE > 0.15) as the aliasing signature, and compare against the VGGT-attention numbers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from diffusers import FluxPipeline
from diffusers.models.attention_processor import apply_rope

SRC_PROMPT = "a 3x3 grid of nine photographs of a stone bear statue in a park"


def encode_images(pipe, images, device):
    t = pipe.image_processor.preprocess(images).to(device).half()
    with torch.autocast("cuda"), torch.inference_mode():
        lat = pipe.vae.encode(t).latent_dist.mode()
    return (lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="G0_grid_source/grid_bear_3x3.png")
    ap.add_argument("--pairs", default="4-3,0-4,0-6")
    ap.add_argument("--roma_cache", default=".pipeline/roma_cache")
    ap.add_argument("--blocks", type=int, nargs="+", default=[6, 9, 12, 15, 17, 18])
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--cert_thresh", type=float, default=0.5)
    ap.add_argument("--n_query", type=int, default=300)
    ap.add_argument("--gross", type=float, default=0.15, help="EE above this = gross/aliased match")
    args = ap.parse_args()

    device = torch.device("cuda")
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)

    grid_img = Image.open(args.grid).convert("RGB")
    x0 = encode_images(pipe, [grid_img], device)
    ncl = pipe.transformer.config.in_channels // 4
    orig_h = x0.shape[2] * pipe.vae_scale_factor // 2
    orig_w = x0.shape[3] * pipe.vae_scale_factor // 2
    x0, img_ids = pipe.prepare_latents(1, ncl, orig_h, orig_w, x0.dtype, device, None, latents=x0)
    x0_packed = pipe._pack_latents(x0, 1, ncl, x0.shape[2], x0.shape[3])
    th, tw = x0.shape[2] // 2, x0.shape[3] // 2          # 69, 93
    ch, cw = th // 3, tw // 3                            # 23, 31
    NT = 512

    prompt_embeds, pooled, text_ids = pipe.encode_prompt(prompt=SRC_PROMPT, prompt_2=None, device=device)
    guidance = torch.tensor([args.guidance], device=device) if pipe.transformer.config.guidance_embeds else None
    noise = torch.randn_like(x0_packed)
    zt = (1 - args.sigma) * x0_packed + args.sigma * noise
    timestep = torch.tensor([args.sigma], device=device)

    qsel_holder = {"idx": None}
    captured = {}

    class CaptureProc:
        def __init__(self, key): self.key = key
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
            bsz = encoder_hidden_states.shape[0]
            q = attn.to_q(hidden_states); k = attn.to_k(hidden_states); v = attn.to_v(hidden_states)
            hd = k.shape[-1] // attn.heads
            q = q.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            k = k.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            v = v.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            if attn.norm_q is not None: q = attn.norm_q(q)
            if attn.norm_k is not None: k = attn.norm_k(k)
            eq = attn.add_q_proj(encoder_hidden_states).view(bsz, -1, attn.heads, hd).transpose(1, 2)
            ek = attn.add_k_proj(encoder_hidden_states).view(bsz, -1, attn.heads, hd).transpose(1, 2)
            ev = attn.add_v_proj(encoder_hidden_states).view(bsz, -1, attn.heads, hd).transpose(1, 2)
            if attn.norm_added_q is not None: eq = attn.norm_added_q(eq)
            if attn.norm_added_k is not None: ek = attn.norm_added_k(ek)
            query = torch.cat([eq, q], dim=2); key = torch.cat([ek, k], dim=2); value = torch.cat([ev, v], dim=2)
            if image_rotary_emb is not None:
                query, key = apply_rope(query, key, image_rotary_emb)
            qi = qsel_holder["idx"]
            qs = query[:, :, qi, :] * (hd ** -0.5)
            att = (qs @ key.transpose(-2, -1)).softmax(dim=-1)
            captured[self.key] = att.mean(dim=1)[0, :, NT:].float()   # (Q, img_tokens) on-device
            hs = F.scaled_dot_product_attention(query, key, value)
            hs = hs.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(query.dtype)
            enc_hs, hs = hs[:, :NT], hs[:, NT:]
            hs = attn.to_out[0](hs); hs = attn.to_out[1](hs)
            return hs, attn.to_add_out(enc_hs)

    blocks = pipe.transformer.transformer_blocks
    for b in args.blocks:
        blocks[b].attn.processor = CaptureProc(b)

    pairs = [tuple(int(x) for x in p.split("-")) for p in args.pairs.split(",")]
    for m, n in pairs:
        roma_pt = Path(args.roma_cache) / f"roma_{m}_{n}.pt"
        if not roma_pt.exists():
            print(f"[skip {m}<-{n}] missing"); continue
        roma = torch.load(roma_pt)
        flow = roma["flow"].to(device); cert = roma["certainty"].to(device)
        H, W = roma["eval_size"]

        ys = torch.linspace(0, H - 1, 40, device=device).long()
        xs = torch.linspace(0, W - 1, 40, device=device).long()
        qy, qx = torch.meshgrid(ys, xs, indexing="ij")
        qy, qx = qy.reshape(-1), qx.reshape(-1)
        keep = cert[qy, qx] > args.cert_thresh
        qy, qx = qy[keep], qx[keep]
        if len(qy) > args.n_query:
            idx = torch.randperm(len(qy), device=device)[:args.n_query]
            qy, qx = qy[idx], qx[idx]

        mcr, mcc = m // 3, m % 3
        ncr, ncc = n // 3, n % 3
        # query grid token per point in cell m
        prc = (qy.float() / (H - 1) * (ch - 1)).round().long().clamp(0, ch - 1)
        pcc = (qx.float() / (W - 1) * (cw - 1)).round().long().clamp(0, cw - 1)
        gtok_r = mcr * ch + prc
        gtok_c = mcc * cw + pcc
        qsel_holder["idx"] = (NT + gtok_r * tw + gtok_c).to(device)

        with torch.no_grad():
            _ = pipe.transformer(hidden_states=zt, timestep=timestep, guidance=guidance,
                                 encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=img_ids,
                                 pooled_projections=pooled, joint_attention_kwargs=None, return_dict=False)

        gt_x = qx.float() + flow[0, qy, qx]
        gt_y = qy.float() + flow[1, qy, qx]

        print(f"\n=== FLUX attn  pair m={m} <- n={n}  (nq={len(qy)}, tok floor≈{1/(cw-1):.3f}x{1/(ch-1):.3f}) ===")
        print(f"{'block':>7} {'medEE':>8} {'meanEE':>8} {'PCK.05':>7} {'PCK.10':>7} {'gross>%.2f' % args.gross:>9}")
        for b in args.blocks:
            att = captured[b].mean(dim=0)                   # (img_tokens,)
            heat = att.reshape(th, tw)
            sub = heat[ncr*ch:(ncr+1)*ch, ncc*cw:(ncc+1)*cw]   # cell n
            # argmax per query? we averaged over queries -> need per-query. redo per-query:
            attq = captured[b]                              # (Q, img_tokens)
            hq = attq.reshape(attq.shape[0], th, tw)[:, ncr*ch:(ncr+1)*ch, ncc*cw:(ncc+1)*cw]  # (Q,ch,cw)
            flat = hq.reshape(hq.shape[0], -1).argmax(dim=1)
            lr = (flat // cw).float(); lc = (flat % cw).float()
            pred_x = lc / (cw - 1) * (W - 1)
            pred_y = lr / (ch - 1) * (H - 1)
            e = torch.sqrt(((pred_x - gt_x) / W) ** 2 + ((pred_y - gt_y) / H) ** 2)
            print(f"{b:>7} {e.median():8.4f} {e.mean():8.4f} "
                  f"{(e<0.05).float().mean():7.3f} {(e<0.10).float().mean():7.3f} "
                  f"{(e>args.gross).float().mean():9.3f}")


if __name__ == "__main__":
    main()
