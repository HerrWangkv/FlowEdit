"""Visualize FLUX joint-attention correspondence on the 3x3 grid.

Analogue of visualize_vggt_attention.py, but for the actual editor. FLUX has NO explicit
geometry head -- its only cross-view correspondence is the grid joint-attention that yields
emergent identity consistency. For a query region (e.g. the bear head) in one grid cell, we
show where that region's image->image attention lands across all 9 cells.

We hook double-stream blocks' attention processor, replicate its q/k (with RoPE, reusing the
image_rotary_emb the transformer passes in), and capture the softmax attention of the query
rows onto the image keys. Keys are reshaped to the 69x93 token grid and split into 3x3 cells.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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
    ap.add_argument("--m", type=int, default=0, help="query cell (view), row-major 0..8")
    ap.add_argument("--qbox", type=float, nargs=4, default=[0.10, 0.25, 0.30, 0.42],
                    help="query box x0 y0 x1 y1 in fractions of the cell")
    ap.add_argument("--blocks", type=int, nargs="+", default=[3, 6, 9, 12, 15, 18],
                    help="which double-stream blocks to hook")
    ap.add_argument("--sigma", type=float, default=0.3, help="flow-matching noise level of the probe latent")
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--pctl", type=float, default=99.5)
    ap.add_argument("--gamma", type=float, default=0.6)
    ap.add_argument("--out", default=".pipeline/docs/flux_attn")
    args = ap.parse_args()

    device = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)

    grid_img = Image.open(args.grid).convert("RGB")
    W_px, H_px = grid_img.size
    x0 = encode_images(pipe, [grid_img], device)              # (1,16,H/8,W/8)
    ncl = pipe.transformer.config.in_channels // 4
    orig_h = x0.shape[2] * pipe.vae_scale_factor // 2
    orig_w = x0.shape[3] * pipe.vae_scale_factor // 2
    x0, img_ids = pipe.prepare_latents(1, ncl, orig_h, orig_w, x0.dtype, device, None, latents=x0)
    x0_packed = pipe._pack_latents(x0, 1, ncl, x0.shape[2], x0.shape[3])
    lat_h, lat_w = x0.shape[2], x0.shape[3]                   # 138, 186
    th, tw = lat_h // 2, lat_w // 2                           # 69, 93 token grid
    NT = 512                                                  # text tokens
    print(f"latent {lat_h}x{lat_w} -> token grid {th}x{tw} = {th*tw} image tokens")

    # cell geometry in token space
    ch, cw = th // 3, tw // 3                                 # 23, 31 tokens per cell
    cr, cc = args.m // 3, args.m % 3
    x0f, y0f, x1f, y1f = args.qbox
    qcols = range(cc * cw + int(x0f * cw), cc * cw + max(int(x0f * cw) + 1, int(x1f * cw)))
    qrows = range(cr * ch + int(y0f * ch), cr * ch + max(int(y0f * ch) + 1, int(y1f * ch)))
    qtok = [r * tw + c for r in qrows for c in qcols]          # image-token indices
    qsel = torch.tensor([NT + t for t in qtok], device=device)  # +512 text offset in joint seq
    print(f"query tokens: {len(qtok)} in cell {args.m} (cell {ch}x{cw} tokens)")

    prompt_embeds, pooled, text_ids = pipe.encode_prompt(prompt=SRC_PROMPT, prompt_2=None, device=device)
    guidance = torch.tensor([args.guidance], device=device) if pipe.transformer.config.guidance_embeds else None

    sigma = args.sigma
    noise = torch.randn_like(x0_packed)
    zt = (1 - sigma) * x0_packed + sigma * noise
    timestep = torch.tensor([sigma], device=device)

    captured = {}

    class CaptureProc:
        def __init__(self, key):
            self.key = key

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
            # capture: selected image-query rows over ALL keys, then keep image-key slice
            scale = hd ** -0.5
            qs = query[:, :, qsel, :] * scale
            att = (qs @ key.transpose(-2, -1)).softmax(dim=-1)      # (B,H,Q, NT+img)
            captured[self.key] = att.mean(dim=1)[0, :, NT:].float().cpu()   # (Q, img_tokens)
            # normal output
            hs = F.scaled_dot_product_attention(query, key, value)
            hs = hs.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(query.dtype)
            enc_hs, hs = hs[:, :NT], hs[:, NT:]
            hs = attn.to_out[0](hs); hs = attn.to_out[1](hs)
            enc_hs = attn.to_add_out(enc_hs)
            return hs, enc_hs

    blocks = pipe.transformer.transformer_blocks
    for b in args.blocks:
        blocks[b].attn.processor = CaptureProc(b)

    with torch.no_grad():
        _ = pipe.transformer(hidden_states=zt, timestep=timestep, guidance=guidance,
                             encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=img_ids,
                             pooled_projections=pooled, joint_attention_kwargs=None, return_dict=False)

    base_grid = grid_img.resize((W_px // 2, H_px // 2))  # display size
    DW, DH = base_grid.size
    for b in args.blocks:
        att = captured[b].mean(dim=0)                    # (img_tokens,) avg over query patches
        heat = att.reshape(th, tw).numpy()
        # per-cell mass
        mass = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                mass[i, j] = heat[i*ch:(i+1)*ch, j*cw:(j+1)*cw].sum()
        hi = np.percentile(heat, args.pctl)
        disp = np.clip(heat / (hi + 1e-9), 0, 1) ** args.gamma
        disp = np.array(Image.fromarray(disp.astype(np.float32)).resize((DW, DH), Image.BILINEAR))

        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.imshow(base_grid)
        ax.imshow(disp, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        # cell grid lines + per-cell mass labels
        for j in range(1, 3): ax.axvline(j * DW / 3, color="w", lw=0.8, alpha=0.6)
        for i in range(1, 3): ax.axhline(i * DH / 3, color="w", lw=0.8, alpha=0.6)
        for i in range(3):
            for j in range(3):
                v = args.m if False else i*3 + j
                ax.text(j*DW/3 + 6, i*DH/3 + 20, f"v{v} {mass[i,j]:.3f}", color="white",
                        fontsize=10, weight="bold", bbox=dict(facecolor="black", alpha=0.4, pad=1))
        # query box in cell m (display coords)
        qx0 = (cc + x0f) * DW / 3; qy0 = (cr + y0f) * DH / 3
        ax.add_patch(Rectangle((qx0, qy0), (x1f - x0f) * DW / 3, (y1f - y0f) * DH / 3,
                               fill=False, edgecolor="lime", lw=2.5))
        ax.set_title(f"FLUX double-block {b} (of {len(blocks)}) — attention from cell {args.m} head box, sigma={sigma}\n"
                     f"per-cell number = fraction of query attention landing on that cell", fontsize=11)
        ax.axis("off"); fig.tight_layout()
        p = out / f"flux_attn_v{args.m}_block{b}.png"
        fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig)
        print(f"saved {p}   self-cell mass v{args.m}={mass[cr,cc]:.3f}")


if __name__ == "__main__":
    main()
