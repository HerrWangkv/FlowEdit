"""Visualize VGGT global-attention correspondence.

For a query region (e.g. the bear's head) in one view, show where VGGT's GLOBAL
(cross-view) attention blocks send that region's attention across all 9 views.
This is the direct picture behind the correspondence probe: does the frozen model's
own cross-view attention land on the corresponding physical part in other views?

We hook chosen global blocks' Attention.forward, replicate its q/k (with RoPE), and
capture the softmax attention of the query rows onto all keys -- then split the keys
back into per-frame 37x37 patch maps and overlay them on each view.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_images(dataset_yaml):
    data = yaml.load(open(dataset_yaml), Loader=yaml.FullLoader)[0]
    paths = data["input_imgs"]
    return paths, [Image.open(p).convert("RGB") for p in paths]


def preprocess(images, image_size, device):
    t = torch.stack([
        torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255.0
        for im in images
    ])
    return F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=True).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    ap.add_argument("--m", type=int, default=0, help="query view")
    ap.add_argument("--qbox", type=float, nargs=4, default=[0.10, 0.25, 0.30, 0.42],
                    help="query box x0 y0 x1 y1 in fractions of the view")
    ap.add_argument("--gblocks", type=int, nargs="+", default=[-1],
                    help="which global blocks to hook (negative = from end)")
    ap.add_argument("--pernorm", action="store_true",
                    help="normalize each view's heatmap to its own max (reveals per-view PEAK location)")
    ap.add_argument("--pctl", type=float, default=99.5,
                    help="percentile clip for contrast when pernorm")
    ap.add_argument("--gamma", type=float, default=0.6, help="gamma (<1 boosts peak contrast)")
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--out", default=".pipeline/docs/vggt_attn")
    args = ap.parse_args()

    device = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    paths, images = load_images(args.dataset_yaml)
    S = len(images)

    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

    gblocks = model.aggregator.global_blocks
    G = len(gblocks)
    sel = [b % G for b in args.gblocks]
    print(f"global blocks: {G}; hooking {sel}")

    # patch grid
    gs = args.image_size // model.aggregator.patch_size   # 518//14 = 37
    psi = model.aggregator.patch_start_idx                  # 5
    P = psi + gs * gs                                       # 1374

    # query rows: head box in view m -> patch (row,col) -> global token indices
    x0, y0, x1, y1 = args.qbox
    cols = range(int(x0 * gs), max(int(x0 * gs) + 1, int(x1 * gs)))
    rows = range(int(y0 * gs), max(int(y0 * gs) + 1, int(y1 * gs)))
    qtok = [psi + r * gs + c for r in rows for c in cols]      # within-frame token idx
    qrows = torch.tensor([args.m * P + t for t in qtok], device=device)
    print(f"query tokens: {len(qrows)} ({len(list(rows))}x{len(list(cols))} patches) in view {args.m}")

    captured = {}

    def wrap(attn_mod, key):
        def fwd(x, pos=None):
            B, N, C = x.shape
            qkv = attn_mod.qkv(x).reshape(B, N, 3, attn_mod.num_heads, attn_mod.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn_mod.q_norm(q), attn_mod.k_norm(k)
            if attn_mod.rope is not None:
                q = attn_mod.rope(q, pos)
                k = attn_mod.rope(k, pos)
            qs = q[:, :, qrows, :] * attn_mod.scale                 # (B,H,Q,d)
            att = (qs @ k.transpose(-2, -1)).softmax(dim=-1)        # (B,H,Q,N)
            captured[key] = att.mean(dim=1)[0].float().cpu()        # (Q,N) head-averaged
            xo = F.scaled_dot_product_attention(q, k, v)
            xo = xo.transpose(1, 2).reshape(B, N, C)
            return attn_mod.proj_drop(attn_mod.proj(xo))
        return fwd

    handles = []
    for b in sel:
        gblocks[b].attn.forward = wrap(gblocks[b].attn, b)

    tensors = preprocess(images, args.image_size, device)
    with torch.inference_mode():
        _ = model.aggregator(tensors.unsqueeze(0))

    # render one figure per hooked block
    for b in sel:
        att = captured[b]                       # (Q, N)
        att_q = att.mean(dim=0)                 # (N,) averaged over query patches
        # per-frame patch maps + mass + argmax peak location
        maps, mass, peaks = [], [], []
        for s in range(S):
            base = s * P + psi
            fr = att_q[base: base + gs * gs].reshape(gs, gs).numpy()
            maps.append(fr)
            mass.append(float(att_q[s * P: (s + 1) * P].sum()))
            pr, pc = np.unravel_index(fr.argmax(), fr.shape)
            peaks.append(((pc + 0.5) / gs * args.image_size, (pr + 0.5) / gs * args.image_size))
        vmax = max(m.max() for m in maps)

        fig, axes = plt.subplots(3, 3, figsize=(13, 11))
        for s, axx in enumerate(axes.flat):
            base_img = images[s].resize((args.image_size, args.image_size))
            axx.imshow(base_img)
            fr = maps[s]
            if args.pernorm:
                hi = np.percentile(fr, args.pctl)
                heat = np.clip(fr / (hi + 1e-9), 0, 1) ** args.gamma
                vlo, vhi = 0.0, 1.0
            else:
                heat = maps[s] ** args.gamma
                vlo, vhi = 0.0, float(vmax ** args.gamma)
            heat = np.array(Image.fromarray(heat.astype(np.float32)).resize((args.image_size, args.image_size), Image.BILINEAR))
            axx.imshow(heat, cmap="jet", alpha=0.55, vmin=vlo, vmax=vhi)
            axx.scatter([peaks[s][0]], [peaks[s][1]], s=90, facecolors="none", edgecolors="white", linewidths=2.2)
            tag = "QUERY VIEW" if s == args.m else ""
            axx.set_title(f"view {s}  mass={mass[s]:.3f} {tag}", fontsize=10)
            axx.axis("off")
            if s == args.m:
                from matplotlib.patches import Rectangle
                axx.add_patch(Rectangle((x0 * args.image_size, y0 * args.image_size),
                                        (x1 - x0) * args.image_size, (y1 - y0) * args.image_size,
                                        fill=False, edgecolor="lime", lw=2.5))
        fig.suptitle(f"VGGT global block {b} (of {G}) — attention from view {args.m} head box onto all views\n"
                     f"per-view mass = fraction of query attention landing on that view's patch tokens",
                     fontsize=12)
        fig.tight_layout()
        p = out / f"vggt_gattn_v{args.m}_block{b}.png"
        fig.savefig(p, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {p}   per-view mass: " + " ".join(f"{s}:{mass[s]:.3f}" for s in range(S)))


if __name__ == "__main__":
    main()
