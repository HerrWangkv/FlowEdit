"""Quantify VGGT GLOBAL-ATTENTION as cross-view correspondence, vs RoMa GT, per block.

Settles the eyeball debate. For a view pair (m<-n): take a grid of query points in
frame m (RoMa high-certainty), read each global block's attention from that query token,
restrict the keys to frame n's patch tokens, and take argmax -> predicted match in n.
Endpoint error vs RoMa GT, per global block. Compares against the feature-NN readout
and the explicit warp already measured in diagnose_correspondence_batch.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from mvflow.geometry import estimate_vggt_geometry, VGGTSceneGeometry


def load_images(dataset_yaml):
    data = yaml.load(open(dataset_yaml), Loader=yaml.FullLoader)[0]
    return [Image.open(p).convert("RGB") for p in data["input_imgs"]]


def preprocess(images, image_size, device):
    t = torch.stack([torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255.0
                     for im in images])
    return F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=True).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    ap.add_argument("--pairs", default="4-3,0-4,0-6")
    ap.add_argument("--roma_cache", default=".pipeline/roma_cache")
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--cert_thresh", type=float, default=0.5)
    ap.add_argument("--n_query", type=int, default=400)
    args = ap.parse_args()

    device = torch.device("cuda")
    images = load_images(args.dataset_yaml)
    S = len(images)

    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    geom = estimate_vggt_geometry(images, device, image_size=args.image_size, model=model)

    gblocks = model.aggregator.global_blocks
    G = len(gblocks)
    gs = args.image_size // model.aggregator.patch_size    # 37
    psi = model.aggregator.patch_start_idx                 # 5
    P = psi + gs * gs                                       # 1374

    # We hook every global block; each stores attention (heads-averaged) for a set of
    # query rows we set just before the forward pass.
    qrows_holder = {"idx": None}
    captured = {}

    def wrap(attn_mod, b):
        def fwd(x, pos=None):
            B, N, C = x.shape
            qkv = attn_mod.qkv(x).reshape(B, N, 3, attn_mod.num_heads, attn_mod.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn_mod.q_norm(q), attn_mod.k_norm(k)
            if attn_mod.rope is not None:
                q = attn_mod.rope(q, pos); k = attn_mod.rope(k, pos)
            qi = qrows_holder["idx"]
            qs = q[:, :, qi, :] * attn_mod.scale
            att = (qs @ k.transpose(-2, -1)).softmax(dim=-1)     # (B,H,Q,N)
            captured[b] = att.mean(dim=1)[0].float()             # (Q,N) on-device
            xo = F.scaled_dot_product_attention(q, k, v)
            xo = xo.transpose(1, 2).reshape(B, N, C)
            return attn_mod.proj_drop(attn_mod.proj(xo))
        return fwd

    for b in range(G):
        gblocks[b].attn.forward = wrap(gblocks[b].attn, b)

    tensors = preprocess(images, args.image_size, device)

    pairs = [tuple(int(x) for x in p.split("-")) for p in args.pairs.split(",")]
    for m, n in pairs:
        roma_pt = Path(args.roma_cache) / f"roma_{m}_{n}.pt"
        if not roma_pt.exists():
            print(f"[skip {m}<-{n}] missing {roma_pt}"); continue
        roma = torch.load(roma_pt)
        flow = roma["flow"].to(device); cert = roma["certainty"].to(device)
        H, W = roma["eval_size"]

        # query grid in frame m at patch-center resolution, keep high-certainty
        ys = torch.linspace(0, H - 1, 40, device=device).long()
        xs = torch.linspace(0, W - 1, 40, device=device).long()
        qy, qx = torch.meshgrid(ys, xs, indexing="ij")
        qy, qx = qy.reshape(-1), qx.reshape(-1)
        keep = cert[qy, qx] > args.cert_thresh
        qy, qx = qy[keep], qx[keep]
        if len(qy) > args.n_query:
            idx = torch.randperm(len(qy), device=device)[:args.n_query]
            qy, qx = qy[idx], qx[idx]

        # query token indices (patch containing each query point) in frame m
        pr = (qy.float() / (H - 1) * (gs - 1)).round().long().clamp(0, gs - 1)
        pc = (qx.float() / (W - 1) * (gs - 1)).round().long().clamp(0, gs - 1)
        qrows_holder["idx"] = (m * P + psi + pr * gs + pc).to(device)

        with torch.inference_mode():
            _ = model.aggregator(tensors.unsqueeze(0))

        gt_x = qx.float() + flow[0, qy, qx]
        gt_y = qy.float() + flow[1, qy, qx]

        # explicit warp for reference
        depth, conf, extr, intr = geom._scaled((H, W), device)
        fe, _, _ = VGGTSceneGeometry._flow_between(m, n, depth, extr, intr)
        fe = fe[0].to(device)
        ex_x = qx.float() + fe[0, qy, qx]; ex_y = qy.float() + fe[1, qy, qx]

        def stats(px_, py_):
            e = torch.sqrt(((px_ - gt_x) / W) ** 2 + ((py_ - gt_y) / H) ** 2)
            return float(e.median()), float(e.mean()), float((e < 0.05).float().mean()), float((e < 0.10).float().mean())

        print(f"\n=== pair m={m} <- n={n}  (nq={len(qy)}, patch-grid floor={1.0/(gs-1):.4f}) ===")
        print(f"{'method':>16} {'medEE':>8} {'meanEE':>8} {'PCK.05':>7} {'PCK.10':>7}")
        me = stats(ex_x, ex_y)
        print(f"{'explicit warp':>16} {me[0]:8.4f} {me[1]:8.4f} {me[2]:7.3f} {me[3]:7.3f}")
        # attention argmax onto frame n's patch tokens, per global block
        base_n = n * P + psi
        best = None
        for b in range(G):
            att = captured[b]                          # (Q, N)
            sub = att[:, base_n: base_n + gs * gs]     # (Q, 37*37) keys in frame n
            nn = sub.argmax(dim=1)
            axx = (nn % gs).float() / (gs - 1) * (W - 1)
            ayy = (nn // gs).float() / (gs - 1) * (H - 1)
            s = stats(axx, ayy)
            if best is None or s[2] > best[1][2]:
                best = (b, s)
            if b % 3 == 0 or b >= G - 4:
                print(f"{'gblock ' + str(b):>16} {s[0]:8.4f} {s[1]:8.4f} {s[2]:7.3f} {s[3]:7.3f}")
        print(f"  >> best block by PCK.05: gblock {best[0]}  PCK.05={best[1][2]:.3f} medEE={best[1][0]:.4f}")


if __name__ == "__main__":
    main()
