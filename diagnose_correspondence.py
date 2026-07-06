"""Is the good cross-view correspondence already inside VGGT's attention/features?

VGGT's explicit depth/camera warp is imprecise (6-10px, W0-W2 audit), but its global-attention
blocks may still carry clean cross-view correspondence. This probe compares, for an adjacent
native bear-view pair (m -> n), three correspondence sources against RoMa dense GT:

  - RoMa dense match          (GT, run separately via roma_match.py)
  - VGGT explicit warp        (VGGTSceneGeometry._flow_between: depth+camera reprojection)
  - VGGT feature cosine-NN    (DIFT-style: nearest neighbour in global-block token features)

Metric: endpoint error (fraction of image size) vs RoMa on high-certainty query points, plus
PCK@{0.05,0.1}. The decisive question: does VGGT-feature correspondence beat VGGT's own
explicit warp and approach RoMa -- i.e. is the usable geometry latent in the attention.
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
    paths = data["input_imgs"]
    return paths, [Image.open(p).convert("RGB") for p in paths]


def vggt_features(model, images, device, image_size, layer):
    """Return per-frame patch features [S, h, w, C] from a chosen aggregator block."""
    tensors = torch.stack([
        torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255.0
        for im in images
    ])
    tensors = F.interpolate(tensors, size=(image_size, image_size), mode="bilinear", align_corners=True).to(device)
    with torch.inference_mode():
        # aggregator expects (B, S, 3, H, W); one scene of S frames -> B=1
        output_list, patch_start_idx = model.aggregator(tensors.unsqueeze(0))
    # only a few blocks are cached (non-None); each is (B, S, P, C) with B=1
    cached = [i for i, o in enumerate(output_list) if o is not None]
    L = cached[layer]
    feat = output_list[L][0]                 # (S, P, C)  drop batch dim
    feat = feat[:, patch_start_idx:, :]      # (S, P_patch, C)  drop special tokens
    S = len(images)
    P = feat.shape[1]
    g = int(round(P ** 0.5))
    C = feat.shape[-1]
    assert g * g == P, f"patch count {P} is not a square grid"
    feat = feat.reshape(S, g, g, C).float()
    feat = F.normalize(feat, dim=-1)
    return feat, cached, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    ap.add_argument("--m", type=int, default=4, help="target view")
    ap.add_argument("--n", type=int, default=3, help="source view")
    ap.add_argument("--roma_cache", default=".pipeline/roma_cache")
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--layer", type=int, default=-1, help="index into cached aggregator outputs")
    ap.add_argument("--cert_thresh", type=float, default=0.5)
    ap.add_argument("--n_query", type=int, default=800)
    ap.add_argument("--out", default=".pipeline/correspondence")
    args = ap.parse_args()

    device = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    m, n = args.m, args.n

    paths, images = load_images(args.dataset_yaml)

    # --- RoMa GT ---
    roma_pt = Path(args.roma_cache) / f"roma_{m}_{n}.pt"
    if not roma_pt.exists():
        raise FileNotFoundError(f"{roma_pt} missing; run: PYTHONPATH=/app/.romadeps python roma_match.py --pairs {m},{n} --out {args.roma_cache}")
    roma = torch.load(roma_pt)
    flow_roma = roma["flow"]                 # (2,H,W) target->source sampling flow
    cert = roma["certainty"]                 # (H,W)
    H, W = roma["eval_size"]
    flow_roma = flow_roma.to(device); cert = cert.to(device)

    # --- VGGT explicit warp ---
    model = None
    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    geom = estimate_vggt_geometry(images, device, image_size=args.image_size, model=model)
    depth, conf, extr, intr = geom._scaled((H, W), device)
    flow_expl, valid_expl, _ = VGGTSceneGeometry._flow_between(m, n, depth, extr, intr)
    flow_expl = flow_expl[0].to(device)      # (2,H,W)

    # --- VGGT features ---
    feat, cached, L = vggt_features(model, images, device, args.image_size, args.layer)
    g = feat.shape[1]
    print(f"cached aggregator layers: {cached}; using L={L}; feature grid {g}x{g}")
    fm = feat[m].reshape(-1, feat.shape[-1])   # (g*g, C)
    fn = feat[n]                                # (g,g,C)

    # --- query points on a grid over view m, keep high-certainty ---
    ys = torch.linspace(0, H - 1, 40, device=device).long()
    xs = torch.linspace(0, W - 1, 40, device=device).long()
    qy, qx = torch.meshgrid(ys, xs, indexing="ij")
    qy, qx = qy.reshape(-1), qx.reshape(-1)
    keep = cert[qy, qx] > args.cert_thresh
    qy, qx = qy[keep], qx[keep]
    if len(qy) > args.n_query:
        idx = torch.randperm(len(qy), device=device)[:args.n_query]
        qy, qx = qy[idx], qx[idx]
    print(f"query points (cert>{args.cert_thresh}): {len(qy)}")

    # GT match in n
    gt_x = qx.float() + flow_roma[0, qy, qx]
    gt_y = qy.float() + flow_roma[1, qy, qx]

    # explicit-warp match in n
    ex_x = qx.float() + flow_expl[0, qy, qx]
    ex_y = qy.float() + flow_expl[1, qy, qx]

    # feature match in n: m's feature at query patch -> cosine-NN over n's feature grid
    py = (qy.float() / (H - 1) * (g - 1)).round().long().clamp(0, g - 1)
    px = (qx.float() / (W - 1) * (g - 1)).round().long().clamp(0, g - 1)
    fq = feat[m][py, px]                       # (Q, C)
    sims = fq @ fn.reshape(-1, feat.shape[-1]).T   # (Q, g*g)
    nn = sims.argmax(dim=1)
    nyy = (nn // g).float(); nxx = (nn % g).float()
    ft_x = nxx / (g - 1) * (W - 1)
    ft_y = nyy / (g - 1) * (H - 1)

    def ee(px_, py_):
        dx = (px_ - gt_x) / W
        dy = (py_ - gt_y) / H
        return torch.sqrt(dx * dx + dy * dy)

    ee_expl = ee(ex_x, ex_y)
    ee_feat = ee(ft_x, ft_y)

    def stats(e):
        return dict(median=float(e.median()), mean=float(e.mean()),
                    pck05=float((e < 0.05).float().mean()), pck10=float((e < 0.10).float().mean()))

    s_expl, s_feat = stats(ee_expl), stats(ee_feat)
    print(f"\n=== correspondence EE vs RoMa GT (pair m={m}<-n={n}, normalized by image size) ===")
    print(f"{'method':>22} {'medianEE':>9} {'meanEE':>8} {'PCK@.05':>8} {'PCK@.10':>8}")
    print(f"{'VGGT explicit warp':>22} {s_expl['median']:9.4f} {s_expl['mean']:8.4f} {s_expl['pck05']:8.3f} {s_expl['pck10']:8.3f}")
    print(f"{'VGGT feature NN':>22} {s_feat['median']:9.4f} {s_feat['mean']:8.4f} {s_feat['pck05']:8.3f} {s_feat['pck10']:8.3f}")
    print(f"  (feature grid quantization floor ~ {1.0/(g-1):.4f})")

    torch.save(dict(pair=(m, n), layer=L, grid=g, ee_expl=ee_expl.cpu(), ee_feat=ee_feat.cpu(),
                    stats_expl=s_expl, stats_feat=s_feat), out / f"corr_{m}_{n}.pt")
    print(f"saved -> {out}/corr_{m}_{n}.pt")


if __name__ == "__main__":
    main()
