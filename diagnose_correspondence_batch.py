"""Batch version of diagnose_correspondence: load VGGT once, sweep (layer x pair).

Characterizes whether VGGT's OWN patch features carry cross-view correspondence that
rivals its explicit depth/camera warp -- across aggregator layers [4,11,17,23] and
across an easy (adjacent) and a hard (wide-baseline) view pair, vs RoMa dense GT.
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


def all_features(model, images, device, image_size):
    """Return {block_idx: [S,g,g,C] normalized} for every cached aggregator block."""
    tensors = torch.stack([
        torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255.0
        for im in images
    ])
    tensors = F.interpolate(tensors, size=(image_size, image_size), mode="bilinear", align_corners=True).to(device)
    with torch.inference_mode():
        output_list, psi = model.aggregator(tensors.unsqueeze(0))
    feats = {}
    S = len(images)
    for i, o in enumerate(output_list):
        if o is None:
            continue
        f = o[0][:, psi:, :]                 # (S, P, C)
        P = f.shape[1]; g = int(round(P ** 0.5)); C = f.shape[-1]
        if g * g != P:
            continue
        feats[i] = F.normalize(f.reshape(S, g, g, C).float(), dim=-1)
    return feats


def eval_pair(m, n, feats_by_layer, geom, roma_cache, image_size, cert_thresh, n_query, device):
    roma_pt = Path(roma_cache) / f"roma_{m}_{n}.pt"
    roma = torch.load(roma_pt)
    flow_roma = roma["flow"].to(device)
    cert = roma["certainty"].to(device)
    H, W = roma["eval_size"]

    depth, conf, extr, intr = geom._scaled((H, W), device)
    flow_expl, valid_expl, _ = VGGTSceneGeometry._flow_between(m, n, depth, extr, intr)
    flow_expl = flow_expl[0].to(device)

    ys = torch.linspace(0, H - 1, 40, device=device).long()
    xs = torch.linspace(0, W - 1, 40, device=device).long()
    qy, qx = torch.meshgrid(ys, xs, indexing="ij")
    qy, qx = qy.reshape(-1), qx.reshape(-1)
    keep = cert[qy, qx] > cert_thresh
    qy, qx = qy[keep], qx[keep]
    if len(qy) > n_query:
        idx = torch.randperm(len(qy), device=device)[:n_query]
        qy, qx = qy[idx], qx[idx]

    gt_x = qx.float() + flow_roma[0, qy, qx]
    gt_y = qy.float() + flow_roma[1, qy, qx]
    ex_x = qx.float() + flow_expl[0, qy, qx]
    ex_y = qy.float() + flow_expl[1, qy, qx]

    def ee(px_, py_):
        return torch.sqrt(((px_ - gt_x) / W) ** 2 + ((py_ - gt_y) / H) ** 2)

    def stats(e):
        return dict(median=float(e.median()), mean=float(e.mean()),
                    pck05=float((e < 0.05).float().mean()), pck10=float((e < 0.10).float().mean()))

    rows = {"nq": int(len(qy)), "expl": stats(ee(ex_x, ex_y))}
    for L, feat in feats_by_layer.items():
        g = feat.shape[1]
        fn = feat[n].reshape(-1, feat.shape[-1])
        py = (qy.float() / (H - 1) * (g - 1)).round().long().clamp(0, g - 1)
        px = (qx.float() / (W - 1) * (g - 1)).round().long().clamp(0, g - 1)
        fq = feat[m][py, px]
        nn = (fq @ fn.T).argmax(dim=1)
        ft_x = (nn % g).float() / (g - 1) * (W - 1)
        ft_y = (nn // g).float() / (g - 1) * (H - 1)
        rows[f"feat_L{L}"] = stats(ee(ft_x, ft_y))
    rows["gridfloor"] = 1.0 / (next(iter(feats_by_layer.values())).shape[1] - 1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    ap.add_argument("--pairs", default="4-3,0-6,0-4", help="comma list of m-n")
    ap.add_argument("--roma_cache", default=".pipeline/roma_cache")
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--cert_thresh", type=float, default=0.5)
    ap.add_argument("--n_query", type=int, default=800)
    ap.add_argument("--out", default=".pipeline/correspondence")
    args = ap.parse_args()

    device = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    paths, images = load_images(args.dataset_yaml)

    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    geom = estimate_vggt_geometry(images, device, image_size=args.image_size, model=model)
    feats = all_features(model, images, device, args.image_size)
    print(f"cached feature layers: {sorted(feats.keys())}; grid {next(iter(feats.values())).shape[1]}")

    pairs = [tuple(int(x) for x in p.split("-")) for p in args.pairs.split(",")]
    for m, n in pairs:
        roma_pt = Path(args.roma_cache) / f"roma_{m}_{n}.pt"
        if not roma_pt.exists():
            print(f"[skip {m}<-{n}] missing {roma_pt}")
            continue
        r = eval_pair(m, n, feats, geom, args.roma_cache, args.image_size,
                      args.cert_thresh, args.n_query, device)
        print(f"\n=== pair m={m} <- n={n}  (nq={r['nq']}, gridfloor={r['gridfloor']:.4f}) ===")
        print(f"{'method':>10} {'medEE':>8} {'meanEE':>8} {'PCK.05':>7} {'PCK.10':>7}")
        for k in ["expl"] + [f"feat_L{L}" for L in sorted(feats.keys())]:
            s = r[k]
            print(f"{k:>10} {s['median']:8.4f} {s['mean']:8.4f} {s['pck05']:7.3f} {s['pck10']:7.3f}")


if __name__ == "__main__":
    main()
