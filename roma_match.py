"""Isolated RoMa dense-matching pass (runs with /app/.romadeps torch, NOT the FLUX stack).

Computes RoMa dense correspondence + certainty for the requested view pairs and saves each
to a .pt at eval resolution, for the VGGT/FLUX container to consume (W1.2 audit, W1.3 B5).

For each ordered pair (m, n) [target m, source n] we store a *sampling flow* in the same
convention as mvflow.geometry: flow[(m,n)] such that warp(source_n, flow) lands on view m,
i.e. flow(x_m) = match_in_n(x_m) - x_m, plus per-pixel certainty in [0,1].

Run (inside container):
    PYTHONPATH=/app/.romadeps python roma_match.py --pairs 3,4 0,8 --out .pipeline/roma_cache
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    ap.add_argument("--pairs", nargs="+", required=True, help="ordered target,source pairs e.g. 3,4 0,8")
    ap.add_argument("--eval_size", type=int, nargs=2, default=(736, 992))
    ap.add_argument("--device_number", type=int, default=0)
    ap.add_argument("--out", default=".pipeline/roma_cache")
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    H, W = int(args.eval_size[0]), int(args.eval_size[1])
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    data = yaml.load(open(args.dataset_yaml), Loader=yaml.FullLoader)[0]
    paths = data["input_imgs"]

    from romatch import roma_outdoor

    # use_custom_corr=False -> pure-torch local correlation (the compiled `local_corr`
    # CUDA extension is not built in this container). symmetric=False -> clean batched
    # A->B warp (1,H,W,4) + certainty (1,H,W).
    roma = roma_outdoor(device=device, use_custom_corr=False, symmetric=False)

    pairs = [tuple(int(v) for v in p.split(",")) for p in args.pairs]
    for (m, n) in pairs:
        # RoMa: match(imA_path, imB_path) -> warp (HW,HW,4) in [-1,1] normalized coords, and
        # certainty (HW,HW). imA=target m, imB=source n. warp[...,:2]=A grid, warp[...,2:]=B match.
        warp, certainty = roma.match(paths[m], paths[n], device=device)
        if warp.ndim == 4:      # (1,H,W,4) non-symmetric batched
            warp = warp[0]
        if certainty.ndim == 3:  # (1,H,W)
            certainty = certainty[0]
        # sample onto our eval grid: RoMa returns at its own resolution; get dense A->B at (H,W).
        warp_hw = torch.nn.functional.interpolate(
            warp.permute(2, 0, 1)[None], size=(H, W), mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)  # (H,W,4)
        cert_hw = torch.nn.functional.interpolate(
            certainty[None, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0]  # (H,W)
        # normalized B-match coords -> pixel coords in source n, then to sampling flow.
        bx = (warp_hw[..., 2] + 1) * 0.5 * (W - 1)
        by = (warp_hw[..., 3] + 1) * 0.5 * (H - 1)
        yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        flow = torch.stack((bx - xx, by - yy), dim=0).float().cpu()  # (2,H,W), target->source sampling
        torch.save({"flow": flow, "certainty": cert_hw.float().cpu(), "pair": (m, n),
                    "eval_size": (H, W)}, out_dir / f"roma_{m}_{n}.pt")
        c = cert_hw
        print(f"saved roma_{m}_{n}.pt  certainty median={float(c.median()):.3f} "
              f"frac>0.5={float((c>0.5).float().mean()):.3f} "
              f"flow_absmed={float(flow.abs().median()):.2f}px")
    print("Done")


if __name__ == "__main__":
    main()
