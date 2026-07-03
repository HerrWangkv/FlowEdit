"""W0 — VGGT warp accuracy audit (plan §3f). Pure read-only diagnostic.

Does NOT touch any method code, yaml, or edit outputs. Answers whether the ~0.084 Ph
photometric floor (source-to-source warp residual) is a physical floor (view-dependent
shading / non-Lambertian stone) or a geometric one (systematically wrong VGGT warps).

Audits (all on the source images, using the exact eval-side edge params):
  1. Photometric floor decomposition: per-edge trusted-region L1/PSNR of warp(src_n)->src_m,
     bucketed by view distance |m-n|; masked-in vs masked-out residual.
  2. Cycle-error distribution: per-edge forward-backward projection error median/P90 (px),
     bucketed; fraction over the 2.0px gate.
  3. Reference matcher (SIFT+RANSAC pseudo-GT; RoMaV2/kornia/cv2 not preinstalled — see
     ledger note): VGGT-warp vs matched-point deviation on near/mid/far pairs (px).
  4. Resolution chain: VGGT 518 prediction -> latent res / eval res interpolation error.
  5. Visualization: checkerboard overlay + residual heatmap for near/mid/far pairs.

Self-check: identity warp (zero flow) residual must be ~0 (script-correctness sanity).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from mvflow.evaluation import image_batch
from mvflow.geometry import estimate_vggt_geometry, warp_tensor


def crop_to_multiple(image, multiple=16):
    w, h = image.width - image.width % multiple, image.height - image.height % multiple
    return image.crop((0, 0, w, h))


def psnr_from_mse(mse):
    mse = max(float(mse), 1e-12)
    return 10.0 * np.log10(1.0 / mse)


def build_flow_map(geometry, field_size, device, cycle_threshold, depth_tol):
    """Return {(m,n): (flow, weight)} for all ordered pairs at ``field_size``."""
    edges = geometry.build_edges(field_size, device, edge_mode="all",
                                 cycle_threshold=cycle_threshold, depth_relative_tolerance=depth_tol)
    return {(e.target, e.source): (e.flow, e.weight) for e in edges}


def audit_photometric_floor(images_batch, flow_map, num_views):
    """Per-edge trusted-region L1/PSNR of warp(src_n)->src_m, bucketed by |m-n|."""
    buckets = {}          # dist -> list of (l1_in, mse_in, l1_out, coverage)
    weighted_num, weighted_den = 0.0, 0.0  # reproduce the Ph floor exactly
    for (m, n), (flow, weight) in flow_map.items():
        warped = warp_tensor(images_batch[n : n + 1], flow)
        residual = (images_batch[m : m + 1] - warped).abs().mean(1, keepdim=True)  # (1,1,H,W)
        gate = (weight > 0).float()
        cov = float(gate.mean())
        inside = float((residual * gate).sum() / gate.sum().clamp_min(1e-6))
        outside = float((residual * (1 - gate)).sum() / (1 - gate).sum().clamp_min(1e-6))
        mse_in = float(((images_batch[m : m + 1] - warped).pow(2).mean(1, keepdim=True) * gate).sum()
                       / gate.sum().clamp_min(1e-6))
        buckets.setdefault(abs(m - n), []).append((inside, mse_in, outside, cov))
        # Ph floor: weighted by the trust map (matches global_ph_loss on source vs source).
        weighted_num += float((weight * residual).sum())
        weighted_den += float(weight.sum())
    ph_floor = weighted_num / max(weighted_den, 1e-8)
    return buckets, ph_floor


def audit_cycle(geometry, field_size, device, cycle_threshold, depth_tol, num_views):
    """Per-edge forward-backward projection error (px) distribution, bucketed by |m-n|."""
    depth, confidence, extrinsics, intrinsics = geometry._scaled(field_size, device)
    flows = {}
    for m in range(num_views):
        for n in range(num_views):
            if m != n:
                flows[(m, n)], _, _ = geometry._flow_between(m, n, depth, extrinsics, intrinsics)
    buckets = {}
    for m in range(num_views):
        for n in range(num_views):
            if m == n:
                continue
            reverse_warped = warp_tensor(flows[(n, m)], flows[(m, n)])
            cyc = (flows[(m, n)] + reverse_warped).square().sum(1, keepdim=True).sqrt()  # (1,1,H,W) px
            _, weight = flow_map_cached[(m, n)]
            gate = (weight > 0)
            vals = cyc[gate] if gate.any() else cyc.flatten()
            buckets.setdefault(abs(m - n), []).append(
                (float(vals.median()), float(torch.quantile(vals, 0.90)),
                 float((vals > cycle_threshold).float().mean()))
            )
    return buckets


def audit_resolution(geometry, native_size, latent_size, eval_size, device, num_views):
    """Interpolation error: native-518 flow upsampled to eval vs flow computed at eval."""
    def flows_at(size):
        depth, _, extr, intr = geometry._scaled(size, device)
        out = {}
        for m in range(num_views):
            for n in range(num_views):
                if m != n:
                    out[(m, n)], _, _ = geometry._flow_between(m, n, depth, extr, intr)
        return out

    native = flows_at(native_size)
    results = {}
    for label, size in (("latent", latent_size), ("eval", eval_size)):
        direct = flows_at(size)
        sh, sw = size
        nh, nw = native_size
        diffs = []
        for key, flow_direct in direct.items():
            up = F.interpolate(native[key], size=size, mode="bilinear", align_corners=True)
            up = up.clone()
            up[:, 0] *= sw / nw
            up[:, 1] *= sh / nh
            d = (flow_direct - up).square().sum(1, keepdim=True).sqrt()  # px at this res
            diffs.append(d.flatten())
        alld = torch.cat(diffs).cpu().numpy()
        results[label] = (float(np.median(alld)), float(np.percentile(alld, 90)), size)
    return results


def audit_reference(images_pil, geometry, flow_map, eval_size, device, pairs):
    """SIFT+RANSAC pseudo-GT: VGGT-warp vs matched-point deviation (px) on given pairs.

    Reports deviations over ALL RANSAC-inlier matches and, separately, restricted to the
    VGGT **trust region** (weight>0 at the keypoint) — the plan's "high-confidence region"
    restriction, which isolates whether the warp is wrong where the method actually uses it.
    """
    try:
        import cv2
    except Exception as exc:  # pragma: no cover
        return None, f"no matcher available ({exc})"
    depth, _, extr, intr = geometry._scaled(eval_size, device)
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher()
    rows = []
    resized = [np.array(img.resize((eval_size[1], eval_size[0]), Image.BILINEAR).convert("L"))
               for img in images_pil]
    for (m, n) in pairs:
        kp_m, des_m = sift.detectAndCompute(resized[m], None)
        kp_n, des_n = sift.detectAndCompute(resized[n], None)
        if des_m is None or des_n is None:
            rows.append((m, n, 0, 0, float("nan"), float("nan"), float("nan"), float("nan"))); continue
        matches = bf.knnMatch(des_m, des_n, k=2)
        good = [a for a, b in matches if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            rows.append((m, n, len(good), 0, float("nan"), float("nan"), float("nan"), float("nan"))); continue
        pts_m = np.float32([kp_m[g.queryIdx].pt for g in good])
        pts_n = np.float32([kp_n[g.trainIdx].pt for g in good])
        _, inliers = cv2.findFundamentalMat(pts_m, pts_n, cv2.FM_RANSAC, 1.0, 0.99)
        if inliers is None:
            rows.append((m, n, len(good), 0, float("nan"), float("nan"), float("nan"), float("nan"))); continue
        inliers = inliers.ravel().astype(bool)
        pts_m, pts_n = pts_m[inliers], pts_n[inliers]
        flow_mn = flow_map[(m, n)][0][0].cpu().numpy()  # (2,H,W) target=m, source=n
        trust = (flow_map[(m, n)][1][0, 0] > 0).cpu().numpy()  # (H,W) VGGT trust gate
        H, W = eval_size
        devs, devs_trust = [], []
        for (xm, ym), (xn, yn) in zip(pts_m, pts_n):
            xi, yi = int(round(xm)), int(round(ym))
            if not (0 <= xi < W and 0 <= yi < H):
                continue
            d = ((xm + float(flow_mn[0, yi, xi]) - xn) ** 2
                 + (ym + float(flow_mn[1, yi, xi]) - yn) ** 2) ** 0.5
            devs.append(d)
            if trust[yi, xi]:
                devs_trust.append(d)
        devs = np.array(devs)
        med = float(np.median(devs)) if len(devs) else float("nan")
        p90 = float(np.percentile(devs, 90)) if len(devs) else float("nan")
        tmed = float(np.median(devs_trust)) if devs_trust else float("nan")
        tp90 = float(np.percentile(devs_trust, 90)) if devs_trust else float("nan")
        rows.append((m, n, len(devs), len(devs_trust), med, p90, tmed, tp90))
    return rows, "SIFT+RANSAC (fundamental-matrix inliers)"


def save_visuals(images_batch, flow_map, pairs, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, (m, n) in pairs.items():
        flow, weight = flow_map[(m, n)]
        warped = warp_tensor(images_batch[n : n + 1], flow)[0].clamp(0, 1)
        target = images_batch[m][0:3] if images_batch[m].ndim == 3 else images_batch[m]
        target = images_batch[m].clamp(0, 1)
        H, W = target.shape[-2:]
        block = max(H // 16, 8)
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        checker = (((yy // block) + (xx // block)) % 2).to(target.device).float()
        overlay = checker * target + (1 - checker) * warped
        residual = (target - warped).abs().mean(0)  # (H,W)
        heat = torch.stack([residual.clamp(0, 0.3) / 0.3,
                            torch.zeros_like(residual),
                            1 - (residual.clamp(0, 0.3) / 0.3)], dim=0)
        for name, ten in (("checker", overlay), ("residual", heat)):
            arr = (ten.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            Image.fromarray(arr).save(out_dir / f"{label}_{m}_{n}_{name}.png")


def audit_roma(flow_map, eval_size, device, roma_dir, cert_thr, out_dir):
    """W1.2: dense VGGT-vs-RoMa deviation in the object region (VGGT trust>0 & RoMa cert>thr)."""
    roma_dir = Path(roma_dir)
    files = sorted(roma_dir.glob("roma_*.pt"))
    rows = []
    for f in files:
        blob = torch.load(f, map_location="cpu")
        m, n = blob["pair"]
        if (m, n) not in flow_map:
            continue
        vggt_flow, weight = flow_map[(m, n)]
        vggt_flow = vggt_flow[0].to(device)            # (2,H,W)
        roma_flow = blob["flow"].to(device)            # (2,H,W)
        certainty = blob["certainty"].to(device)       # (H,W)
        trust = (weight[0, 0] > 0).to(device)
        region = trust & (certainty > cert_thr)
        dev = (vggt_flow - roma_flow).square().sum(0).sqrt()  # (H,W) px
        n_reg = int(region.sum())
        if n_reg < 50:
            rows.append((m, n, n_reg, float("nan"), float("nan"), float(trust.float().mean()),
                         float((certainty > cert_thr).float().mean())))
            continue
        vals = dev[region]
        rows.append((m, n, n_reg, float(vals.median()), float(torch.quantile(vals.float(), 0.90)),
                     float(trust.float().mean()), float((certainty > cert_thr).float().mean())))
        # spatial error heatmap over the region (blue=aligned, red=large; gray=outside region)
        heat = dev.clamp(0, 15) / 15
        rgb = torch.stack([heat, torch.zeros_like(heat), 1 - heat], 0)
        rgb = region.float() * rgb + (1 - region.float()) * 0.15
        arr = (rgb.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(Path(out_dir) / f"romadev_{m}_{n}.png")
    return rows


def save_trust_masked_visuals(images_batch, flow_map, pairs, out_dir):
    """W1.0: checkerboard restricted to the trust>0 region (dim the rest).

    Answers how much visible misalignment falls inside the region the consensus actually
    consumes: outside trust is dimmed to 25% so the eye reads only the consumed area.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, (m, n) in pairs.items():
        flow, weight = flow_map[(m, n)]
        warped = warp_tensor(images_batch[n : n + 1], flow)[0].clamp(0, 1)
        target = images_batch[m].clamp(0, 1)
        H, W = target.shape[-2:]
        block = max(H // 24, 6)
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        checker = (((yy // block) + (xx // block)) % 2).to(target.device).float()
        overlay = checker * target + (1 - checker) * warped
        trust = (weight[0, 0] > 0).float()
        # trust region at full brightness with a green tint boundary; rest dimmed to 25%.
        display = trust * overlay + (1 - trust) * (0.25 * overlay)
        arr = (display.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(out_dir / f"trustmask_{label}_{m}_{n}_checker.png")
        cov = float(trust.mean())
        print(f"  trust-masked {label} ({m},{n}): trust coverage = {cov:.3f}")


flow_map_cached = None


def main():
    global flow_map_cached
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--eval_size", type=int, nargs=2, default=(736, 992))
    parser.add_argument("--cycle_threshold", type=float, default=2.0)
    parser.add_argument("--depth_tol", type=float, default=0.08)
    parser.add_argument("--vggt_image_size", type=int, default=518)
    parser.add_argument("--out_dir", default=".pipeline/warp_audit")
    parser.add_argument("--w10_only", action="store_true",
                        help="W1.0: only the trust-masked checkerboards for (3,4)/(0,8), then exit")
    parser.add_argument("--roma_audit", action="store_true",
                        help="W1.2: dense VGGT-vs-RoMa deviation audit from --roma_dir, then exit")
    parser.add_argument("--roma_dir", default=".pipeline/roma_cache")
    parser.add_argument("--roma_cert_thr", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    data = yaml.load(open(args.dataset_yaml), Loader=yaml.FullLoader)[0]
    # Match evaluate_edits exactly (open images directly, no crop) so the Ph floor and the
    # eval-side geometry reproduce; the FLUX-pipeline mult-of-16 crop only affects latent res.
    images_pil = [Image.open(p).convert("RGB") for p in data["input_imgs"]]
    num_views = len(images_pil)
    eval_size = (int(args.eval_size[0]), int(args.eval_size[1]))
    img_w, img_h = images_pil[0].width, images_pil[0].height
    latent_size = (img_h // 8, img_w // 8)
    native_size = (args.vggt_image_size, args.vggt_image_size)
    print(f"views={num_views} image={img_h}x{img_w} latent={latent_size} eval={eval_size} "
          f"native={native_size} cycle_thr={args.cycle_threshold} depth_tol={args.depth_tol}")

    geometry = estimate_vggt_geometry(images_pil, device, image_size=args.vggt_image_size)
    images_batch = image_batch(images_pil, eval_size, device)  # (N,3,H,W) in [0,1]

    # --- self-check: identity (zero) warp must be a near-exact no-op ---
    zero_flow = torch.zeros(1, 2, *eval_size, device=device)
    id_resid = float((images_batch[0:1] - warp_tensor(images_batch[0:1], zero_flow)).abs().mean())
    print(f"[self-check] identity-warp residual = {id_resid:.2e} (must be ~0)")
    assert id_resid < 1e-6, "identity warp is not a no-op — script/geometry bug"

    flow_map = build_flow_map(geometry, eval_size, device, args.cycle_threshold, args.depth_tol)
    flow_map_cached = flow_map

    if args.w10_only:
        print("\n=== W1.0: trust-masked checkerboards (only trust>0 shown at full brightness) ===")
        save_trust_masked_visuals(images_batch, flow_map, {"near": (3, 4), "far": (0, 8)}, Path(args.out_dir))
        print(f"saved to {args.out_dir}\nDone")
        return

    if args.roma_audit:
        print(f"\n=== W1.2: dense VGGT-vs-RoMa deviation (object region: trust>0 & cert>{args.roma_cert_thr}) ===")
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        rows = audit_roma(flow_map, eval_size, device, args.roma_dir, args.roma_cert_thr, args.out_dir)
        print(f"{'pair':>7} {'|m-n|':>5} {'reg_px':>8} {'dev_med':>8} {'dev_P90':>8} "
              f"{'trust_cov':>9} {'cert_cov':>8}")
        for (m, n, npx, med, p90, tcov, ccov) in rows:
            print(f"  ({m},{n}) {abs(m-n):>5} {npx:>8} {med:>8.2f} {p90:>8.2f} {tcov:>9.3f} {ccov:>8.3f}")
        print(f"saved deviation heatmaps to {args.out_dir}\nDone")
        return

    print("\n=== AUDIT 1: photometric floor decomposition (eval res) ===")
    buckets, ph_floor = audit_photometric_floor(images_batch, flow_map, num_views)
    print(f"reproduced Ph floor (weighted) = {ph_floor:.4f}  (B4 SOURCE row Ph = 0.0842)")
    print(f"{'|m-n|':>5} {'edges':>5} {'L1_in':>8} {'PSNR_in':>8} {'L1_out':>8} {'coverage':>9}")
    for dist in sorted(buckets):
        rows = buckets[dist]
        l1_in = np.mean([r[0] for r in rows]); mse_in = np.mean([r[1] for r in rows])
        l1_out = np.mean([r[2] for r in rows]); cov = np.mean([r[3] for r in rows])
        print(f"{dist:>5} {len(rows):>5} {l1_in:>8.4f} {psnr_from_mse(mse_in):>8.2f} "
              f"{l1_out:>8.4f} {cov:>9.3f}")

    print("\n=== AUDIT 2: cycle-error distribution (eval res, px) ===")
    cyc = audit_cycle(geometry, eval_size, device, args.cycle_threshold, args.depth_tol, num_views)
    print(f"{'|m-n|':>5} {'edges':>5} {'median':>8} {'P90':>8} {'frac>thr':>9}")
    for dist in sorted(cyc):
        rows = cyc[dist]
        print(f"{dist:>5} {len(rows):>5} {np.mean([r[0] for r in rows]):>8.3f} "
              f"{np.mean([r[1] for r in rows]):>8.3f} {np.mean([r[2] for r in rows]):>9.3f}")

    print("\n=== AUDIT 4: resolution chain (interp error vs directly-computed flow) ===")
    res = audit_resolution(geometry, native_size, latent_size, eval_size, device, num_views)
    for label, (med, p90, size) in res.items():
        print(f"{label:>6} {size}: interp-error median={med:.3f}px P90={p90:.3f}px")

    print("\n=== AUDIT 3: reference matcher (near/mid/far pairs) ===")
    ref_pairs = [(3, 4), (2, 5), (0, 8)]
    rows, note = audit_reference(images_pil, geometry, flow_map, eval_size, device, ref_pairs)
    print(f"matcher: {note}")
    if rows is not None:
        print(f"{'pair':>7} {'|m-n|':>5} {'inl':>5} {'inl_trust':>9} "
              f"{'dev_med':>8} {'dev_P90':>8} {'trust_med':>9} {'trust_P90':>9}")
        for (m, n, k, kt, med, p90, tmed, tp90) in rows:
            print(f"  ({m},{n}) {abs(m-n):>5} {k:>5} {kt:>9} "
                  f"{med:>8.2f} {p90:>8.2f} {tmed:>9.2f} {tp90:>9.2f}")

    print("\n=== AUDIT 5: visualizations ===")
    vis_pairs = {"near": (3, 4), "mid": (2, 5), "far": (0, 8)}
    save_visuals(images_batch, flow_map, vis_pairs, Path(args.out_dir))
    print(f"saved checkerboard + residual heatmaps to {args.out_dir}")
    print("Done")


if __name__ == "__main__":
    main()
