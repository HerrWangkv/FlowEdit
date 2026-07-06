"""Inference-time spectral phase diagnostic (goal: eliminate the radius hyperparameter).

For every active FlowEdit step we capture the pre-update edit-state latent z_t and the
editing velocity V = V_tar - V_src that is about to be applied. In the 2-D spatial Fourier
domain we bin frequencies into radial bands (Nyquist-normalized, same convention as
mvflow.frequency) and, per band b and per step t, measure the *complex coherence*

    rho_b(t) = sum_f Z(f) conj(V(f)) / ( ||Z_b|| * ||V_b|| )

aggregated over views and channels.  |rho| in [0,1] is how phase-locked the velocity is to
the current latent in that band; arg(rho) is the mean phase lead of the latent over the
velocity:
    arg ~= 0      -> velocity is IN PHASE with the latent  (reinforces existing structure)
    arg ~= +/-pi  -> velocity is ANTI-PHASE                (erases existing structure)
    arg ~= +/-pi/2-> velocity is in QUADRATURE             (translates/rotates structure)

We also log per-band velocity vs latent energy. The point: read off, without tuning, WHICH
(band, step) cells the editing velocity is doing real editing work in versus merely drifting
the coarse low-frequency structure -- that band/step partition is the parameter-free
replacement for a hand-picked radius.

Runs the borderless grid (no VGGT / no filter: field_projector=None) so the RAW editing
velocity is observed. Outputs a JSON summary, an .npz of the raw arrays, and PIL heatmaps.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline
from PIL import Image

from FlowEdit_utils import FlowEditFLUX
from run_script import load_images, encode_images


# Nyquist-normalized radial band edges. Finer near DC (where the highpass sweep showed the
# action is) so the parameter-free readout resolves the very-low-frequency structure band.
BAND_EDGES = [0.0, 0.02, 0.04, 0.06, 0.10, 0.16, 0.26, 0.42, 0.70, 1.60]


def radial_distance(h: int, w: int, device) -> torch.Tensor:
    fy = torch.fft.fftfreq(h, device=device).abs() / 0.5
    fx = torch.fft.fftfreq(w, device=device).abs() / 0.5
    return torch.sqrt(fy[:, None].square() + fx[None, :].square())


def make_probe(records: list, band_edges: list[float]):
    def probe(*, i, progress, sigma, latent, velocity):
        z = latent.to(torch.float32)          # [V, C, H, W]
        v = velocity.to(torch.float32)
        h, w = z.shape[-2:]
        d = radial_distance(h, w, z.device)
        Z = torch.fft.fft2(z, dim=(-2, -1))
        V = torch.fft.fft2(v, dim=(-2, -1))
        bands = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            m = (d >= lo) & (d < hi)
            if not bool(m.any()):
                bands.append(dict(lo=lo, hi=hi, n=0, coh=0.0, phase=0.0, e_z=0.0, e_v=0.0))
                continue
            Zb = Z[..., m]                     # [V, C, Nf] complex
            Vb = V[..., m]
            cross = (Zb * Vb.conj()).sum()
            nz = (Zb.abs() ** 2).sum()
            nv = (Vb.abs() ** 2).sum()
            denom = torch.sqrt(nz * nv).clamp_min(1e-20)
            rho = cross / denom
            count = int(m.sum()) * Zb.shape[0] * Zb.shape[1]
            bands.append(dict(
                lo=float(lo), hi=float(hi), n=int(m.sum()),
                coh=float(rho.abs()), phase=float(torch.angle(rho)),
                e_z=float(nz / count), e_v=float(nv / count),
            ))
        records.append(dict(i=int(i), progress=float(progress), sigma=float(sigma), bands=bands))
        print(f"  step i={i} progress={progress:.3f} sigma={sigma:.3f} "
              f"| lowest-band coh={bands[0]['coh']:.3f} phase={bands[0]['phase']:+.2f} "
              f"| highest-band coh={bands[-2]['coh']:.3f} phase={bands[-2]['phase']:+.2f}")
    return probe


def heatmap(values: np.ndarray, path: Path, *, diverging: bool, vmin=None, vmax=None, scale=22):
    """values [B, T] -> RGB PIL heatmap. diverging: blue(-)/white(0)/red(+); else viridis-ish."""
    a = values.astype(np.float32)
    if vmin is None:
        vmin = float(np.nanmin(a))
    if vmax is None:
        vmax = float(np.nanmax(a))
    if diverging:
        m = max(abs(vmin), abs(vmax), 1e-6)
        t = np.clip(a / m, -1, 1)
        r = np.where(t >= 0, 1.0, 1.0 + t)
        g = 1.0 - np.abs(t)
        b = np.where(t <= 0, 1.0, 1.0 - t)
        rgb = np.stack([r, g, b], -1)
    else:
        t = np.clip((a - vmin) / max(vmax - vmin, 1e-6), 0, 1)
        # simple perceptual ramp: dark purple -> teal -> yellow
        r = np.clip(1.4 * t - 0.2, 0, 1)
        g = np.clip(1.2 * t, 0, 1)
        b = np.clip(1.0 - t, 0, 1) * 0.8 + 0.2 * (1 - t)
        rgb = np.stack([r, g, b], -1)
    img = (rgb * 255).astype(np.uint8)
    img = np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8))
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_img", default="G0_grid_source/grid_bear_3x3.png")
    ap.add_argument("--source_prompt", default="a 3x3 grid of nine photographs of a stone bear statue in a park")
    ap.add_argument("--target_prompt", default="a 3x3 grid of nine photographs of a stone lion statue in a park")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--T_steps", type=int, default=28)
    ap.add_argument("--n_max", type=int, default=24)
    ap.add_argument("--out", default=".pipeline/velphase")
    args = ap.parse_args()

    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    _, images = load_images({"input_img": args.input_img})
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    source_latents = encode_images(pipe, images, device, len(images)).to(device)

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    records: list = []
    print(f"Running velphase diagnostic (seed={args.seed}, no filter) ...")
    FlowEditFLUX(
        pipe=pipe, scheduler=pipe.scheduler, x_src=source_latents,
        src_prompt=args.source_prompt, tar_prompt=args.target_prompt, negative_prompt="",
        T_steps=args.T_steps, n_avg=1, src_guidance_scale=1.5, tar_guidance_scale=5.5,
        n_min=0, n_max=args.n_max, shared_noise=False,
        step_probe=make_probe(records, BAND_EDGES),
    )

    # Assemble [B, T] arrays (bands x active steps), sorted by progress.
    records.sort(key=lambda r: r["progress"])
    B = len(BAND_EDGES) - 1
    T = len(records)
    coh = np.zeros((B, T)); phase = np.zeros((B, T))
    e_v = np.zeros((B, T)); e_z = np.zeros((B, T))
    for t, rec in enumerate(records):
        for b, bd in enumerate(rec["bands"]):
            coh[b, t] = bd["coh"]; phase[b, t] = bd["phase"]
            e_v[b, t] = bd["e_v"]; e_z[b, t] = bd["e_z"]
    progress = np.array([r["progress"] for r in records])
    band_lo = np.array(BAND_EDGES[:-1]); band_hi = np.array(BAND_EDGES[1:])

    # Parameter-free readout: velocity energy fraction per band per step (where the edit
    # actually spends its magnitude) and phase regime. rows top=low-freq -> flip so DC at bottom.
    e_v_frac = e_v / np.clip(e_v.sum(0, keepdims=True), 1e-20, None)

    np.savez(out / "velphase.npz", coh=coh, phase=phase, e_v=e_v, e_z=e_z,
             e_v_frac=e_v_frac, progress=progress, band_lo=band_lo, band_hi=band_hi)
    heatmap(coh[::-1], out / "coherence.png", diverging=False, vmin=0, vmax=1)
    heatmap(phase[::-1], out / "phase.png", diverging=True, vmin=-math.pi, vmax=math.pi)
    heatmap(e_v_frac[::-1], out / "vel_energy_frac.png", diverging=False, vmin=0)
    heatmap(np.log10(e_v[::-1] + 1e-12), out / "vel_energy_log.png", diverging=False)

    # Text summary: per-band means over time.
    summary = dict(seed=args.seed, T_active=T, band_edges=BAND_EDGES,
                   progress=progress.tolist(), bands=[])
    for b in range(B):
        summary["bands"].append(dict(
            lo=float(band_lo[b]), hi=float(band_hi[b]),
            coh_mean=float(coh[b].mean()), phase_mean=float(phase[b].mean()),
            vel_energy_frac_mean=float(e_v_frac[b].mean()),
        ))
    (out / "velphase.json").write_text(json.dumps(summary, indent=2))
    print("\nPer-band time-averaged summary (band = [lo,hi) Nyquist-normalized):")
    print(f"{'band':>16} {'coh':>6} {'phase(rad)':>11} {'vel_E_frac':>11}")
    for bd in summary["bands"]:
        print(f"  [{bd['lo']:.2f},{bd['hi']:.2f})".rjust(16)
              + f" {bd['coh_mean']:6.3f} {bd['phase_mean']:+11.3f} {bd['vel_energy_frac_mean']:11.3f}")
    print(f"\nSaved -> {out}/ (velphase.json, velphase.npz, coherence.png, phase.png, "
          f"vel_energy_frac.png, vel_energy_log.png)")


if __name__ == "__main__":
    main()
