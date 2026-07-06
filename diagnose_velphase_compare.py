"""Frequency/phase forensics of the r=0.03 high-pass trajectories for 3 seeds.

Reruns the EXACT generation config (borderless grid, velocity high-pass radius 0.03) that
produced:
  seed 40 -> good (coherent maned lion, 3x3, orientation follows source)
  seed 20 -> 180-degree per-cell orientation flips
  seed 30 -> layout re-tiled 3x3 -> 4x4

For each active step we capture the pre-update latent z_t and the APPLIED editing velocity
(post high-pass) and log two things:

1. TILING SPECTRUM of the latent: |rFFT| along width and height, averaged over channels/rows.
   The 3x3 grid is a global periodicity -> peak at wavenumber k=3 (and harmonic k=6); a 4x4
   re-tile -> k=4 (harmonic k=8). Tracks whether/when energy migrates k=3 -> k=4 (seed 30).

2. Per radial band: coherence |rho|, phase, and the split of velocity energy into the
   PARALLEL (Re(alpha)Z: rescale/substitute = appearance) vs QUADRATURE (Im(alpha)Z:
   translate/rotate = geometry) components. The 180-degree flip (seed 20) should carry more
   low-band quadrature energy than the good seed 40.

Loads FLUX once, runs all 3 seeds. Outputs per-seed npz/heatmaps + a printed comparison.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline

from FlowEdit_utils import FlowEditFLUX
from mvflow.frequency import highpass_fft
from run_script import load_images, encode_images
from diagnose_velphase import heatmap, radial_distance, BAND_EDGES

SEEDS = [40, 20, 30]
LABEL = {40: "good", 20: "flip180", 30: "retile4x4"}
RADIUS = 0.03
KMAX = 9  # track tiling wavenumbers k=1..8


def make_probe(records: list):
    def probe(*, i, progress, sigma, latent, velocity):
        z = latent.to(torch.float32)          # [V, C, H, W]
        v = velocity.to(torch.float32)
        h, w = z.shape[-2:]
        d = radial_distance(h, w, z.device)
        Z = torch.fft.fft2(z, dim=(-2, -1))
        V = torch.fft.fft2(v, dim=(-2, -1))
        pw = (Z.real.square() + Z.imag.square()).clamp_min(1e-20)
        alpha = (V * Z.conj()) / pw            # complex [V,C,H,W]

        bands = []
        for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
            m = (d >= lo) & (d < hi)
            if not bool(m.any()):
                bands.append(dict(coh=0.0, phase=0.0, par_E=0.0, quad_E=0.0)); continue
            Zb = Z[..., m]; Vb = V[..., m]; ab = alpha[..., m]; pwb = pw[..., m]
            cross = (Zb * Vb.conj()).sum()
            rho = cross / torch.sqrt((Zb.abs() ** 2).sum() * (Vb.abs() ** 2).sum()).clamp_min(1e-20)
            par_E = (ab.real.square() * pwb).sum()
            quad_E = (ab.imag.square() * pwb).sum()
            bands.append(dict(coh=float(rho.abs()), phase=float(torch.angle(rho)),
                              par_E=float(par_E), quad_E=float(quad_E)))

        # Tiling spectrum of the latent along width and height (mean |rFFT| over V,C and the
        # other spatial axis). k=0 (DC) dropped; keep k=1..KMAX-1.
        prof_w = torch.fft.rfft(z, dim=-1).abs().mean(dim=(0, 1, 2))  # [Wf]
        prof_h = torch.fft.rfft(z, dim=-2).abs().mean(dim=(0, 1, 3))  # [Hf]
        tile_w = prof_w[1:KMAX].detach().cpu().numpy()
        tile_h = prof_h[1:KMAX].detach().cpu().numpy()

        records.append(dict(i=int(i), progress=float(progress), bands=bands,
                            tile_w=tile_w, tile_h=tile_h))
    return probe


def run_seed(pipe, source_latents, sp, tp, seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    records: list = []
    FlowEditFLUX(
        pipe=pipe, scheduler=pipe.scheduler, x_src=source_latents,
        src_prompt=sp, tar_prompt=tp, negative_prompt="",
        T_steps=28, n_avg=1, src_guidance_scale=1.5, tar_guidance_scale=5.5,
        n_min=0, n_max=24, shared_noise=False,
        field_projector=(lambda field, progress: highpass_fft(field, RADIUS)),
        step_probe=make_probe(records),
    )
    records.sort(key=lambda r: r["progress"])
    return records


def to_arrays(records):
    B = len(BAND_EDGES) - 1
    T = len(records)
    coh = np.zeros((B, T)); phase = np.zeros((B, T))
    quad_frac = np.zeros((B, T))
    tile_w = np.zeros((KMAX - 1, T)); tile_h = np.zeros((KMAX - 1, T))
    for t, r in enumerate(records):
        for b, bd in enumerate(r["bands"]):
            coh[b, t] = bd["coh"]; phase[b, t] = bd["phase"]
            tot = bd["par_E"] + bd["quad_E"]
            quad_frac[b, t] = bd["quad_E"] / tot if tot > 1e-20 else 0.0
        tile_w[:, t] = r["tile_w"]; tile_h[:, t] = r["tile_h"]
    prog = np.array([r["progress"] for r in records])
    return dict(coh=coh, phase=phase, quad_frac=quad_frac, tile_w=tile_w, tile_h=tile_h, progress=prog)


def main():
    device = torch.device("cuda")
    out = Path(".pipeline/velphase_compare"); out.mkdir(parents=True, exist_ok=True)
    sp = "a 3x3 grid of nine photographs of a stone bear statue in a park"
    tp = "a 3x3 grid of nine photographs of a stone lion statue in a park"

    _, images = load_images({"input_img": "G0_grid_source/grid_bear_3x3.png"})
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16).to(device)
    source_latents = encode_images(pipe, images, device, len(images)).to(device)

    alld = {}
    for seed in SEEDS:
        print(f"\n=== seed {seed} ({LABEL[seed]}) radius={RADIUS} ===")
        recs = run_seed(pipe, source_latents, sp, tp, seed)
        d = to_arrays(recs)
        alld[seed] = d
        tag = f"seed{seed}_{LABEL[seed]}"
        np.savez(out / f"{tag}.npz", **d)
        # tiling: rows = k=1..8 (k=3 => 3x3, k=4 => 4x4); flip so k=1 at bottom
        # normalize each column so we see WHERE the energy sits, not absolute scale
        tw = d["tile_w"] / np.clip(d["tile_w"].sum(0, keepdims=True), 1e-20, None)
        heatmap(tw[::-1], out / f"{tag}_tiling_w.png", diverging=False, vmin=0, scale=26)
        heatmap(d["quad_frac"][::-1], out / f"{tag}_quadfrac.png", diverging=False, vmin=0, vmax=1, scale=22)

    # Comparison summary: tiling energy share at k=3 vs k=4 (width), and low-band quad fraction.
    print("\n================ COMPARISON ================")
    print(f"{'seed':>16} | {'k3 share t0->tF':>18} | {'k4 share t0->tF':>18} | {'lowband quadfrac mean':>22}")
    summary = {}
    for seed in SEEDS:
        d = alld[seed]
        tw = d["tile_w"] / np.clip(d["tile_w"].sum(0, keepdims=True), 1e-20, None)
        k3 = tw[2]  # index 2 = k=3
        k4 = tw[3]  # index 3 = k=4
        # low band = radial bands [0.02,0.06) (indices 1,2) where quadrature=translation/rotation
        lowband_quad = d["quad_frac"][1:3].mean()
        print(f"{LABEL[seed]:>16} | {k3[0]:.3f} -> {k3[-1]:.3f}      | {k4[0]:.3f} -> {k4[-1]:.3f}      | {lowband_quad:22.3f}")
        summary[LABEL[seed]] = dict(
            k3_share=[float(k3[0]), float(k3[-1])], k4_share=[float(k4[0]), float(k4[-1])],
            k4_over_k3_final=float(k4[-1] / max(k3[-1], 1e-9)),
            lowband_quad_frac_mean=float(lowband_quad),
            quad_frac_mean=float(d["quad_frac"].mean()),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out}/ (per-seed npz + tiling_w/quadfrac heatmaps + summary.json)")


if __name__ == "__main__":
    main()
