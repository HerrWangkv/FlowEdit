"""DTCWPT phase-lock state filter (plan §3n).

Reuses PPD-examples/wavelet_noise.py (DTCWT complex phase/magnitude fusion). At each FlowEdit
step we lock the coarse structure PHASE of the edit state to the source latent, per local
oriented subband -- freezing where/which-way every coarse feature sits (per-cell position +
orientation, and the 3x3 grid layout) while leaving MAGNITUDE (appearance strength) and the
finest octave (new high-frequency detail, e.g. mane texture) free. This targets exactly the
per-cell 180-degree flip and 4x4 re-tile that global FFT filters were structurally blind to
(they lack spatial localization + directionality; DTCWT has both).

structure := source latent  -> supplies PHASE below the cutoff (locked)
appearance := current edit state -> supplies MAGNITUDE everywhere + PHASE above the cutoff (free)
"""

from __future__ import annotations

import os
import sys
import types

import torch


def _load_ppd():
    """Import PPD's wavelet_noise, stubbing its unused structured_noise dependency."""
    if "structured_noise" not in sys.modules:
        stub = types.ModuleType("structured_noise")
        stub.generate_structured_noise_batch_vectorized = None  # unused here
        sys.modules["structured_noise"] = stub
    ppd = os.environ.get("PPD_EXAMPLES_PATH", "/ppd")
    if ppd not in sys.path:
        sys.path.insert(0, ppd)
    import wavelet_noise as wn  # noqa: E402
    return wn


def build_wavelet_phase_lock(cutoff: float | str = 0.5, J: int = 4,
                             biort: str = "near_sym_b", qshift: str = "qshift_b",
                             mask: torch.Tensor | None = None):
    """Return ``lock(appearance, structure, progress) -> fused`` (spatial NCHW tensors).

    ``cutoff`` is Nyquist-normalized: subbands with frequency BELOW it take the structure's
    phase (locked); above it stay with the appearance (free). Larger cutoff = lock more.
    Supports a comma-separated schedule (e.g. "0.03125,0.03125,0.125,0.25") to linearly
    interpolate cutoff frequency based on integration progress [0, 1].
    """
    wn = _load_ppd()

    def lock(appearance: torch.Tensor, structure: torch.Tensor,
             velocity: torch.Tensor, progress: float) -> torch.Tensor:
        device = appearance.device
        N, _, H, W = appearance.shape
        if mask is not None:
            with torch.no_grad():
                mask_resized = torch.nn.functional.interpolate(mask.float(), size=(H, W), mode="nearest").to(device)
                fused = mask_resized * appearance + (1.0 - mask_resized) * structure
            return fused.to(appearance.dtype)

        # Resolve current cutoff from schedule
        current_cutoff = cutoff
        if isinstance(cutoff, str):
            import math
            knots = [float(x) for x in cutoff.split(",")]
            num_knots = len(knots)
            if num_knots == 1:
                current_cutoff = knots[0]
            else:
                idx = progress * (num_knots - 1)
                idx_low = int(math.floor(idx))
                idx_high = min(idx_low + 1, num_knots - 1)
                alpha = idx - idx_low
                current_cutoff = (1.0 - alpha) * knots[idx_low] + alpha * knots[idx_high]

        decomp, fuser = wn._get_cached_modules(J, biort, qshift, device)
        a = appearance.float()
        s = structure.float()
        with torch.no_grad():
            LL_s, C_s = decomp(s)   # structure -> phase source ("img")
            LL_a, C_a = decomp(a)   # appearance -> magnitude source ("z")
            freq_map = torch.full((N, 1, H, W), float(current_cutoff), device=device)
            x_hat, _, _ = fuser(
                LL_s, C_s, LL_a, C_a,
                freq_map=freq_map, drop_ll=False, hf_only=False,
            )
        x_hat = x_hat[..., :H, :W]  # DTCWT may pad to even dims; crop back
        return x_hat.to(appearance.dtype)

    return lock


def build_wavelet_gated_lock(J: int = 4, biort: str = "near_sym_b", qshift: str = "qshift_b",
                             eps: float = 1e-6, lock_ll: bool = False, mask: torch.Tensor | None = None):
    """Data-driven per-subband/orientation phase-lock (plan §3o). No cutoff, no segmentation.

    For every DTCWT coefficient (scale x orientation x location) we decompose the editing
    velocity ``V`` against the source coefficient ``Z`` into radial (magnitude change =
    appearance / new content) and tangential (phase rotation = pose/structure drift) parts,
    and build a soft lock weight::

        w = significance(|Z|) * tangential_fraction

    where ``significance = |Z| / (|Z| + mean_subband|Z|)`` (locks only where the source
    actually HAS structure -> where a mane would grow the source is empty -> freed) and
    ``tangential_fraction = |Im a| / (|Im a| + |Re a| + eps)`` with ``a = V conj(Z)/|Z|``
    (locks only rotation/drift, frees magnitude/appearance changes). ``w`` is used as the
    per-coefficient phase-mix mask (w=1 -> source phase, w=0 -> edit phase); magnitude always
    follows the edit. Answers: "compare latent vs velocity per subband/orientation to decide
    what to free."
    """
    wn = _load_ppd()

    def lock(appearance: torch.Tensor, structure: torch.Tensor,
             velocity: torch.Tensor, progress: float) -> torch.Tensor:
        device = appearance.device
        N, _, H, W = appearance.shape
        if mask is not None:
            with torch.no_grad():
                mask_resized = torch.nn.functional.interpolate(mask.float(), size=(H, W), mode="nearest").to(device)
                fused = mask_resized * appearance + (1.0 - mask_resized) * structure
            return fused.to(appearance.dtype)

        decomp, fuser = wn._get_cached_modules(J, biort, qshift, device)
        a = appearance.float()
        s = structure.float()
        v = velocity.float()
        with torch.no_grad():
            LL_s, C_s = decomp(s)
            LL_a, C_a = decomp(a)
            _, C_v = decomp(v)
            LL_mix = wn.ll_fusion_fftshift_global_phase(LL_s, LL_a) if lock_ll else LL_a
            
            if mask is not None and lock_ll:
                H_ll, W_ll = LL_a.shape[-2:]
                mask_ll = torch.nn.functional.interpolate(mask.float(), size=(H_ll, W_ll), mode="bilinear").to(device)
                LL_mix = mask_ll * LL_a + (1.0 - mask_ll) * LL_mix

            C_mix = []
            gate_by_level = []
            for l in range(len(C_s)):
                C_mix_l = []
                gate_o = []
                if mask is not None:
                    H_l, W_l = C_s[l][0].shape[-3:-1]
                    mask_l = torch.nn.functional.interpolate(mask.float(), size=(H_l, W_l), mode="bilinear").to(device)
                else:
                    mask_l = None
                for o in range(6):
                    Zc, Ec, Vc = C_s[l][o], C_a[l][o], C_v[l][o]
                    zr, zi = Zc[..., 0], Zc[..., 1]
                    vr, vi = Vc[..., 0], Vc[..., 1]
                    zmag = torch.sqrt(zr * zr + zi * zi + eps)
                    inner_r = vr * zr + vi * zi           # Re(V conj Z)
                    inner_i = vi * zr - vr * zi           # Im(V conj Z)
                    radial = (inner_r / zmag).abs()       # magnitude-change rate (appearance)
                    tang = (inner_i / zmag).abs()         # phase-rotation rate (drift)
                    tau = tang / (tang + radial + eps)    # tangential fraction in [0,1]
                    scale = zmag.mean(dim=(-2, -1), keepdim=True)
                    sig = zmag / (zmag + scale + eps)     # structure significance in [0,1]
                    w = (sig * tau).clamp(0.0, 1.0)       # (N,C,H,W) lock weight
                    if mask_l is not None:
                        w = w * (1.0 - mask_l)
                    # Circular phase interpolation in the COMPLEX domain (linear angle interp
                    # wraps around and produces mesh artifacts): mix unit phasors of source
                    # (locked) and edit (free), renormalize; magnitude always from the edit.
                    er, ei = Ec[..., 0], Ec[..., 1]
                    emag = torch.sqrt(er * er + ei * ei + eps)
                    zur, zui = zr / zmag, zi / zmag       # source unit phasor
                    eur, eui = er / emag, ei / emag       # edit unit phasor
                    mr = w * zur + (1.0 - w) * eur
                    mi = w * zui + (1.0 - w) * eui
                    mmag = torch.sqrt(mr * mr + mi * mi + eps)
                    out = torch.stack([emag * mr / mmag, emag * mi / mmag], dim=-1)
                    C_mix_l.append(out)
                    gate_o.append(float(w.mean()))
                C_mix.append(C_mix_l)
                gate_by_level.append(sum(gate_o) / len(gate_o))
            yh_mix = wn.pack_C_to_yh_list(C_mix, o_dim=2)
            x_hat = fuser.ifm((LL_mix, yh_mix))
        x_hat = x_hat[..., :H, :W]
        if progress <= 0.0:  # print gate profile once at the first active step
            print(f"  gated-lock mean lock-weight by level (coarse->fine): "
                  f"{[round(g, 3) for g in reversed(gate_by_level)]}")
        return x_hat.to(appearance.dtype)

    return lock
