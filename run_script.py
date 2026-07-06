import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusers import FluxPipeline, StableDiffusion3Pipeline
from PIL import Image

from FlowEdit_utils import FlowEditFLUX, FlowEditSD3, _flowedit_progress
from mvflow.canonical import CanonicalStateProjector, MultiChartCanonicalProjector, blend_flow
from mvflow.frequency import apply_lowfreq_residual, highpass_fft, lowpass_fft
from mvflow.geometry import VGGTSceneGeometry, estimate_vggt_geometry
from mvflow.grid import build_gutter_mask
from mvflow.noise import WarpedNoise
from mvflow.semantic_gate import (
    build_semantic_edges,
    mean_field_disagreement,
    select_candidate_medoid,
    select_global_candidate,
    select_holdout_validated_candidate,
)
from mvflow.schedules import parse_schedule
from mvflow.semantic import AnchorKVController
from mvflow.wls import WarpWLSProjector


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device_number", type=int, default=0, help="device number to use")
    parser.add_argument("--exp_yaml", type=str, default="FLUX_exp.yaml", help="experiment yaml file")
    parser.add_argument("--mv", action="store_true", help="enable MV projection for input_imgs batches")
    parser.add_argument("--mv-gamma-schedule", default=None, help="comma-separated WLS gamma knots")
    parser.add_argument("--mv-alpha-schedule", default=None, help="comma-separated residual-mix knots")
    parser.add_argument("--mv-lowfreq-residual", action="store_true", default=None)
    parser.add_argument("--mv-lowfreq-radius", type=float, default=None)
    parser.add_argument("--mv-lowfreq-radius-schedule", default=None, help="comma-separated radius knots")
    parser.add_argument("--velocity-highpass", action="store_true", default=None, help="plan §3l: apply each step's editing velocity only at high frequencies (zero the low-frequency edit)")
    parser.add_argument("--velocity-highpass-radius", type=float, default=None, help="Nyquist-normalized cutoff; editing-velocity freqs <= radius are zeroed")
    parser.add_argument("--velocity-phase-lock", action="store_true", default=None, help="plan §3m: parameter-free geometry lock — project editing velocity onto the latent-aligned (appearance) subspace, dropping the quadrature (structure-translating) component")
    parser.add_argument("--wavelet-phase-lock", action="store_true", default=None, help="plan §3n: DTCWPT phase-lock — freeze edit-state coarse structure phase to the source per local oriented subband (locks per-cell pose + grid layout)")
    parser.add_argument("--wavelet-cutoff", default=None, help="Nyquist-normalized DTCWPT cutoff; subbands below take source phase (locked), above stay free (supports comma-separated schedules)")
    parser.add_argument("--mv-canonical-state", action="store_true", help="enable canonical state-space consensus")
    parser.add_argument("--mv-canonical-view", default=None, help="canonical view index or 'auto'")
    parser.add_argument("--mv-canonical-alpha-schedule", default=None, help="comma-separated canonical alpha knots")
    parser.add_argument("--mv-canonical-radius-schedule", default=None, help="comma-separated canonical LP radius knots")
    parser.add_argument("--mv-canonical-charts", default=None, help="'auto' or comma-separated chart view indices (enables multi-chart)")
    parser.add_argument("--mv-canonical-max-charts", type=int, default=None)
    parser.add_argument("--mv-canonical-min-coverage", type=float, default=None)
    parser.add_argument("--mv-canonical-min-link", type=float, default=None)
    parser.add_argument("--mv-geometry-refresh-at", default=None, help="comma-separated progress checkpoints for target-domain geometry refresh (Stage B)")
    parser.add_argument("--mv-refresh-confidence-drop", type=float, default=None, help="revert refresh if mean VGGT confidence drops by more than this fraction")
    parser.add_argument("--mv-refresh-coverage-ratio", type=float, default=None, help="revert refresh if union coverage falls below this fraction of the previous geometry")
    parser.add_argument("--mv-bestofk", type=int, default=None, help="Stage C: number of trajectories to score at the commitment point (>1 enables best-of-K)")
    parser.add_argument("--mv-bestofk-commit", type=float, default=None, help="commitment progress in [0,1] (default 0.3)")
    parser.add_argument("--mv-bestofk-lambda", type=float, default=None, help="FG-Mode weight in the score (default 1.0)")
    parser.add_argument("--mv-escape-transplant", action="store_true", default=None, help="B4: one-time basin initialization of stubborn views at the escape checkpoint")
    parser.add_argument("--mv-escape-transplant-threshold", type=float, default=None, help="B4: escape per-view CLIP-Dir below this marks a view stubborn (default 0.02)")
    parser.add_argument("--mv-roma-flow-dir", default=None, help="W2: dir of cached RoMa dense flow/certainty; swaps consensus correspondence (trust weights unchanged)")
    parser.add_argument("--seed", type=int, default=None, help="override the seed in every experiment (for seed-robustness sweeps; leaves the yaml untouched)")
    parser.add_argument("--exp-name-suffix", type=str, default=None, help="append this to every experiment's exp_name so overridden runs land in distinct output dirs")
    parser.add_argument("--mv-warped-noise", action="store_true", default=None, help="N0 (plan §3i): geometry-consistent warped noise (canonical tracks) replacing shared CRN noise")
    parser.add_argument("--wavelet-semantic-mask", type=str, default=None, help="CLIPSeg semantic prompt to generate a foreground mask that locally relaxes wavelet phase lock (e.g. 'bear statue')")
    return parser.parse_args()


def build_gutter_repaint(exp, source_latents, pipe):
    """G1 (plan §3k): RePaint-freeze the gutter lattice to the source for the whole
    trajectory, making a re-tiling of the grid structurally impossible. Reuses the B5
    ``_apply_repaint`` machine: mask=1 on gutter (frame + separators) at latent res,
    condition = the encoded source grid itself.
    """
    cfg = exp.get("g1_gutter")
    if not cfg:
        return None
    Hs, Ws = int(source_latents.shape[-2]), int(source_latents.shape[-1])
    num_channels = pipe.transformer.config.in_channels // 4
    mask = build_gutter_mask(
        rows=int(cfg.get("rows", 3)), cols=int(cfg.get("cols", 3)),
        cell_h=int(cfg["cell_h_latent"]), cell_w=int(cfg["cell_w_latent"]),
        gutter=int(cfg["gutter_latent"]), height=Hs, width=Ws,
    ).to(source_latents.device)
    frac = float(mask.mean())
    print(f"G1 gutter repaint: latent {Hs}x{Ws}, gutter pixels {frac*100:.1f}% pinned to source")
    mask_packed = pipe._pack_latents(
        mask.expand(1, num_channels, Hs, Ws).contiguous(), 1, num_channels, Hs, Ws
    )
    ref_packed = pipe._pack_latents(
        source_latents.to(source_latents.dtype).contiguous(), 1, num_channels, Hs, Ws
    )
    return {"latent": ref_packed, "mask": mask_packed}


def build_warped_noise(geometry, source_latents, exp, args):
    """N0 (plan §3i): geometry-consistent warped noise over canonical tracks.

    Reuses the frozen VGGT gates (cycle/depth) to build correspondence edges, then
    identifies corresponding latent pixels into surface tracks (point-cloud canonical,
    the all-pairs union of §3.2). The per-view correlated coverage ``c_v`` is measured
    against a soft foreground proxy (VGGT normalized confidence) and the pre-registered
    interpretability gate (stubborn {0,3,6,8} each ≥0.60) is reported.
    """
    field_size = source_latents.shape[-2:]
    device = source_latents.device
    edges = geometry.build_edges(
        field_size,
        device,
        edge_mode=exp.get("mv_edges", "all"),
        cycle_threshold=float(exp.get("mv_cycle_threshold", 2.0)),
        depth_relative_tolerance=float(exp.get("mv_depth_relative_tolerance", 0.08)),
    )
    _, confidence, _, _ = geometry._scaled(field_size, device)
    foreground = confidence[:, None]  # soft object proxy in [0,1] for the c_v denominator
    warped = WarpedNoise.from_edges(
        edges, geometry.num_views, int(field_size[0]), int(field_size[1]),
        enabled=True, foreground=foreground,
    )
    cov = warped.coverage
    print("N0 warped-noise per-view correlated coverage c_v: "
          + " ".join(f"{c:.2f}" for c in cov.tolist()))
    stubborn = [v for v in (0, 3, 6, 8) if v < geometry.num_views]
    stub_cov = {v: float(cov[v]) for v in stubborn}
    warped.gate_ok = all(c >= 0.60 for c in stub_cov.values())
    warped.stubborn_coverage = stub_cov
    print(f"N0 stubborn coverage {stub_cov}; "
          f"interpretability gate (>=0.60) {'PASS' if warped.gate_ok else 'FAIL'}")
    print(f"N0 canonical tracks: {warped.num_tracks} "
          f"(of {geometry.num_views * field_size[0] * field_size[1]} pixels)")
    return warped


def _build_view_prompts(target_prompt, exp, num_views, mv_enabled):
    """Return the shared target prompt, or a per-view list if ``mv_view_prompts`` overrides.

    ``mv_view_prompts`` is a ``{view_index: prompt}`` mapping in the exp config; listed
    views get their override, all others keep ``target_prompt``.  With no override (or MV
    disabled) the shared string is returned unchanged (backward compatible).
    """
    view_prompts = exp.get("mv_view_prompts")
    if not view_prompts or not mv_enabled:
        return target_prompt
    per_view = [target_prompt] * num_views
    for key, prompt in view_prompts.items():
        index = int(key)
        if not 0 <= index < num_views:
            raise ValueError(f"mv_view_prompts view {index} is outside {num_views} views")
        per_view[index] = prompt
    return per_view


def load_images(data_dict):
    paths = data_dict.get("input_imgs")
    if paths is None:
        paths = [data_dict["input_img"]]
    images = [Image.open(path).convert("RGB") for path in paths]
    width = min(image.width for image in images)
    height = min(image.height for image in images)
    width -= width % 16
    height -= height % 16
    if width == 0 or height == 0:
        raise ValueError("input images must be at least 16x16")
    return paths, [image.crop((0, 0, width, height)) for image in images]


def encode_images(pipe, images, device, batch_size=1):
    encoded = []
    for start in range(0, len(images), batch_size):
        image_tensor = pipe.image_processor.preprocess(images[start : start + batch_size]).to(device).half()
        with torch.autocast("cuda"), torch.inference_mode():
            latent_denorm = pipe.vae.encode(image_tensor).latent_dist.mode()
        encoded.append((latent_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor)
    return torch.cat(encoded, dim=0)


def _mv_schedule_values(exp, args):
    schedule = exp.get("mv_schedule") or {}
    mode = schedule.get("mode", "legacy")
    if mode == "legacy":
        gamma_value = args.mv_gamma_schedule or exp.get("mv_gamma_schedule")
        alpha_value = args.mv_alpha_schedule or exp.get("mv_alpha_schedule")
    elif mode == "manual":
        gamma_value = args.mv_gamma_schedule or schedule.get("gamma")
        alpha_value = args.mv_alpha_schedule or schedule.get("alpha")
    elif mode == "delayed":
        gamma_value = args.mv_gamma_schedule or schedule.get("gamma", [0.0, 0.0, 10.0, 6.0, 1.0, 0.0])
        alpha_value = args.mv_alpha_schedule or schedule.get("alpha", [0.0, 0.0, 0.8, 0.6, 0.2, 0.0])
    elif mode == "bell":
        gamma_value = args.mv_gamma_schedule or schedule.get("gamma", [0.0, 3.0, 10.0, 6.0, 1.0, 0.0])
        alpha_value = args.mv_alpha_schedule or schedule.get("alpha", [0.0, 0.4, 0.8, 0.6, 0.2, 0.0])
    else:
        raise ValueError("mv_schedule.mode must be legacy, delayed, bell, or manual")
    return (
        parse_schedule(gamma_value, [20.0, 10.0, 3.0, 0.0]),
        parse_schedule(alpha_value, [1.0, 0.7, 0.3, 0.0]),
        mode,
    )


def build_velocity_highpass_projector(exp, args):
    """High-frequency-only editing velocity (plan §3l).

    At every FlowEdit step the editing field ``V_delta = V_tar - V_src`` is passed
    through an ideal radial FFT high-pass: frequencies below ``radius`` (Nyquist-
    normalized) are zeroed, so only the high-frequency part of the edit is applied and
    the low-frequency editing velocity is held at 0. This leaves the coarse layout /
    geometry of the source untouched while letting texture / fine detail change --
    the single-image grid path benefits because the 3x3 cell lattice (a low-frequency
    structure) cannot drift or re-tile. Works view-agnostically on the spatial field.

    Config (``velocity_highpass``):
      enabled: true
      radius: 0.25            # cutoff; freqs <= radius zeroed. optional radius_schedule.
    """
    cfg = exp.get("velocity_highpass")
    enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else bool(cfg)
    if args.velocity_highpass is not None:
        enabled = args.velocity_highpass
    if not enabled:
        return None

    cfg = cfg if isinstance(cfg, dict) else {}
    radius_value = args.velocity_highpass_radius
    if radius_value is None:
        radius_value = float(cfg.get("radius", 0.25))
    radius_schedule = parse_schedule(cfg.get("radius_schedule"), [radius_value])

    def project(field, progress, *candidates):
        return highpass_fft(field, radius_schedule(progress))

    print(f"Velocity high-pass: zeroing editing-velocity freqs <= {radius_value} each step")
    return project


def build_velocity_phase_lock(exp, args):
    """Parameter-free geometry lock (plan §3m). Projects the per-step editing velocity onto
    the phase-aligned (in-phase/anti-phase) subspace of the latent per Fourier mode, dropping
    the quadrature (structure-translating) component. Derived from the velphase diagnostic:
    pose/layout drift lives in the +/-90-degrees velocity component; appearance editing lives
    in the co-linear component. No radius to tune. Config: ``velocity_phase_lock.enabled``."""
    cfg = exp.get("velocity_phase_lock")
    enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else bool(cfg)
    if getattr(args, "velocity_phase_lock", None):
        enabled = True
    if not enabled:
        return None

    from mvflow.frequency import phase_project_velocity

    def lock(velocity, latent, progress):
        return phase_project_velocity(velocity, latent)

    print("Velocity phase-lock: projecting editing velocity onto latent-aligned subspace "
          "(parameter-free geometry lock)")
    return lock


def build_wavelet_state_lock(exp, args, mask=None):
    """DTCWPT phase-lock (plan §3n). Freezes the edit state's coarse structure phase to the
    source per local oriented subband (locks per-cell pose + grid layout), magnitude free,
    finest octave free. Localized + directional -> can separate the per-cell flip that global
    FFT filters could not. Config: ``wavelet_phase_lock.{enabled,cutoff,J}``."""
    cfg = exp.get("wavelet_phase_lock")
    enabled = bool(cfg.get("enabled", False)) if isinstance(cfg, dict) else bool(cfg)
    if getattr(args, "wavelet_phase_lock", None):
        enabled = True
    if not enabled:
        return None
    cfg = cfg if isinstance(cfg, dict) else {}
    J = int(cfg.get("J", 4))
    if bool(cfg.get("gated", False)):
        from mvflow.wavelet_lock import build_wavelet_gated_lock
        print(f"Wavelet gated phase-lock: data-driven per-subband/orientation gate "
              f"(source |Z| significance x velocity tangential fraction), J={J}")
        return build_wavelet_gated_lock(J=J, lock_ll=bool(cfg.get("lock_ll", False)), mask=mask)
    cutoff_val = args.wavelet_cutoff if getattr(args, "wavelet_cutoff", None) is not None else cfg.get("cutoff", 0.5)
    if isinstance(cutoff_val, str) and "," in cutoff_val:
        cutoff = cutoff_val
    else:
        cutoff = float(cutoff_val)
    from mvflow.wavelet_lock import build_wavelet_phase_lock
    if mask is not None:
        print(f"Wavelet phase-lock: DTCWPT freeze coarse structure phase to source with MASK relaxation (cutoff={cutoff}, J={J})")
    else:
        print(f"Wavelet phase-lock: DTCWPT freeze coarse structure phase to source (cutoff={cutoff}, J={J})")
    return build_wavelet_phase_lock(cutoff=cutoff, J=J, mask=mask)


def build_mv_projector(geometry, source_latents, exp, args):
    gamma_schedule, alpha_schedule, schedule_mode = _mv_schedule_values(exp, args)
    lowfreq_config = exp.get("mv_lowfreq_residual", False)
    if isinstance(lowfreq_config, dict):
        lowfreq = bool(lowfreq_config.get("enabled", False))
        nested_radius = lowfreq_config.get("radius")
        nested_radius_schedule = lowfreq_config.get("radius_schedule")
    else:
        lowfreq = bool(lowfreq_config)
        nested_radius = None
        nested_radius_schedule = None
    if args.mv_lowfreq_residual is not None:
        lowfreq = args.mv_lowfreq_residual
    radius_value = args.mv_lowfreq_radius
    if radius_value is None:
        radius_value = float(nested_radius or exp.get("mv_lowfreq_radius", 0.25))
    radius_schedule_value = (
        args.mv_lowfreq_radius_schedule
        or nested_radius_schedule
        or exp.get("mv_lowfreq_radius_schedule")
    )
    radius_schedule = parse_schedule(radius_schedule_value, [radius_value])

    wls_config = exp.get("mv_wls") or {}
    wls_enabled = bool(wls_config.get("enabled", True))
    if wls_config.get("solver", "pcg") != "pcg":
        raise ValueError("Semantic-Gated MV-FlowEdit currently supports only PCG symmetric WLS")
    degree_normalized = bool(wls_config.get("normalize_target_degree", False))
    normalization_eps = float(wls_config.get("normalization_eps", 1e-6))
    semantic_config = exp.get("mv_semantic_gate") or {}
    semantic_enabled = bool(semantic_config.get("enabled", False))
    edit_config = exp.get("mv_edit_mask") or {}
    edit_enabled = bool(edit_config.get("enabled", False))
    candidate_config = exp.get("mv_candidate_selection") or exp.get("mv_semantic_selection") or {}
    candidate_enabled = bool(candidate_config.get("enabled", False))
    candidate_method = candidate_config.get("method", "medoid")
    if candidate_method not in ("medoid", "global_shared", "temporal_prototype", "holdout_validate"):
        raise ValueError("mv_candidate_selection.method must be medoid, global_shared, temporal_prototype, or holdout_validate")
    if float(candidate_config.get("prompt_weight", 0.0)) != 0.0:
        raise ValueError("prompt_weight is not available for field-space candidate selection")

    edges = geometry.build_edges(
        source_latents.shape[-2:],
        source_latents.device,
        edge_mode=exp.get("mv_edges", "all"),
        cycle_threshold=float(exp.get("mv_cycle_threshold", 2.0)),
        depth_relative_tolerance=float(exp.get("mv_depth_relative_tolerance", 0.08)),
    )
    max_iters = int(exp.get("mv_pcg_iters", 20))
    tolerance = float(exp.get("mv_pcg_tol", 1e-5))
    solver = WarpWLSProjector(geometry.num_views, edges, max_iters=max_iters, tol=tolerance)
    projection_mode = exp.get("mv_projection_mode", "symmetric")
    if projection_mode not in ("symmetric", "causal"):
        raise ValueError("mv_projection_mode must be 'symmetric' or 'causal'")
    if projection_mode != "symmetric" and (semantic_enabled or edit_enabled or degree_normalized):
        raise ValueError("semantic gating, edit masks, and degree normalization require symmetric projection")
    causal_order = [int(view) for view in exp.get("mv_causal_order", range(geometry.num_views))]

    print(
        f"MV-FlowEdit: {geometry.num_views} views, {len(edges)} VGGT projective edges, "
        f"mode={projection_mode}, schedule={schedule_mode}, gamma={gamma_schedule.knots}, "
        f"alpha={alpha_schedule.knots}, lowfreq={lowfreq}, semantic_gate={semantic_enabled}, "
        f"edit_mask={edit_enabled}, degree_norm={degree_normalized}, candidates={candidate_enabled}"
    )

    step_index = 0
    temporal_prototype = None

    def project(field, progress, candidates=None):
        nonlocal step_index, temporal_prototype
        selection_active = candidate_enabled and progress <= float(candidate_config.get("disable_after_progress", 1.0))
        validation_gate = None
        if selection_active:
            if candidates is None:
                raise ValueError("candidate selection enabled but FlowEdit candidates were not retained")
            if candidate_method == "holdout_validate":
                field, validation_gate, validation_diagnostics = select_holdout_validated_candidate(
                    candidates,
                    proposal_count=int(candidate_config.get("proposal_count", 2)),
                    validator_count=int(candidate_config.get("validator_count", 2)),
                    lowpass_radius=float(candidate_config.get("lowpass_radius", semantic_config.get("lowpass_radius", 0.25))),
                    rejection_threshold=float(candidate_config.get("rejection_threshold", 0.5)),
                    confidence_power=float(candidate_config.get("confidence_power", 1.0)),
                )
                print(
                    "MV self-validation diagnostics "
                    f"step={step_index} selected_index={validation_diagnostics.selected_index} "
                    f"cost={validation_diagnostics.selected_cost:.6f} "
                    f"mean_confidence={validation_diagnostics.mean_confidence:.6f} "
                    f"rejected_fraction={validation_diagnostics.rejected_fraction:.6f} "
                    f"proposals={validation_diagnostics.proposal_count} "
                    f"validators={validation_diagnostics.validator_count}"
                )
            elif candidate_method in ("global_shared", "temporal_prototype"):
                use_temporal = candidate_method == "temporal_prototype" and temporal_prototype is not None
                field, candidate_diagnostics = select_global_candidate(
                    candidates,
                    edges,
                    lowpass_radius=float(candidate_config.get("lowpass_radius", semantic_config.get("lowpass_radius", 0.25))),
                    max_candidates=int(candidate_config.get("max_candidates", 4)),
                    pairwise_weight=float(candidate_config.get("pairwise_weight", 1.0)),
                    edit_strength_floor=float(candidate_config.get("edit_strength_floor", 1.0)),
                    temporal_prototype=temporal_prototype if use_temporal else None,
                    temporal_weight=float(candidate_config.get("temporal_weight", 1.0)) if use_temporal else 0.0,
                )
                if candidate_method == "temporal_prototype":
                    momentum = float(candidate_config.get("prototype_momentum", 0.8))
                    if not 0.0 <= momentum < 1.0:
                        raise ValueError("prototype_momentum must be in [0, 1)")
                    temporal_prototype = (
                        field.detach().float()
                        if temporal_prototype is None
                        else momentum * temporal_prototype + (1.0 - momentum) * field.detach().float()
                    )
                print(
                    "MV candidate diagnostics "
                    f"step={step_index} selected_index={candidate_diagnostics.selected_index} "
                    f"cost={candidate_diagnostics.selected_cost:.6f} "
                    f"pairwise_cost={candidate_diagnostics.selected_pairwise_cost:.6f} "
                    f"temporal_cost={candidate_diagnostics.selected_temporal_cost:.6f} "
                    f"strength={candidate_diagnostics.selected_strength:.6f} "
                    f"strength_threshold={candidate_diagnostics.strength_threshold:.6f}"
                )
            else:
                field = select_candidate_medoid(
                    candidates,
                    edges,
                    lowpass_radius=float(candidate_config.get("lowpass_radius", semantic_config.get("lowpass_radius", 0.25))),
                    max_candidates=int(candidate_config.get("max_candidates", 4)),
                    pairwise_weight=float(candidate_config.get("pairwise_weight", 1.0)),
                )
        gamma = gamma_schedule(progress)
        alpha = alpha_schedule(progress)
        if not wls_enabled or gamma <= 0.0 or alpha <= 0.0:
            step_index += 1
            return field
        if projection_mode == "causal":
            result = solver.project_causal(
                field,
                gamma,
                order=causal_order,
                alpha=alpha,
                lowfreq_radius=radius_schedule(progress) if lowfreq else None,
                confidence_tau=exp.get("mv_causal_confidence_tau"),
            )
            step_index += 1
            return result

        dynamic_edges = edges
        gate_diagnostics = None
        if semantic_enabled or edit_enabled or degree_normalized:
            dynamic_edges, gate_diagnostics = build_semantic_edges(
                field,
                edges,
                semantic_enabled=semantic_enabled,
                temperature=float(semantic_config.get("temperature", 0.2)),
                temperature_mode=semantic_config.get("temperature_mode", "fixed"),
                temperature_quantile=float(semantic_config.get("temperature_quantile", 0.5)),
                temperature_min=float(semantic_config.get("temperature_min", 1e-3)),
                lowpass_radius=float(semantic_config.get("lowpass_radius", 0.25)),
                min_gate=float(semantic_config.get("min_gate", 0.0)),
                rejection_threshold=float(semantic_config.get("rejection_threshold", 0.5)),
                edit_mask_enabled=edit_enabled,
                quantile_low=float(edit_config.get("quantile_low", 0.5)),
                quantile_high=float(edit_config.get("quantile_high", 0.9)),
                lambda_edit=float(edit_config.get("lambda_edit", 0.25)),
                degree_normalized=degree_normalized,
                normalization_eps=normalization_eps,
            )
        step_solver = (
            solver
            if dynamic_edges is edges
            else WarpWLSProjector(geometry.num_views, dynamic_edges, max_iters=max_iters, tol=tolerance)
        )
        disagreement_before = mean_field_disagreement(field, dynamic_edges)
        wls_field = step_solver.project(field, gamma)
        disagreement_after = mean_field_disagreement(wls_field, dynamic_edges)
        if gate_diagnostics is not None:
            print(
                "MV semantic diagnostics "
                f"step={step_index} progress={progress:.4f} "
                f"mean_geometry_weight={gate_diagnostics.mean_geometry_weight:.6f} "
                f"mean_semantic_gate={gate_diagnostics.mean_semantic_gate:.6f} "
                f"rejected_fraction={gate_diagnostics.rejected_fraction:.6f} "
                f"disagreement_before={disagreement_before:.6f} "
                f"disagreement_after={disagreement_after:.6f}"
            )
        step_index += 1
        correction = wls_field - field
        if lowfreq:
            correction = lowpass_fft(correction, radius_schedule(progress))
        if validation_gate is not None:
            correction = correction * validation_gate.to(correction.device, correction.dtype)
        return field + alpha * correction

    if exp.get("mv_anchor_view", "auto") == "auto":
        degree = torch.zeros(geometry.num_views, device=source_latents.device)
        for edge in edges:
            mass = edge.weight.mean()
            degree[edge.target] += mass
            degree[edge.source] += mass
        extrinsics = geometry.extrinsics.to(source_latents.device)
        centers = torch.stack([-(pose[:3, :3].T @ pose[:3, 3]) for pose in extrinsics])
        mean_distance = torch.cdist(centers, centers).mean(1)
        centrality = 1.0 / mean_distance.clamp_min(1e-6)
        confidence = geometry.confidence.flatten(1).mean(1).to(source_latents.device)

        def normalize(value):
            return value / value.max().clamp_min(1e-6)

        anchor_score = 0.5 * normalize(degree) + 0.3 * normalize(centrality) + 0.2 * normalize(confidence)
        anchor_view = int(anchor_score.argmax())
    else:
        anchor_view = int(exp["mv_anchor_view"])
        if not 0 <= anchor_view < geometry.num_views:
            raise ValueError(f"mv_anchor_view={anchor_view} is outside {geometry.num_views} views")
    return project, anchor_view, candidate_enabled


def _refresh_checkpoints(exp, args):
    """Parse the Stage-B geometry-refresh progress checkpoints (empty if disabled)."""
    config = exp.get("mv_canonical") or {}
    value = args.mv_geometry_refresh_at if args.mv_geometry_refresh_at is not None else config.get("geometry_refresh_at")
    if not value:
        return []
    if isinstance(value, str):
        value = [v for v in value.split(",") if v.strip() != ""]
    return sorted(float(v) for v in value)


def _projector_mean_warp(projector):
    """Mean per-pixel warp magnitude over a multi-chart projector's chart warps."""
    total, count = 0.0, 0
    for j in range(projector.num_charts):
        for m in range(projector.num_views):
            flow = projector.flows[j][m]
            if flow is not None:
                total += float(flow.float().norm(dim=1).mean())
                count += 1
    return total / max(count, 1)


def build_canonical_projector(geometry, source_latents, exp, args, pipe=None, vggt_model=None,
                              source_images=None, data=None):
    """Canonical state-space consensus: no gamma/degree/order knobs, only alpha + LP radius.

    Single-view (Stage A) unless a chart set is configured, in which case the
    multi-chart projector (Stage A', plan §2b) is used; K=1 charts reduce to the
    single-view path bit-exactly.
    """
    config = exp.get("mv_canonical") or {}
    alpha_schedule = parse_schedule(
        args.mv_canonical_alpha_schedule or config.get("alpha_schedule"), [0.4, 0.4, 0.3, 0.0]
    )
    radius_schedule = parse_schedule(
        args.mv_canonical_radius_schedule or config.get("radius_schedule"), [0.25]
    )
    edge_kwargs = dict(
        cycle_threshold=float(exp.get("mv_cycle_threshold", 2.0)),
        depth_relative_tolerance=float(exp.get("mv_depth_relative_tolerance", 0.08)),
    )
    common = dict(
        eps=float(config.get("eps", 1e-4)),
        max_iters=int(config.get("pcg_iters", 40)),
        tol=float(config.get("pcg_tol", 1e-5)),
        edge_kwargs=edge_kwargs,
    )
    charts_config = args.mv_canonical_charts if args.mv_canonical_charts is not None else config.get("charts")
    field_size = source_latents.shape[-2:]
    device = source_latents.device
    min_link_threshold = float(args.mv_canonical_min_link or config.get("min_link", 0.05))

    # W2 (plan §3h): optional single-variable swap of the consensus correspondence to RoMa
    # (only where RoMa is confident); trust weights untouched. RoMa flows are precomputed by
    # the isolated matcher and cached at eval res; here we resample to latent res on demand.
    roma_flow_dir = args.mv_roma_flow_dir if args.mv_roma_flow_dir is not None else config.get("roma_flow_dir")
    roma_cert_thr = float(config.get("roma_cert_thr", 0.5))
    flow_override = None
    if roma_flow_dir:
        _roma_latent_cache = {}

        def _roma_at_latent(m, c):
            if (m, c) not in _roma_latent_cache:
                path = Path(roma_flow_dir) / f"roma_{m}_{c}.pt"
                if not path.exists():
                    _roma_latent_cache[(m, c)] = None
                else:
                    blob = torch.load(path, map_location="cpu")
                    fe, ce, es = blob["flow"], blob["certainty"], blob["eval_size"]
                    Hl, Wl = field_size
                    He, We = es
                    flow = torch.nn.functional.interpolate(
                        fe[None], size=field_size, mode="bilinear", align_corners=False)[0].clone()
                    flow[0] *= Wl / We
                    flow[1] *= Hl / He
                    cert = torch.nn.functional.interpolate(
                        ce[None, None], size=field_size, mode="bilinear", align_corners=False)[0, 0]
                    _roma_latent_cache[(m, c)] = (flow.to(device), cert.to(device))
            return _roma_latent_cache[(m, c)]

        def flow_override(m, c, vggt_flow):
            data = _roma_at_latent(m, c)
            if data is None or vggt_flow is None:
                return vggt_flow
            roma_flow, cert = data
            return blend_flow(vggt_flow.to(device), roma_flow, cert, roma_cert_thr)

        print(f"MV W2 RoMa consensus flow enabled from {roma_flow_dir} (cert>{roma_cert_thr}; VGGT trust unchanged)")

    def build_multi(geom, *, label):
        charts = charts_config
        if isinstance(charts, str) and charts != "auto":
            charts = [int(v) for v in charts.split(",") if v.strip() != ""]
        proj = MultiChartCanonicalProjector.from_geometry(
            geom, field_size, device, charts=charts,
            max_charts=int(args.mv_canonical_max_charts or config.get("max_charts", 4)),
            min_coverage=float(args.mv_canonical_min_coverage or config.get("min_coverage", 0.85)),
            min_link=min_link_threshold, flow_override=flow_override, **common,
        )
        per_view, union = proj.coverage_profile(device=device)
        couplings = proj.chart_couplings(device=device)
        print(
            f"MV multi-chart canonical ({label}): {geom.num_views} views, charts={proj.charts}, "
            f"K={proj.num_charts}, union_coverage={union:.4f}, mean_confidence={float(geom.confidence.mean()):.4f}, "
            f"mean_warp={_projector_mean_warp(proj):.3f}px, eps={proj.eps}"
        )
        print(f"MV multi-chart per-view coverage ({label}): " + " ".join(f"{c:.2f}" for c in per_view))
        for (a, b), value in couplings.items():
            flag = " WARNING<min_link" if value < min_link_threshold else ""
            print(f"MV multi-chart coupling ({label}) ({a},{b})={value:.4f}{flag}")
        return proj, per_view, union

    is_multi = charts_config is not None
    if is_multi:
        projector, _, source_union = build_multi(geometry, label="source")
        print(
            f"MV canonical schedules: alpha={alpha_schedule.knots}, radius={radius_schedule.knots}"
        )
    else:
        canon_view = args.mv_canonical_view if args.mv_canonical_view is not None else config.get("view", "auto")
        if canon_view != "auto":
            canon_view = int(canon_view)
        projector = CanonicalStateProjector.from_geometry(
            geometry, field_size, device, canon_view=canon_view, **common,
        )
        print(
            f"MV canonical consensus: {geometry.num_views} views, canon_view={projector.canon_view}, "
            f"alpha={alpha_schedule.knots}, radius={radius_schedule.knots}, eps={projector.eps}"
        )

    # Stage B: target-domain geometry refresh. Requires a live VGGT model and the
    # multi-chart path (the redundant-DOF well-posedness / coverage machinery).
    refresh_at = _refresh_checkpoints(exp, args) if (is_multi and pipe is not None and vggt_model is not None) else []
    pending = list(refresh_at)
    image_size = int(exp.get("mv_vggt_image_size", 518))
    view_batch = int(exp.get("mv_view_batch_size", 1))
    confidence_drop = float(
        args.mv_refresh_confidence_drop if args.mv_refresh_confidence_drop is not None
        else config.get("refresh_confidence_drop", 0.3)
    )
    coverage_ratio = float(
        args.mv_refresh_coverage_ratio if args.mv_refresh_coverage_ratio is not None
        else config.get("refresh_coverage_ratio", 0.8)
    )
    state = {"projector": projector}
    if refresh_at:
        state.update(conf=float(geometry.confidence.mean()), union=source_union)
        print(
            f"MV geometry refresh enabled at progress {refresh_at} "
            f"(revert if confidence drop >{confidence_drop:.0%} or coverage <{coverage_ratio:.0%} of previous)"
        )

    # B4 (plan §3d): one-time escape transplant. At the escape checkpoint (the refresh
    # decode), score each view's escape (per-view CLIP-Dir of the decoded intermediate),
    # solve the canonical field from escaped views only, and overwrite the stubborn
    # views' low-frequency state once (basin initialization). Reuses the refresh decode.
    transplant_enabled = bool(
        args.mv_escape_transplant if args.mv_escape_transplant is not None
        else exp.get("mv_escape_transplant", config.get("escape_transplant", False))
    ) and is_multi and pipe is not None and vggt_model is not None
    transplant_threshold = float(
        args.mv_escape_transplant_threshold if args.mv_escape_transplant_threshold is not None
        else exp.get("mv_escape_transplant_threshold", config.get("escape_transplant_threshold", 0.02))
    )
    transplant_pending = [transplant_enabled]
    if transplant_enabled:
        if not refresh_at:
            raise ValueError("escape transplant needs a geometry refresh checkpoint (the escape decode)")
        if source_images is None or data is None:
            raise ValueError("escape transplant needs source_images and data for CLIP escape scoring")
        from transformers import CLIPModel, CLIPProcessor

        clip_name = exp.get("mv_escape_clip_model", "openai/clip-vit-large-patch14")
        escape_clip = CLIPModel.from_pretrained(clip_name).to(device).eval()
        escape_proc = CLIPProcessor.from_pretrained(clip_name)
        with torch.no_grad():
            _text = escape_proc(text=[data["source_prompt"], data["target_prompts"][0]],
                                return_tensors="pt", padding=True).to(device)
            _tf = torch.nn.functional.normalize(escape_clip.get_text_features(**_text), dim=-1)
            escape_text_dir = torch.nn.functional.normalize(_tf[1] - _tf[0], dim=-1)
            escape_src_feat = escape_clip.get_image_features(
                **escape_proc(images=source_images, return_tensors="pt").to(device)
            )
        print(
            f"MV escape transplant enabled: stubborn if per-view escape CLIP-Dir < {transplant_threshold} "
            f"(one-time basin init of stubborn views at the escape checkpoint)"
        )

    def _escape_scores(images):
        with torch.no_grad():
            feat = escape_clip.get_image_features(
                **escape_proc(images=images, return_tensors="pt").to(device)
            )
        direction = torch.nn.functional.normalize(feat - escape_src_feat, dim=-1)
        return (direction * escape_text_dir[None]).sum(-1)  # (num_views,)

    def _apply_transplant(displacement, images, checkpoint):
        num_views = state["projector"].num_views
        scores = _escape_scores(images)
        weights = scores.clamp_min(0.0)
        max_w = float(weights.max())
        norm_weights = (weights / max_w) if max_w > 1e-8 else weights
        stubborn = [bool(float(scores[m]) < transplant_threshold) for m in range(num_views)]
        radius = radius_schedule(checkpoint)
        print(
            f"MV escape transplant @progress={checkpoint:.2f}: "
            f"per-view escape CLIP-Dir=[" + " ".join(f"{float(s):.3f}" for s in scores) + "] "
            f"stubborn={[m for m in range(num_views) if stubborn[m]]}"
        )
        if not any(stubborn) or max_w <= 1e-8:
            print("MV escape transplant: no stubborn view (or no escaped view) -> no-op")
            return displacement
        transplanted, diag = state["projector"].transplant(
            displacement.float(), norm_weights.tolist(), stubborn, radius=radius
        )
        print(
            f"MV escape transplant applied: pcg_iters={diag.pcg_iters} "
            f"residual={diag.residual:.3e} coverage={diag.coverage:.4f} "
            f"correction_ratio={diag.correction_ratio:.4f}"
        )
        return transplanted.to(displacement.dtype)

    def maybe_refresh(displacement, progress):
        if not pending or progress < pending[0]:
            return displacement
        checkpoint = pending.pop(0)
        # FlowEdit's z_k is a clean latent: z_k = z_0 + D. Decode current views and
        # re-estimate geometry in the (partly edited) target domain.
        z_k = (source_latents + displacement).to(source_latents.dtype)
        images = decode_latents(pipe, z_k, view_batch)
        # Diagnostic dump: the decoded intermediate at the refresh checkpoint is exactly
        # the "escape confirmation" image set (per-view CLIP-Dir scored offline).
        decode_dir = Path("outputs") / exp["exp_name"] / "refresh_decodes"
        decode_dir.mkdir(parents=True, exist_ok=True)
        for view_index, decoded in enumerate(images):
            decoded.save(decode_dir / f"p{checkpoint:.2f}_view_{view_index:02d}.png")
        refreshed = estimate_vggt_geometry(images, device, image_size=image_size, model=vggt_model)
        # Detach geometry tensors from any inference-mode context so the autograd-based
        # warp adjoint (used inside PCG) can run on them.
        refreshed = VGGTSceneGeometry(
            depth=refreshed.depth.clone(),
            confidence=refreshed.confidence.clone(),
            extrinsics=refreshed.extrinsics.clone(),
            intrinsics=refreshed.intrinsics.clone(),
            prediction_size=refreshed.prediction_size,
        )
        new_projector, _, new_union = build_multi(refreshed, label=f"refresh@{checkpoint:.2f}")
        new_conf = float(refreshed.confidence.mean())
        drop = (state["conf"] - new_conf) / max(state["conf"], 1e-8)
        coverage_ok = new_union >= coverage_ratio * state["union"]
        confidence_ok = drop <= confidence_drop
        accept = coverage_ok and confidence_ok
        print(
            f"MV geometry refresh @progress={checkpoint:.2f}: "
            f"old_charts={state['projector'].charts} new_charts={new_projector.charts} "
            f"confidence {state['conf']:.4f}->{new_conf:.4f} (drop {drop:+.1%}) "
            f"union_coverage {state['union']:.4f}->{new_union:.4f} "
            f"warp {_projector_mean_warp(state['projector']):.3f}->{_projector_mean_warp(new_projector):.3f}px "
            f"decision={'ACCEPT' if accept else 'REVERT'}"
            + ("" if accept else f" (coverage_ok={coverage_ok} confidence_ok={confidence_ok})")
        )
        if accept:
            state.update(projector=new_projector, conf=new_conf, union=new_union)

        # B4: one-time basin initialization, reusing this checkpoint's escape decode and
        # the (possibly refreshed) projector now in state.
        if transplant_pending[0]:
            displacement = _apply_transplant(displacement, images, checkpoint)
            transplant_pending[0] = False
        return displacement

    step_index = 0

    def state_project(displacement, progress):
        nonlocal step_index
        displacement = maybe_refresh(displacement, progress)
        alpha = alpha_schedule(progress)
        radius = radius_schedule(progress)
        corrected, diagnostics = state["projector"].project(displacement, alpha, radius)
        charts = getattr(state["projector"], "charts", None)
        print(
            "MV canonical diagnostics "
            f"step={step_index} progress={progress:.4f} alpha={alpha:.3f} radius={radius:.3f} "
            f"pcg_iters={diagnostics.pcg_iters} residual={diagnostics.residual:.3e} "
            f"coverage={diagnostics.coverage:.4f} correction_ratio={diagnostics.correction_ratio:.4f}"
            + (f" charts={charts}" if charts is not None else "")
        )
        step_index += 1
        return corrected

    return state_project


def build_semantic_controller(pipe, exp, anchor_view):
    mode = exp.get("mv_semantic_coupling", "none")
    if mode in (None, "none", False):
        return None, None
    if mode != "anchor_kv":
        raise ValueError(f"unknown mv_semantic_coupling {mode!r}")
    if int(exp.get("mv_view_batch_size", 1)) != 1:
        raise ValueError("anchor_kv requires mv_view_batch_size: 1")
    layers = exp.get("mv_anchor_kv_layers", [4, 14])
    if len(layers) != 2:
        raise ValueError("mv_anchor_kv_layers must contain [first, last]")
    beta_schedule = parse_schedule(exp.get("mv_anchor_kv_beta_schedule"), [0.3, 0.25, 0.1, 0.0])
    guidance_schedule = parse_schedule(
        exp.get("mv_target_guidance_schedule"), [6.5, 6.5, 5.5, 5.5]
    )
    controller = AnchorKVController(
        pipe.transformer,
        anchor_view,
        beta_schedule,
        first_layer=int(layers[0]),
        last_layer=int(layers[1]),
        max_tokens=int(exp.get("mv_anchor_kv_max_tokens", 512)),
    )
    print(
        f"Anchor K/V: anchor={anchor_view}, layers={tuple(layers)}, "
        f"beta={beta_schedule.knots}, target_guidance={guidance_schedule.knots}"
    )
    return controller, guidance_schedule


def decode_latents(pipe, latents, batch_size=1):
    images = []
    for start in range(0, latents.shape[0], batch_size):
        denorm = (
            latents[start : start + batch_size] / pipe.vae.config.scaling_factor
            + pipe.vae.config.shift_factor
        )
        with torch.autocast("cuda"), torch.inference_mode():
            decoded = pipe.vae.decode(denorm, return_dict=False)[0]
        images.extend(pipe.image_processor.postprocess(decoded))
    return images


def build_bestofk_scorer(source_images, src_prompt, tar_prompt, device, clip_model, eval_size=(224, 224)):
    """Return a scorer(candidate_images) -> (score, mean_clipdir, fgmode, per_view_clipdir).

    score = mean per-view CLIP-Dir + lambda * FG-Mode (lambda applied by the caller);
    reuses the same CLIP-Dir / foreground-mode-consistency parts as evaluate_edits.py.
    """
    from transformers import CLIPModel, CLIPProcessor

    from mvflow.evaluation import edit_masks, foreground_mode_consistency, image_batch

    clip = CLIPModel.from_pretrained(clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(clip_model)
    with torch.no_grad():
        text = processor(text=[src_prompt, tar_prompt], return_tensors="pt", padding=True).to(device)
        text_features = torch.nn.functional.normalize(clip.get_text_features(**text), dim=-1)
        text_direction = torch.nn.functional.normalize(text_features[1] - text_features[0], dim=-1)
        source_features = clip.get_image_features(
            **processor(images=source_images, return_tensors="pt").to(device)
        )
    source_batch = image_batch(source_images, eval_size, device)

    def score(candidate_images, lambda_fg):
        with torch.no_grad():
            candidate_features = clip.get_image_features(
                **processor(images=candidate_images, return_tensors="pt").to(device)
            )
        direction = torch.nn.functional.normalize(candidate_features - source_features, dim=-1)
        per_view = (direction * text_direction[None]).sum(-1)
        candidate_batch = image_batch(candidate_images, eval_size, device)
        masks = edit_masks(source_batch, candidate_batch, threshold=0.08, dilation=15).cpu()
        foreground = []
        import numpy as np
        for view, image in enumerate(candidate_images):
            array = torch.from_numpy(np.array(image, copy=True)).float() / 255.0
            resized = torch.nn.functional.interpolate(
                masks[view : view + 1], size=array.shape[:2], mode="nearest"
            )[0, 0]
            foreground.append(
                Image.fromarray(((array * resized[..., None]).clamp(0, 1).numpy() * 255).astype("uint8"))
            )
        with torch.no_grad():
            foreground_features = clip.get_image_features(
                **processor(images=foreground, return_tensors="pt").to(device)
            )
        mean_clipdir = float(per_view.mean())
        fgmode = foreground_mode_consistency(foreground_features)
        return mean_clipdir + lambda_fg * fgmode, mean_clipdir, fgmode, per_view.tolist()

    return score


def run_best_of_k(common, pipe, source_latents, exp, args, state_projector, commit_index, view_batch, scorer):
    """Stage C: run K seeded trajectories to the commitment point, score, resume the best."""
    seed = int(exp["seed"])
    K = int(args.mv_bestofk or (exp.get("mv_bestofk") or {}).get("K", 4))
    lambda_fg = float(
        args.mv_bestofk_lambda if args.mv_bestofk_lambda is not None
        else (exp.get("mv_bestofk") or {}).get("lambda", 1.0)
    )
    print(f"MV best-of-K: K={K}, commit_index={commit_index}, lambda={lambda_fg}")
    candidates = []
    for k in range(K):
        torch.manual_seed(seed + 1000 * (k + 1))
        torch.cuda.manual_seed_all(seed + 1000 * (k + 1))
        checkpoint = FlowEditFLUX(**common, state_projector=None, commit_index=commit_index)
        images = decode_latents(pipe, checkpoint["unpacked"], view_batch)
        total, mean_clipdir, fgmode, per_view = scorer(images, lambda_fg)
        spread = float(torch.tensor(per_view).std())
        print(
            f"MV best-of-K trajectory {k}: score={total:.4f} mean_clipdir={mean_clipdir:.4f} "
            f"fgmode={fgmode:.4f} per_view_std={spread:.4f} "
            f"per_view_clipdir=[{' '.join(f'{v:.3f}' for v in per_view)}]"
        )
        candidates.append((total, k, checkpoint))
    best_total, best_k, best_checkpoint = max(candidates, key=lambda item: item[0])
    scores = [c[0] for c in candidates]
    print(
        f"MV best-of-K selected trajectory {best_k} (score={best_total:.4f}); "
        f"score spread over K: min={min(scores):.4f} max={max(scores):.4f} "
        f"std={float(torch.tensor(scores).std()):.4f}"
    )
    return FlowEditFLUX(**common, state_projector=state_projector, resume=best_checkpoint)


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    with open(args.exp_yaml) as file:
        experiments = yaml.load(file, Loader=yaml.FullLoader)
    if not experiments:
        raise ValueError(f"no experiments in {args.exp_yaml}")
    if args.seed is not None:
        for exp in experiments:
            exp["seed"] = args.seed
    if args.exp_name_suffix:
        for exp in experiments:
            exp["exp_name"] = exp["exp_name"] + args.exp_name_suffix

    model_type = experiments[0]["model_type"]
    if any(exp["model_type"] != model_type for exp in experiments):
        raise ValueError("all experiments in one invocation must use the same model_type")

    datasets = {}
    geometry_cache = {}
    geometry_jobs = []
    vggt_model = None
    need_live_vggt = any(_refresh_checkpoints(exp, args) for exp in experiments)
    for exp in experiments:
        dataset_path = exp["dataset_yaml"]
        if dataset_path not in datasets:
            with open(dataset_path) as file:
                datasets[dataset_path] = yaml.load(file, Loader=yaml.FullLoader)
        for data in datasets[dataset_path]:
            paths, images = load_images(data)
            enabled = len(images) > 1 and (args.mv or exp.get("mv_enabled", False))
            key = tuple(paths)
            if enabled and key not in {job[0] for job in geometry_jobs}:
                geometry_jobs.append((key, images, exp))

    if geometry_jobs:
        from vggt.models.vggt import VGGT

        print(f"Precomputing VGGT geometry for {len(geometry_jobs)} scene(s) ...")
        vggt_checkpoint = geometry_jobs[0][2].get("mv_vggt_checkpoint")
        if any(job[2].get("mv_vggt_checkpoint") != vggt_checkpoint for job in geometry_jobs):
            raise ValueError("all geometry jobs must use the same mv_vggt_checkpoint")
        if vggt_checkpoint:
            print(f"Loading VGGT checkpoint from {vggt_checkpoint}")
            vggt = VGGT()
            state_dict = torch.load(vggt_checkpoint, map_location="cpu", weights_only=True)
            vggt.load_state_dict(state_dict)
        else:
            vggt = VGGT.from_pretrained("facebook/VGGT-1B")
        vggt = vggt.to(device).eval()
        for parameter in vggt.parameters():
            parameter.requires_grad = False
        for key, images, exp in geometry_jobs:
            geometry_cache[key] = estimate_vggt_geometry(
                images,
                device,
                image_size=int(exp.get("mv_vggt_image_size", 518)),
                model=vggt,
            )
        if need_live_vggt:
            vggt_model = vggt  # Stage B refresh re-estimates geometry during the run
            print("Keeping VGGT model resident for Stage B geometry refresh")
        else:
            del vggt
            torch.cuda.empty_cache()

    if model_type == "FLUX":
        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16)
    elif model_type == "SD3":
        pipe = StableDiffusion3Pipeline.from_pretrained(
            "stabilityai/stable-diffusion-3-medium-diffusers", torch_dtype=torch.float16
        )
    else:
        raise NotImplementedError(f"Model type {model_type} not implemented")
    scheduler = pipe.scheduler
    pipe = pipe.to(device)

    for exp in experiments:
        seed = int(exp["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        dataset = datasets[exp["dataset_yaml"]]

        for data in dataset:
            image_paths, images = load_images(data)
            mv_enabled = len(images) > 1 and (args.mv or exp.get("mv_enabled", False))
            view_batch_size = int(exp.get("mv_view_batch_size", 1)) if mv_enabled else int(exp.get("view_batch_size", 1))
            source_latents = encode_images(pipe, images, device, view_batch_size).to(device)
            if len(images) > 1 and not mv_enabled:
                print("input_imgs supplied with MV disabled; views will be edited independently")
            canonical_enabled = mv_enabled and (
                args.mv_canonical_state or bool((exp.get("mv_canonical") or {}).get("enabled", False))
            )
            state_projector = None
            if canonical_enabled:
                state_projector = build_canonical_projector(
                    geometry_cache[tuple(image_paths)], source_latents, exp, args,
                    pipe=pipe, vggt_model=vggt_model, source_images=images, data=data,
                )
                field_projector, retain_mc_candidates = None, False
                # B3 (plan §3c): post-escape Anchor K/V may be stacked on the canonical
                # schedule. Anchor view is not the old auto rule but the escape-diagnostic
                # winner (highest per-view CLIP-Dir at t_escape), supplied via config.
                anchor_view = int(exp.get("mv_anchor_kv_view", 0))
                semantic_controller, guidance_schedule = (
                    build_semantic_controller(pipe, exp, anchor_view)
                    if model_type == "FLUX" and mv_enabled
                    else (None, None)
                )
            else:
                projector_result = (
                    build_mv_projector(geometry_cache[tuple(image_paths)], source_latents, exp, args)
                    if mv_enabled
                    else (None, 0, False)
                )
                field_projector, anchor_view, retain_mc_candidates = projector_result
                semantic_controller, guidance_schedule = (
                    build_semantic_controller(pipe, exp, anchor_view)
                    if model_type == "FLUX" and mv_enabled
                    else (None, None)
                )

            # plan §3l: high-frequency-only editing velocity. Standalone field
            # projector (view-agnostic) for the single-image grid path where no MV
            # projector is active. Applied each step to V_delta = V_tar - V_src.
            velocity_highpass = build_velocity_highpass_projector(exp, args)
            if velocity_highpass is not None:
                if field_projector is not None:
                    raise ValueError("velocity_highpass cannot be combined with an MV field projector")
                field_projector = velocity_highpass

            warped_noise = None
            if mv_enabled and (args.mv_warped_noise or exp.get("mv_warped_noise", False)):
                warped_noise = build_warped_noise(
                    geometry_cache[tuple(image_paths)], source_latents, exp, args
                )

            # plan §3m: parameter-free geometry lock (velphase-derived phase projection).
            velocity_phase_lock = build_velocity_phase_lock(exp, args)
            # plan §3n: DTCWPT phase-lock state filter.
            wavelet_mask = None
            if getattr(args, "wavelet_semantic_mask", None) is not None:
                print(f"Generating semantic mask for wavelet lock relaxation using CLIPSeg with prompt: '{args.wavelet_semantic_mask}'")
                from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
                seg_model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(device).eval()
                seg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
                
                def largest_cc(mask):
                    V, _, H, W = mask.shape
                    out = torch.zeros_like(mask)
                    idx = (torch.arange(H * W, device=mask.device, dtype=torch.float32).reshape(1, 1, H, W) + 1)
                    for v in range(V):
                        m = (mask[v:v + 1] > 0.5).float()
                        if m.sum() == 0:
                            continue
                        lab = idx * m
                        for _ in range(H + W):
                            new = torch.nn.functional.max_pool2d(lab, 3, stride=1, padding=1) * m
                            if torch.equal(new, lab):
                                break
                            lab = new
                        vals, counts = lab[m > 0].unique(return_counts=True)
                        top = vals[counts.argmax()]
                        out[v:v + 1] = (lab == top).float()
                    return out

                def dilate(mask, k=15):
                    if k <= 1:
                        return mask
                    return torch.nn.functional.max_pool2d(mask, k, stride=1, padding=k // 2)
                
                seg_masks = []
                if len(images) == 1:
                    grid_img = images[0]
                    rows, cols = 3, 3
                    cell_h = grid_img.height // rows
                    cell_w = grid_img.width // cols
                    
                    sub_masks = []
                    for r in range(rows):
                        for c in range(cols):
                            left = c * cell_w
                            top = r * cell_h
                            right = left + cell_w
                            bottom = top + cell_h
                            cell_img = grid_img.crop((left, top, right, bottom))
                            
                            inp = seg_proc(text=[args.wavelet_semantic_mask], images=[cell_img], return_tensors="pt").to(device)
                            with torch.no_grad():
                                out = seg_model(**inp).logits
                            prob = torch.sigmoid(out.reshape(1, 1, *out.shape[-2:]).float())
                            binary = (prob >= 0.4).float()
                            binary = largest_cc(binary)
                            binary = torch.nn.functional.interpolate(binary, size=(cell_h, cell_w), mode="nearest")
                            binary = dilate(binary, 15)
                            sub_masks.append(binary[0, 0].cpu().numpy())
                            
                    large_mask_np = np.zeros((grid_img.height, grid_img.width), dtype=np.float32)
                    for i in range(rows * cols):
                        r, c = i // cols, i % cols
                        large_mask_np[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = sub_masks[i]
                    
                    wavelet_mask = torch.from_numpy(large_mask_np).unsqueeze(0).unsqueeze(0).to(device)
                else:
                    for img in images:
                        inp = seg_proc(text=[args.wavelet_semantic_mask], images=[img], return_tensors="pt").to(device)
                        with torch.no_grad():
                            out = seg_model(**inp).logits
                        prob = torch.sigmoid(out.reshape(1, 1, *out.shape[-2:]).float())
                        binary = (prob >= 0.4).float()
                        binary = largest_cc(binary)
                        binary = torch.nn.functional.interpolate(binary, size=(img.height, img.width), mode="nearest")
                        binary = dilate(binary, 15)
                        seg_masks.append(binary)
                    wavelet_mask = torch.cat(seg_masks, dim=0).to(device)
                
            wavelet_state_lock = build_wavelet_state_lock(exp, args, mask=wavelet_mask)

            # G1 (plan §3k): gutter-freeze repaint for the single-image grid path.
            gutter_repaint = build_gutter_repaint(exp, source_latents, pipe)

            bestofk_config = exp.get("mv_bestofk") or {}
            bestofk_k = int(args.mv_bestofk or bestofk_config.get("K", 1))
            bestofk_enabled = (
                model_type == "FLUX" and canonical_enabled and bestofk_k > 1
            )
            commit_progress = float(
                args.mv_bestofk_commit if args.mv_bestofk_commit is not None
                else bestofk_config.get("commit", 0.3)
            )
            commit_index = None
            if bestofk_enabled:
                progress_by_step = _flowedit_progress(int(exp["T_steps"]), int(exp["n_min"]), int(exp["n_max"]))
                eligible = [i for i, p in progress_by_step.items() if p <= commit_progress]
                commit_index = max(eligible) if eligible else min(progress_by_step)

            for target_number, target_prompt in enumerate(data["target_prompts"]):
                # A0 (plan §3e): optional per-view target prompt override. Backward
                # compatible — with no override tar_prompt stays the shared string.
                tar_prompt_arg = _build_view_prompts(target_prompt, exp, len(images), mv_enabled)
                common = dict(
                    pipe=pipe,
                    scheduler=scheduler,
                    x_src=source_latents,
                    src_prompt=data["source_prompt"],
                    tar_prompt=tar_prompt_arg,
                    negative_prompt="",
                    T_steps=int(exp["T_steps"]),
                    n_avg=int(exp["n_avg"]),
                    src_guidance_scale=float(exp["src_guidance_scale"]),
                    tar_guidance_scale=float(exp["tar_guidance_scale"]),
                    n_min=int(exp["n_min"]),
                    n_max=int(exp["n_max"]),
                    field_projector=field_projector,
                    shared_noise=mv_enabled,
                    view_batch_size=view_batch_size if mv_enabled else None,
                    retain_mc_candidates=retain_mc_candidates,
                    state_projector=state_projector,
                )
                if model_type == "SD3":
                    edited = FlowEditSD3(**common)
                elif bestofk_enabled:
                    scorer = build_bestofk_scorer(
                        images, data["source_prompt"], target_prompt, device,
                        exp.get("mv_bestofk_clip_model", "openai/clip-vit-large-patch14"),
                    )
                    common_no_projector = {k: v for k, v in common.items() if k != "state_projector"}
                    edited = run_best_of_k(
                        common_no_projector, pipe, source_latents, exp, args,
                        state_projector, commit_index, view_batch_size, scorer,
                    )
                else:
                    edited = FlowEditFLUX(
                        **common,
                        semantic_controller=semantic_controller,
                        target_guidance_schedule=guidance_schedule,
                        warped_noise=warped_noise,
                        repaint=gutter_repaint,
                        phase_lock=velocity_phase_lock,
                        state_filter=wavelet_state_lock,
                    )
                output_images = decode_latents(pipe, edited, view_batch_size)

                source_name = data.get("name", Path(image_paths[0]).stem)
                save_dir = Path("outputs") / exp["exp_name"] / model_type / f"src_{source_name}" / f"tar_{target_number}"
                save_dir.mkdir(parents=True, exist_ok=True)
                suffix = (
                    f"T_steps_{exp['T_steps']}_n_avg_{exp['n_avg']}_cfg_enc_{exp['src_guidance_scale']}_"
                    f"cfg_dec{exp['tar_guidance_scale']}_n_min_{exp['n_min']}_n_max_{exp['n_max']}_seed{seed}"
                )
                for view, output_image in enumerate(output_images):
                    view_suffix = f"_view_{view:02d}" if len(output_images) > 1 else ""
                    output_image.save(save_dir / f"output_{suffix}{view_suffix}.png")
                with open(save_dir / "prompts.txt", "w") as file:
                    file.write(f"Source prompt: {data['source_prompt']}\n")
                    file.write(f"Target prompt: {target_prompt}\n")
                    file.write(f"Seed: {seed}\n")
                    file.write(f"Sampler type: {model_type}\n")
                    file.write(f"Multi-view projection: {mv_enabled}\n")
                    file.write(f"Semantic coupling: {exp.get('mv_semantic_coupling', 'none')}\n")
                    if semantic_controller is not None:
                        file.write(f"Anchor view: {anchor_view}\n")
            if semantic_controller is not None:
                semantic_controller.close()
    print("Done")


if __name__ == "__main__":
    main()
