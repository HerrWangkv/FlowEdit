"""VGGT-only source geometry and projective latent-field warping."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .wls import WarpEdge


def warp_tensor(tensor: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp ``tensor`` with target-to-source displacements in field pixels."""
    if tensor.ndim != 4 or flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError("expected tensor (B,C,H,W) and flow (B,2,H,W)")
    batch, _, height, width = tensor.shape
    if flow.shape[0] not in (1, batch) or flow.shape[-2:] != (height, width):
        raise ValueError("flow batch/spatial shape is incompatible with tensor")

    yy, xx = torch.meshgrid(
        torch.arange(height, device=tensor.device),
        torch.arange(width, device=tensor.device),
        indexing="ij",
    )
    grid = torch.stack((xx, yy), dim=-1).float().unsqueeze(0)
    target = grid + flow.permute(0, 2, 3, 1).float()
    target = torch.stack(
        (
            2.0 * target[..., 0] / max(width - 1, 1) - 1.0,
            2.0 * target[..., 1] / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )
    return F.grid_sample(
        tensor,
        target.to(tensor.dtype),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def _edge_pairs(num_views: int, mode: str | Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    if not isinstance(mode, str):
        return list(mode)
    if mode == "all":
        return [(m, n) for m in range(num_views) for n in range(num_views) if m != n]
    if mode == "adjacent":
        return [pair for i in range(num_views - 1) for pair in ((i, i + 1), (i + 1, i))]
    raise ValueError(f"unknown edge mode {mode!r}; expected 'adjacent' or 'all'")


@dataclass
class VGGTSceneGeometry:
    """Joint VGGT depth/camera prediction in one internally consistent gauge."""

    depth: torch.Tensor
    confidence: torch.Tensor
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    prediction_size: tuple[int, int]

    @property
    def num_views(self) -> int:
        return int(self.depth.shape[0])

    def _scaled(self, field_size: tuple[int, int], device) -> tuple[torch.Tensor, ...]:
        height, width = field_size
        pred_h, pred_w = self.prediction_size
        depth = F.interpolate(
            self.depth[:, None].to(device), size=field_size, mode="bilinear", align_corners=True
        )[:, 0]
        confidence = F.interpolate(
            self.confidence[:, None].to(device), size=field_size, mode="bilinear", align_corners=True
        )
        normalized_confidence = torch.empty_like(confidence)
        for view in range(self.num_views):
            scale = torch.quantile(confidence[view].flatten(), 0.95).clamp_min(1e-6)
            normalized_confidence[view] = (confidence[view] / scale).clamp(0.0, 1.0)
        intrinsics = self.intrinsics.to(device).clone()
        intrinsics[:, 0] *= width / pred_w
        intrinsics[:, 1] *= height / pred_h
        return depth.float(), normalized_confidence.float(), self.extrinsics.to(device).float(), intrinsics.float()

    @staticmethod
    def _flow_between(
        target: int,
        source: int,
        depth: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project target-view surface points into the source view."""
        height, width = depth.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=depth.device),
            torch.arange(width, device=depth.device),
            indexing="ij",
        )
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).float().reshape(-1, 3)
        rays = pixels @ torch.linalg.inv(intrinsics[target]).T
        points_target = rays * depth[target].reshape(-1, 1)

        rotation_target = extrinsics[target, :3, :3]
        translation_target = extrinsics[target, :3, 3]
        points_world = (points_target - translation_target) @ rotation_target
        rotation_source = extrinsics[source, :3, :3]
        translation_source = extrinsics[source, :3, 3]
        points_source = points_world @ rotation_source.T + translation_source

        projected = points_source @ intrinsics[source].T
        z = points_source[:, 2]
        sample_x = projected[:, 0] / projected[:, 2].clamp_min(1e-6)
        sample_y = projected[:, 1] / projected[:, 2].clamp_min(1e-6)
        valid = (
            (z > 1e-4)
            & (sample_x >= 0)
            & (sample_x <= width - 1)
            & (sample_y >= 0)
            & (sample_y <= height - 1)
        ).reshape(1, 1, height, width)
        flow = torch.stack((sample_x - pixels[:, 0], sample_y - pixels[:, 1]), dim=0)
        flow = flow.reshape(1, 2, height, width)
        flow = torch.where(valid.expand_as(flow), flow, torch.zeros_like(flow))
        return flow, valid, z.reshape(1, 1, height, width)

    def build_edges(
        self,
        field_size: tuple[int, int],
        device: torch.device | str,
        *,
        edge_mode: str | Iterable[tuple[int, int]] = "all",
        cycle_threshold: float = 2.0,
        depth_relative_tolerance: float = 0.08,
    ) -> list[WarpEdge]:
        """Create VGGT projective warps with confidence, occlusion, and cycle gates."""
        depth, confidence, extrinsics, intrinsics = self._scaled(field_size, device)
        pairs = _edge_pairs(self.num_views, edge_mode)
        required = set(pairs) | {(n, m) for m, n in pairs}
        flows: dict[tuple[int, int], torch.Tensor] = {}
        initial_weights: dict[tuple[int, int], torch.Tensor] = {}

        for target, source in sorted(required):
            flow, valid, projected_depth = self._flow_between(
                target, source, depth, extrinsics, intrinsics
            )
            sampled_depth = warp_tensor(depth[source : source + 1, None], flow)
            tolerance = float(depth_relative_tolerance) * torch.maximum(
                sampled_depth.abs(), projected_depth.abs()
            ).clamp_min(1e-4)
            depth_consistent = (sampled_depth - projected_depth).abs() <= tolerance
            sampled_confidence = warp_tensor(confidence[source : source + 1], flow)
            weight = (
                valid.float()
                * depth_consistent.float()
                * confidence[target : target + 1]
                * sampled_confidence
            )
            flows[(target, source)] = flow
            initial_weights[(target, source)] = weight

        edges = []
        for target, source in pairs:
            flow = flows[(target, source)]
            reverse_warped = warp_tensor(flows[(source, target)], flow)
            cycle_error = (flow + reverse_warped).square().sum(1, keepdim=True).sqrt()
            cycle_gate = (cycle_error <= float(cycle_threshold)).float()
            edges.append(
                WarpEdge(target, source, flow, initial_weights[(target, source)] * cycle_gate)
            )
        return edges


def estimate_vggt_geometry(
    images: Sequence[Image.Image],
    device: torch.device | str,
    *,
    image_size: int = 518,
    model=None,
) -> VGGTSceneGeometry:
    """Estimate depth and cameras jointly from source views; no GT is consumed."""
    if model is None:
        from vggt.models.vggt import VGGT

        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    tensors = torch.stack(
        [
            torch.from_numpy(np.array(image.convert("RGB"), copy=True))
            .permute(2, 0, 1)
            .float()
            / 255.0
            for image in images
        ]
    )
    tensors = F.interpolate(
        tensors, size=(image_size, image_size), mode="bilinear", align_corners=True
    ).to(device)
    with torch.inference_mode():
        prediction = model(tensors.unsqueeze(0))
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        prediction["pose_enc"], (image_size, image_size)
    )
    return VGGTSceneGeometry(
        depth=prediction["depth"][0, ..., 0].float().cpu(),
        confidence=prediction["depth_conf"][0].float().cpu(),
        extrinsics=extrinsics[0].float().cpu(),
        intrinsics=intrinsics[0].float().cpu(),
        prediction_size=(image_size, image_size),
    )
