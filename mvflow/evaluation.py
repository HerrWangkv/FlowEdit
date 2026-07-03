"""Foreground-aware evaluation helpers for multi-view edits."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from .geometry import warp_tensor
from .wls import WarpEdge


def image_batch(images: list[Image.Image], size: tuple[int, int], device="cpu") -> torch.Tensor:
    tensors = [
        torch.from_numpy(np.array(image.convert("RGB"), copy=True))
        .permute(2, 0, 1)
        .float()
        / 255.0
        for image in images
    ]
    return F.interpolate(torch.stack(tensors), size=size, mode="bilinear", align_corners=True).to(device)


def edit_masks(
    source: torch.Tensor,
    edited: torch.Tensor,
    *,
    threshold: float = 0.08,
    dilation: int = 15,
) -> torch.Tensor:
    """Detect and dilate regions materially changed from the source views."""
    difference = (edited - source).abs().mean(1, keepdim=True)
    masks = (difference >= float(threshold)).float()
    if dilation > 1:
        if dilation % 2 == 0:
            raise ValueError("dilation kernel must be odd")
        masks = F.max_pool2d(masks, dilation, stride=1, padding=dilation // 2)
    return masks


def edit_region_ph_loss(
    source: torch.Tensor,
    edited: torch.Tensor,
    edges: list[WarpEdge],
    *,
    threshold: float = 0.08,
    dilation: int = 15,
) -> float:
    """Weighted photometric disagreement restricted to the union of edited regions."""
    masks = edit_masks(source, edited, threshold=threshold, dilation=dilation)
    numerator = edited.new_tensor(0.0)
    denominator = edited.new_tensor(0.0)
    for edge in edges:
        warped_image = warp_tensor(edited[edge.source : edge.source + 1], edge.flow)
        warped_mask = warp_tensor(masks[edge.source : edge.source + 1], edge.flow)
        region = torch.maximum(masks[edge.target : edge.target + 1], warped_mask)
        weight = edge.weight.to(edited.device, edited.dtype) * region
        residual = (edited[edge.target : edge.target + 1] - warped_image).abs().mean(1, keepdim=True)
        numerator += (weight * residual).sum()
        denominator += weight.sum()
    return float(numerator / denominator.clamp_min(1e-8))


def foreground_mode_consistency(embeddings: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity of per-view foreground embeddings."""
    normalized = F.normalize(embeddings.float(), dim=-1)
    similarities = normalized @ normalized.T
    count = embeddings.shape[0]
    if count < 2:
        return 1.0
    return float((similarities.sum() - count) / (count * (count - 1)))
