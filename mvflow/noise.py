"""Geometry-consistent warped noise for multi-view FlowEdit (plan §3i, N0).

Discrete measure-preserving realization of `docs/warped_noise_theory.md` §2.3/§3.
Corresponding latent pixels across views are identified into one canonical *track*
(a surface point) and share a single standard-normal draw. Two guarantees follow
by construction, which is why the marginal stays exactly on the training manifold:

* **within-view injective** — a track is never allowed to contain two pixels of the
  same view (a surface point projects at most once per view), so every pixel of a
  given view maps to a *distinct* track and each per-view marginal is exactly
  ``N(0, I)`` (each pixel is one independent standard-normal draw);
* **cross-view identity** — matched pixels in different views share the same track and
  therefore the *same* draw, i.e. correlation 1 along a gated correspondence.

A track with a single pixel (no cross-view match) is its own independent draw — this
is exactly the fresh disocclusion noise of §3.4, obtained for free. The union over all
view pairs realizes the point-cloud canonical of §3.2 (a stubborn view's pixel is
covered as soon as it matches *any* other view), which is the construction with
non-collapsing per-view coverage.

The module is deliberately pipeline-agnostic: it consumes gated correspondence edges
(the same `WarpEdge(target, source, flow, weight)` produced by
`mvflow.geometry.build_edges`) and produces per-view spatial noise plus a per-view
correlated-coverage readout ``c_v``. The VGGT/RoMa maps are built by the caller.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def _iter_find(parent: np.ndarray, i: int) -> int:
    """Union-find root with path halving (iterative, no recursion depth limit)."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def build_canonical_tracks(
    edges: Sequence,
    num_views: int,
    height: int,
    width: int,
    *,
    weight_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify corresponding latent pixels across views into canonical tracks.

    Greedy union-find over the gated correspondences, rejecting any merge that would
    place two pixels of the *same* view in one track (preserving within-view
    injectivity, hence the exact per-view Gaussian marginal). Each unordered view pair
    is processed once (edges usually contain both directions).

    Returns
    -------
    labels : LongTensor ``[num_views, height, width]``
        Compact track id in ``[0, num_tracks)`` for every pixel.
    sizes : LongTensor ``[num_tracks]``
        Number of pixels (equivalently, distinct views) in each track.
    """
    n = num_views * height * width
    parent = np.arange(n, dtype=np.int64)
    # Per-root bitmask of which views are present in the component (num_views <= 63).
    if num_views > 63:
        raise ValueError("build_canonical_tracks supports up to 63 views (bitmask)")
    view_mask = np.zeros(n, dtype=np.int64)
    base = np.arange(height * width, dtype=np.int64)
    for v in range(num_views):
        view_mask[v * height * width + base] = np.int64(1) << np.int64(v)

    hw = height * width
    seen_pairs: set[tuple[int, int]] = set()
    for edge in edges:
        target = int(edge.target)
        source = int(edge.source)
        if target == source:
            continue
        key = (min(target, source), max(target, source))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        flow = edge.flow  # [1, 2, H, W]  target -> source displacement in field pixels
        weight = edge.weight  # [1, 1, H, W] gate (>0 where trusted/consistent)
        flow = flow[0].detach().to(torch.float32).cpu()
        gate = weight[0, 0].detach().to(torch.float32).cpu().numpy()

        yy, xx = torch.meshgrid(
            torch.arange(height), torch.arange(width), indexing="ij"
        )
        src_x = torch.round(xx.float() + flow[0]).long()
        src_y = torch.round(yy.float() + flow[1]).long()
        in_bounds = (
            (src_x >= 0) & (src_x < width) & (src_y >= 0) & (src_y < height)
        ).numpy()
        valid = (gate > float(weight_threshold)) & in_bounds
        if not valid.any():
            continue

        tgt_flat = (target * hw + (yy * width + xx).numpy())[valid]
        src_flat = (
            source * hw + (src_y * width + src_x).numpy()
        )[valid]
        for a, b in zip(tgt_flat.tolist(), src_flat.tolist()):
            ra = _iter_find(parent, a)
            rb = _iter_find(parent, b)
            if ra == rb:
                continue
            if view_mask[ra] & view_mask[rb]:
                continue  # would collide two pixels of the same view -> reject
            # union by attaching rb under ra
            parent[rb] = ra
            view_mask[ra] |= view_mask[rb]

    roots = np.array([_iter_find(parent, i) for i in range(n)], dtype=np.int64)
    unique, inverse, counts = np.unique(roots, return_inverse=True, return_counts=True)
    labels = torch.from_numpy(inverse.reshape(num_views, height, width).astype(np.int64))
    sizes = torch.from_numpy(counts.astype(np.int64))
    return labels, sizes


def correlated_coverage(
    labels: torch.Tensor,
    sizes: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-view fraction of (foreground) pixels whose track is shared with ≥1 view.

    A pixel is *correlated* iff its track has size ≥ 2; by the within-view injectivity
    guarantee that necessarily means it matches a pixel in a different view. With no
    foreground mask the denominator is all pixels; the interpretability gate (§3.2)
    uses a foreground mask so background pixels do not dilute the stubborn-view budget.
    """
    num_views, height, width = labels.shape
    covered = (sizes[labels] >= 2).float()  # [V, H, W]
    if foreground is None:
        return covered.reshape(num_views, -1).mean(dim=1)
    fg = foreground.to(device=covered.device, dtype=covered.dtype)
    if fg.ndim == 4:
        fg = fg[:, 0]
    fg = fg.reshape(num_views, -1)
    num = (covered.reshape(num_views, -1) * fg).sum(dim=1)
    den = fg.sum(dim=1).clamp_min(1.0)
    return num / den


class WarpedNoise:
    """Geometry-consistent warped-noise sampler over precomputed canonical tracks.

    Enabled: draws one standard normal per track and scatters it to every view, giving
    cross-view-correlated, per-view-white ``N(0, I)`` noise. Disabled: reproduces the
    shared-CRN path (``torch.randn_like(x[:1]).expand_as(x)``) **bit-for-bit**, so the
    ``--mv-warped-noise`` off state is a strict superset of the frozen method.
    """

    def __init__(
        self,
        labels: torch.Tensor,
        sizes: torch.Tensor,
        *,
        enabled: bool = True,
        coverage: Optional[torch.Tensor] = None,
    ) -> None:
        self.labels = labels
        self.sizes = sizes
        self.enabled = bool(enabled)
        self.num_views, self.height, self.width = labels.shape
        self.num_tracks = int(sizes.shape[0])
        self.coverage = coverage

    @classmethod
    def from_edges(
        cls,
        edges: Sequence,
        num_views: int,
        height: int,
        width: int,
        *,
        enabled: bool = True,
        foreground: Optional[torch.Tensor] = None,
        weight_threshold: float = 0.0,
    ) -> "WarpedNoise":
        labels, sizes = build_canonical_tracks(
            edges, num_views, height, width, weight_threshold=weight_threshold
        )
        coverage = correlated_coverage(labels, sizes, foreground)
        return cls(labels, sizes, enabled=enabled, coverage=coverage)

    @staticmethod
    def shared_like(x: torch.Tensor) -> torch.Tensor:
        """Bit-identical to ``FlowEdit_utils._randn_like_views(x, shared=True)``."""
        if x.shape[0] == 1:
            return torch.randn_like(x)
        return torch.randn_like(x[:1]).expand_as(x).clone()

    def sample_spatial(self, channels: int, device, dtype) -> torch.Tensor:
        """Per-view warped noise ``[V, C, H, W]``; each pixel one standard-normal draw."""
        track_noise = torch.randn(
            self.num_tracks, channels, device=device, dtype=torch.float32
        )
        labels = self.labels.to(device)
        eps = track_noise[labels.reshape(-1)]  # [V*H*W, C]
        eps = eps.reshape(self.num_views, self.height, self.width, channels)
        eps = eps.permute(0, 3, 1, 2).contiguous()
        return eps.to(dtype)

    def sample_like(self, x: torch.Tensor) -> torch.Tensor:
        """Return warped (enabled) or shared-CRN (disabled) noise shaped like ``x``.

        ``x`` is a spatial latent ``[V, C, H, W]`` matching the track grid. Packed
        FLUX latents are handled by the caller (unpack shape -> sample -> pack).
        """
        if not self.enabled:
            return self.shared_like(x)
        if x.shape[-2:] != (self.height, self.width):
            raise ValueError(
                f"warped-noise grid {(self.height, self.width)} != latent grid {tuple(x.shape[-2:])}"
            )
        return self.sample_spatial(x.shape[1], x.device, x.dtype)
