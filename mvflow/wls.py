"""Matrix-free symmetric WLS projection for multi-view latent fields."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WarpEdge:
    """A directed residual ``sqrt(weight) * (u[target] - W u[source])``."""

    target: int
    source: int
    flow: torch.Tensor
    weight: torch.Tensor


class WarpWLSProjector:
    """Solve ``(I + gamma A^T A) u = c`` with matrix-free PCG."""

    def __init__(self, num_views: int, edges: list[WarpEdge], *, max_iters: int = 20, tol: float = 1e-5):
        self.num_views = int(num_views)
        self.edges = list(edges)
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        for edge in self.edges:
            if not (0 <= edge.target < num_views and 0 <= edge.source < num_views):
                raise ValueError(f"edge {(edge.target, edge.source)} is outside {num_views} views")

    @staticmethod
    def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        from .geometry import warp_tensor

        return warp_tensor(x, flow)

    def _warp_adjoint(self, residual: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            x = torch.zeros_like(residual, requires_grad=True)
            warped = self._warp(x, flow)
            (gradient,) = torch.autograd.grad(warped, x, grad_outputs=residual)
        return gradient.detach()

    def normal(self, field: torch.Tensor) -> torch.Tensor:
        """Apply ``A^T A`` for the configured directed residual graph."""
        if field.ndim != 4 or field.shape[0] != self.num_views:
            raise ValueError(f"expected ({self.num_views},C,H,W), got {tuple(field.shape)}")
        output = torch.zeros_like(field)
        for edge in self.edges:
            flow = edge.flow.to(device=field.device, dtype=torch.float32)
            weight = edge.weight.to(device=field.device, dtype=field.dtype)
            residual = weight * (
                field[edge.target : edge.target + 1]
                - self._warp(field[edge.source : edge.source + 1], flow)
            )
            output[edge.target : edge.target + 1] += residual
            output[edge.source : edge.source + 1] -= self._warp_adjoint(residual, flow)
        return output

    def _preconditioner(self, like: torch.Tensor, gamma: float) -> torch.Tensor:
        degree = torch.zeros(
            (self.num_views, 1, *like.shape[-2:]), device=like.device, dtype=like.dtype
        )
        for edge in self.edges:
            degree[edge.target : edge.target + 1] += edge.weight.to(like.device, like.dtype)
        return (1.0 + float(gamma) * degree).clamp_min(1e-6)

    def project(self, field: torch.Tensor, gamma: float) -> torch.Tensor:
        """Return the unique WLS field, preserving input dtype and shape."""
        gamma = float(gamma)
        if gamma <= 0.0 or not self.edges or self.num_views == 1:
            return field

        original_dtype = field.dtype
        right_hand_side = field.float()

        def hessian(value: torch.Tensor) -> torch.Tensor:
            return value + gamma * self.normal(value)

        estimate = right_hand_side.clone()
        residual = right_hand_side - hessian(estimate)
        scale = torch.linalg.vector_norm(right_hand_side).clamp_min(1e-12)
        diagonal = self._preconditioner(right_hand_side, gamma)
        preconditioned = residual / diagonal
        direction = preconditioned.clone()
        rz = torch.sum(residual * preconditioned)

        for _ in range(self.max_iters):
            h_direction = hessian(direction)
            denominator = torch.sum(direction * h_direction).clamp_min(1e-20)
            step = rz / denominator
            estimate = estimate + step * direction
            residual = residual - step * h_direction
            if torch.linalg.vector_norm(residual) / scale <= self.tol:
                break
            preconditioned = residual / diagonal
            rz_next = torch.sum(residual * preconditioned)
            direction = preconditioned + (rz_next / rz.clamp_min(1e-20)) * direction
            rz = rz_next
        return estimate.to(original_dtype)

    def project_causal(
        self,
        field: torch.Tensor,
        gamma: float,
        *,
        order: list[int] | tuple[int, ...] | None = None,
        alpha: float = 1.0,
        lowfreq_radius: float | None = None,
        confidence_tau: float | None = None,
    ) -> torch.Tensor:
        """Frozen-parent directed projection with no adjoint/backward influence.

        When ``confidence_tau`` is set, parent fields are degree-normalized and
        gamma is attenuated by ``clamp(sum(weights) / confidence_tau, 0, 1)``.
        This makes gamma independent of the number of reliable parents while
        retaining weak coupling where total geometric confidence is low.
        """
        gamma = float(gamma)
        alpha = float(alpha)
        if gamma <= 0.0 or alpha <= 0.0 or self.num_views == 1:
            return field
        order = list(range(self.num_views)) if order is None else [int(view) for view in order]
        if sorted(order) != list(range(self.num_views)):
            raise ValueError(f"causal order must be a permutation of 0..{self.num_views - 1}")
        if confidence_tau is not None and float(confidence_tau) <= 0.0:
            raise ValueError("confidence_tau must be positive")
        original_dtype = field.dtype
        raw = field.float()
        output = raw.clone()
        edge_by_pair = {(edge.target, edge.source): edge for edge in self.edges}
        processed: list[int] = []
        for target in order:
            if not processed:
                processed.append(target)
                continue
            weighted_sum = torch.zeros_like(raw[target : target + 1])
            weight_sum = torch.zeros((1, 1, *raw.shape[-2:]), device=raw.device, dtype=raw.dtype)
            for source in processed:
                edge = edge_by_pair.get((target, source))
                if edge is None:
                    continue
                weight = edge.weight.to(raw.device, raw.dtype)
                flow = edge.flow.to(raw.device, torch.float32)
                weighted_sum += weight * self._warp(output[source : source + 1], flow)
                weight_sum += weight
            if confidence_tau is None:
                candidate = (raw[target : target + 1] + gamma * weighted_sum) / (1.0 + gamma * weight_sum)
            else:
                has_support = weight_sum > 0
                parent_mean = weighted_sum / weight_sum.clamp_min(1e-8)
                reliability = (weight_sum / float(confidence_tau)).clamp(0.0, 1.0)
                effective_gamma = gamma * reliability
                candidate = (
                    raw[target : target + 1] + effective_gamma * parent_mean
                ) / (1.0 + effective_gamma)
                candidate = torch.where(has_support, candidate, raw[target : target + 1])
            if lowfreq_radius is None:
                output[target : target + 1] = raw[target : target + 1] + alpha * (candidate - raw[target : target + 1])
            else:
                from .frequency import apply_lowfreq_residual
                output[target : target + 1] = apply_lowfreq_residual(
                    raw[target : target + 1], candidate, alpha, float(lowfreq_radius)
                )
            processed.append(target)
        return output.to(original_dtype)
