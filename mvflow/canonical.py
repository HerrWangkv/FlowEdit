"""Canonical state-space consensus projection for accumulated MV-edit displacements.

Instead of penalizing a dense pairwise warp graph with a ``gamma`` weight (see
``mvflow/wls.py``), this parametrizes the warp-consistent subspace directly: the
edit is a *single* canonical low-frequency displacement field ``e`` living on one
chosen view's grid, warped into every view and mixed into the accumulated state
residual.  The theory-doc derivation (§8.2) shows the symmetric WLS solution
collapses onto this subspace as ``gamma -> inf``; here we skip the penalty and
solve on the subspace itself.

Consequences (each has a unit test in ``tests/test_mvflow.py``):
- ``gamma``, degree normalization, causal ``rho``/``tau`` and root/order choices
  all disappear.  The only surviving knobs are ``alpha`` (state-residual mix) and
  the low-pass radius ``r``.
- The constrained object is the *accumulated* displacement ``D = z_k - z_0`` (a
  persistent state), not the per-step instantaneous velocity field, so temporal
  consistency comes for free and early mistakes remain correctable.

Extension directions (first version keeps one view grid as the canonical domain):
a VGGT point-cloud canonical domain, or a multi-chart union of view grids.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .frequency import lowpass_fft
from .geometry import warp_tensor


@dataclass(frozen=True)
class CanonicalDiagnostics:
    """Per-step diagnostics for logging into the ledger."""

    pcg_iters: int
    residual: float
    coverage: float
    correction_ratio: float


class CanonicalStateProjector:
    r"""Project an accumulated displacement onto one canonical warp-consistent field.

    Solves the normal equations for a single canonical field ``e`` on the
    ``canon_view`` grid::

        (eps I + sum_m W_{m<-c}^T S_m W_{m<-c}) e = sum_m W_{m<-c}^T S_m D^(m)

    then corrects each view's displacement toward its warped canonical estimate::

        D^(m) <- D^(m) + alpha * LP_r( gate_m . (W_{m<-c} e - D^(m)) )

    ``W_{m<-c}`` warps a canonical-grid field to view ``m`` (``grid_sample`` via
    ``warp_tensor``); ``S_m`` is the VGGT trust map on view ``m``'s grid; the
    canonical view itself contributes an identity warp with full trust so ``e`` is
    anchored to ``D^(canon)``.  ``gate_m = (S_m > 0)`` prevents pulling views where
    the canonical grid provides no support (uncovered pixels fall back to plain
    FlowEdit).
    """

    def __init__(
        self,
        num_views: int,
        canon_view: int,
        flows: dict[int, torch.Tensor | None],
        weights: dict[int, torch.Tensor],
        *,
        eps: float = 1e-4,
        max_iters: int = 40,
        tol: float = 1e-5,
    ):
        self.num_views = int(num_views)
        self.canon_view = int(canon_view)
        # flows[m]: (1,2,H,W) canonical-grid -> view-m sampling offsets; None == identity.
        # weights[m]: (1,1,H,W) trust S_m on view-m grid.
        self.flows = flows
        self.weights = weights
        self.eps = float(eps)
        self.max_iters = int(max_iters)
        self.tol = float(tol)

    # --- warp primitives (reuse the exact grid_sample / VJP pair from wls.py) ---
    def _warp_to_view(self, field: torch.Tensor, view: int) -> torch.Tensor:
        flow = self.flows[view]
        if flow is None:
            return field
        return warp_tensor(field, flow.to(field.device, torch.float32))

    def _warp_adjoint(self, residual: torch.Tensor, view: int) -> torch.Tensor:
        flow = self.flows[view]
        if flow is None:
            return residual
        with torch.enable_grad():
            x = torch.zeros_like(residual, requires_grad=True)
            warped = warp_tensor(x, flow.to(residual.device, torch.float32))
            (gradient,) = torch.autograd.grad(warped, x, grad_outputs=residual)
        return gradient.detach()

    def _normal(self, field: torch.Tensor) -> torch.Tensor:
        """Apply ``eps I + sum_m W^T S_m W`` on the canonical grid."""
        output = self.eps * field
        for view in range(self.num_views):
            weight = self.weights[view].to(field.device, field.dtype)
            output = output + self._warp_adjoint(weight * self._warp_to_view(field, view), view)
        return output

    def _rhs(self, displacement: torch.Tensor) -> torch.Tensor:
        b = torch.zeros_like(displacement[:1])
        for view in range(self.num_views):
            weight = self.weights[view].to(displacement.device, displacement.dtype)
            b = b + self._warp_adjoint(weight * displacement[view : view + 1], view)
        return b

    def _preconditioner(self, like: torch.Tensor) -> torch.Tensor:
        diagonal = torch.full(
            (1, 1, *like.shape[-2:]), self.eps, device=like.device, dtype=like.dtype
        )
        for view in range(self.num_views):
            weight = self.weights[view].to(like.device, like.dtype)
            diagonal = diagonal + self._warp_adjoint(weight, view)
        return diagonal.clamp_min(1e-8)

    def solve(self, displacement: torch.Tensor) -> tuple[torch.Tensor, int, float]:
        """Matrix-free PCG for the canonical field; returns ``(e, iters, rel_residual)``."""
        rhs = self._rhs(displacement.float())
        estimate = torch.zeros_like(rhs)
        residual = rhs - self._normal(estimate)
        scale = torch.linalg.vector_norm(rhs).clamp_min(1e-12)
        diagonal = self._preconditioner(rhs)
        preconditioned = residual / diagonal
        direction = preconditioned.clone()
        rz = torch.sum(residual * preconditioned)
        iters = 0
        relative = float(torch.linalg.vector_norm(residual) / scale)
        for _ in range(self.max_iters):
            iters += 1
            h_direction = self._normal(direction)
            denominator = torch.sum(direction * h_direction).clamp_min(1e-20)
            step = rz / denominator
            estimate = estimate + step * direction
            residual = residual - step * h_direction
            relative = float(torch.linalg.vector_norm(residual) / scale)
            if relative <= self.tol:
                break
            preconditioned = residual / diagonal
            rz_next = torch.sum(residual * preconditioned)
            direction = preconditioned + (rz_next / rz.clamp_min(1e-20)) * direction
            rz = rz_next
        return estimate, iters, relative

    def project(
        self, displacement: torch.Tensor, alpha: float, radius: float | None = None
    ) -> tuple[torch.Tensor, CanonicalDiagnostics]:
        """Return the canonically corrected displacement and step diagnostics.

        ``displacement`` is ``(num_views, C, H, W)``.  With ``alpha == 0``, a single
        view, or negligible total support the input is returned unchanged (exact
        FlowEdit fallback).
        """
        alpha = float(alpha)
        if displacement.ndim != 4 or displacement.shape[0] != self.num_views:
            raise ValueError(
                f"expected ({self.num_views},C,H,W), got {tuple(displacement.shape)}"
            )
        if self.num_views == 1 or alpha == 0.0:
            return displacement, CanonicalDiagnostics(0, 0.0, 0.0, 0.0)

        total_support = sum(float(self.weights[m].sum()) for m in range(self.num_views))
        if total_support <= 1e-8:
            return displacement, CanonicalDiagnostics(0, 0.0, 0.0, 0.0)

        original_dtype = displacement.dtype
        field = displacement.float()
        estimate, iters, relative = self.solve(field)

        output = field.clone()
        correction_energy = 0.0
        state_energy = 0.0
        coverage_sum = 0.0
        coverage_views = 0
        for view in range(self.num_views):
            warped = self._warp_to_view(estimate, view)
            gate = (self.weights[view].to(field.device, field.dtype) > 0).float()
            correction = gate * (warped - field[view : view + 1])
            if radius is not None:
                correction = lowpass_fft(correction, float(radius))
            correction = alpha * correction
            output[view : view + 1] = field[view : view + 1] + correction
            correction_energy += float(correction.pow(2).sum())
            state_energy += float(field[view : view + 1].pow(2).sum())
            if view != self.canon_view:
                coverage_sum += float(gate.mean())
                coverage_views += 1

        coverage = coverage_sum / coverage_views if coverage_views else 1.0
        correction_ratio = (correction_energy ** 0.5) / (state_energy ** 0.5 + 1e-12)
        return output.to(original_dtype), CanonicalDiagnostics(
            iters, relative, coverage, correction_ratio
        )

    # --- construction from VGGT source geometry ---
    @staticmethod
    def _auto_canon_view(geometry, field_size, device, edge_kwargs) -> int:
        """Pick the view best covered by the others (max target trust mass)."""
        edges = geometry.build_edges(field_size, device, edge_mode="all", **edge_kwargs)
        coverage = torch.zeros(geometry.num_views)
        for edge in edges:
            coverage[edge.target] += edge.weight.mean().cpu()
        return int(coverage.argmax())

    @classmethod
    def from_geometry(
        cls,
        geometry,
        field_size: tuple[int, int],
        device,
        *,
        canon_view: int | str = "auto",
        eps: float = 1e-4,
        max_iters: int = 40,
        tol: float = 1e-5,
        edge_kwargs: dict | None = None,
    ) -> "CanonicalStateProjector":
        num_views = geometry.num_views
        edge_kwargs = dict(edge_kwargs or {})
        edge_kwargs.pop("edge_mode", None)  # canonical warps use fixed (m, canon) pairs
        if canon_view == "auto":
            canon = cls._auto_canon_view(geometry, field_size, device, edge_kwargs)
        else:
            canon = int(canon_view)
            if not 0 <= canon < num_views:
                raise ValueError(f"canon_view={canon} is outside {num_views} views")

        height, width = field_size
        flows: dict[int, torch.Tensor | None] = {}
        weights: dict[int, torch.Tensor] = {}
        pairs = [(m, canon) for m in range(num_views) if m != canon]
        edges = geometry.build_edges(field_size, device, edge_mode=pairs, **edge_kwargs)
        edge_by_target = {edge.target: edge for edge in edges}
        for view in range(num_views):
            if view == canon:
                flows[view] = None
                weights[view] = torch.ones((1, 1, height, width), device=device)
            else:
                edge = edge_by_target[view]  # target=view, source=canon: W_{view<-canon}
                flows[view] = edge.flow
                weights[view] = edge.weight
        return cls(num_views, canon, flows, weights, eps=eps, max_iters=max_iters, tol=tol)


def blend_flow(vggt_flow, roma_flow, certainty, threshold=0.5):
    """W2: use the RoMa correspondence where it is confident, else keep the VGGT flow.

    Single-variable swap for the consensus probe — only the *correspondence* changes; the
    trust weights are untouched by the caller.  ``vggt_flow`` is ``(1,2,H,W)`` (or ``None``
    for an identity chart-to-self warp, which is never overridden); ``roma_flow`` ``(2,H,W)``
    or ``(1,2,H,W)``; ``certainty`` ``(H,W)`` or ``(1,1,H,W)``.  With certainty all
    ``<= threshold`` this returns ``vggt_flow`` bit-for-bit (exact VGGT-only fallback).
    """
    if vggt_flow is None:
        return None
    roma = roma_flow if roma_flow.ndim == 4 else roma_flow[None]
    cert = certainty if certainty.ndim == 4 else certainty.reshape(1, 1, *certainty.shape[-2:])
    mask = (cert > float(threshold)).to(vggt_flow.dtype)
    return mask * roma.to(vggt_flow.dtype) + (1.0 - mask) * vggt_flow


def _build_pair_maps(geometry, field_size, device, edge_kwargs):
    """All ordered warps ``W_{m<-c}`` and trust maps ``S_{m<-c}`` including the diagonal.

    Returns ``(flow_by, weight_by)`` keyed by ``(m, c)``.  For ``m == c`` the warp is
    identity (flow ``None``) with full trust (ones), matching the anchoring of a
    chart to its own view.
    """
    edge_kwargs = dict(edge_kwargs or {})
    edge_kwargs.pop("edge_mode", None)
    num_views = geometry.num_views
    height, width = field_size
    edges = geometry.build_edges(field_size, device, edge_mode="all", **edge_kwargs)
    flow_by: dict[tuple[int, int], torch.Tensor | None] = {}
    weight_by: dict[tuple[int, int], torch.Tensor] = {}
    for edge in edges:  # target=m, source=c: W_{m<-c}, S_{m<-c}
        flow_by[(edge.target, edge.source)] = edge.flow
        weight_by[(edge.target, edge.source)] = edge.weight
    for view in range(num_views):
        flow_by[(view, view)] = None
        weight_by[(view, view)] = torch.ones((1, 1, height, width), device=device)
    return flow_by, weight_by


def select_charts(weight_by, num_views, *, max_charts=4, min_coverage=0.85,
                  min_link=0.05, first=None):
    """Greedy chart selection with a connectivity (overlap) constraint (plan §2b).

    First chart maximizes incoming trust mass (``_auto_canon_view``); each further
    chart maximizes marginal union coverage but must overlap an already-selected
    chart by at least ``min_link`` so the charts stay coupled through shared
    observations (otherwise the constraint graph disconnects into coherent blocks
    and the Stage A failure recurs at chart granularity).
    """
    def trust(m, c):
        return weight_by[(m, c)]

    def union_coverage(selected):
        total = 0.0
        for m in range(num_views):
            stacked = torch.stack([trust(m, c) for c in selected])
            total += float(stacked.sum(0).clamp(max=1.0).mean())
        return total / num_views

    def overlap(c, other):
        value = 0.0
        for m in range(num_views):
            value += float((trust(m, c) * trust(m, other)).mean())
        return value

    if first is None:
        mass = torch.zeros(num_views)
        for c in range(num_views):
            for m in range(num_views):
                if m != c:
                    mass[c] += weight_by[(c, m)].mean().cpu()
        first = int(mass.argmax())
    selected = [int(first)]
    links: dict[tuple[int, int], float] = {}
    while len(selected) < max_charts and union_coverage(selected) < min_coverage:
        base = union_coverage(selected)
        best, best_gain = None, 0.0
        for candidate in range(num_views):
            if candidate in selected:
                continue
            candidate_links = {other: overlap(candidate, other) for other in selected}
            if max(candidate_links.values()) < min_link:
                continue
            gain = union_coverage(selected + [candidate]) - base
            if gain > best_gain:
                best, best_gain = candidate, gain
                best_links = candidate_links
        if best is None:
            break
        for other, value in best_links.items():
            links[(min(best, other), max(best, other))] = value
        selected.append(best)
    return selected, links


class MultiChartCanonicalProjector:
    r"""Canonical consensus over a *set* of charts coupled by a partition of unity.

    Generalizes ``CanonicalStateProjector`` from one canonical grid to ``K`` charts
    ``c_1..c_K``, each carrying a field ``e_c`` on its own view grid.  Every view is
    the partition-of-unity blend of the charts that see it::

        beta_c^(m) = S_{m<-c} / T_m          (T_m = sum_c S_{m<-c};  0 where T_m=0)
        P^(m)      = sum_c beta_c^(m) . W_{m<-c} e_c
        {e_c*}     = argmin sum_m || S_m^{1/2}(P^(m) - D^(m)) ||^2 + eps sum_c ||e_c||^2
        D^(m)     <- D^(m) + alpha . LP_r( gate_m . (P^(m) - D^(m)) )

    with ``S_m = clamp(T_m, max=1)`` and ``gate_m = (T_m > 0)``.  The normal
    equations are solved *jointly* (one PCG over the stacked ``(K,C,H,W)`` field):
    the off-diagonal blocks ``W_c^T beta_c S beta_{c'} W_{c'}`` couple charts through
    shared observations, which is exactly the inter-chart connectivity the coverage
    diagnostic requires.

    K=1 with the chart's own view as canon reduces bit-exactly to
    ``CanonicalStateProjector`` (``beta = S/S = 1`` on covered pixels, ``0`` on the
    gate; ``clamp(S,1) = S`` for trust in ``[0,1]``; all deviations are IEEE-exact
    multiplications by ``1.0``).
    """

    def __init__(self, num_views, charts, flows, weights, *, eps=1e-4,
                 max_iters=40, tol=1e-5):
        self.num_views = int(num_views)
        self.charts = [int(c) for c in charts]
        self.num_charts = len(self.charts)
        # flows[j][m]: W_{m<-c_j} (None == identity); weights[j][m]: S_{m<-c_j}.
        self.flows = flows
        self.weights = weights
        self.eps = float(eps)
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self._prepared_device = None

    def _prepare(self, device, dtype):
        """Precompute per-view total trust, partition weights, solve trust, and gate."""
        if self._prepared_device == (device, dtype):
            return
        self.beta = [[None] * self.num_views for _ in range(self.num_charts)]
        self.solve_trust = [None] * self.num_views
        self.gate = [None] * self.num_views
        for m in range(self.num_views):
            total = None
            for j in range(self.num_charts):
                weight = self.weights[j][m].to(device, dtype)
                total = weight if total is None else total + weight
            covered = total > 0
            safe_total = torch.where(covered, total, torch.ones_like(total))
            for j in range(self.num_charts):
                weight = self.weights[j][m].to(device, dtype)
                self.beta[j][m] = torch.where(covered, weight / safe_total, torch.zeros_like(weight))
            self.solve_trust[m] = total.clamp(max=1.0)
            self.gate[m] = covered.to(dtype)
        self._prepared_device = (device, dtype)

    def _warp(self, field, j, m):
        flow = self.flows[j][m]
        if flow is None:
            return field
        return warp_tensor(field, flow.to(field.device, torch.float32))

    def _warp_adjoint(self, residual, j, m):
        flow = self.flows[j][m]
        if flow is None:
            return residual
        with torch.enable_grad():
            x = torch.zeros_like(residual, requires_grad=True)
            warped = warp_tensor(x, flow.to(residual.device, torch.float32))
            (gradient,) = torch.autograd.grad(warped, x, grad_outputs=residual)
        return gradient.detach()

    def _blend(self, field):
        """P^(m) = sum_c beta_c^(m) W_{m<-c} e_c for every view; list of (1,C,H,W)."""
        predictions = []
        for m in range(self.num_views):
            blended = None
            for j in range(self.num_charts):
                term = self.beta[j][m] * self._warp(field[j : j + 1], j, m)
                blended = term if blended is None else blended + term
            predictions.append(blended)
        return predictions

    def _normal(self, field, trust=None):
        # ``trust`` overrides the per-view data weight S_m (used by the B4 transplant to
        # down-weight un-escaped views); None keeps solve_trust so the normal path and
        # K=1 bit-exactness are untouched.
        trust = self.solve_trust if trust is None else trust
        output = self.eps * field
        predictions = self._blend(field)
        for m in range(self.num_views):
            weighted = trust[m] * predictions[m]
            for j in range(self.num_charts):
                output[j : j + 1] = output[j : j + 1] + self._warp_adjoint(
                    self.beta[j][m] * weighted, j, m
                )
        return output

    def _rhs(self, displacement, trust=None):
        trust = self.solve_trust if trust is None else trust
        b = torch.zeros(
            (self.num_charts, *displacement.shape[1:]),
            device=displacement.device, dtype=displacement.dtype,
        )
        for m in range(self.num_views):
            weighted = trust[m] * displacement[m : m + 1]
            for j in range(self.num_charts):
                b[j : j + 1] = b[j : j + 1] + self._warp_adjoint(
                    self.beta[j][m] * weighted, j, m
                )
        return b

    def _preconditioner(self, like, trust=None):
        trust = self.solve_trust if trust is None else trust
        # Row-sum-lumped Jacobi: the off-diagonal chart-chart blocks
        # W_j^T diag(beta_j S beta_{c'}) W_{c'} are strong when charts overlap (we
        # deliberately require overlap via min_link), so a pure block-diagonal
        # (beta_j^2 S) Jacobi under-damps the coupled directions and CG stalls.
        # Lumping each row's cross terms into the diagonal uses sum_c beta_c = 1 on
        # covered pixels, giving beta_j S instead of beta_j^2 S.  For K=1 beta_j = 1
        # on covered pixels so beta_j S = beta_j^2 S = S -- bit-identical to the
        # single-chart projector's preconditioner.
        diagonal = torch.full(
            (self.num_charts, 1, *like.shape[-2:]), self.eps,
            device=like.device, dtype=like.dtype,
        )
        for m in range(self.num_views):
            for j in range(self.num_charts):
                diagonal[j : j + 1] = diagonal[j : j + 1] + self._warp_adjoint(
                    self.beta[j][m] * trust[m], j, m
                )
        return diagonal.clamp_min(1e-8)

    def solve(self, displacement, trust=None):
        self._prepare(displacement.device, torch.float32)
        rhs = self._rhs(displacement.float(), trust)
        estimate = torch.zeros_like(rhs)
        residual = rhs - self._normal(estimate, trust)
        scale = torch.linalg.vector_norm(rhs).clamp_min(1e-12)
        diagonal = self._preconditioner(rhs, trust)
        preconditioned = residual / diagonal
        direction = preconditioned.clone()
        rz = torch.sum(residual * preconditioned)
        iters = 0
        relative = float(torch.linalg.vector_norm(residual) / scale)
        for _ in range(self.max_iters):
            iters += 1
            h_direction = self._normal(direction, trust)
            denominator = torch.sum(direction * h_direction).clamp_min(1e-20)
            step = rz / denominator
            estimate = estimate + step * direction
            residual = residual - step * h_direction
            relative = float(torch.linalg.vector_norm(residual) / scale)
            if relative <= self.tol:
                break
            preconditioned = residual / diagonal
            rz_next = torch.sum(residual * preconditioned)
            direction = preconditioned + (rz_next / rz.clamp_min(1e-20)) * direction
            rz = rz_next
        return estimate, iters, relative

    def project(self, displacement, alpha, radius=None):
        alpha = float(alpha)
        if displacement.ndim != 4 or displacement.shape[0] != self.num_views:
            raise ValueError(
                f"expected ({self.num_views},C,H,W), got {tuple(displacement.shape)}"
            )
        if self.num_views == 1 or alpha == 0.0:
            return displacement, CanonicalDiagnostics(0, 0.0, 0.0, 0.0)
        self._prepare(displacement.device, torch.float32)
        total_support = sum(
            float(self.weights[j][m].sum())
            for j in range(self.num_charts) for m in range(self.num_views)
        )
        if total_support <= 1e-8:
            return displacement, CanonicalDiagnostics(0, 0.0, 0.0, 0.0)

        original_dtype = displacement.dtype
        field = displacement.float()
        estimate, iters, relative = self.solve(field)
        predictions = self._blend(estimate)

        output = field.clone()
        correction_energy = 0.0
        state_energy = 0.0
        coverage_sum = 0.0
        for m in range(self.num_views):
            gate = self.gate[m]
            correction = gate * (predictions[m] - field[m : m + 1])
            if radius is not None:
                correction = lowpass_fft(correction, float(radius))
            correction = alpha * correction
            output[m : m + 1] = field[m : m + 1] + correction
            correction_energy += float(correction.pow(2).sum())
            state_energy += float(field[m : m + 1].pow(2).sum())
            coverage_sum += float(gate.mean())

        coverage = coverage_sum / self.num_views
        correction_ratio = (correction_energy ** 0.5) / (state_energy ** 0.5 + 1e-12)
        return output.to(original_dtype), CanonicalDiagnostics(
            iters, relative, coverage, correction_ratio
        )

    def transplant(self, displacement, escape_weight, stubborn_mask, radius=None):
        r"""One-time basin initialization for stubborn views (B4, plan §3d).

        Unlike ``project`` (a per-step, all-view soft consensus), this is a single
        state overwrite performed at the commitment moment:

        - the canonical field ``e`` is solved with the per-view data weight scaled by
          the normalized escape score, so **only already-escaped views contribute**
          (``trust_m = escape_weight_m . S_m``);
        - the LP-filtered consensus prediction ``P^(m)`` overwrites the state of the
          **stubborn views only** at ``alpha = 1`` on their covered pixels
          (``D^(m) <- D^(m) + gate_m . LP_r(P^(m) - D^(m))``);
        - every escaped / non-stubborn view is returned **bit-unchanged**, and each
          stubborn view keeps its own high frequencies and uncovered pixels.

        ``escape_weight``/``stubborn_mask`` are per-view sequences of length
        ``num_views``.  With no stubborn view this is an exact no-op.
        """
        if displacement.ndim != 4 or displacement.shape[0] != self.num_views:
            raise ValueError(
                f"expected ({self.num_views},C,H,W), got {tuple(displacement.shape)}"
            )
        stubborn = [bool(s) for s in stubborn_mask]
        if len(stubborn) != self.num_views or len(escape_weight) != self.num_views:
            raise ValueError("escape_weight and stubborn_mask must have num_views entries")
        if not any(stubborn):
            return displacement, CanonicalDiagnostics(0, 0.0, 0.0, 0.0)

        self._prepare(displacement.device, torch.float32)
        original_dtype = displacement.dtype
        field = displacement.float()
        trust_w = [
            self.solve_trust[m] * float(escape_weight[m]) for m in range(self.num_views)
        ]
        estimate, iters, relative = self.solve(field, trust=trust_w)
        predictions = self._blend(estimate)

        output = field.clone()
        correction_energy = 0.0
        state_energy = 0.0
        coverage_sum = 0.0
        stubborn_count = 0
        for m in range(self.num_views):
            if not stubborn[m]:
                continue
            gate = self.gate[m]
            correction = gate * (predictions[m] - field[m : m + 1])
            if radius is not None:
                correction = lowpass_fft(correction, float(radius))
            output[m : m + 1] = field[m : m + 1] + correction  # alpha = 1 (overwrite)
            correction_energy += float(correction.pow(2).sum())
            state_energy += float(field[m : m + 1].pow(2).sum())
            coverage_sum += float(gate.mean())
            stubborn_count += 1

        coverage = coverage_sum / max(stubborn_count, 1)
        correction_ratio = (correction_energy ** 0.5) / (state_energy ** 0.5 + 1e-12)
        return output.to(original_dtype), CanonicalDiagnostics(
            iters, relative, coverage, correction_ratio
        )

    def coverage_profile(self, device="cpu"):
        """Per-view covered-pixel fraction (union gate) and the union-coverage scalar."""
        self._prepare(torch.device(device), torch.float32)
        per_view = [float(self.gate[m].mean()) for m in range(self.num_views)]
        union = 0.0
        for m in range(self.num_views):
            union += float(self.solve_trust[m].mean())
        return per_view, union / self.num_views

    def chart_couplings(self, device="cpu"):
        """Effective coupling ``sum_m mean(beta_c beta_c' S_m)`` for each chart pair."""
        self._prepare(torch.device(device), torch.float32)
        couplings = {}
        for a in range(self.num_charts):
            for b in range(a + 1, self.num_charts):
                value = 0.0
                for m in range(self.num_views):
                    value += float(
                        (self.beta[a][m] * self.beta[b][m] * self.solve_trust[m]).mean()
                    )
                couplings[(self.charts[a], self.charts[b])] = value
        return couplings

    @classmethod
    def from_geometry(cls, geometry, field_size, device, *, charts="auto",
                      max_charts=4, min_coverage=0.85, min_link=0.05,
                      eps=1e-4, max_iters=40, tol=1e-5, edge_kwargs=None,
                      flow_override=None):
        num_views = geometry.num_views
        flow_by, weight_by = _build_pair_maps(geometry, field_size, device, edge_kwargs)
        # W2 single-variable probe: replace the VGGT correspondence with an external one
        # (RoMa) where available. Weights (weight_by) are deliberately left untouched so the
        # only variable is correspondence accuracy. ``flow_override(m, c, vggt_flow)->flow``.
        if flow_override is not None:
            for (m, c), flow in list(flow_by.items()):
                if m != c:
                    flow_by[(m, c)] = flow_override(m, c, flow)
        if charts == "auto":
            selected, links = select_charts(
                weight_by, num_views, max_charts=max_charts,
                min_coverage=min_coverage, min_link=min_link,
            )
        else:
            selected = [int(c) for c in charts]
            for c in selected:
                if not 0 <= c < num_views:
                    raise ValueError(f"chart {c} is outside {num_views} views")
            links = {
                (min(a, b), max(a, b)): sum(
                    float((weight_by[(m, a)] * weight_by[(m, b)]).mean())
                    for m in range(num_views)
                )
                for i, a in enumerate(selected) for b in selected[i + 1 :]
            }
        flows = [
            {m: flow_by[(m, c)] for m in range(num_views)} for c in selected
        ]
        weights = [
            {m: weight_by[(m, c)] for m in range(num_views)} for c in selected
        ]
        projector = cls(num_views, selected, flows, weights,
                        eps=eps, max_iters=max_iters, tol=tol)
        projector.selection_links = links
        return projector
