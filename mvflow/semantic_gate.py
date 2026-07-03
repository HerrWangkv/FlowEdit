"""Field-space semantic gating for Semantic-Gated Annealed MV-FlowEdit."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .frequency import lowpass_fft
from .geometry import warp_tensor
from .wls import WarpEdge


@dataclass(frozen=True)
class SemanticGateDiagnostics:
    mean_geometry_weight: float
    mean_semantic_gate: float
    rejected_fraction: float


def _channel_cosine_gate(
    target: torch.Tensor,
    source: torch.Tensor,
    *,
    temperature: float,
    lowpass_radius: float,
    min_gate: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached per-pixel gate and cosine disagreement."""
    if temperature <= 0.0:
        raise ValueError("semantic gate temperature must be positive")
    if not 0.0 <= min_gate <= 1.0:
        raise ValueError("semantic gate min_gate must be in [0, 1]")
    target_lp = lowpass_fft(target.float(), lowpass_radius)
    source_lp = lowpass_fft(source.float(), lowpass_radius)
    target_norm = torch.linalg.vector_norm(target_lp, dim=1, keepdim=True)
    source_norm = torch.linalg.vector_norm(source_lp, dim=1, keepdim=True)
    denominator = (target_norm * source_norm).clamp_min(1e-8)
    cosine = (target_lp * source_lp).sum(1, keepdim=True) / denominator
    both_zero = (target_norm <= 1e-8) & (source_norm <= 1e-8)
    cosine = torch.where(both_zero, torch.ones_like(cosine), cosine).clamp(-1.0, 1.0)
    disagreement = (1.0 - cosine).clamp(0.0, 2.0)
    gate = torch.exp(-disagreement / float(temperature)).clamp_min(float(min_gate))
    return gate.detach(), disagreement.detach()


def semantic_compatibility_gate(
    target: torch.Tensor,
    warped_source: torch.Tensor,
    *,
    temperature: float = 0.2,
    lowpass_radius: float = 0.25,
    min_gate: float = 0.0,
) -> torch.Tensor:
    return _channel_cosine_gate(
        target,
        warped_source,
        temperature=temperature,
        lowpass_radius=lowpass_radius,
        min_gate=min_gate,
    )[0]


def robust_edit_mask(
    field: torch.Tensor,
    *,
    quantile_low: float = 0.5,
    quantile_high: float = 0.9,
) -> torch.Tensor:
    """Quantile-normalized per-view field magnitude in [0, 1]."""
    if not 0.0 <= quantile_low < quantile_high <= 1.0:
        raise ValueError("edit-mask quantiles must satisfy 0 <= low < high <= 1")
    magnitude = torch.linalg.vector_norm(field.float(), dim=1, keepdim=True)
    flat = magnitude.flatten(1)
    low = torch.quantile(flat, quantile_low, dim=1).view(-1, 1, 1, 1)
    high = torch.quantile(flat, quantile_high, dim=1).view(-1, 1, 1, 1)
    scale = high - low
    normalized = (magnitude - low) / scale.clamp_min(1e-8)
    normalized = normalized.clamp(0.0, 1.0)
    normalized = torch.where(scale > 1e-8, normalized, torch.zeros_like(normalized))
    return normalized.detach().to(field.dtype)


def normalize_target_degree(
    edges: list[WarpEdge],
    *,
    num_views: int,
    eps: float = 1e-6,
) -> list[WarpEdge]:
    """Normalize incoming weights so their per-target pixel sum is at most one."""
    if eps <= 0.0:
        raise ValueError("normalization_eps must be positive")
    if not edges:
        return []
    reference = edges[0].weight
    degree = torch.zeros(
        (num_views, 1, *reference.shape[-2:]),
        device=reference.device,
        dtype=reference.dtype,
    )
    for edge in edges:
        degree[edge.target : edge.target + 1] += edge.weight.to(reference)
    return [
        WarpEdge(
            edge.target,
            edge.source,
            edge.flow,
            edge.weight / (degree[edge.target : edge.target + 1] + float(eps)),
        )
        for edge in edges
    ]


def build_semantic_edges(
    field: torch.Tensor,
    geometry_edges: list[WarpEdge],
    *,
    semantic_enabled: bool,
    temperature: float = 0.2,
    temperature_mode: str = "fixed",
    temperature_quantile: float = 0.5,
    temperature_min: float = 1e-3,
    lowpass_radius: float = 0.25,
    min_gate: float = 0.0,
    rejection_threshold: float = 0.5,
    edit_mask_enabled: bool = False,
    quantile_low: float = 0.5,
    quantile_high: float = 0.9,
    lambda_edit: float = 0.25,
    degree_normalized: bool = False,
    normalization_eps: float = 1e-6,
) -> tuple[list[WarpEdge], SemanticGateDiagnostics]:
    """Build fixed detached weights for one FlowEdit step."""
    if not 0.0 <= lambda_edit <= 1.0:
        raise ValueError("lambda_edit must be in [0, 1]")
    if not 0.0 <= rejection_threshold <= 1.0:
        raise ValueError("rejection_threshold must be in [0, 1]")
    masks = (
        robust_edit_mask(field, quantile_low=quantile_low, quantile_high=quantile_high)
        if edit_mask_enabled
        else None
    )
    if temperature_mode not in ("fixed", "quantile"):
        raise ValueError("temperature_mode must be fixed or quantile")
    if not 0.0 <= temperature_quantile <= 1.0:
        raise ValueError("temperature_quantile must be in [0, 1]")
    if temperature_min <= 0.0:
        raise ValueError("temperature_min must be positive")

    disagreements: list[torch.Tensor] = []
    if semantic_enabled:
        for edge in geometry_edges:
            warped = warp_tensor(
                field[edge.source : edge.source + 1],
                edge.flow.to(field.device, torch.float32),
            )
            _, disagreement = _channel_cosine_gate(
                field[edge.target : edge.target + 1],
                warped,
                temperature=max(float(temperature), float(temperature_min)),
                lowpass_radius=lowpass_radius,
                min_gate=0.0,
            )
            disagreements.append(disagreement)
        if temperature_mode == "quantile" and disagreements:
            all_disagreement = torch.cat([value.flatten() for value in disagreements])
            step_temperature = max(
                float(torch.quantile(all_disagreement.float(), temperature_quantile)),
                float(temperature_min),
            )
        else:
            step_temperature = float(temperature)
    else:
        step_temperature = float(temperature)

    dynamic: list[WarpEdge] = []
    geometry_means: list[torch.Tensor] = []
    gate_means: list[torch.Tensor] = []
    rejected: list[torch.Tensor] = []
    for edge_index, edge in enumerate(geometry_edges):
        geometry_weight = edge.weight.to(field.device, field.dtype).detach()
        if semantic_enabled:
            gate = torch.exp(-disagreements[edge_index] / step_temperature).clamp_min(float(min_gate)).detach().to(field.dtype)
        else:
            gate = torch.ones_like(geometry_weight)
        if masks is None:
            multiplier = gate if semantic_enabled else torch.ones_like(gate)
        else:
            edit = masks[edge.target : edge.target + 1]
            multiplier = (1.0 - edit) + float(lambda_edit) * edit * gate
        weight = (geometry_weight * multiplier).detach()
        dynamic.append(WarpEdge(edge.target, edge.source, edge.flow, weight))
        geometry_means.append(geometry_weight.float().mean())
        gate_means.append(gate.float().mean())
        rejected.append((gate < rejection_threshold).float().mean())
    if degree_normalized:
        dynamic = normalize_target_degree(
            dynamic, num_views=field.shape[0], eps=normalization_eps
        )
    if geometry_means:
        diagnostics = SemanticGateDiagnostics(
            float(torch.stack(geometry_means).mean()),
            float(torch.stack(gate_means).mean()),
            float(torch.stack(rejected).mean()),
        )
    else:
        diagnostics = SemanticGateDiagnostics(0.0, 1.0, 0.0)
    return dynamic, diagnostics


def mean_field_disagreement(field: torch.Tensor, edges: list[WarpEdge]) -> float:
    """Mean weighted channel-cosine disagreement across fixed edges."""
    values = []
    for edge in edges:
        warped = warp_tensor(
            field[edge.source : edge.source + 1], edge.flow.to(field.device, torch.float32)
        )
        target = field[edge.target : edge.target + 1].float()
        source = warped.float()
        tn = torch.linalg.vector_norm(target, dim=1, keepdim=True)
        sn = torch.linalg.vector_norm(source, dim=1, keepdim=True)
        cosine = (target * source).sum(1, keepdim=True) / (tn * sn).clamp_min(1e-8)
        both_zero = (tn <= 1e-8) & (sn <= 1e-8)
        disagreement = 1.0 - torch.where(both_zero, torch.ones_like(cosine), cosine.clamp(-1, 1))
        weight = edge.weight.to(field.device, torch.float32)
        values.append((disagreement * weight).sum() / weight.sum().clamp_min(1e-8))
    return float(torch.stack(values).mean()) if values else 0.0


def select_candidate_medoid(
    candidates: torch.Tensor,
    edges: list[WarpEdge],
    *,
    lowpass_radius: float = 0.25,
    max_candidates: int = 4,
    pairwise_weight: float = 1.0,
) -> torch.Tensor:
    """Select one field candidate per view by cross-view field-space medoid cost."""
    if candidates.ndim != 5:
        raise ValueError("candidates must have shape (J,M,C,H,W)")
    count, views = candidates.shape[:2]
    count = min(count, int(max_candidates))
    if count <= 0:
        raise ValueError("max_candidates must be positive")
    candidates = candidates[:count]
    if count == 1 or not edges:
        return candidates[0]
    selected = []
    incoming = [[edge for edge in edges if edge.target == view] for view in range(views)]
    for view in range(views):
        costs = []
        for candidate_index in range(count):
            target = lowpass_fft(candidates[candidate_index, view : view + 1].float(), lowpass_radius)
            edge_costs = []
            for edge in incoming[view]:
                source_costs = []
                for source_index in range(count):
                    warped = warp_tensor(
                        lowpass_fft(candidates[source_index, edge.source : edge.source + 1].float(), lowpass_radius),
                        edge.flow.to(candidates.device, torch.float32),
                    )
                    tn = torch.linalg.vector_norm(target, dim=1, keepdim=True)
                    sn = torch.linalg.vector_norm(warped, dim=1, keepdim=True)
                    cosine = (target * warped).sum(1, keepdim=True) / (tn * sn).clamp_min(1e-8)
                    both_zero = (tn <= 1e-8) & (sn <= 1e-8)
                    disagreement = 1.0 - torch.where(both_zero, torch.ones_like(cosine), cosine.clamp(-1, 1))
                    weight = edge.weight.to(candidates.device, torch.float32)
                    source_costs.append((disagreement * weight).sum() / weight.sum().clamp_min(1e-8))
                edge_costs.append(torch.stack(source_costs).min())
            cost = torch.stack(edge_costs).mean() if edge_costs else target.new_zeros(())
            costs.append(float(pairwise_weight) * cost)
        selected.append(candidates[int(torch.stack(costs).argmin()), view])
    return torch.stack(selected).detach()


@dataclass(frozen=True)
class HoldoutValidationDiagnostics:
    selected_index: int
    selected_cost: float
    mean_confidence: float
    rejected_fraction: float
    proposal_count: int
    validator_count: int


def select_holdout_validated_candidate(
    candidates: torch.Tensor,
    *,
    proposal_count: int = 2,
    validator_count: int = 2,
    lowpass_radius: float = 0.25,
    rejection_threshold: float = 0.5,
    confidence_power: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, HoldoutValidationDiagnostics]:
    """Select a proposal using disjoint MC validators and return a detached local gate.

    Candidate layout is ``(J,M,C,H,W)``.  The first proposal_count samples
    are scored against the mean of the following validator_count samples.
    Validators never enter the returned editing field.
    """
    if candidates.ndim != 5:
        raise ValueError("candidates must have shape (J,M,C,H,W)")
    if proposal_count <= 0 or validator_count <= 0:
        raise ValueError("proposal_count and validator_count must be positive")
    required = int(proposal_count) + int(validator_count)
    if candidates.shape[0] < required:
        raise ValueError(f"holdout validation needs at least {required} candidates")
    if confidence_power <= 0.0:
        raise ValueError("confidence_power must be positive")

    proposals = candidates[:proposal_count].float()
    validators = candidates[proposal_count:required].float()
    validator_consensus = validators.mean(dim=0)
    proposal_lp = lowpass_fft(
        proposals.flatten(0, 1), lowpass_radius
    ).reshape_as(proposals)
    validator_lp = lowpass_fft(validator_consensus, lowpass_radius)

    pn = torch.linalg.vector_norm(proposal_lp, dim=2, keepdim=True)
    vn = torch.linalg.vector_norm(validator_lp, dim=1, keepdim=True).unsqueeze(0)
    cosine = (proposal_lp * validator_lp.unsqueeze(0)).sum(2, keepdim=True) / (pn * vn).clamp_min(1e-8)
    both_zero = (pn <= 1e-8) & (vn <= 1e-8)
    cosine = torch.where(both_zero, torch.ones_like(cosine), cosine.clamp(-1.0, 1.0))
    costs = (1.0 - cosine).mean(dim=(1, 2, 3, 4))
    selected_index = int(costs.argmin())

    # Negative agreement receives no MV correction.  This is evidence gating,
    # not an edit-strength mask; the selected raw FlowEdit field is preserved.
    confidence = cosine[selected_index].clamp_min(0.0).pow(float(confidence_power))
    confidence = confidence.detach()
    selected = candidates[selected_index].detach()
    diagnostics = HoldoutValidationDiagnostics(
        selected_index=selected_index,
        selected_cost=float(costs[selected_index]),
        mean_confidence=float(confidence.mean()),
        rejected_fraction=float((confidence < float(rejection_threshold)).float().mean()),
        proposal_count=int(proposal_count),
        validator_count=int(validator_count),
    )
    return selected, confidence, diagnostics


@dataclass(frozen=True)
class GlobalCandidateDiagnostics:
    selected_index: int
    selected_cost: float
    selected_pairwise_cost: float
    selected_temporal_cost: float
    selected_strength: float
    strength_threshold: float


def select_global_candidate(
    candidates: torch.Tensor,
    edges: list[WarpEdge],
    *,
    lowpass_radius: float = 0.25,
    max_candidates: int = 4,
    pairwise_weight: float = 1.0,
    edit_strength_floor: float = 1.0,
    temporal_prototype: torch.Tensor | None = None,
    temporal_weight: float = 0.0,
) -> tuple[torch.Tensor, GlobalCandidateDiagnostics]:
    """Choose one shared MC index for all views with an edit-strength floor."""
    if candidates.ndim != 5:
        raise ValueError("candidates must have shape (J,M,C,H,W)")
    count = min(candidates.shape[0], int(max_candidates))
    if count <= 0:
        raise ValueError("max_candidates must be positive")
    if edit_strength_floor < 0.0:
        raise ValueError("edit_strength_floor must be non-negative")
    candidates = candidates[:count]
    strengths = torch.linalg.vector_norm(candidates.float(), dim=2).mean(dim=(1, 2, 3))
    threshold = float(edit_strength_floor) * torch.quantile(strengths, 0.5)
    lowpass = lowpass_fft(candidates.flatten(0, 1).float(), lowpass_radius).reshape_as(candidates)
    if temporal_weight < 0.0:
        raise ValueError("temporal_weight must be non-negative")
    prototype_lp = None
    if temporal_prototype is not None:
        if temporal_prototype.shape != candidates.shape[1:]:
            raise ValueError("temporal prototype shape differs from candidate field")
        prototype_lp = lowpass_fft(temporal_prototype.float(), lowpass_radius)
    pairwise_costs = []
    temporal_costs = []
    for candidate_index in range(count):
        edge_costs = []
        for edge in edges:
            target = lowpass[candidate_index, edge.target : edge.target + 1]
            warped = warp_tensor(
                lowpass[candidate_index, edge.source : edge.source + 1],
                edge.flow.to(candidates.device, torch.float32),
            )
            tn = torch.linalg.vector_norm(target, dim=1, keepdim=True)
            sn = torch.linalg.vector_norm(warped, dim=1, keepdim=True)
            cosine = (target * warped).sum(1, keepdim=True) / (tn * sn).clamp_min(1e-8)
            both_zero = (tn <= 1e-8) & (sn <= 1e-8)
            disagreement = 1.0 - torch.where(both_zero, torch.ones_like(cosine), cosine.clamp(-1, 1))
            weight = edge.weight.to(candidates.device, torch.float32)
            edge_costs.append((disagreement * weight).sum() / weight.sum().clamp_min(1e-8))
        pairwise_cost = torch.stack(edge_costs).mean() if edge_costs else candidates.new_zeros((), dtype=torch.float32)
        pairwise_costs.append(pairwise_cost)
        if prototype_lp is None:
            temporal_cost = pairwise_cost.new_zeros(())
        else:
            current = lowpass[candidate_index]
            cn = torch.linalg.vector_norm(current, dim=1, keepdim=True)
            pn = torch.linalg.vector_norm(prototype_lp, dim=1, keepdim=True)
            cosine = (current * prototype_lp).sum(1, keepdim=True) / (cn * pn).clamp_min(1e-8)
            both_zero = (cn <= 1e-8) & (pn <= 1e-8)
            temporal_cost = (1.0 - torch.where(both_zero, torch.ones_like(cosine), cosine.clamp(-1, 1))).mean()
        temporal_costs.append(temporal_cost)
    pairwise_costs = torch.stack(pairwise_costs)
    temporal_costs = torch.stack(temporal_costs)
    costs = float(pairwise_weight) * pairwise_costs + float(temporal_weight) * temporal_costs
    admissible = strengths >= threshold
    if not bool(admissible.any()):
        admissible[strengths.argmax()] = True
    constrained_costs = torch.where(admissible, costs, torch.full_like(costs, float("inf")))
    selected_index = int(constrained_costs.argmin())
    diagnostics = GlobalCandidateDiagnostics(
        selected_index=selected_index,
        selected_cost=float(costs[selected_index]),
        selected_pairwise_cost=float(pairwise_costs[selected_index]),
        selected_temporal_cost=float(temporal_costs[selected_index]),
        selected_strength=float(strengths[selected_index]),
        strength_threshold=float(threshold),
    )
    return candidates[selected_index].detach(), diagnostics
