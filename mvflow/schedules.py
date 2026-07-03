"""Small schedule utilities evaluated over normalized FlowEdit progress."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PiecewiseLinearSchedule:
    """Linearly interpolate equally spaced knots over progress in ``[0, 1]``."""

    knots: tuple[float, ...]

    def __init__(self, knots: float | Sequence[float]):
        values = (float(knots),) if isinstance(knots, (int, float)) else tuple(float(v) for v in knots)
        if not values:
            raise ValueError("a schedule needs at least one knot")
        object.__setattr__(self, "knots", values)

    def __call__(self, progress: float) -> float:
        if len(self.knots) == 1:
            return self.knots[0]
        p = min(max(float(progress), 0.0), 1.0)
        position = p * (len(self.knots) - 1)
        left = min(int(position), len(self.knots) - 2)
        fraction = position - left
        return self.knots[left] * (1.0 - fraction) + self.knots[left + 1] * fraction


def parse_schedule(value: str | float | Sequence[float] | None, default: Sequence[float]) -> PiecewiseLinearSchedule:
    """Parse a scalar, sequence, or comma-separated schedule."""
    if value is None:
        return PiecewiseLinearSchedule(default)
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",") if part.strip()]
        if not values:
            raise ValueError("empty schedule")
        return PiecewiseLinearSchedule([float(part) for part in values])
    return PiecewiseLinearSchedule(value)
