"""Search small, permitted control changes; recommendations remain simulator-specific."""

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from .interventions import InterventionEstimate, estimate_effect


@dataclass
class Recommendation:
    changes: dict[str, float]
    estimated_outcome_rate: float


def recommend(controls: Iterable[str], target_rate: float = 0.05) -> list[Recommendation]:
    """Evaluate a compact predefined grid. Values and results are computed, not fixed."""
    controls = list(controls)
    candidates = [{control: value} for control in controls for value in (0.35, 0.65, 0.85)]
    candidates += [{a: 0.75, b: 0.75} for a, b in combinations(controls, 2)]
    evaluated: list[Recommendation] = []
    for candidate in candidates:
        estimate: InterventionEstimate = estimate_effect(candidate, n_simulations=10, n_steps=300)
        evaluated.append(Recommendation(candidate, estimate.outcome_rate))
    return sorted(evaluated, key=lambda item: (item.estimated_outcome_rate > target_rate, item.estimated_outcome_rate))
