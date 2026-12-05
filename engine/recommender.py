"""Bounded discrete search for small feasible control changes in the simulator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable, Mapping

from simulator.core import SimulatorConfig
from simulator.ground_truth import CONTROL_BOUNDS, CONTROL_DEFAULTS
from .interventions import InterventionEstimate, estimate_effect


@dataclass
class Recommendation:
    changes: dict[str, float]
    estimated_outcome_rate: float
    confidence_interval: tuple[float, float]
    relative_change: float
    meets_target: bool


@dataclass
class MinimumEffectiveResult:
    baseline_rate: float
    target_rate: float
    recommendation: Recommendation | None
    evaluated_count: int
    message: str


def _validate_controls(controls: list[str], bounds: Mapping[str, tuple[float, float]]) -> None:
    if not controls:
        raise ValueError("At least one control variable must be provided.")
    for control in controls:
        if control not in bounds:
            raise ValueError(f"Unsupported control variable: {control!r}")


def _single_grid(control: str, low: float, high: float) -> list[float]:
    if control == "feed_rate":
        raw = (0.20, 0.35, 0.45, 0.50, 0.70, 0.85)
    else:
        raw = (0.25, 0.45, 0.70, 0.80, 0.90, 0.98)
    vals = sorted({round(min(high, max(low, v)), 4) for v in raw})
    return vals


def _pairwise_levels(control: str, low: float, high: float) -> list[float]:
    if control == "feed_rate":
        raw = (0.25, 0.40)
    else:
        raw = (0.75, 0.90)
    return sorted({round(min(high, max(low, v)), 4) for v in raw})


def recommend(
    controls: Iterable[str],
    target_rate: float = 0.05,
    *,
    n_simulations: int = 20,
    n_steps: int = 400,
    seed: int = 19,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    defaults: Mapping[str, float] | None = None,
    config: SimulatorConfig | None = None,
) -> list[Recommendation]:
    """Evaluate a bounded discrete single+pairwise grid and rank by feasibility, then cost."""
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate must be in [0, 1], got {target_rate}")
    control_list = list(controls)
    active_bounds = dict(bounds or CONTROL_BOUNDS)
    active_defaults = dict(defaults or CONTROL_DEFAULTS)
    _validate_controls(control_list, active_bounds)

    candidates: list[dict[str, float]] = []
    for control in control_list:
        low, high = active_bounds[control]
        for value in _single_grid(control, low, high):
            candidates.append({control: value})

    for a, b in combinations(control_list, 2):
        levels_a = _pairwise_levels(a, *active_bounds[a])
        levels_b = _pairwise_levels(b, *active_bounds[b])
        for va, vb in product(levels_a, levels_b):
            candidates.append({a: va, b: vb})

    evaluated: list[Recommendation] = []
    for candidate in candidates:
        for control, val in candidate.items():
            low, high = active_bounds[control]
            if not (low <= val <= high):
                raise ValueError(f"Candidate {control}={val} outside bounds [{low}, {high}]")
        estimate: InterventionEstimate = estimate_effect(
            candidate,
            n_simulations=n_simulations,
            n_steps=n_steps,
            seed=seed,
            config=config,
        )
        movement = sum(abs(value - active_defaults.get(control, 0.5)) for control, value in candidate.items())
        evaluated.append(
            Recommendation(
                changes=candidate,
                estimated_outcome_rate=estimate.outcome_rate,
                confidence_interval=estimate.confidence_interval,
                relative_change=float(movement),
                meets_target=bool(estimate.outcome_rate <= target_rate),
            )
        )
    return sorted(evaluated, key=lambda item: (not item.meets_target, item.relative_change, item.estimated_outcome_rate))


def find_minimum_effective(
    controls: Iterable[str],
    target_rate: float = 0.05,
    *,
    n_simulations: int = 20,
    n_steps: int = 400,
    seed: int = 19,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    defaults: Mapping[str, float] | None = None,
    config: SimulatorConfig | None = None,
) -> MinimumEffectiveResult:
    """Return the smallest feasible candidate in the evaluated discrete search space.

    This is explicitly a bounded discrete grid search rather than a global continuous
    optimum. Outcome rates are verified via matched simulator rollouts.
    """
    baseline = estimate_effect(
        {},
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        config=config,
    )
    candidates = recommend(
        controls,
        target_rate,
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        bounds=bounds,
        defaults=defaults,
        config=config,
    )
    feasible = next((item for item in candidates if item.meets_target), None)
    message = (
        "Smallest feasible candidate found within the evaluated discrete search space (not a continuous global optimum)."
        if feasible
        else "No feasible candidate found within the evaluated discrete search space; expand operational ranges or revise the target."
    )
    return MinimumEffectiveResult(baseline.outcome_rate, target_rate, feasible, len(candidates), message)
