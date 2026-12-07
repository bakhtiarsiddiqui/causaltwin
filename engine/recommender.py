"""Learned causal-twin candidate search with independent CRN simulator validation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from simulator.core import SimulatorConfig
from simulator.ground_truth import CONTROL_BOUNDS, CONTROL_DEFAULTS
from .discovery import DiscoveryResult, discover_graph
from .interventions import (
    InterventionEstimate,
    PairedInterventionComparison,
    compare_paired_interventions,
    estimate_effect,
)
from .mechanisms import CausalMechanismTwin, fit_causal_twin, rollout_twin_intervention

DEFAULT_CALIBRATION_MAE_THRESHOLD: float = 0.05
DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD: float = 0.05
DEFAULT_HELD_OUT_CALIBRATION_INTERVENTIONS: tuple[dict[str, float], ...] = (
    {"cleaning_frequency": 0.90},
    {"feed_rate": 0.40},
    {"fan_maintenance": 0.90},
    {"grounding_quality": 0.90},
    {"cleaning_frequency": 0.78, "fan_maintenance": 0.85},
)


@dataclass(frozen=True)
class OutcomeOrientationAudit:
    """Audit trail keeping PCMCI+ discovered edges distinct from domain outcome constraints."""

    discovered_edges: tuple[tuple[str, str], ...]
    domain_oriented_edges: tuple[tuple[str, str], ...]
    combined_edges: tuple[tuple[str, str], ...]
    edge_provenance: dict[tuple[str, str], str]
    conflicts: tuple[str, ...] = ()
    cycle_rejections: tuple[str, ...] = ()


@dataclass
class TwinCalibrationDiagnostics:
    """Quantitative prediction-error calibration report for learned twin vs simulator CRN runs.

    Directional benefit (confirming positive risk reduction under simulator do()) is kept
    strictly separate from quantitative predictive accuracy.
    """

    n_held_out: int
    mae_rate_error: float | None
    max_rate_error: float | None
    mae_reduction_error: float | None
    max_reduction_error: float | None
    calibration_mae_threshold: float
    reduction_mae_threshold: float
    calibration_status: str
    calibration_passed: bool
    evaluation_seeds: tuple[int, ...] = ()
    per_intervention: tuple[dict[str, object], ...] = ()


@dataclass
class TwinCandidatePrediction:
    """Candidate outcome metrics predicted solely by a fitted CausalMechanismTwin."""

    changes: dict[str, float]
    relative_change: float
    twin_baseline_rate: float
    twin_predicted_rate: float
    twin_trajectory_interval: tuple[float, float]
    twin_risk_reduction: float
    twin_meets_target: bool
    twin_beneficial: bool
    twin_rank: int = 0


@dataclass
class Recommendation:
    changes: dict[str, float]
    # Primary outcome rate and trajectory interval retained for backward API compatibility
    # (holds simulator-validated values when `validate_with_simulator=True`, else twin values).
    estimated_outcome_rate: float
    confidence_interval: tuple[float, float]
    relative_change: float
    meets_target: bool
    twin_baseline_rate: float | None = None
    twin_predicted_rate: float | None = None
    twin_trajectory_interval: tuple[float, float] | None = None
    twin_risk_reduction: float | None = None
    twin_meets_target: bool = False
    twin_rank: int | None = None
    simulator_baseline_rate: float | None = None
    simulator_validated_rate: float | None = None
    simulator_trajectory_interval: tuple[float, float] | None = None
    simulator_risk_reduction: float | None = None
    prediction_error: float | None = None
    reduction_prediction_error: float | None = None
    paired_reduction_se: float | None = None
    paired_reduction_ci: tuple[float, float] | None = None
    uncertainty_method: str = "unpaired"
    n_evaluation_seeds: int = 0
    evaluation_seeds: tuple[int, ...] = ()
    validation_status: str = "unvalidated"
    rejection_reason: str | None = None
    calibration_status: str = "not_evaluated"
    selection_rationale: str | None = None
    domain_oriented_edges: tuple[tuple[str, str], ...] = ()
    edge_provenance: dict[str, str] | None = None


@dataclass
class MinimumEffectiveResult:
    baseline_rate: float
    target_rate: float
    recommendation: Recommendation | None
    evaluated_count: int
    message: str
    twin_baseline_rate: float | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    validation_status: str = "validated"
    n_evaluation_seeds: int = 0
    evaluation_seeds: tuple[int, ...] = ()
    discovery_method: str | None = None
    selected_twin_rank: int | None = None
    selection_rationale: str | None = None
    candidate_ordering: str = "learned_twin_rank"
    domain_oriented_edges: tuple[tuple[str, str], ...] = ()
    discovered_edges_count: int | None = None
    orientation_conflicts: tuple[str, ...] = ()
    calibration: TwinCalibrationDiagnostics | None = None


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


def _build_candidate_grid(
    control_list: list[str],
    active_bounds: Mapping[str, tuple[float, float]],
) -> list[dict[str, float]]:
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

    for candidate in candidates:
        for control, val in candidate.items():
            low, high = active_bounds[control]
            if not (low <= val <= high):
                raise ValueError(f"Candidate {control}={val} outside bounds [{low}, {high}]")
    return candidates


def apply_terminal_outcome_constraint(
    discovered: DiscoveryResult,
    outcome: str = "explosion",
    *,
    strict: bool = False,
) -> tuple[set[tuple[str, str]], dict[tuple[str, str], tuple[int, ...]], OutcomeOrientationAudit]:
    """Apply terminal-outcome domain orientation without conflating it with PCMCI+ discovery.

    Original directed edges in ``discovered.edges`` are preserved verbatim and tagged as
    ``"pcmci_discovered"``. Undirected links incident to ``outcome`` are checked against
    conflicting reverse directions and contemporaneous lag-0 cycles before introducing
    ``"domain_constraint_terminal_outcome"`` orientations.
    """
    discovered_edges = set(discovered.edges)
    combined_edges = set(discovered_edges)
    lags = {edge: tuple(vals) for edge, vals in discovered.lags_by_edge.items()}
    edge_provenance: dict[tuple[str, str], str] = {
        edge: "pcmci_discovered" for edge in discovered_edges
    }

    contemp_dag = nx.DiGraph()
    for edge in sorted(discovered_edges):
        if edge[0] == edge[1]:
            continue
        edge_lags = lags.get(edge, (0,))
        if 0 in edge_lags:
            contemp_dag.add_edge(edge[0], edge[1])

    domain_oriented: list[tuple[str, str]] = []
    conflicts: list[str] = []
    cycle_rejections: list[str] = []

    for u, v in sorted(discovered.undirected_edges):
        if v != outcome and u != outcome:
            continue
        source = u if v == outcome else v
        if source == outcome:
            conflicts.append(f"Rejected self-loop orientation ({source!r} -> {outcome!r}).")
            continue
        if (outcome, source) in discovered_edges:
            conflicts.append(
                f"Conflicting direction: PCMCI+ discovered ({outcome!r} -> {source!r}); "
                f"rejected domain constraint ({source!r} -> {outcome!r})."
            )
            continue

        # Check contemporaneous lag-0 acyclicity before introducing (source -> outcome).
        contemp_dag.add_node(source)
        contemp_dag.add_node(outcome)
        if (source, outcome) not in contemp_dag.edges() and nx.has_path(contemp_dag, outcome, source):
            msg = (
                f"Cycle rejected: introducing contemporaneous ({source!r} -> {outcome!r}) creates a "
                f"lag-0 cycle with existing path ({outcome!r} ~> {source!r})."
            )
            cycle_rejections.append(msg)
            conflicts.append(msg)
            continue

        candidate_edge = (source, outcome)
        if candidate_edge in discovered_edges:
            existing_lags = lags.get(candidate_edge, ())
            if 0 not in existing_lags:
                lags[candidate_edge] = tuple(sorted({*existing_lags, 0}))
                edge_provenance[candidate_edge] = "pcmci_discovered+domain_constraint_lag0"
                domain_oriented.append(candidate_edge)
                contemp_dag.add_edge(source, outcome)
        else:
            combined_edges.add(candidate_edge)
            lags[candidate_edge] = (0,)
            edge_provenance[candidate_edge] = "domain_constraint_terminal_outcome"
            domain_oriented.append(candidate_edge)
            contemp_dag.add_edge(source, outcome)

    if strict and conflicts:
        raise ValueError("; ".join(conflicts))

    audit = OutcomeOrientationAudit(
        discovered_edges=tuple(sorted(discovered_edges)),
        domain_oriented_edges=tuple(sorted(set(domain_oriented))),
        combined_edges=tuple(sorted(combined_edges)),
        edge_provenance=edge_provenance,
        conflicts=tuple(conflicts),
        cycle_rejections=tuple(cycle_rejections),
    )
    return combined_edges, lags, audit


def _build_strict_discovered_audit(discovered: DiscoveryResult) -> OutcomeOrientationAudit:
    discovered_edges = tuple(sorted(discovered.edges))
    return OutcomeOrientationAudit(
        discovered_edges=discovered_edges,
        domain_oriented_edges=(),
        combined_edges=discovered_edges,
        edge_provenance={edge: "pcmci_discovered" for edge in discovered_edges},
        conflicts=(),
        cycle_rejections=(),
    )


def prepare_recommendation_twin(
    *,
    twin: CausalMechanismTwin | None = None,
    observational_data: pd.DataFrame | None = None,
    discovery_result: DiscoveryResult | None = None,
    train_seed: int | None = None,
    eval_seed: int = 19,
    n_steps: int = 400,
    config: SimulatorConfig | None = None,
    orient_outcome_sink: bool = True,
) -> tuple[CausalMechanismTwin | None, DiscoveryResult | None, OutcomeOrientationAudit | None, str | None, str | None]:
    """Obtain or fit a CausalMechanismTwin strictly separated from simulator validation seeds."""
    if discovery_result is not None and "fallback" in discovery_result.method.lower():
        return (
            None,
            discovery_result,
            None,
            "abstained_fallback_not_causal",
            "Discovery fell back to lagged correlation without causal PCMCI+ evidence; abstaining from causal recommendations.",
        )

    if twin is not None:
        if "explosion" not in twin.mechanisms or not twin.nodes:
            return (
                None,
                discovery_result,
                None,
                "abstained_missing_outcome_mechanism",
                "Fitted CausalMechanismTwin lacks a learned mechanism for target outcome 'explosion'.",
            )
        discovered_edges = tuple(sorted(discovery_result.edges)) if discovery_result is not None else tuple(sorted(twin.graph_edges))
        raw_oriented = twin.assumptions.get("domain_oriented_edges", ())
        domain_oriented = tuple(tuple(edge) for edge in raw_oriented)
        raw_prov = twin.assumptions.get("edge_provenance")
        prov: dict[tuple[str, str], str] = {}
        if isinstance(raw_prov, Mapping):
            for key, val in raw_prov.items():
                if isinstance(key, str) and "->" in key:
                    u, v = key.split("->", 1)
                    prov[(u, v)] = str(val)
        elif discovery_result is not None:
            for e in discovered_edges:
                prov[e] = "pcmci_discovered"
        audit = OutcomeOrientationAudit(
            discovered_edges=discovered_edges,
            domain_oriented_edges=domain_oriented,
            combined_edges=tuple(sorted(twin.graph_edges)),
            edge_provenance=prov,
            conflicts=tuple(str(c) for c in twin.assumptions.get("domain_orientation_conflicts", ())),
            cycle_rejections=tuple(str(c) for c in twin.assumptions.get("domain_orientation_cycle_rejections", ())),
        )
        return twin, discovery_result, audit, None, None

    obs = observational_data
    if obs is None:
        from simulator.core import simulate_observational_data

        active_train_seed = int(eval_seed) + 1000 if train_seed is None else int(train_seed)
        obs = simulate_observational_data(
            n_steps=max(500, n_steps),
            seed=active_train_seed,
            config=config,
        ).data
    elif len(obs) < 30:
        return (
            None,
            discovery_result,
            None,
            "abstained_insufficient_training_data",
            f"Observational training data has only {len(obs)} rows (< 30 required) to fit a causal twin.",
        )

    discovered = discovery_result if discovery_result is not None else discover_graph(obs, bootstrap_runs=0)
    if "fallback" in discovered.method.lower():
        return (
            None,
            discovered,
            None,
            "abstained_fallback_not_causal",
            "Discovery fell back to lagged correlation without causal PCMCI+ evidence; abstaining from causal recommendations.",
        )

    if orient_outcome_sink:
        edges, lags, audit = apply_terminal_outcome_constraint(discovered, outcome="explosion")
    else:
        edges = set(discovered.edges)
        lags = dict(discovered.lags_by_edge)
        audit = _build_strict_discovered_audit(discovered)

    fitted_twin = fit_causal_twin(obs, edges, lags)
    fitted_twin.assumptions.update({
        "discovered_edges": list(audit.discovered_edges),
        "domain_oriented_edges": list(audit.domain_oriented_edges),
        "domain_orientation_conflicts": list(audit.conflicts),
        "domain_orientation_cycle_rejections": list(audit.cycle_rejections),
        "edge_provenance": {f"{u}->{v}": src for (u, v), src in sorted(audit.edge_provenance.items())},
        "outcome_orientation_policy": (
            "domain_constraint_terminal_outcome" if orient_outcome_sink else "strict_discovered_only"
        ),
    })
    if "explosion" not in fitted_twin.mechanisms or not fitted_twin.nodes:
        return (
            None,
            discovered,
            audit,
            "abstained_missing_outcome_mechanism",
            "Fitted CausalMechanismTwin lacks a learned mechanism for target outcome 'explosion'.",
        )
    return fitted_twin, discovered, audit, None, None


def evaluate_candidates_with_twin(
    twin: CausalMechanismTwin,
    candidates: Sequence[Mapping[str, float]],
    target_rate: float = 0.05,
    *,
    n_simulations: int = 20,
    n_steps: int = 400,
    seed: int = 519,
    defaults: Mapping[str, float] | None = None,
) -> tuple[float, list[TwinCandidatePrediction]]:
    """Score and rank intervention candidates purely using the learned CausalMechanismTwin.

    Never imports or invokes simulator ground-truth equations.
    """
    active_defaults = dict(defaults or CONTROL_DEFAULTS)
    twin_base_rate, _, _, _ = rollout_twin_intervention(
        twin,
        {},
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
    )

    predictions: list[TwinCandidatePrediction] = []
    for raw_candidate in candidates:
        candidate = dict(raw_candidate)
        pred_rate, pred_ci, _, _ = rollout_twin_intervention(
            twin,
            candidate,
            n_simulations=n_simulations,
            n_steps=n_steps,
            seed=seed,
        )
        movement = sum(abs(value - active_defaults.get(control, 0.5)) for control, value in candidate.items())
        twin_reduction = float(twin_base_rate - pred_rate)
        twin_beneficial = bool(twin_reduction > 0.0)
        twin_meets_target = bool(twin_beneficial and pred_rate <= target_rate)
        predictions.append(
            TwinCandidatePrediction(
                changes=candidate,
                relative_change=float(movement),
                twin_baseline_rate=float(twin_base_rate),
                twin_predicted_rate=float(pred_rate),
                twin_trajectory_interval=(float(pred_ci[0]), float(pred_ci[1])),
                twin_risk_reduction=twin_reduction,
                twin_meets_target=twin_meets_target,
                twin_beneficial=twin_beneficial,
            )
        )

    ranked = sorted(
        predictions,
        key=lambda item: (
            not item.twin_meets_target,
            not item.twin_beneficial,
            item.relative_change,
            item.twin_predicted_rate,
        ),
    )
    for idx, item in enumerate(ranked):
        item.twin_rank = idx
    return float(twin_base_rate), ranked


def validate_candidate_with_simulator(
    twin_prediction: TwinCandidatePrediction,
    sim_baseline: InterventionEstimate,
    *,
    target_rate: float,
    n_simulations: int,
    n_steps: int,
    seed: int,
    evaluation_seeds: tuple[int, ...] | None = None,
    config: SimulatorConfig | None = None,
    sim_proposed: InterventionEstimate | None = None,
    paired: bool = True,
    calibration_mae_threshold: float = DEFAULT_CALIBRATION_MAE_THRESHOLD,
    calibration_reduction_mae_threshold: float = DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
    audit: OutcomeOrientationAudit | None = None,
) -> Recommendation:
    """Validate a twin-evaluated candidate against independent simulator CRN rollouts and safety gates."""
    proposed = (
        sim_proposed
        if sim_proposed is not None
        else estimate_effect(
            twin_prediction.changes,
            n_simulations=n_simulations,
            n_steps=n_steps,
            seed=seed,
            config=config,
        )
    )
    paired_res: PairedInterventionComparison = compare_paired_interventions(
        sim_baseline,
        proposed,
        paired=paired,
        evaluation_seeds=evaluation_seeds,
    )
    prediction_error = float(abs(twin_prediction.twin_predicted_rate - paired_res.intervened_rate))
    reduction_prediction_error = float(abs(twin_prediction.twin_risk_reduction - paired_res.mean_risk_reduction))
    cal_ok = bool(
        prediction_error <= calibration_mae_threshold
        and reduction_prediction_error <= calibration_reduction_mae_threshold
    )
    calibration_status = "within_threshold" if cal_ok else "calibration_insufficient"

    meets_target = False
    rejection_reason: str | None = None
    ci = paired_res.mean_reduction_ci
    se = paired_res.mean_reduction_se
    if (
        paired_res.n_evaluation_seeds < 2
        or ci is None
        or se is None
        or "insufficient" in paired_res.uncertainty_method
    ):
        validation_status = "abstained_insufficient_evaluation_data"
        rejection_reason = (
            "Insufficient evaluation seeds (< 2) to compute standard error and Student-t CI."
        )
    else:
        ci_low, ci_high = ci
        if paired_res.mean_risk_reduction < 0.0 or ci_high < 0.0 or paired_res.intervened_rate > paired_res.baseline_rate:
            validation_status = "rejected_harmful_intervention"
            rejection_reason = "Simulator validation shows the intervention increases outcome risk relative to baseline."
        elif paired_res.mean_risk_reduction <= 0.0 or ci_low <= 0.0:
            validation_status = "rejected_no_supported_reduction"
            rejection_reason = "Confidence interval for risk reduction includes zero or adverse effects."
        elif paired_res.intervened_rate > target_rate:
            validation_status = "validated_above_target"
            rejection_reason = "Positive risk reduction is supported, but simulator-validated rate exceeds target_rate."
        else:
            validation_status = "validated_beneficial"
            meets_target = True

    oriented_edges = audit.domain_oriented_edges if audit is not None else ()
    provenance_map = (
        {f"{u}->{v}": src for (u, v), src in sorted(audit.edge_provenance.items())}
        if audit is not None
        else None
    )

    return Recommendation(
        changes=dict(twin_prediction.changes),
        estimated_outcome_rate=float(paired_res.intervened_rate),
        confidence_interval=proposed.confidence_interval,
        relative_change=float(twin_prediction.relative_change),
        meets_target=meets_target,
        twin_baseline_rate=float(twin_prediction.twin_baseline_rate),
        twin_predicted_rate=float(twin_prediction.twin_predicted_rate),
        twin_trajectory_interval=twin_prediction.twin_trajectory_interval,
        twin_risk_reduction=float(twin_prediction.twin_risk_reduction),
        twin_meets_target=bool(twin_prediction.twin_meets_target),
        twin_rank=int(twin_prediction.twin_rank),
        simulator_baseline_rate=float(paired_res.baseline_rate),
        simulator_validated_rate=float(paired_res.intervened_rate),
        simulator_trajectory_interval=proposed.confidence_interval,
        simulator_risk_reduction=float(paired_res.mean_risk_reduction),
        prediction_error=prediction_error,
        reduction_prediction_error=reduction_prediction_error,
        paired_reduction_se=se,
        paired_reduction_ci=ci,
        uncertainty_method=paired_res.uncertainty_method,
        n_evaluation_seeds=paired_res.n_evaluation_seeds,
        evaluation_seeds=paired_res.evaluation_seeds,
        validation_status=validation_status,
        rejection_reason=rejection_reason,
        calibration_status=calibration_status,
        domain_oriented_edges=oriented_edges,
        edge_provenance=provenance_map,
    )


def summarize_twin_calibration(
    recommendations: Sequence[Recommendation],
    *,
    mae_threshold: float = DEFAULT_CALIBRATION_MAE_THRESHOLD,
    reduction_mae_threshold: float = DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
    min_held_out: int = 2,
) -> TwinCalibrationDiagnostics:
    """Summarize learned-twin vs simulator prediction errors across evaluated interventions.

    Directional benefit (``validated_beneficial``) is kept separate from calibration acceptance.
    """
    rows: list[dict[str, object]] = []
    rate_errors: list[float] = []
    red_errors: list[float] = []
    eval_seeds: tuple[int, ...] = ()

    for item in recommendations:
        if item.prediction_error is None or item.reduction_prediction_error is None:
            continue
        if item.evaluation_seeds and not eval_seeds:
            eval_seeds = item.evaluation_seeds
        rate_errors.append(float(item.prediction_error))
        red_errors.append(float(item.reduction_prediction_error))
        rows.append({
            "changes": dict(item.changes),
            "twin_predicted_rate": item.twin_predicted_rate,
            "simulator_validated_rate": item.simulator_validated_rate,
            "abs_rate_error": float(item.prediction_error),
            "twin_risk_reduction": item.twin_risk_reduction,
            "simulator_risk_reduction": item.simulator_risk_reduction,
            "abs_reduction_error": float(item.reduction_prediction_error),
            "validation_status": item.validation_status,
            "calibration_status": item.calibration_status,
        })

    n = len(rows)
    if n == 0:
        return TwinCalibrationDiagnostics(
            n_held_out=0,
            mae_rate_error=None,
            max_rate_error=None,
            mae_reduction_error=None,
            max_reduction_error=None,
            calibration_mae_threshold=float(mae_threshold),
            reduction_mae_threshold=float(reduction_mae_threshold),
            calibration_status="not_evaluated",
            calibration_passed=False,
            evaluation_seeds=eval_seeds,
            per_intervention=(),
        )

    mae_rate = float(np.mean(rate_errors))
    max_rate = float(np.max(rate_errors))
    mae_red = float(np.mean(red_errors))
    max_red = float(np.max(red_errors))
    if n < min_held_out:
        status = "calibration_insufficient"
        passed = False
    elif mae_rate <= mae_threshold and mae_red <= reduction_mae_threshold:
        status = "calibrated"
        passed = True
    else:
        status = "calibration_insufficient"
        passed = False

    return TwinCalibrationDiagnostics(
        n_held_out=n,
        mae_rate_error=mae_rate,
        max_rate_error=max_rate,
        mae_reduction_error=mae_red,
        max_reduction_error=max_red,
        calibration_mae_threshold=float(mae_threshold),
        reduction_mae_threshold=float(reduction_mae_threshold),
        calibration_status=status,
        calibration_passed=passed,
        evaluation_seeds=eval_seeds,
        per_intervention=tuple(rows),
    )


def evaluate_twin_calibration(
    twin: CausalMechanismTwin,
    held_out_interventions: Sequence[Mapping[str, float]] | None = None,
    *,
    n_simulations: int = 12,
    n_steps: int = 300,
    seed: int = 2000,
    twin_seed: int | None = None,
    mae_threshold: float = DEFAULT_CALIBRATION_MAE_THRESHOLD,
    reduction_mae_threshold: float = DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
    min_held_out: int = 2,
    config: SimulatorConfig | None = None,
) -> TwinCalibrationDiagnostics:
    """Evaluate quantitative calibration of a learned twin against an explicit held-out set."""
    interventions = (
        [dict(spec) for spec in held_out_interventions]
        if held_out_interventions is not None
        else [dict(spec) for spec in DEFAULT_HELD_OUT_CALIBRATION_INTERVENTIONS]
    )
    active_twin_seed = int(twin_seed) if twin_seed is not None else int(seed) + 500
    _, twin_preds = evaluate_candidates_with_twin(
        twin,
        interventions,
        target_rate=0.05,
        n_simulations=max(2, int(n_simulations)),
        n_steps=n_steps,
        seed=active_twin_seed,
    )
    sim_baseline = estimate_effect(
        {},
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        config=config,
    )
    recs = [
        validate_candidate_with_simulator(
            tp,
            sim_baseline,
            target_rate=0.05,
            n_simulations=n_simulations,
            n_steps=n_steps,
            seed=seed,
            config=config,
            calibration_mae_threshold=mae_threshold,
            calibration_reduction_mae_threshold=reduction_mae_threshold,
        )
        for tp in twin_preds
    ]
    return summarize_twin_calibration(
        recs,
        mae_threshold=mae_threshold,
        reduction_mae_threshold=reduction_mae_threshold,
        min_held_out=min_held_out,
    )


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
    twin: CausalMechanismTwin | None = None,
    observational_data: pd.DataFrame | None = None,
    discovery_result: DiscoveryResult | None = None,
    train_seed: int | None = None,
    twin_n_simulations: int | None = None,
    twin_seed: int | None = None,
    validate_with_simulator: bool = True,
    orient_outcome_sink: bool = True,
    calibration_mae_threshold: float = DEFAULT_CALIBRATION_MAE_THRESHOLD,
    calibration_reduction_mae_threshold: float = DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
) -> list[Recommendation]:
    """Evaluate candidates on the learned causal twin, preserve twin ranking, and independently validate."""
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate must be in [0, 1], got {target_rate}")
    control_list = list(controls)
    active_bounds = dict(bounds or CONTROL_BOUNDS)
    active_defaults = dict(defaults or CONTROL_DEFAULTS)
    _validate_controls(control_list, active_bounds)

    active_twin, _, audit, abstention_status, _ = prepare_recommendation_twin(
        twin=twin,
        observational_data=observational_data,
        discovery_result=discovery_result,
        train_seed=train_seed,
        eval_seed=seed,
        n_steps=n_steps,
        config=config,
        orient_outcome_sink=orient_outcome_sink,
    )
    if active_twin is None or abstention_status is not None:
        return []

    candidates = _build_candidate_grid(control_list, active_bounds)
    active_twin_sims = int(twin_n_simulations) if twin_n_simulations is not None else max(2, int(n_simulations))
    active_twin_seed = int(twin_seed) if twin_seed is not None else int(seed) + 500

    _, twin_ranked = evaluate_candidates_with_twin(
        active_twin,
        candidates,
        target_rate=target_rate,
        n_simulations=active_twin_sims,
        n_steps=n_steps,
        seed=active_twin_seed,
        defaults=active_defaults,
    )

    oriented_edges = audit.domain_oriented_edges if audit is not None else ()
    provenance_map = (
        {f"{u}->{v}": src for (u, v), src in sorted(audit.edge_provenance.items())}
        if audit is not None
        else None
    )

    if not validate_with_simulator:
        return [
            Recommendation(
                changes=dict(item.changes),
                estimated_outcome_rate=item.twin_predicted_rate,
                confidence_interval=item.twin_trajectory_interval,
                relative_change=item.relative_change,
                meets_target=item.twin_meets_target,
                twin_baseline_rate=item.twin_baseline_rate,
                twin_predicted_rate=item.twin_predicted_rate,
                twin_trajectory_interval=item.twin_trajectory_interval,
                twin_risk_reduction=item.twin_risk_reduction,
                twin_meets_target=item.twin_meets_target,
                twin_rank=item.twin_rank,
                validation_status="twin_only_unvalidated",
                calibration_status="not_evaluated",
                domain_oriented_edges=oriented_edges,
                edge_provenance=provenance_map,
            )
            for item in twin_ranked
        ]

    sim_baseline = estimate_effect(
        {},
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        config=config,
    )
    # Preserve the exact candidate ordering and twin_rank produced by evaluate_candidates_with_twin().
    return [
        validate_candidate_with_simulator(
            twin_pred,
            sim_baseline,
            target_rate=target_rate,
            n_simulations=n_simulations,
            n_steps=n_steps,
            seed=seed,
            evaluation_seeds=sim_baseline.evaluation_seeds,
            config=config,
            calibration_mae_threshold=calibration_mae_threshold,
            calibration_reduction_mae_threshold=calibration_reduction_mae_threshold,
            audit=audit,
        )
        for twin_pred in twin_ranked
    ]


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
    twin: CausalMechanismTwin | None = None,
    observational_data: pd.DataFrame | None = None,
    discovery_result: DiscoveryResult | None = None,
    train_seed: int | None = None,
    twin_n_simulations: int | None = None,
    twin_seed: int | None = None,
    orient_outcome_sink: bool = True,
    calibration_mae_threshold: float = DEFAULT_CALIBRATION_MAE_THRESHOLD,
    calibration_reduction_mae_threshold: float = DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
) -> MinimumEffectiveResult:
    """Select the smallest simulator-validated feasible candidate while preserving twin ranking.

    Candidate ranking stays strictly ordered by ``evaluate_candidates_with_twin()``. This
    function then applies an explicit constrained selection step over simulator-validated
    feasible candidates, recording both the selected candidate's unchanged ``twin_rank``
    and explicit ``selection_rationale``, alongside held-out calibration diagnostics.
    """
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate must be in [0, 1], got {target_rate}")
    control_list = list(controls)
    active_bounds = dict(bounds or CONTROL_BOUNDS)
    _validate_controls(control_list, active_bounds)

    baseline = estimate_effect(
        {},
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        config=config,
    )
    evaluation_seeds = baseline.evaluation_seeds

    active_twin, resolved_discovery, audit, abstention_status, abstention_reason = prepare_recommendation_twin(
        twin=twin,
        observational_data=observational_data,
        discovery_result=discovery_result,
        train_seed=train_seed,
        eval_seed=seed,
        n_steps=n_steps,
        config=config,
        orient_outcome_sink=orient_outcome_sink,
    )
    discovery_method = resolved_discovery.method if resolved_discovery is not None else None
    domain_oriented = audit.domain_oriented_edges if audit is not None else ()
    discovered_count = len(audit.discovered_edges) if audit is not None else None
    conflicts = audit.conflicts if audit is not None else ()

    if active_twin is None or abstention_status is not None:
        return MinimumEffectiveResult(
            baseline_rate=baseline.outcome_rate,
            target_rate=target_rate,
            recommendation=None,
            evaluated_count=0,
            message=f"Abstained from causal recommendation: {abstention_reason}",
            twin_baseline_rate=None,
            abstained=True,
            abstention_reason=abstention_reason,
            validation_status=abstention_status or "abstained",
            n_evaluation_seeds=len(evaluation_seeds),
            evaluation_seeds=evaluation_seeds,
            discovery_method=discovery_method,
            domain_oriented_edges=domain_oriented,
            discovered_edges_count=discovered_count,
            orientation_conflicts=conflicts,
        )

    if len(baseline.samples) < 2 or n_simulations < 2:
        reason = "Insufficient evaluation seeds (< 2) to compute standard error and Student-t confidence interval."
        return MinimumEffectiveResult(
            baseline_rate=baseline.outcome_rate,
            target_rate=target_rate,
            recommendation=None,
            evaluated_count=0,
            message=f"Abstained from causal recommendation: {reason}",
            twin_baseline_rate=None,
            abstained=True,
            abstention_reason=reason,
            validation_status="abstained_insufficient_evaluation_data",
            n_evaluation_seeds=len(baseline.samples),
            evaluation_seeds=evaluation_seeds,
            discovery_method=discovery_method,
            domain_oriented_edges=domain_oriented,
            discovered_edges_count=discovered_count,
            orientation_conflicts=conflicts,
        )

    candidates = recommend(
        control_list,
        target_rate,
        n_simulations=n_simulations,
        n_steps=n_steps,
        seed=seed,
        bounds=bounds,
        defaults=defaults,
        config=config,
        twin=active_twin,
        discovery_result=resolved_discovery,
        twin_n_simulations=twin_n_simulations,
        twin_seed=twin_seed,
        validate_with_simulator=True,
        orient_outcome_sink=orient_outcome_sink,
        calibration_mae_threshold=calibration_mae_threshold,
        calibration_reduction_mae_threshold=calibration_reduction_mae_threshold,
    )
    calibration = summarize_twin_calibration(
        candidates,
        mae_threshold=calibration_mae_threshold,
        reduction_mae_threshold=calibration_reduction_mae_threshold,
    )

    validated_feasible = [item for item in candidates if item.meets_target]
    if validated_feasible:
        feasible = min(
            validated_feasible,
            key=lambda item: (
                item.relative_change,
                item.estimated_outcome_rate,
                item.twin_rank if item.twin_rank is not None else 0,
            ),
        )
        selection_rationale = (
            f"Constrained selection over {len(validated_feasible)} simulator-validated feasible "
            f"candidates (from {len(candidates)} twin-ranked candidates): chose minimum movement "
            f"(relative_change={feasible.relative_change:.4f}, validated_rate={feasible.estimated_outcome_rate:.4f}) "
            f"while preserving learned twin_rank={feasible.twin_rank}."
        )
        feasible.selection_rationale = selection_rationale
    else:
        feasible = None
        selection_rationale = (
            f"No candidate out of {len(candidates)} twin-ranked evaluations satisfied both target_rate<={target_rate} "
            "and paired CRN safety validation."
        )

    twin_base = candidates[0].twin_baseline_rate if candidates else None
    message = (
        "Smallest feasible candidate found within the evaluated discrete search space (not a continuous global optimum)."
        if feasible
        else "No feasible candidate found within the evaluated discrete search space; expand operational ranges or revise the target."
    )
    return MinimumEffectiveResult(
        baseline_rate=baseline.outcome_rate,
        target_rate=target_rate,
        recommendation=feasible,
        evaluated_count=len(candidates),
        message=message,
        twin_baseline_rate=twin_base,
        abstained=False,
        abstention_reason=None,
        validation_status="validated" if feasible else "no_validated_feasible_candidate",
        n_evaluation_seeds=len(evaluation_seeds),
        evaluation_seeds=evaluation_seeds,
        discovery_method=discovery_method,
        selected_twin_rank=feasible.twin_rank if feasible else None,
        selection_rationale=selection_rationale,
        candidate_ordering="learned_twin_rank",
        domain_oriented_edges=domain_oriented,
        discovered_edges_count=discovered_count,
        orientation_conflicts=conflicts,
        calibration=calibration,
    )
