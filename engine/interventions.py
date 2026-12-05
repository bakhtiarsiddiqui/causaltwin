"""Engine facade for simulator-verified do() estimates and learned-twin verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from simulator.core import SimulatorConfig, simulate_intervention
from .mechanisms import CausalMechanismTwin, fit_causal_twin, rollout_twin_intervention


@dataclass
class InterventionEstimate:
    intervention: Mapping[str, float]
    outcome_rate: float
    samples: pd.Series
    confidence_interval: tuple[float, float]
    downstream_means: pd.Series


@dataclass(frozen=True)
class InterventionAccuracySummary:
    mae: float
    rmse: float
    risk_reduction_mae: float
    risk_reduction_rmse: float
    direction_accuracy: float
    ci_coverage: float
    n_interventions: int
    single_mae: float
    pairwise_mae: float
    trap_max_abs_ate: float


def estimate_effect(
    intervention: Mapping[str, float],
    *,
    n_simulations: int = 30,
    n_steps: int = 500,
    seed: int = 19,
    warmup: int = 50,
    config: SimulatorConfig | None = None,
) -> InterventionEstimate:
    """Estimate a simulator-verified do-style effect and a 95% rollout interval."""
    result = simulate_intervention(
        intervention,
        seed=seed,
        n_steps=n_steps,
        n_simulations=n_simulations,
        config=config,
    )
    post_warmup = result.data[result.data["time"] >= min(warmup, max(0, n_steps - 1))]
    rates = post_warmup.groupby("simulation")["explosion"].mean()
    interval = tuple(float(value) for value in np.quantile(rates, [0.025, 0.975]))
    downstream_cols = [
        col
        for col in (
            "dust_accumulation",
            "dust_concentration",
            "airflow",
            "dryer_temp",
            "static_charge",
            "ignition_risk",
            "hazard_index",
        )
        if col in post_warmup.columns
    ]
    downstream = post_warmup.groupby("simulation")[downstream_cols].mean().mean()
    return InterventionEstimate(
        dict(intervention),
        float(rates.mean()),
        rates,
        (interval[0], interval[1]),
        downstream,
    )


def compare_to_baseline(
    intervention: Mapping[str, float],
    *,
    n_simulations: int = 30,
    n_steps: int = 500,
    seed: int = 19,
    config: SimulatorConfig | None = None,
) -> tuple[InterventionEstimate, InterventionEstimate]:
    """Use matched random seeds (Common Random Numbers) so differences come from do()."""
    baseline = estimate_effect({}, n_simulations=n_simulations, n_steps=n_steps, seed=seed, config=config)
    proposed = estimate_effect(intervention, n_simulations=n_simulations, n_steps=n_steps, seed=seed, config=config)
    return baseline, proposed


def evaluate_intervention_accuracy(
    observational_data: pd.DataFrame,
    graph_edges: set[tuple[str, str]],
    lags_by_edge: Mapping[tuple[str, str], int | tuple[int, ...]] | None = None,
    *,
    interventions: list[dict[str, float]] | None = None,
    n_simulations: int = 30,
    n_steps: int = 400,
    seed: int = 1000,
    config: SimulatorConfig | None = None,
) -> tuple[InterventionAccuracySummary, pd.DataFrame]:
    """Compare learned CausalMechanismTwin do() predictions against true simulator do() rollouts."""
    twin: CausalMechanismTwin = fit_causal_twin(observational_data, graph_edges, lags_by_edge)
    if interventions is None:
        interventions = [
            {"cleaning_frequency": 0.85},
            {"cleaning_frequency": 0.25},
            {"fan_maintenance": 0.90},
            {"fan_maintenance": 0.25},
            {"feed_rate": 0.35},
            {"feed_rate": 0.80},
            {"grounding_quality": 0.95},
            {"cleaning_frequency": 0.85, "fan_maintenance": 0.85},
            {"feed_rate": 0.35, "cleaning_frequency": 0.80},
            {"fan_maintenance": 0.85, "grounding_quality": 0.90},
            {"vibration": 0.05},
            {"temp_alarm_count": 0.0},
        ]

    true_base = estimate_effect({}, n_simulations=n_simulations, n_steps=n_steps, seed=seed, config=config)
    pred_base_rate, _, _, _ = rollout_twin_intervention(twin, {}, n_simulations=n_simulations, n_steps=n_steps, seed=seed)

    rows = []
    for idx, spec in enumerate(interventions):
        true_int = estimate_effect(spec, n_simulations=n_simulations, n_steps=n_steps, seed=seed, config=config)
        pred_rate, pred_ci, _, _ = rollout_twin_intervention(
            twin, spec, n_simulations=n_simulations, n_steps=n_steps, seed=seed
        )
        true_ate = true_int.outcome_rate - true_base.outcome_rate
        pred_ate = pred_rate - pred_base_rate
        true_red = -true_ate
        pred_red = -pred_ate

        is_trap = set(spec.keys()).issubset({"vibration", "temp_alarm_count"})
        if is_trap or abs(true_ate) < 0.005:
            dir_match = abs(pred_ate) < 0.015 if is_trap else (np.sign(pred_ate) == np.sign(true_ate) or abs(pred_ate) < 0.01)
        else:
            dir_match = bool(np.sign(pred_ate) == np.sign(true_ate))

        # Check coverage against +/- 2*SE uncertainty or Monte Carlo rollout quantile interval
        covered = bool(pred_ci[0] <= true_int.outcome_rate <= pred_ci[1])
        kind = "trap" if is_trap else ("pairwise" if len(spec) >= 2 else "single")
        rows.append({
            "intervention": ", ".join(f"{k}={v:.2f}" for k, v in spec.items()),
            "kind": kind,
            "true_baseline_rate": true_base.outcome_rate,
            "pred_baseline_rate": pred_base_rate,
            "true_intervened_rate": true_int.outcome_rate,
            "pred_intervened_rate": pred_rate,
            "true_ci_low": true_int.confidence_interval[0],
            "true_ci_high": true_int.confidence_interval[1],
            "pred_ci_low": pred_ci[0],
            "pred_ci_high": pred_ci[1],
            "true_risk_reduction": true_red,
            "pred_risk_reduction": pred_red,
            "abs_rate_error": abs(pred_rate - true_int.outcome_rate),
            "abs_reduction_error": abs(pred_red - true_red),
            "direction_match": bool(dir_match),
            "ci_covered": covered,
        })

    df = pd.DataFrame(rows)
    single_df = df[df["kind"] == "single"]
    pair_df = df[df["kind"] == "pairwise"]
    trap_df = df[df["kind"] == "trap"]

    summary = InterventionAccuracySummary(
        mae=float(df["abs_rate_error"].mean()),
        rmse=float(np.sqrt(np.mean(df["abs_rate_error"] ** 2))),
        risk_reduction_mae=float(df["abs_reduction_error"].mean()),
        risk_reduction_rmse=float(np.sqrt(np.mean(df["abs_reduction_error"] ** 2))),
        direction_accuracy=float(df["direction_match"].mean()),
        ci_coverage=float(df["ci_covered"].mean()),
        n_interventions=len(df),
        single_mae=float(single_df["abs_rate_error"].mean()) if not single_df.empty else 0.0,
        pairwise_mae=float(pair_df["abs_rate_error"].mean()) if not pair_df.empty else 0.0,
        trap_max_abs_ate=float(np.max(np.abs(trap_df["true_risk_reduction"]))) if not trap_df.empty else 0.0,
    )
    return summary, df
