"""Engine facade for simulator-verified do() estimates and learned-twin verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from simulator.core import SimulatorConfig, simulate_intervention
from .mechanisms import CausalMechanismTwin, fit_causal_twin, rollout_twin_intervention


@dataclass
class InterventionEstimate:
    intervention: Mapping[str, float]
    outcome_rate: float
    samples: pd.Series
    # Empirical 2.5th-97.5th percentile across simulated trajectories (kept as
    # `confidence_interval` for backward API compatibility).
    confidence_interval: tuple[float, float]
    downstream_means: pd.Series
    evaluation_seeds: tuple[int, ...] = ()

    @property
    def mean_standard_error(self) -> float | None:
        """Monte Carlo standard error across rollouts, or None when fewer than 2 samples exist."""
        n = len(self.samples)
        if n <= 1:
            return None
        return float(self.samples.std(ddof=1) / np.sqrt(n))

    @property
    def mean_effect_interval(self) -> tuple[float, float] | None:
        """Approximate 95% Monte Carlo interval for the expected outcome rate (mean +/- 1.96*SE)."""
        se = self.mean_standard_error
        if se is None:
            return None
        return (
            float(max(0.0, self.outcome_rate - 1.96 * se)),
            float(min(1.0, self.outcome_rate + 1.96 * se)),
        )


@dataclass(frozen=True)
class InterventionAccuracySummary:
    mae: float
    rmse: float
    risk_reduction_mae: float
    risk_reduction_rmse: float
    direction_accuracy: float
    trajectory_interval_containment: float
    n_interventions: int
    single_mae: float
    pairwise_mae: float
    trap_max_abs_ate: float

    @property
    def ci_coverage(self) -> float:
        """Backward-compatible alias for trajectory_interval_containment (NOT statistical CI coverage)."""
        return self.trajectory_interval_containment


def estimate_effect(
    intervention: Mapping[str, float],
    *,
    n_simulations: int = 30,
    n_steps: int = 500,
    seed: int = 19,
    warmup: int = 50,
    config: SimulatorConfig | None = None,
) -> InterventionEstimate:
    """Estimate a simulator-verified do-style mean rate and 95% trajectory quantile interval.

    ``confidence_interval`` stores the empirical 2.5th-97.5th percentile across
    simulated trajectories (trajectory variation), while ``mean_standard_error``
    quantifies Monte Carlo uncertainty of the estimated mean rate.
    """
    result = simulate_intervention(
        intervention,
        seed=seed,
        n_steps=n_steps,
        n_simulations=n_simulations,
        config=config,
    )
    post_warmup = result.data[result.data["time"] >= min(warmup, max(0, n_steps - 1))]
    rates = post_warmup.groupby("simulation")["explosion"].mean().reindex(range(n_simulations))
    seed_sequence = tuple(int(seed) + run for run in range(n_simulations))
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
        evaluation_seeds=seed_sequence,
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

        # Empirical trajectory quantile containment: checks whether simulator mean falls
        # inside the predicted 2.5th-97.5th rollout trajectory interval (not CI coverage).
        in_traj_interval = bool(pred_ci[0] <= true_int.outcome_rate <= pred_ci[1])
        kind = "trap" if is_trap else ("pairwise" if len(spec) >= 2 else "single")
        rows.append({
            "intervention": ", ".join(f"{k}={v:.2f}" for k, v in spec.items()),
            "kind": kind,
            "true_baseline_rate": true_base.outcome_rate,
            "pred_baseline_rate": pred_base_rate,
            "true_intervened_rate": true_int.outcome_rate,
            "true_mean_se": true_int.mean_standard_error,
            "pred_intervened_rate": pred_rate,
            "true_traj_low": true_int.confidence_interval[0],
            "true_traj_high": true_int.confidence_interval[1],
            "pred_traj_low": pred_ci[0],
            "pred_traj_high": pred_ci[1],
            "true_risk_reduction": true_red,
            "pred_risk_reduction": pred_red,
            "abs_rate_error": abs(pred_rate - true_int.outcome_rate),
            "abs_reduction_error": abs(pred_red - true_red),
            "direction_match": bool(dir_match),
            "in_predicted_trajectory_interval": in_traj_interval,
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
        trajectory_interval_containment=float(df["in_predicted_trajectory_interval"].mean()),
        n_interventions=len(df),
        single_mae=float(single_df["abs_rate_error"].mean()) if not single_df.empty else 0.0,
        pairwise_mae=float(pair_df["abs_rate_error"].mean()) if not pair_df.empty else 0.0,
        trap_max_abs_ate=float(np.max(np.abs(trap_df["true_risk_reduction"]))) if not trap_df.empty else 0.0,
    )
    return summary, df


@dataclass
class PairedInterventionComparison:
    """Paired common-random-numbers comparison between baseline and proposed do() runs."""

    baseline_rate: float
    intervened_rate: float
    baseline_mean_se: float | None
    intervened_mean_se: float | None
    paired_differences: tuple[float, ...]
    mean_risk_reduction: float
    mean_reduction_se: float | None
    mean_reduction_ci: tuple[float, float] | None
    paired: bool
    uncertainty_method: str
    n_evaluation_seeds: int
    evaluation_seeds: tuple[int, ...]
    baseline_seeds: tuple[int, ...] = ()
    proposed_seeds: tuple[int, ...] = ()
    pairing_note: str | None = None


def _resolve_estimate_seeds(
    estimate: InterventionEstimate,
    explicit_seeds: Iterable[int] | None,
    label: str,
) -> tuple[int, ...]:
    """Validate sample-to-seed identity and ordering for an InterventionEstimate."""
    n_samples = len(estimate.samples)
    attr_seeds = tuple(int(s) for s in estimate.evaluation_seeds)
    if attr_seeds and len(attr_seeds) != n_samples:
        raise ValueError(
            f"Inconsistent seed metadata for {label}: "
            f"{len(attr_seeds)} evaluation_seeds recorded for {n_samples} samples."
        )
    if explicit_seeds is not None:
        arg_seeds = tuple(int(s) for s in explicit_seeds)
        if len(arg_seeds) != n_samples:
            raise ValueError(
                f"Inconsistent seed metadata for {label}: "
                f"{len(arg_seeds)} explicit seeds provided for {n_samples} samples."
            )
        if attr_seeds and arg_seeds != attr_seeds:
            raise ValueError(
                f"Inconsistent seed metadata for {label}: "
                f"explicit seeds {arg_seeds} conflict with estimate seeds {attr_seeds}."
            )
        return arg_seeds
    return attr_seeds


def compare_paired_interventions(
    baseline: InterventionEstimate,
    proposed: InterventionEstimate,
    *,
    paired: bool = True,
    evaluation_seeds: Iterable[int] | None = None,
    baseline_seeds: Iterable[int] | None = None,
    proposed_seeds: Iterable[int] | None = None,
    confidence_level: float = 0.95,
) -> PairedInterventionComparison:
    """Compute mean risk reduction (baseline - proposed) and its Student-t confidence interval.

    Pairing is permitted ONLY when both estimates carry validated sample-to-seed identities
    whose ordered seed sequences match identically. Equal sample counts alone never trigger
    pairing. When pairing cannot be verified (missing seeds, different seed values, different
    seed orderings, or ``paired=False``), falls back explicitly to an unpaired Welch
    t-interval when both groups have >= 2 samples. Returns ``None`` for SE and CI when fewer
    than 2 samples are available rather than fabricating zero-width intervals.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    b_arr = np.asarray(baseline.samples, dtype=float)
    p_arr = np.asarray(proposed.samples, dtype=float)
    b_seeds = _resolve_estimate_seeds(baseline, baseline_seeds, "baseline")
    p_seeds = _resolve_estimate_seeds(proposed, proposed_seeds, "proposed")

    if evaluation_seeds is not None:
        caller_seeds = tuple(int(s) for s in evaluation_seeds)
        if b_seeds and caller_seeds != b_seeds:
            raise ValueError(
                "Inconsistent seed metadata: evaluation_seeds conflicts with baseline seed sequence."
            )
        if p_seeds and caller_seeds != p_seeds:
            raise ValueError(
                "Inconsistent seed metadata: evaluation_seeds conflicts with proposed seed sequence."
            )
        if not caller_seeds and (b_seeds or p_seeds):
            raise ValueError(
                "Inconsistent seed metadata: empty evaluation_seeds conflicts with recorded estimate seeds."
            )

    seeds_verified = bool(len(b_seeds) > 0 and len(p_seeds) > 0 and b_seeds == p_seeds)
    if not paired:
        pairing_note = "Pairing disabled by caller; using unpaired Welch interval."
    elif len(b_seeds) == 0 or len(p_seeds) == 0:
        pairing_note = "Missing per-sample seed identity on baseline or proposed estimate; cannot pair."
    elif len(b_seeds) != len(p_seeds):
        pairing_note = "Baseline and proposed sample/seed counts differ; cannot pair."
    elif b_seeds != p_seeds:
        if sorted(b_seeds) == sorted(p_seeds):
            pairing_note = "Baseline and proposed seeds share values but differ in ordering; cannot pair."
        else:
            pairing_note = "Baseline and proposed evaluation seed sequences differ; cannot pair."
    else:
        pairing_note = None

    alpha = 1.0 - confidence_level
    can_pair = bool(paired and seeds_verified and len(b_arr) == len(p_arr))
    if can_pair and len(b_arr) >= 2:
        diffs = b_arr - p_arr
        n = len(diffs)
        mean_diff = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1))
        se = float(sd / np.sqrt(n))
        t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
        ci = (float(mean_diff - t_crit * se), float(mean_diff + t_crit * se))
        return PairedInterventionComparison(
            baseline_rate=float(baseline.outcome_rate),
            intervened_rate=float(proposed.outcome_rate),
            baseline_mean_se=baseline.mean_standard_error,
            intervened_mean_se=proposed.mean_standard_error,
            paired_differences=tuple(float(x) for x in diffs),
            mean_risk_reduction=mean_diff,
            mean_reduction_se=se,
            mean_reduction_ci=ci,
            paired=True,
            uncertainty_method="paired_crn_student_t_interval",
            n_evaluation_seeds=n,
            evaluation_seeds=b_seeds,
            baseline_seeds=b_seeds,
            proposed_seeds=p_seeds,
            pairing_note="Exact CRN seed identity and ordering verified.",
        )

    if len(b_arr) >= 2 and len(p_arr) >= 2:
        mean_diff = float(np.mean(b_arr) - np.mean(p_arr))
        var_b = float(np.var(b_arr, ddof=1)) / len(b_arr)
        var_p = float(np.var(p_arr, ddof=1)) / len(p_arr)
        se = float(np.sqrt(var_b + var_p))
        if se == 0.0:
            ci = (mean_diff, mean_diff)
        else:
            denom = (var_b**2 / (len(b_arr) - 1)) + (var_p**2 / (len(p_arr) - 1))
            df = float(((var_b + var_p) ** 2) / denom) if denom > 0.0 else float(min(len(b_arr), len(p_arr)) - 1)
            t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=max(1.0, df)))
            ci = (float(mean_diff - t_crit * se), float(mean_diff + t_crit * se))
        return PairedInterventionComparison(
            baseline_rate=float(baseline.outcome_rate),
            intervened_rate=float(proposed.outcome_rate),
            baseline_mean_se=baseline.mean_standard_error,
            intervened_mean_se=proposed.mean_standard_error,
            paired_differences=(),
            mean_risk_reduction=mean_diff,
            mean_reduction_se=se,
            mean_reduction_ci=ci,
            paired=False,
            uncertainty_method="unpaired_welch_t_interval",
            n_evaluation_seeds=min(len(b_arr), len(p_arr)),
            evaluation_seeds=(),
            baseline_seeds=b_seeds,
            proposed_seeds=p_seeds,
            pairing_note=pairing_note,
        )

    n_min = int(min(len(b_arr), len(p_arr)))
    mean_diff = float(baseline.outcome_rate - proposed.outcome_rate)
    paired_diffs = tuple(float(x) for x in (b_arr - p_arr)) if (can_pair and n_min == 1) else ()
    return PairedInterventionComparison(
        baseline_rate=float(baseline.outcome_rate),
        intervened_rate=float(proposed.outcome_rate),
        baseline_mean_se=baseline.mean_standard_error,
        intervened_mean_se=proposed.mean_standard_error,
        paired_differences=paired_diffs,
        mean_risk_reduction=mean_diff,
        mean_reduction_se=None,
        mean_reduction_ci=None,
        paired=bool(can_pair),
        uncertainty_method="insufficient_samples",
        n_evaluation_seeds=n_min,
        evaluation_seeds=b_seeds if seeds_verified else (),
        baseline_seeds=b_seeds,
        proposed_seeds=p_seeds,
        pairing_note=pairing_note or "Fewer than 2 evaluation samples; uncertainty interval is unavailable.",
    )
