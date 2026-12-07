"""Reproducible, simulator-only validity benchmarks. Results are never prefilled."""

from __future__ import annotations

from dataclasses import asdict
import json
import time
import tracemalloc
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from simulator.core import SimulatorConfig, simulate_observational_data
from simulator.ground_truth import (
    CONTROLLABLES,
    CORRELATION_TRAPS,
    TRUE_EDGES,
    TRUE_EDGES_V1,
    TRUE_EDGES_WITH_LAGS,
    get_true_edges,
    get_true_lags,
)
from .baseline import fit_baseline
from .discovery import discover_graph
from .dynamics import compare_windows, rolling_discovery
from .evaluation import score_graph
from .events import event_rows
from .interventions import estimate_effect, evaluate_intervention_accuracy
from .mechanisms import fit_causal_twin, rollout_twin_intervention
from .recommender import apply_terminal_outcome_constraint, find_minimum_effective


def noise_sweep(
    noise_levels: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15),
    sample_sizes: tuple[int, ...] = (400, 800, 1500),
    *,
    seed: int = 1001,
) -> pd.DataFrame:
    """Stress discovery across observation noise levels and sample sizes."""
    rows = []
    for n_steps in sample_sizes:
        for level in noise_levels:
            cfg = SimulatorConfig(version="v2", observation_noise=level)
            noisy = simulate_observational_data(seed=seed, n_steps=n_steps, config=cfg).data
            discovered = discover_graph(noisy, bootstrap_runs=0)
            metrics = score_graph(
                discovered.edges,
                set(TRUE_EDGES),
                learned_lags=discovered.lags_by_edge,
                true_lags=TRUE_EDGES_WITH_LAGS,
            )
            rows.append({
                "version": "v2",
                "seed": seed,
                "n_steps": n_steps,
                "noise": level,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "shd": metrics.shd,
                "lag_accuracy": metrics.lag_accuracy,
                "discovered_edges": len(discovered.edges),
                "undirected_edges": len(discovered.undirected_edges),
            })
    return pd.DataFrame(rows)


def null_test(*, seed: int = 1001, n_steps: int = 800) -> dict[str, object]:
    """Run both row-permutation (temporal null) and column-permutation (full independence null).

    - Row permutation breaks all lag >= 1 dependencies while preserving lag == 0 joint
      distributions; therefore temporal validity requires lagged (tau >= 1) edges to vanish.
    - Column-wise independent permutation breaks both lagged and contemporaneous associations;
      therefore total discovered edges should vanish.
    """
    data = simulate_observational_data(seed=seed, n_steps=n_steps).data
    original = discover_graph(data, bootstrap_runs=0)
    orig_metrics = score_graph(original.edges, set(TRUE_EDGES))

    # 1. Temporal-order row permutation (preserves lag=0, destroys lag >= 1)
    row_shuffled = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    row_shuffled["time"] = np.arange(len(row_shuffled))
    row_null = discover_graph(row_shuffled, bootstrap_runs=0)
    row_metrics = score_graph(row_null.edges, set(TRUE_EDGES))

    # 2. Independent column-wise permutation (destroys both lag >= 1 and lag == 0)
    rng = np.random.default_rng(seed)
    col_shuffled = data.copy()
    for col in col_shuffled.columns:
        if col not in ("time", "simulation"):
            col_shuffled[col] = rng.permutation(col_shuffled[col].to_numpy())
    col_null = discover_graph(col_shuffled, bootstrap_runs=0)
    col_metrics = score_graph(col_null.edges, set(TRUE_EDGES))

    # Frozen v1 diagnostic comparison (reproduces original v1 failure cleanly)
    v1_data = simulate_observational_data(seed=17, n_steps=800, config=SimulatorConfig(version="v1")).data
    v1_orig = discover_graph(v1_data, tau_min=1, fdr_method="none", bootstrap_runs=0)
    v1_shuf_df = v1_data.sample(frac=1.0, random_state=17).reset_index(drop=True)
    v1_shuf_df["time"] = np.arange(len(v1_shuf_df))
    v1_shuf = discover_graph(v1_shuf_df, tau_min=1, fdr_method="none", bootstrap_runs=0)

    temporal_null_passed = len(row_null.lagged_edges) <= 1 and len(row_null.lagged_edges) < max(1, len(original.lagged_edges) // 3)
    full_null_passed = len(col_null.edges) <= 1 and len(col_null.undirected_edges) <= 1

    return {
        "method": original.method,
        "seed": seed,
        "n_steps": n_steps,
        "original_total_edges": len(original.edges),
        "original_lagged_edges": len(original.lagged_edges),
        "original_contemp_edges": len(original.contemporaneous_edges),
        "original_f1": round(orig_metrics.f1, 4),
        "row_shuffled_total_edges": len(row_null.edges),
        "row_shuffled_lagged_edges": len(row_null.lagged_edges),
        "row_shuffled_contemp_edges": len(row_null.contemporaneous_edges),
        "row_shuffled_f1": round(row_metrics.f1, 4),
        "col_shuffled_total_edges": len(col_null.edges),
        "col_shuffled_lagged_edges": len(col_null.lagged_edges),
        "col_shuffled_contemp_edges": len(col_null.contemporaneous_edges),
        "col_shuffled_undirected_edges": len(col_null.undirected_edges),
        "col_shuffled_f1": round(col_metrics.f1, 4),
        "temporal_null_passed": bool(temporal_null_passed),
        "full_null_passed": bool(full_null_passed),
        "frozen_v1_reference": {
            "original_edges": len(v1_orig.edges),
            "shuffled_edges": len(v1_shuf.edges),
            "v1_true_edges_count": len(TRUE_EDGES_V1),
        },
    }


def weak_baselines(
    seeds: Iterable[int] = range(1000, 1005),
    *,
    n_steps: int = 800,
    corr_threshold: float = 0.25,
) -> pd.DataFrame:
    """Compare PCMCI+ against random, Pearson correlation, lag-1 correlation, and RF importance."""
    truth = set(TRUE_EDGES)
    rows = []
    for seed in seeds:
        data = simulate_observational_data(seed=seed, n_steps=n_steps).data
        numeric = data.select_dtypes("number").drop(columns=["time", "simulation", "hazard_index"], errors="ignore")
        cols = [c for c in numeric.columns if numeric[c].nunique(dropna=True) >= 2]
        numeric = numeric[cols]

        # 1. PCMCI+
        pcmci_res = discover_graph(data, bootstrap_runs=0)
        pcmci_m = score_graph(pcmci_res.edges, truth)
        rows.append({
            "seed": seed,
            "method": "PCMCI+ (ParCorr, BH-FDR)",
            "precision": pcmci_m.precision,
            "recall": pcmci_m.recall,
            "f1": pcmci_m.f1,
            "shd": pcmci_m.shd,
            "edge_count": len(pcmci_res.edges),
            "trap_edges_to_outcome": sum(1 for t in CORRELATION_TRAPS if (t, "explosion") in pcmci_res.edges),
        })

        # 2. Random directed graph with matched expected density (~19 edges out of N*(N-1))
        rng = np.random.default_rng(seed + 50_000)
        all_pairs = [(u, v) for u in cols for v in cols if u != v]
        sample_idx = rng.choice(len(all_pairs), size=min(len(truth), len(all_pairs)), replace=False)
        rand_edges = {all_pairs[int(i)] for i in sample_idx}
        rand_m = score_graph(rand_edges, truth)
        rows.append({
            "seed": seed,
            "method": "Random graph (matched density)",
            "precision": rand_m.precision,
            "recall": rand_m.recall,
            "f1": rand_m.f1,
            "shd": rand_m.shd,
            "edge_count": len(rand_edges),
            "trap_edges_to_outcome": sum(1 for t in CORRELATION_TRAPS if (t, "explosion") in rand_edges),
        })

        # 3. Lag-1 cross-correlation graph
        lagged = numeric.shift(1).add_suffix("_lag1")
        joined = pd.concat([lagged, numeric], axis=1).iloc[1:]
        lag1_edges: set[tuple[str, str]] = set()
        for src in cols:
            for dst in cols:
                if src == dst:
                    continue
                corr = abs(joined[f"{src}_lag1"].corr(joined[dst]))
                if pd.notna(corr) and corr >= corr_threshold:
                    lag1_edges.add((src, dst))
        lag1_m = score_graph(lag1_edges, truth)
        rows.append({
            "seed": seed,
            "method": f"Lag-1 correlation (|r|>={corr_threshold})",
            "precision": lag1_m.precision,
            "recall": lag1_m.recall,
            "f1": lag1_m.f1,
            "shd": lag1_m.shd,
            "edge_count": len(lag1_edges),
            "trap_edges_to_outcome": sum(1 for t in CORRELATION_TRAPS if (t, "explosion") in lag1_edges),
        })

        # 4. Contemporaneous Pearson correlation (undirected -> both directions, naive association)
        corr_edges: set[tuple[str, str]] = set()
        corr_mat = numeric.corr().abs()
        for src in cols:
            for dst in cols:
                if src != dst and pd.notna(corr_mat.loc[src, dst]) and corr_mat.loc[src, dst] >= corr_threshold:
                    corr_edges.add((src, dst))
        corr_m = score_graph(corr_edges, truth)
        rows.append({
            "seed": seed,
            "method": f"Lag-0 Pearson correlation (|r|>={corr_threshold})",
            "precision": corr_m.precision,
            "recall": corr_m.recall,
            "f1": corr_m.f1,
            "shd": corr_m.shd,
            "edge_count": len(corr_edges),
            "trap_edges_to_outcome": sum(1 for t in CORRELATION_TRAPS if (t, "explosion") in corr_edges),
        })

        # 5. Predictive RF feature-importance baseline (top-6 important features -> explosion)
        rf_res = fit_baseline(data)
        top_feats = list(rf_res.feature_importance.head(6).index)
        rf_edges = {(feat, "explosion") for feat in top_feats if feat in cols}
        rf_m = score_graph(rf_edges, truth)
        rows.append({
            "seed": seed,
            "method": "Predictive RF importance (top-6 -> explosion)",
            "precision": rf_m.precision,
            "recall": rf_m.recall,
            "f1": rf_m.f1,
            "shd": rf_m.shd,
            "edge_count": len(rf_edges),
            "trap_edges_to_outcome": sum(1 for t in CORRELATION_TRAPS if (t, "explosion") in rf_edges),
        })

    return pd.DataFrame(rows)


def seed_spread(
    seeds: Iterable[int] = range(1000, 1020),
    *,
    n_steps: int = 800,
    split: str = "held_out_eval",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate discovery stability across 20 independent simulated histories."""
    rows = []
    for seed in seeds:
        data = simulate_observational_data(seed=seed, n_steps=n_steps).data
        discovered = discover_graph(data, bootstrap_runs=0)
        metrics = score_graph(
            discovered.edges,
            set(TRUE_EDGES),
            learned_lags=discovered.lags_by_edge,
            true_lags=TRUE_EDGES_WITH_LAGS,
        )
        rows.append({
            "split": split,
            "seed": seed,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "shd": metrics.shd,
            "lag_accuracy": metrics.lag_accuracy,
            "true_positives": metrics.true_positives,
            "false_positives": metrics.false_positives,
            "false_negatives": metrics.false_negatives,
            "undirected_count": len(discovered.undirected_edges),
        })
    df = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "split": split,
        "n_seeds": len(df),
        "n_steps": n_steps,
    }
    for metric in ("precision", "recall", "f1", "shd", "lag_accuracy"):
        vals = df[metric].dropna().to_numpy(dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        se = std / np.sqrt(len(vals)) if len(vals) > 0 else 0.0
        ci_low = float(mean - 1.96 * se)
        ci_high = float(mean + 1.96 * se)
        summary[metric] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "median": round(float(np.median(vals)), 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
        }
    return df, summary


def surprise_incident_evaluation(
    *,
    train_seed: int = 100,
    test_seed: int = 1050,
    n_train: int = 1_000,
    n_test: int = 1_000,
    onset: int = 400,
) -> dict[str, object]:
    """Evaluate detection and out-of-distribution calibration on an unseen compound incident."""
    train_data = simulate_observational_data(seed=train_seed, n_steps=n_train).data
    rf_baseline = fit_baseline(train_data)
    feature_cols = list(rf_baseline.model.feature_names_in_)

    # Compound regime shift unseen during training
    shift_cfg = SimulatorConfig(
        version="v2",
        regime_shift={
            "time": onset,
            "fan_degradation": 0.42,
            "airflow_efficiency": 0.72,
            "humidity_offset": 0.16,
            "drift_offset": 0.22,
            "hazard_threshold": 0.25,
        },
    )
    test_data = simulate_observational_data(seed=test_seed, n_steps=n_test, config=shift_cfg).data

    pre = test_data[test_data["time"] < onset]
    post = test_data[test_data["time"] >= onset]

    rf_probs_pre = rf_baseline.model.predict_proba(pre[feature_cols])[:, 1]
    rf_probs_post = rf_baseline.model.predict_proba(post[feature_cols])[:, 1]

    pre_actual = float(pre["explosion"].mean())
    post_actual = float(post["explosion"].mean())
    pre_pred = float(np.mean(rf_probs_pre))
    post_pred = float(np.mean(rf_probs_post))
    post_brier = float(brier_score_loss(post["explosion"].astype(int), rf_probs_post))

    # Overconfidence check: fraction of post-onset explosion events where RF predicted p < 0.20,
    # and fraction of high-confidence predictions (p >= 0.80 or p <= 0.10) that are wrong.
    high_conf_mask = (rf_probs_post >= 0.80) | (rf_probs_post <= 0.10)
    high_conf_err = float(
        np.mean((rf_probs_post[high_conf_mask] >= 0.5).astype(int) != post["explosion"].to_numpy(dtype=int)[high_conf_mask])
    ) if np.any(high_conf_mask) else 0.0

    # Rolling-window monitoring detection
    windows = rolling_discovery(test_data, window=250, step=150, bootstrap_runs=3)
    changes = compare_windows(windows, data=test_data, shift_z_threshold=1.0)
    pre_alerts = sum(1 for c in changes if c.window_end < onset and c.operating_shift_detected)
    post_alert_window = next((c for c in changes if c.window_end >= onset and c.operating_shift_detected), None)
    detection_delay = int(post_alert_window.window_end - onset) if post_alert_window is not None else None

    return {
        "train_seed": train_seed,
        "test_seed": test_seed,
        "onset_time": onset,
        "pre_onset_explosion_rate": round(pre_actual, 4),
        "post_onset_explosion_rate": round(post_actual, 4),
        "rf_pre_mean_predicted_prob": round(pre_pred, 4),
        "rf_post_mean_predicted_prob": round(post_pred, 4),
        "rf_post_calibration_gap": round(post_pred - post_actual, 4),
        "rf_post_brier_score": round(post_brier, 4),
        "rf_post_high_conf_fraction": round(float(np.mean(high_conf_mask)), 4),
        "rf_post_high_conf_error_rate": round(high_conf_err, 4),
        "rolling_shift_detected": post_alert_window is not None,
        "detection_delay_steps": detection_delay,
        "pre_onset_false_alerts": pre_alerts,
        "max_post_distribution_shift_z": round(max((c.distribution_shift_z for c in changes if c.window_end >= onset), default=0.0), 3),
    }


def rolling_fault_evaluation(*, seed: int = 1005, n_steps: int = 1_000, onset: int = 400) -> pd.DataFrame:
    """Test rolling-window monitoring across 4 fault scenarios plus a clean stationary baseline."""
    scenarios = [
        ("clean_baseline", None, None),
        (
            "fan_degradation_failure",
            event_rows([{"time": t, "event_type": "equipment_failure"} for t in range(onset, n_steps)]).to_dict("records"),
            None,
        ),
        (
            "skipped_cleaning",
            event_rows([{"time": t, "event_type": "cleaning_skipped"} for t in range(onset, n_steps)]).to_dict("records"),
            None,
        ),
        (
            "feed_rate_surge",
            event_rows([{"time": t, "event_type": "production_surge"} for t in range(onset, n_steps)]).to_dict("records"),
            None,
        ),
        (
            "sensor_drift",
            None,
            SimulatorConfig(version="v2", regime_shift={"time": onset, "drift_offset": 0.20}),
        ),
    ]
    rows = []
    for name, evs, cfg in scenarios:
        data = simulate_observational_data(seed=seed, n_steps=n_steps, events=evs, config=cfg).data
        windows = rolling_discovery(data, window=250, step=150, bootstrap_runs=3)
        changes = compare_windows(windows, data=data, shift_z_threshold=1.0)
        false_alerts = sum(1 for c in changes if (name == "clean_baseline" or c.window_end < onset) and c.operating_shift_detected)
        first_post = next((c for c in changes if name != "clean_baseline" and c.window_end >= onset and c.operating_shift_detected), None)
        rows.append({
            "scenario": name,
            "seed": seed,
            "onset_time": onset if name != "clean_baseline" else None,
            "n_windows": len(windows),
            "detected": first_post is not None if name != "clean_baseline" else False,
            "detection_delay_steps": (first_post.window_end - onset) if first_post is not None else None,
            "false_alerts": false_alerts,
            "max_distribution_shift_z": round(max((c.distribution_shift_z for c in changes), default=0.0), 3),
            "max_jaccard_distance": round(max((c.jaccard_distance for c in changes), default=0.0), 3),
        })
    return pd.DataFrame(rows)


def intervention_and_optimizer_benchmark(*, train_seed: int = 100, eval_seed: int = 1000) -> dict[str, object]:
    """Run Workstream D (learned twin vs simulator do()) and Workstream E (optimizer)."""
    obs = simulate_observational_data(seed=train_seed, n_steps=1200).data
    discovered = discover_graph(obs, bootstrap_runs=0)

    # 1. Strict discovered directed edges only
    strict_summary, strict_df = evaluate_intervention_accuracy(
        obs,
        discovered.edges,
        discovered.lags_by_edge,
        n_simulations=30,
        n_steps=400,
        seed=eval_seed,
    )

    # 2. Discovered + explicit terminal-outcome sink domain constraint (audit trail kept separate)
    oriented_edges, oriented_lags, _ = apply_terminal_outcome_constraint(discovered, outcome="explosion")
    sink_summary, sink_df = evaluate_intervention_accuracy(
        obs,
        oriented_edges,
        oriented_lags,
        n_simulations=30,
        n_steps=400,
        seed=eval_seed,
    )

    # 3. Declared simulator ground-truth graph
    truth_summary, truth_df = evaluate_intervention_accuracy(
        obs,
        set(TRUE_EDGES),
        TRUE_EDGES_WITH_LAGS,
        n_simulations=30,
        n_steps=400,
        seed=eval_seed,
    )

    feasible_res = find_minimum_effective(CONTROLLABLES, target_rate=0.04, n_simulations=20, n_steps=350, seed=eval_seed)
    strict_res = find_minimum_effective(
        ("grounding_quality",),
        target_rate=0.001,
        n_simulations=20,
        n_steps=350,
        seed=eval_seed,
        bounds={"grounding_quality": (0.60, 0.70)},
    )
    pair_res = find_minimum_effective(
        ("cleaning_frequency", "fan_maintenance"),
        target_rate=0.005,
        n_simulations=20,
        n_steps=350,
        seed=eval_seed,
        bounds={"cleaning_frequency": (0.10, 0.78), "fan_maintenance": (0.10, 0.85)},
    )
    trap_base = estimate_effect({}, n_simulations=20, n_steps=350, seed=eval_seed)
    trap_vib = estimate_effect({"vibration": 0.0}, n_simulations=20, n_steps=350, seed=eval_seed)
    trap_alarm = estimate_effect({"temp_alarm_count": 0.0}, n_simulations=20, n_steps=350, seed=eval_seed)

    combined_df = pd.concat(
        [
            strict_df.assign(graph_source="discovered_strict"),
            sink_df.assign(graph_source="discovered_outcome_sink"),
            truth_df.assign(graph_source="declared_truth"),
        ],
        ignore_index=True,
    )

    return {
        "intervention_summary": {
            "discovered_strict": asdict(strict_summary),
            "discovered_outcome_sink": asdict(sink_summary),
            "declared_truth": asdict(truth_summary),
        },
        "per_intervention_df": combined_df,
        "optimizer": {
            "feasible_target_0_04": {
                "baseline_rate": round(feasible_res.baseline_rate, 4),
                "target_rate": feasible_res.target_rate,
                "evaluated_count": feasible_res.evaluated_count,
                "candidate_ordering": feasible_res.candidate_ordering,
                "selected_twin_rank": feasible_res.selected_twin_rank,
                "selection_rationale": feasible_res.selection_rationale,
                "domain_oriented_edges": [list(edge) for edge in feasible_res.domain_oriented_edges],
                "orientation_conflicts": list(feasible_res.orientation_conflicts),
                "calibration": asdict(feasible_res.calibration) if feasible_res.calibration else None,
                "recommendation": asdict(feasible_res.recommendation) if feasible_res.recommendation else None,
                "message": feasible_res.message,
            },
            "infeasible_bounded_target_0_001": {
                "baseline_rate": round(strict_res.baseline_rate, 4),
                "target_rate": strict_res.target_rate,
                "evaluated_count": strict_res.evaluated_count,
                "candidate_ordering": strict_res.candidate_ordering,
                "selected_twin_rank": strict_res.selected_twin_rank,
                "selection_rationale": strict_res.selection_rationale,
                "calibration": asdict(strict_res.calibration) if strict_res.calibration else None,
                "recommendation": asdict(strict_res.recommendation) if strict_res.recommendation else None,
                "message": strict_res.message,
            },
            "bounded_pairwise_target_0_005": {
                "baseline_rate": round(pair_res.baseline_rate, 4),
                "target_rate": pair_res.target_rate,
                "evaluated_count": pair_res.evaluated_count,
                "candidate_ordering": pair_res.candidate_ordering,
                "selected_twin_rank": pair_res.selected_twin_rank,
                "selection_rationale": pair_res.selection_rationale,
                "domain_oriented_edges": [list(edge) for edge in pair_res.domain_oriented_edges],
                "orientation_conflicts": list(pair_res.orientation_conflicts),
                "calibration": asdict(pair_res.calibration) if pair_res.calibration else None,
                "recommendation": asdict(pair_res.recommendation) if pair_res.recommendation else None,
                "message": pair_res.message,
            },
            "correlation_trap_checks": {
                "baseline_rate": round(trap_base.outcome_rate, 4),
                "do_vibration_0_rate": round(trap_vib.outcome_rate, 4),
                "do_temp_alarm_0_rate": round(trap_alarm.outcome_rate, 4),
            },
        },
    }


def _orient_outcome_sink(discovered) -> tuple[set[tuple[str, str]], dict[tuple[str, str], tuple[int, ...]]]:
    edges, lags, _ = apply_terminal_outcome_constraint(discovered, outcome="explosion")
    return edges, lags


def v2_vs_v3_comparison(
    eval_seeds: Iterable[int] = range(2000, 2020),
    *,
    n_steps: int = 800,
    train_seed: int = 100,
    eval_seed: int = 2000,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Controlled comparison of frozen V2 vs Wave 1 V3 on held-out seeds 2000-2019."""
    seed_list = list(eval_seeds)
    per_seed_rows = []
    summary_by_version: dict[str, object] = {}

    for version in ("v2", "v3"):
        cfg = SimulatorConfig(version=version)
        truth = set(get_true_edges(version))
        true_lags = get_true_lags(version)

        # 1. Held-out 20-seed discovery runtime (uninstrumented) + single-run peak memory
        t0 = time.perf_counter()
        version_rows = []
        for s in seed_list:
            df = simulate_observational_data(seed=s, n_steps=n_steps, config=cfg).data
            disc = discover_graph(df, bootstrap_runs=0)
            m = score_graph(disc.edges, truth, learned_lags=disc.lags_by_edge, true_lags=true_lags)
            row = {
                "version": version,
                "seed": s,
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "shd": m.shd,
                "lag_accuracy": m.lag_accuracy,
                "discovered_edges": len(disc.edges),
                "undirected_edges": len(disc.undirected_edges),
            }
            version_rows.append(row)
            per_seed_rows.append(row)
        discovery_20seed_sec = time.perf_counter() - t0

        tracemalloc.start()
        _mem_df = simulate_observational_data(seed=eval_seed, n_steps=n_steps, config=cfg).data
        _ = discover_graph(_mem_df, bootstrap_runs=0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 2. Bootstrap edge stability on seed eval_seed (10 moving-block resamples)
        boot_df = simulate_observational_data(seed=eval_seed, n_steps=n_steps, config=cfg).data
        boot_disc = discover_graph(boot_df, bootstrap_runs=10, seed=eval_seed)
        mean_stability = float(np.mean(list(boot_disc.stability.values()))) if boot_disc.stability else 0.0

        # 3. Learned twin do() intervention accuracy (sink-oriented & declared truth)
        obs_train = simulate_observational_data(seed=train_seed, n_steps=1200, config=cfg).data
        disc_train = discover_graph(obs_train, bootstrap_runs=0)
        sink_edges, sink_lags = _orient_outcome_sink(disc_train)
        t_int0 = time.perf_counter()
        sink_sum, _ = evaluate_intervention_accuracy(
            obs_train, sink_edges, sink_lags, n_simulations=25, n_steps=350, seed=eval_seed, config=cfg
        )
        truth_sum, _ = evaluate_intervention_accuracy(
            obs_train, truth, true_lags, n_simulations=25, n_steps=350, seed=eval_seed, config=cfg
        )
        intervention_eval_sec = time.perf_counter() - t_int0

        # 4. Data quality stress: missingness + drift, high noise, unseen operating shift
        dq_cfg = SimulatorConfig(version=version, missing_rate=0.05, drift_rate=0.002)
        dq_df = simulate_observational_data(seed=eval_seed + 1, n_steps=n_steps, config=dq_cfg).data
        dq_disc = discover_graph(dq_df, bootstrap_runs=0)
        dq_m = score_graph(dq_disc.edges, truth, learned_lags=dq_disc.lags_by_edge, true_lags=true_lags)

        noise_cfg = SimulatorConfig(version=version, observation_noise=0.10)
        noise_df = simulate_observational_data(seed=eval_seed + 1, n_steps=n_steps, config=noise_cfg).data
        noise_disc = discover_graph(noise_df, bootstrap_runs=0)
        noise_m = score_graph(noise_disc.edges, truth, learned_lags=noise_disc.lags_by_edge, true_lags=true_lags)

        # Unseen operating shift at t=400
        shift_params: dict[str, float] = {
            "time": 400,
            "fan_degradation": 0.42,
            "airflow_efficiency": 0.72,
            "humidity_offset": 0.16,
            "drift_offset": 0.22,
            "hazard_threshold": 0.25,
        }
        if version == "v3":
            shift_params.update({"moisture_offset": -3.0, "size_log_offset": -0.5})
        shift_cfg = SimulatorConfig(version=version, regime_shift=shift_params)
        rf_train = fit_baseline(obs_train)
        rf_cols = list(rf_train.model.feature_names_in_)
        shift_test = simulate_observational_data(seed=eval_seed + 50, n_steps=1000, config=shift_cfg).data
        post = shift_test[shift_test["time"] >= 400]
        rf_probs = rf_train.model.predict_proba(post[rf_cols])[:, 1]
        ood_brier = float(brier_score_loss(post["explosion"].astype(int), rf_probs))
        ood_cal_gap = float(np.mean(rf_probs) - post["explosion"].mean())
        windows = rolling_discovery(shift_test, window=250, step=150, bootstrap_runs=3)
        changes = compare_windows(windows, data=shift_test, shift_z_threshold=1.0)
        first_post = next((c for c in changes if c.window_end >= 400 and c.operating_shift_detected), None)

        vdf = pd.DataFrame(version_rows)
        summary_by_version[version] = {
            "n_seeds": len(vdf),
            "seed_range": f"{seed_list[0]}-{seed_list[-1]}",
            "n_true_edges": len(truth),
            "precision_mean": round(float(vdf["precision"].mean()), 4),
            "precision_std": round(float(vdf["precision"].std(ddof=1)), 4),
            "recall_mean": round(float(vdf["recall"].mean()), 4),
            "recall_std": round(float(vdf["recall"].std(ddof=1)), 4),
            "f1_mean": round(float(vdf["f1"].mean()), 4),
            "f1_std": round(float(vdf["f1"].std(ddof=1)), 4),
            "shd_mean": round(float(vdf["shd"].mean()), 4),
            "lag_accuracy_mean": round(float(vdf["lag_accuracy"].mean()), 4),
            "bootstrap_mean_stability": round(mean_stability, 4),
            "twin_sink_mae": round(sink_sum.mae, 4),
            "twin_sink_rmse": round(sink_sum.rmse, 4),
            "twin_sink_traj_containment": round(sink_sum.trajectory_interval_containment, 4),
            "twin_sink_direction_acc": round(sink_sum.direction_accuracy, 4),
            "twin_truth_mae": round(truth_sum.mae, 4),
            "twin_truth_rmse": round(truth_sum.rmse, 4),
            "twin_truth_traj_containment": round(truth_sum.trajectory_interval_containment, 4),
            "missing_and_drift_f1": round(dq_m.f1, 4),
            "missing_and_drift_shd": dq_m.shd,
            "high_noise_0_10_f1": round(noise_m.f1, 4),
            "high_noise_0_10_shd": noise_m.shd,
            "unseen_shift_rf_brier": round(ood_brier, 4),
            "unseen_shift_rf_cal_gap": round(ood_cal_gap, 4),
            "unseen_shift_detected": first_post is not None,
            "unseen_shift_delay_steps": int(first_post.window_end - 400) if first_post else None,
            "discovery_20seed_runtime_sec": round(discovery_20seed_sec, 2),
            "discovery_peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
            "intervention_eval_runtime_sec": round(intervention_eval_sec, 2),
        }

    return pd.DataFrame(per_seed_rows), summary_by_version


def v3_ablation_study(
    eval_seeds: Iterable[int] = range(2000, 2005),
    *,
    n_steps: int = 800,
    train_seed: int = 100,
    eval_seed: int = 2000,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare full V3 against ablations removing each Wave 1 variable from observation."""
    cfg = SimulatorConfig(version="v3")
    full_edges = set(get_true_edges("v3"))
    full_lags = get_true_lags("v3")
    seed_list = list(eval_seeds)

    ablations = [
        ("v3_full", ()),
        ("v3_without_raw_material_moisture", ("raw_material_moisture",)),
        ("v3_without_particle_size_median", ("particle_size_median",)),
        ("v3_without_dust_concentration", ("dust_concentration",)),
    ]

    # Precompute true V3 simulator do() outcomes once for consistent ablation comparison
    test_interventions = [
        {"cleaning_frequency": 0.85},
        {"cleaning_frequency": 0.25},
        {"fan_maintenance": 0.90},
        {"fan_maintenance": 0.25},
        {"feed_rate": 0.35},
        {"feed_rate": 0.80},
        {"grounding_quality": 0.95},
        {"cleaning_frequency": 0.85, "fan_maintenance": 0.85},
        {"feed_rate": 0.35, "cleaning_frequency": 0.80},
        {"vibration": 0.05},
    ]
    true_base = estimate_effect({}, n_simulations=25, n_steps=350, seed=eval_seed, config=cfg)
    true_targets = {
        idx: estimate_effect(spec, n_simulations=25, n_steps=350, seed=eval_seed, config=cfg)
        for idx, spec in enumerate(test_interventions)
    }

    obs_train_full = simulate_observational_data(seed=train_seed, n_steps=1200, config=cfg).data
    obs_eval_full = simulate_observational_data(seed=eval_seed, n_steps=n_steps, config=cfg).data

    rows = []
    summary: dict[str, object] = {}

    for label, dropped in ablations:
        sub_truth = {e for e in full_edges if e[0] not in dropped and e[1] not in dropped}
        sub_lags = {e: lag for e, lag in full_lags.items() if e in sub_truth}

        seed_f1s, seed_shds = [], []
        for s in seed_list:
            df = simulate_observational_data(seed=s, n_steps=n_steps, config=cfg).data.drop(columns=list(dropped), errors="ignore")
            disc = discover_graph(df, bootstrap_runs=0)
            m = score_graph(disc.edges, sub_truth, learned_lags=disc.lags_by_edge, true_lags=sub_lags)
            seed_f1s.append(m.f1)
            seed_shds.append(m.shd)
            rows.append({
                "ablation": label,
                "dropped": ",".join(dropped) or "none",
                "seed": s,
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "shd": m.shd,
                "lag_accuracy": m.lag_accuracy,
            })

        # Fit twin on the ablated observable training data using observable subgraph truth
        train_sub = obs_train_full.drop(columns=list(dropped), errors="ignore")
        twin = fit_causal_twin(train_sub, sub_truth, sub_lags)
        pred_base, _, _, _ = rollout_twin_intervention(twin, {}, n_simulations=25, n_steps=350, seed=eval_seed)

        abs_errs = []
        red_errs = []
        dir_matches = []
        in_traj_interval = []
        for idx, spec in enumerate(test_interventions):
            pred_rate, pred_ci, _, _ = rollout_twin_intervention(twin, spec, n_simulations=25, n_steps=350, seed=eval_seed)
            true_int = true_targets[idx]
            abs_errs.append(abs(pred_rate - true_int.outcome_rate))
            true_red = true_base.outcome_rate - true_int.outcome_rate
            pred_red = pred_base - pred_rate
            red_errs.append(abs(pred_red - true_red))
            if set(spec.keys()).issubset({"vibration", "temp_alarm_count"}):
                dir_matches.append(abs(pred_red) < 0.015)
            else:
                dir_matches.append(np.sign(pred_red) == np.sign(true_red))
            in_traj_interval.append(bool(pred_ci[0] <= true_int.outcome_rate <= pred_ci[1]))

        # Observational explosion Brier score on held-out eval data using RF with/without ablated vars
        eval_sub = obs_eval_full.drop(columns=list(dropped), errors="ignore")
        rf_sub = fit_baseline(train_sub)
        rf_cols = list(rf_sub.model.feature_names_in_)
        probs_eval = rf_sub.model.predict_proba(eval_sub[rf_cols])[:, 1]
        obs_brier = float(brier_score_loss(eval_sub["explosion"].astype(int), probs_eval))

        summary[label] = {
            "dropped_variables": list(dropped),
            "observable_truth_edges": len(sub_truth),
            "mean_f1": round(float(np.mean(seed_f1s)), 4),
            "mean_shd": round(float(np.mean(seed_shds)), 4),
            "twin_do_mae": round(float(np.mean(abs_errs)), 4),
            "twin_do_rmse": round(float(np.sqrt(np.mean(np.square(abs_errs)))), 4),
            "twin_risk_reduction_mae": round(float(np.mean(red_errs)), 4),
            "twin_direction_accuracy": round(float(np.mean(dir_matches)), 4),
            "twin_traj_containment": round(float(np.mean(in_traj_interval)), 4),
            "rf_eval_brier_score": round(obs_brier, 4),
        }

    return pd.DataFrame(rows), summary


def v3_null_test(*, seed: int = 2001, n_steps: int = 800) -> dict[str, object]:
    """Run row-permutation and column-permutation null tests on Wave 1 V3."""
    cfg = SimulatorConfig(version="v3")
    truth = set(get_true_edges("v3"))
    data = simulate_observational_data(seed=seed, n_steps=n_steps, config=cfg).data
    original = discover_graph(data, bootstrap_runs=0)
    orig_m = score_graph(original.edges, truth)

    row_shuf = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    row_shuf["time"] = np.arange(len(row_shuf))
    row_null = discover_graph(row_shuf, bootstrap_runs=0)

    rng = np.random.default_rng(seed)
    col_shuf = data.copy()
    for col in col_shuf.columns:
        if col not in ("time", "simulation"):
            col_shuf[col] = rng.permutation(col_shuf[col].to_numpy())
    col_null = discover_graph(col_shuf, bootstrap_runs=0)

    temporal_null_passed = len(row_null.lagged_edges) <= 1 and len(row_null.lagged_edges) < max(1, len(original.lagged_edges) // 3)
    full_null_passed = len(col_null.edges) <= 1 and len(col_null.undirected_edges) <= 1

    return {
        "version": "v3",
        "method": original.method,
        "seed": seed,
        "n_steps": n_steps,
        "original_total_edges": len(original.edges),
        "original_lagged_edges": len(original.lagged_edges),
        "original_contemp_edges": len(original.contemporaneous_edges),
        "original_f1": round(orig_m.f1, 4),
        "row_shuffled_total_edges": len(row_null.edges),
        "row_shuffled_lagged_edges": len(row_null.lagged_edges),
        "row_shuffled_contemp_edges": len(row_null.contemporaneous_edges),
        "col_shuffled_total_edges": len(col_null.edges),
        "col_shuffled_undirected_edges": len(col_null.undirected_edges),
        "temporal_null_passed": bool(temporal_null_passed),
        "full_null_passed": bool(full_null_passed),
    }
