"""Streamlit dashboard composed from independently testable helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from engine.baseline import fit_baseline
from engine.discovery import discover_graph
from engine.dynamics import compare_windows, rolling_discovery
from engine.evaluation import score_graph
from engine.events import event_rows
from engine.interventions import compare_paired_interventions, compare_to_baseline
from engine.mechanisms import fit_causal_twin, rollout_twin_intervention
from engine.recommender import (
    DEFAULT_CALIBRATION_MAE_THRESHOLD,
    DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD,
    apply_terminal_outcome_constraint,
    recommend,
    summarize_twin_calibration,
)
from simulator.core import SimulatorConfig, simulate_observational_data
from simulator.ground_truth import (
    CONTROLLABLES,
    CONTROL_DEFAULTS,
    CORRELATION_TRAPS,
    get_true_edges,
    get_true_lags,
)
from .causal_graph import graph_figure
from .charts import (
    baseline_comparison_chart,
    noise_sensitivity_chart,
    recommendation_chart,
    trend_chart,
    wave1_material_chart,
)

_SCENARIO_OPTIONS: dict[str, str] = {
    "v3 (Wave 1: Moisture, Particle Size, Airborne Dust)": "v3",
    "v2 (Frozen Baseline)": "v2",
    "v1 (Frozen Audit)": "v1",
}


def _load_artifacts(artifact_dir: Path = Path("artifacts")) -> dict[str, object]:
    loaded: dict[str, object] = {}
    json_names = (
        "null_test.json",
        "v3_null_test.json",
        "seed_spread_summary.json",
        "surprise_incident.json",
        "intervention_summary.json",
        "optimizer_benchmark.json",
        "v2_vs_v3_summary.json",
        "v3_ablation_summary.json",
    )
    for name in json_names:
        path = artifact_dir / name
        if path.exists():
            loaded[name] = json.loads(path.read_text())
    csv_names = (
        "noise_sweep.csv",
        "baseline_comparison.csv",
        "seed_spread.csv",
        "rolling_faults.csv",
        "intervention_accuracy.csv",
        "v2_vs_v3_comparison.csv",
        "v3_ablation.csv",
    )
    for name in csv_names:
        path = artifact_dir / name
        if path.exists():
            loaded[name] = pd.read_csv(path)
    return loaded


def render_dashboard(st) -> None:
    st.title("CausalTwin")

    select_fn = getattr(st.sidebar, "selectbox", None)
    if callable(select_fn):
        selected_label = select_fn("Scenario version", list(_SCENARIO_OPTIONS.keys()), index=0)
        version = _SCENARIO_OPTIONS[selected_label]
    else:
        version = "v3"

    st.warning(
        f"All data is simulated (`powder_handling_{version}`). This is a synthetic scenario inspired by publicly "
        "reported industrial safety factors, NOT a reconstruction or prevention claim about any real-world incident."
    )

    steps = st.sidebar.slider("History length", 500, 3_000, 1_200, step=250)
    seed = st.sidebar.number_input("Simulation seed", value=7, step=1)
    include_events = st.sidebar.checkbox("Inject demo operational events", value=True)
    demo_events = (
        event_rows([
            {"time": int(steps * 0.35), "event_type": "production_surge"},
            {"time": int(steps * 0.60), "event_type": "cleaning_skipped"},
            {"time": int(steps * 0.78), "event_type": "equipment_failure"},
        ])
        if include_events
        else pd.DataFrame(columns=["time", "event_type"])
    )

    sim_config = SimulatorConfig(version=version)
    events_payload = demo_events.to_dict("records") if not demo_events.empty else None
    sim_res = simulate_observational_data(seed=int(seed), n_steps=steps, events=events_payload, config=sim_config)
    data = sim_res.data
    true_edges = set(get_true_edges(version))
    true_lags = get_true_lags(version)
    artifacts = _load_artifacts()

    # Global validation banner based on exported artifact checks (never hardcoded)
    null_key = "v3_null_test.json" if version == "v3" and "v3_null_test.json" in artifacts else "null_test.json"
    null_art = artifacts.get(null_key)
    if isinstance(null_art, dict):
        t_pass = bool(null_art.get("temporal_null_passed"))
        f_pass = bool(null_art.get("full_null_passed"))
        if not (t_pass and f_pass):
            st.error(
                "Validation alert: One or more null-model discovery checks FAILED on exported benchmark artifacts "
                f"(temporal_null_passed={t_pass}, full_null_passed={f_pass}). Do not treat discovered edges as validated."
            )
    else:
        st.info("Run `scripts/run_benchmarks.py` and `scripts/run_wave1_benchmarks.py` to generate exported validation artifacts.")

    live, graph_tab, what_if, recommendations_tab, evidence_tab = st.tabs(
        ["Live plant", "Causal graph", "What-if", "Recommendations", "Evidence & Validation"]
    )

    with live:
        latest = data.iloc[-1]
        st.subheader("Simulated observed sensor & material readings")
        if version == "v3":
            obs_cols = st.columns(4)
            obs_cols[0].metric("Raw material moisture (sim)", f"{latest.raw_material_moisture:.2f} % w/w")
            obs_cols[1].metric("Median particle size (sim)", f"{latest.particle_size_median:.1f} um")
            obs_cols[2].metric("Airborne dust conc (sim)", f"{latest.dust_concentration:.1f} g/m^3")
            obs_cols[3].metric("Settled dust accum (sim)", f"{latest.dust_accumulation:.2f}")
            if latest.dust_concentration > 45.0 or latest.raw_material_moisture < 2.5:
                st.warning(
                    f"Simulated airborne dust condition elevated (conc={latest.dust_concentration:.1f} g/m^3, "
                    f"moisture={latest.raw_material_moisture:.2f}% w/w). Settled dust remains distinct ({latest.dust_accumulation:.2f})."
                )
        else:
            obs_cols = st.columns(2)
            obs_cols[0].metric("Settled dust accumulation (sim)", f"{latest.dust_accumulation:.2f}")
            obs_cols[1].metric("Observed incident rate (sim)", f"{data['explosion'].mean():.3f}")

        st.subheader("Simulated internal / latent state summary")
        lat_cols = st.columns(3)
        lat_cols[0].metric("Ignition risk (latent sim)", f"{latest.ignition_risk:.2f}")
        lat_cols[1].metric("Hazard index (latent sim)", f"{latest.hazard_index:.2f}", "incident" if latest.explosion else "no incident")
        lat_cols[2].metric("Simulated incident rate", f"{data['explosion'].mean():.3f}")
        st.caption("Ignition risk and hazard index are internal simulator summaries excluded from causal discovery.")

        st.plotly_chart(trend_chart(data), use_container_width=True)
        if version == "v3":
            st.plotly_chart(wave1_material_chart(data), use_container_width=True)
        st.subheader("Operational event timeline")
        st.dataframe(demo_events, use_container_width=True)
        st.caption("Events are explicit scenario inputs. Their presence does not itself establish a causal edge.")

    baseline = fit_baseline(data)
    discovered = discover_graph(data, bootstrap_runs=4, seed=int(seed))
    metrics = score_graph(
        discovered.edges,
        true_edges,
        learned_lags=discovered.lags_by_edge,
        true_lags=true_lags,
    )

    with graph_tab:
        st.info(
            f"Scenario `{version}` | Method: {discovered.method}. {discovered.note} "
            "(Bootstrap stability uses moving-block resampling to preserve temporal order.)"
        )
        st.plotly_chart(
            graph_figure(
                discovered.edges,
                discovered.stability,
                true_edges,
                undirected_edges=discovered.undirected_edges,
                lag_by_edge=discovered.lag_by_edge,
            ),
            use_container_width=True,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Edge Precision", f"{metrics.precision:.3f}")
        c2.metric("Edge Recall", f"{metrics.recall:.3f}")
        c3.metric("Edge F1", f"{metrics.f1:.3f}")
        c4.metric("Directed SHD", str(metrics.shd))
        c5.metric("Lag Accuracy", f"{metrics.lag_accuracy:.3f}" if metrics.lag_accuracy is not None else "n/a")

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Learned candidate edges (PCMCI+)")
            edge_rows = [
                {
                    "source": u,
                    "target": v,
                    "lag": discovered.lag_by_edge.get((u, v), 0),
                    "bootstrap_stability": round(discovered.stability.get((u, v), 0.0), 2),
                    "in_simulator_ground_truth": (u, v) in true_edges,
                }
                for u, v in sorted(discovered.edges)
            ]
            st.dataframe(edge_rows, use_container_width=True)
            _, _, graph_orientation_audit = apply_terminal_outcome_constraint(discovered, outcome="explosion")
            if discovered.undirected_edges:
                st.caption(f"Unoriented Markov-equivalent contemporaneous links (PCMCI+): {sorted(discovered.undirected_edges)}")
            if graph_orientation_audit.domain_oriented_edges or graph_orientation_audit.conflicts:
                st.caption(
                    "Domain-constrained terminal-outcome orientations (explicit constraint, NOT PCMCI+ discovery): "
                    f"{[(u, v) for u, v in graph_orientation_audit.domain_oriented_edges]} | "
                    f"conflicts/cycle rejections: {list(graph_orientation_audit.conflicts)}"
                )
        with col_right:
            st.subheader("Predictive baseline (association only)")
            st.caption(
                f"Random Forest feature importance reflects predictive association, NOT causation. "
                f"Correlation traps ({', '.join(CORRELATION_TRAPS)}) have zero do() effect on explosion."
            )
            st.bar_chart(baseline.feature_importance.head(10))

    with what_if:
        st.caption(
            "Changing an operator control replaces its simulated structural mechanism (`do()`). "
            "Observed material properties (raw_material_moisture, particle_size_median) and airborne dust_concentration "
            "are NOT operator controls. Matched seeds isolate causal effects."
        )
        selected = {
            "feed_rate": st.slider("Feed rate", 0.15, 0.95, CONTROL_DEFAULTS["feed_rate"]),
            "cleaning_frequency": st.slider("Cleaning frequency", 0.10, 1.00, CONTROL_DEFAULTS["cleaning_frequency"]),
            "fan_maintenance": st.slider("Fan maintenance", 0.10, 1.00, CONTROL_DEFAULTS["fan_maintenance"]),
            "grounding_quality": st.slider("Grounding quality", 0.10, 1.00, CONTROL_DEFAULTS["grounding_quality"]),
        }
        baseline_effect, proposed = compare_to_baseline(
            selected, n_simulations=20, n_steps=350, seed=int(seed), config=sim_config
        )
        twin = fit_causal_twin(data, discovered.edges, discovered.lags_by_edge)
        twin_base_rate, _, _, _ = rollout_twin_intervention(twin, {}, n_simulations=15, n_steps=350, seed=int(seed) + 500)
        twin_rate, twin_ci, _, _ = rollout_twin_intervention(twin, selected, n_simulations=15, n_steps=350, seed=int(seed) + 500)
        whatif_rate_err = abs(twin_rate - proposed.outcome_rate)
        whatif_red_err = abs((twin_base_rate - twin_rate) - paired_whatif.mean_risk_reduction)
        whatif_cal_status = (
            "within_threshold"
            if (
                whatif_rate_err <= DEFAULT_CALIBRATION_MAE_THRESHOLD
                and whatif_red_err <= DEFAULT_CALIBRATION_REDUCTION_MAE_THRESHOLD
            )
            else "calibration_insufficient"
        )

        paired_whatif = compare_paired_interventions(
            baseline_effect,
            proposed,
            paired=True,
        )
        base_se_label = (
            f"mean SE ±{baseline_effect.mean_standard_error:.3f}"
            if baseline_effect.mean_standard_error is not None
            else "mean SE unavailable (<2 samples)"
        )
        paired_se_label = (
            f"SE ±{paired_whatif.mean_reduction_se:.3f}"
            if paired_whatif.mean_reduction_se is not None
            else "SE unavailable (<2 samples)"
        )
        paired_ci_label = (
            f"[{paired_whatif.mean_reduction_ci[0]:+.4f}, {paired_whatif.mean_reduction_ci[1]:+.4f}]"
            if paired_whatif.mean_reduction_ci is not None
            else "unavailable (<2 samples)"
        )
        col_a, col_b, col_c = st.columns(3)
        col_a.metric(
            "Simulator baseline mean rate",
            f"{baseline_effect.outcome_rate:.3f}",
            f"{base_se_label} (n={len(baseline_effect.samples)})",
        )
        col_b.metric(
            "Simulator do() mean rate",
            f"{proposed.outcome_rate:.3f}",
            f"paired diff {paired_whatif.mean_risk_reduction:+.3f} ({paired_se_label})",
        )
        col_c.metric(
            "Learned causal twin mean rate",
            f"{twin_rate:.3f}",
            f"95% twin traj quantile [{twin_ci[0]:.3f}, {twin_ci[1]:.3f}] (excludes graph/fit uncertainty)",
        )
        st.caption(
            f"Paired comparison 95% CI for mean risk reduction: {paired_ci_label} "
            f"({paired_whatif.uncertainty_method}, n_samples={paired_whatif.n_evaluation_seeds}, "
            f"seeds={list(paired_whatif.evaluation_seeds)}). Note: validation uses the synthetic simulator, not real-world plant data."
        )
        st.caption(
            f"Learned-twin prediction error vs synthetic simulator: abs_rate_error={whatif_rate_err:.4f}, "
            f"abs_reduction_error={whatif_red_err:.4f} | calibration_status={whatif_cal_status}"
        )
        if whatif_cal_status == "calibration_insufficient":
            st.warning(
                f"Twin what-if calibration quality is `calibration_insufficient` (abs_rate_error={whatif_rate_err:.4f}, "
                f"abs_reduction_error={whatif_red_err:.4f}; thresholds={DEFAULT_CALIBRATION_MAE_THRESHOLD:.2f})."
            )
        base_down = baseline_effect.downstream_means.copy()
        prop_down = proposed.downstream_means.copy()
        if "dust_concentration" in base_down.index:
            base_down["dust_concentration (scaled /150)"] = base_down.pop("dust_concentration") / 150.0
            prop_down["dust_concentration (scaled /150)"] = prop_down.pop("dust_concentration") / 150.0
        st.bar_chart(pd.DataFrame({"baseline (sim)": base_down, "intervention (sim)": prop_down}))

    with recommendations_tab:
        target = st.slider("Target simulated incident rate", 0.0, 0.30, 0.04, 0.01)
        validation_seed = int(seed) + 100
        candidates = recommend(
            CONTROLLABLES,
            target_rate=target,
            n_simulations=12,
            n_steps=300,
            seed=validation_seed,
            config=sim_config,
            observational_data=data,
            discovery_result=discovered,
        )
        feasible = min(
            (item for item in candidates if item.meets_target),
            key=lambda item: (item.relative_change, item.estimated_outcome_rate, item.twin_rank or 0),
            default=None,
        )
        cal_summary = summarize_twin_calibration(candidates)
        if not candidates:
            st.warning(
                "Causal recommendations abstained: insufficient causal discovery evidence "
                f"(method={discovered.method}) or missing outcome mechanism."
            )
        elif feasible:
            st.success(
                "Smallest feasible candidate selected from learned-twin ranking via independent "
                "synthetic-simulator CRN validation within the discrete search space "
                "(synthetic validation only, not real-world validation or a continuous global optimum)."
            )
        else:
            st.warning(
                "No feasible candidate passed independent synthetic-simulator validation within the evaluated discrete search space; "
                "expand operational ranges or revise the target."
            )
        if candidates and (cal_summary.calibration_status == "calibration_insufficient" or (feasible and feasible.calibration_status == "calibration_insufficient")):
            st.warning(
                f"Twin calibration status: `{cal_summary.calibration_status}` "
                f"(MAE rate error={cal_summary.mae_rate_error:.4f}, "
                f"MAE reduction error={cal_summary.mae_reduction_error:.4f}, "
                f"thresholds=({cal_summary.calibration_mae_threshold:.2f}, {cal_summary.reduction_mae_threshold:.2f})). "
                "Directional synthetic-simulator benefit does not imply accurate learned-twin calibration."
            )
        ref_item = feasible or (candidates[0] if candidates else None)
        summary = {
            "scenario_version": version,
            "discovery_method": discovered.method,
            "candidate_ordering": "learned_twin_rank",
            "domain_oriented_outcome_edges (constraint, not discovered)": [
                f"{u} -> {v}" for u, v in (ref_item.domain_oriented_edges if ref_item else ())
            ],
            "synthetic_baseline_risk (simulator, validation seed)": round(candidates[0].simulator_baseline_rate, 4)
            if candidates and candidates[0].simulator_baseline_rate is not None
            else round(baseline_effect.outcome_rate, 4),
            "learned_twin_baseline_risk": round(candidates[0].twin_baseline_rate, 4)
            if candidates and candidates[0].twin_baseline_rate is not None
            else None,
            "calibration_status": cal_summary.calibration_status,
            "calibration_mae_rate_error": round(cal_summary.mae_rate_error, 4)
            if cal_summary.mae_rate_error is not None
            else None,
            "calibration_mae_reduction_error": round(cal_summary.mae_reduction_error, 4)
            if cal_summary.mae_reduction_error is not None
            else None,
            "target": target,
            "evaluation_sample_count": ref_item.n_evaluation_seeds if ref_item else 0,
            "evaluation_seeds": list(ref_item.evaluation_seeds) if ref_item else [],
            "evaluated discrete candidates": len(candidates),
        }
        if feasible:
            summary.update({
                "smallest evaluated feasible adjustment": feasible.changes,
                "learned_twin_rank": feasible.twin_rank,
                "learned-twin predicted risk": round(feasible.twin_predicted_rate, 4)
                if feasible.twin_predicted_rate is not None
                else None,
                "synthetic-simulator validated risk": round(feasible.estimated_outcome_rate, 4),
                "prediction error (abs)": round(feasible.prediction_error, 4)
                if feasible.prediction_error is not None
                else None,
                "paired CRN risk reduction": round(feasible.simulator_risk_reduction, 4)
                if feasible.simulator_risk_reduction is not None
                else None,
                "paired reduction mean SE": round(feasible.paired_reduction_se, 4)
                if feasible.paired_reduction_se is not None
                else "unavailable (<2 samples)",
                "95% paired reduction CI": tuple(round(value, 4) for value in feasible.paired_reduction_ci)
                if feasible.paired_reduction_ci is not None
                else "unavailable (<2 samples)",
                "validation_status": feasible.validation_status,
                "selected_calibration_status": feasible.calibration_status,
                "movement / cost proxy": round(feasible.relative_change, 3),
                "95% trajectory quantile interval": tuple(round(value, 4) for value in feasible.confidence_interval),
            })
        st.json(summary)
        if candidates:
            st.plotly_chart(recommendation_chart(candidates[:20]), use_container_width=True)
            st.dataframe(
                [
                    {
                        "twin rank": item.twin_rank,
                        "changes": item.changes,
                        "twin predicted rate": round(item.twin_predicted_rate, 4)
                        if item.twin_predicted_rate is not None
                        else None,
                        "simulator validated rate": round(item.estimated_outcome_rate, 4),
                        "abs pred error": round(item.prediction_error, 4)
                        if item.prediction_error is not None
                        else None,
                        "paired reduction": round(item.simulator_risk_reduction, 4)
                        if item.simulator_risk_reduction is not None
                        else None,
                        "paired SE": round(item.paired_reduction_se, 4)
                        if item.paired_reduction_se is not None
                        else "unavailable",
                        "95% paired reduction CI": tuple(round(value, 4) for value in item.paired_reduction_ci)
                        if item.paired_reduction_ci is not None
                        else "unavailable",
                        "validation status": item.validation_status,
                        "calibration status": item.calibration_status,
                        "n eval samples": item.n_evaluation_seeds,
                        "cost proxy": item.relative_change,
                        "target met": item.meets_target,
                    }
                    for item in candidates
                ],
                use_container_width=True,
            )

    with evidence_tab:
        st.subheader("Dynamic rolling-window monitoring")
        windows = rolling_discovery(data, window=min(350, steps // 2), step=max(150, steps // 4), bootstrap_runs=3)
        changes = compare_windows(windows, data=data)
        if not changes:
            st.warning("Insufficient history for rolling-window comparison.")
        else:
            st.dataframe(
                [
                    {
                        "window": f"{item.window_start}-{item.window_end}",
                        "new edges": len(item.new_edges),
                        "disappeared edges": len(item.disappeared_edges),
                        "jaccard distance": round(item.jaccard_distance, 3),
                        "dist shift z": round(item.distribution_shift_z, 2),
                        "shift detected": item.operating_shift_detected,
                        "warning": item.warning or "",
                    }
                    for item in changes
                ],
                use_container_width=True,
            )
            st.caption("Window differences are monitoring evidence, not proof that a physical causal mechanism changed.")

        st.subheader("Exported scientific validation checks (`artifacts/`)")
        if not artifacts:
            st.warning("No exported benchmark files found in `artifacts/`.")
        else:
            v2_v3 = artifacts.get("v2_vs_v3_summary.json")
            if isinstance(v2_v3, dict):
                st.markdown("**Wave 1: Frozen V2 vs V3 comparison (held-out seeds)**")
                st.json(v2_v3)
            v3_abl = artifacts.get("v3_ablation_summary.json")
            if isinstance(v3_abl, dict):
                st.markdown("**Wave 1: V3 ablation summary**")
                st.json(v3_abl)
            if isinstance(null_art, dict):
                st.markdown("**Null-model checks**")
                st.json(null_art)
            seed_sum = artifacts.get("seed_spread_summary.json")
            if isinstance(seed_sum, dict):
                st.markdown("**V2 20-seed held-out evaluation summary**")
                st.json(seed_sum)
            noise_df = artifacts.get("noise_sweep.csv")
            if isinstance(noise_df, pd.DataFrame):
                st.plotly_chart(noise_sensitivity_chart(noise_df), use_container_width=True)
            base_df = artifacts.get("baseline_comparison.csv")
            if isinstance(base_df, pd.DataFrame):
                st.plotly_chart(baseline_comparison_chart(base_df), use_container_width=True)
            int_sum = artifacts.get("intervention_summary.json")
            if isinstance(int_sum, dict):
                st.markdown("**V2 learned causal twin vs simulator `do()` accuracy**")
                st.json(int_sum)
            surp = artifacts.get("surprise_incident.json")
            if isinstance(surp, dict):
                st.markdown("**Surprise incident / out-of-distribution test**")
                st.json(surp)
            roll_df = artifacts.get("rolling_faults.csv")
            if isinstance(roll_df, pd.DataFrame):
                st.markdown("**Rolling-window fault detection benchmarks**")
                st.dataframe(roll_df, use_container_width=True)

        st.subheader("Uncertainty and synthetic-data assumptions")
        st.markdown(
            "- All metrics and time series are synthetic (`powder_handling_v1`/`v2`/`v3`) and not validated against real industrial plant data.\n"
            "- Edge stability is intra-episode block-resample consistency, not the probability an edge is causal.\n"
            "- Trajectory quantile intervals (2.5th-97.5th pct across simulated rollouts) measure variation across trajectories, NOT confidence intervals for the expected mean risk.\n"
            "- Mean uncertainty from finite Monte Carlo rollouts is reported separately via the standard error (`SE = std / sqrt(n_simulations)`).\n"
            "- Learned-twin trajectory intervals do not include uncertainty from causal graph discovery or mechanism parameter estimation.\n"
            "- Observed common causes are assumed; hidden confounding and unseen operating regimes can invalidate estimates."
        )
