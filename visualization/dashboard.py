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
from engine.interventions import compare_to_baseline
from engine.mechanisms import fit_causal_twin, rollout_twin_intervention
from engine.recommender import recommend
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
            if discovered.undirected_edges:
                st.caption(f"Unoriented Markov-equivalent contemporaneous links: {sorted(discovered.undirected_edges)}")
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
        twin_rate, twin_ci, _, _ = rollout_twin_intervention(twin, selected, n_simulations=15, n_steps=350, seed=int(seed))

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Simulator baseline rate", f"{baseline_effect.outcome_rate:.3f}")
        col_b.metric(
            "Simulator do() rate",
            f"{proposed.outcome_rate:.3f}",
            f"95% CI [{proposed.confidence_interval[0]:.3f}, {proposed.confidence_interval[1]:.3f}]",
        )
        col_c.metric(
            "Learned causal twin prediction",
            f"{twin_rate:.3f}",
            f"95% CI [{twin_ci[0]:.3f}, {twin_ci[1]:.3f}]",
        )
        base_down = baseline_effect.downstream_means.copy()
        prop_down = proposed.downstream_means.copy()
        if "dust_concentration" in base_down.index:
            base_down["dust_concentration (scaled /150)"] = base_down.pop("dust_concentration") / 150.0
            prop_down["dust_concentration (scaled /150)"] = prop_down.pop("dust_concentration") / 150.0
        st.bar_chart(pd.DataFrame({"baseline (sim)": base_down, "intervention (sim)": prop_down}))

    with recommendations_tab:
        target = st.slider("Target simulated incident rate", 0.0, 0.30, 0.04, 0.01)
        candidates = recommend(CONTROLLABLES, target_rate=target, n_simulations=12, n_steps=300, seed=int(seed), config=sim_config)
        feasible = next((item for item in candidates if item.meets_target), None)
        if feasible:
            st.success("Smallest feasible candidate found within the evaluated discrete search space (not a continuous global optimum).")
        else:
            st.warning("No feasible candidate found within the evaluated discrete search space; expand operational ranges or revise the target.")
        summary = {
            "scenario_version": version,
            "baseline risk": round(baseline_effect.outcome_rate, 4),
            "target": target,
            "evaluated discrete candidates": len(candidates),
        }
        if feasible:
            summary.update({
                "smallest evaluated feasible adjustment": feasible.changes,
                "simulator-verified risk": round(feasible.estimated_outcome_rate, 4),
                "movement / cost proxy": round(feasible.relative_change, 3),
                "95% rollout interval": tuple(round(value, 4) for value in feasible.confidence_interval),
            })
        st.json(summary)
        st.plotly_chart(recommendation_chart(candidates[:20]), use_container_width=True)
        st.dataframe(
            [
                {
                    "changes": item.changes,
                    "incident rate": round(item.estimated_outcome_rate, 4),
                    "95% interval": tuple(round(value, 4) for value in item.confidence_interval),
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
            "- Edge stability is moving-block resample consistency, not the probability an edge is causal.\n"
            "- Effect intervals describe repeated synthetic rollouts, not real-world safety guarantees.\n"
            "- Observed common causes are assumed; hidden confounding and unseen operating regimes can invalidate estimates."
        )
