import numpy as np
import pandas as pd
import pytest

from engine.discovery import (
    _correlation_fallback,
    _moving_block_bootstrap_blocks,
    discover_graph,
)
from engine.interventions import estimate_effect, evaluate_intervention_accuracy
from engine.mechanisms import _split_clean_episodes, fit_causal_twin
from simulator.core import SimulatorConfig, simulate_observational_data


def test_single_episode_discovery_matches_no_episode_col():
    data = simulate_observational_data(seed=4, n_steps=300, config=SimulatorConfig(version="v2")).data
    res_default = discover_graph(data, bootstrap_runs=2, seed=7)
    res_no_col = discover_graph(data.drop(columns=["simulation"], errors="ignore"), bootstrap_runs=2, seed=7)
    assert res_default.edges == res_no_col.edges
    assert res_default.lags_by_edge == res_no_col.lags_by_edge
    assert res_default.stability == res_no_col.stability
    assert res_default.assumptions_checked["n_episodes"] == 1


def test_multi_episode_discovery_and_fallback_ignore_cross_boundary_transitions():
    rng = np.random.default_rng(42)
    episodes = []
    boundary_signals = rng.normal(0.0, 20.0, size=40)
    for ep_id in range(40):
        n = 15
        x = rng.normal(0.0, 0.5, size=n)
        y = rng.normal(0.0, 0.5, size=n)
        if ep_id > 0:
            y[0] = boundary_signals[ep_id - 1]
        x[-1] = boundary_signals[ep_id]
        episodes.append(pd.DataFrame({"time": np.arange(n), "simulation": ep_id, "x": x, "y": y}))
    df = pd.concat(episodes, ignore_index=True)

    aware = discover_graph(df, tau_min=1, tau_max=1, episode_col="simulation", bootstrap_runs=0)
    assert ("x", "y") not in aware.edges
    assert aware.assumptions_checked["n_episodes"] == 40
    assert aware.assumptions_checked["episode_aware"] is True

    # With sequential timestamps but no episode_col, naive concatenation DOES leak across boundaries
    naive_df = df.drop(columns=["simulation"]).copy()
    naive_df["time"] = np.arange(len(naive_df))
    naive = discover_graph(naive_df, tau_min=1, tau_max=1, episode_col=None, bootstrap_runs=0)
    assert ("x", "y") in naive.edges

    ep_frames = [g[["x", "y"]].reset_index(drop=True) for _, g in df.groupby("simulation", sort=False)]
    fb = _correlation_fallback(ep_frames, threshold=0.25, reason="unit test")
    assert ("x", "y") not in fb.edges


def test_bootstrap_blocks_never_cross_episode_boundaries():
    ep0 = pd.DataFrame({"x": np.arange(0.0, 40.0), "y": np.arange(0.0, 40.0)})
    ep1 = pd.DataFrame({"x": np.arange(1000.0, 1040.0), "y": np.arange(1000.0, 1040.0)})
    rng = np.random.default_rng(9)
    blocks = _moving_block_bootstrap_blocks([ep0, ep1], block_size=12, rng=rng)
    assert len(blocks) >= 2
    for block in blocks:
        is_ep0 = bool((block["x"] < 100.0).all())
        is_ep1 = bool((block["x"] >= 1000.0).all())
        assert is_ep0 ^ is_ep1
        diffs = np.diff(block["x"].to_numpy())
        assert np.allclose(diffs, 1.0)


def test_bootstrap_episode_weighting_matches_unequal_episode_lengths():
    rng = np.random.default_rng(17)
    ep_long = pd.DataFrame({"tag": np.ones(900), "x": rng.normal(size=900)})
    ep_short = pd.DataFrame({"tag": np.zeros(100), "x": rng.normal(size=100)})
    long_row_fracs = []
    for _ in range(150):
        blocks = _moving_block_bootstrap_blocks([ep_long, ep_short], block_size=25, rng=rng)
        assert all(len(b) >= 25 for b in blocks)
        assert all(b["tag"].nunique() == 1 for b in blocks)
        n_long = sum(len(b) for b in blocks if b["tag"].iloc[0] == 1.0)
        n_total = sum(len(b) for b in blocks)
        long_row_fracs.append(n_long / n_total)
    # Expected proportion ~ 900 / 1000 = 0.90 (never 0.50 uniform!)
    assert 0.85 <= float(np.mean(long_row_fracs)) <= 0.95

    # Also test when short episode is shorter than block_size (15 < 25)
    ep_tiny = pd.DataFrame({"tag": np.zeros(15), "x": rng.normal(size=15)})
    tiny_row_fracs = []
    for _ in range(150):
        blocks = _moving_block_bootstrap_blocks([ep_long, ep_tiny], block_size=25, rng=rng)
        assert all(len(b) >= 15 for b in blocks)
        n_tiny = sum(len(b) for b in blocks if b["tag"].iloc[0] == 0.0)
        n_total = sum(len(b) for b in blocks)
        tiny_row_fracs.append(n_tiny / n_total)
    # Target ratio = 15 / 915 = 0.0164
    assert 0.005 <= float(np.mean(tiny_row_fracs)) <= 0.04


def test_causal_imputation_prevents_future_leakage_and_handles_leading_missing():
    base = pd.DataFrame({
        "time": np.arange(15),
        "simulation": 0,
        "x": [np.nan, np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        "y": [np.nan, np.nan, np.nan, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
    })
    altered_future = base.copy()
    altered_future.loc[altered_future["time"] == 3, "x"] = 9999.0

    # Under causal ffill, leading missing rows (t=0..2) stay NaN and never absorb t=3 future values
    clean_base = _split_clean_episodes(base, "simulation", "time", "causal_ffill_drop_leading")[0]
    clean_alt = _split_clean_episodes(altered_future, "simulation", "time", "causal_ffill_drop_leading")[0]
    assert clean_base.iloc[:3].isna().all().all()
    assert clean_alt.iloc[:3].isna().all().all()

    twin = fit_causal_twin(
        base,
        edges={("x", "y")},
        lags_by_edge={("x", "y"): (0,)},
        include_self_lag=False,
        max_lag=0,
        nonlinear=False,
    )
    assert twin.assumptions["imputation_policy"] == "causal_ffill_drop_leading"
    assert twin.assumptions["imputation_uses_future"] is False
    assert twin.assumptions["dropped_missing_samples_by_node"]["y"] == 3
    assert abs(float(twin.mechanisms["y"].model.coef_[0]) - 2.0) < 0.05

    zero_twin = fit_causal_twin(
        base,
        edges={("x", "y")},
        lags_by_edge={("x", "y"): (0,)},
        include_self_lag=False,
        nonlinear=False,
        imputation_policy="causal_ffill_zero",
    )
    assert zero_twin.assumptions["imputation_policy"] == "causal_ffill_zero"

    with pytest.raises(ValueError):
        fit_causal_twin(base, edges={("x", "y")}, imputation_policy="bfill_leaky")


def test_episode_and_timestamp_validation_rejects_missing_shuffled_and_duplicates():
    valid = simulate_observational_data(seed=4, n_steps=40, config=SimulatorConfig(version="v2")).data

    # 1. Missing episode identifier
    missing_ep = valid.copy()
    missing_ep.loc[5, "simulation"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        discover_graph(missing_ep, bootstrap_runs=0)
    with pytest.raises(ValueError, match="missing"):
        fit_causal_twin(missing_ep, edges=set())

    # 2. Shuffled / out-of-order timestamps within episode
    shuffled_time = valid.sample(frac=1.0, random_state=3).reset_index(drop=True)
    with pytest.raises(ValueError, match="chronological"):
        discover_graph(shuffled_time, bootstrap_runs=0)
    with pytest.raises(ValueError, match="chronological"):
        fit_causal_twin(shuffled_time, edges=set())

    # 3. Duplicate timestamps within episode
    dup_time = valid.copy()
    dup_time.loc[10, "time"] = dup_time.loc[9, "time"]
    with pytest.raises(ValueError, match="duplicate"):
        discover_graph(dup_time, bootstrap_runs=0)
    with pytest.raises(ValueError, match="duplicate"):
        fit_causal_twin(dup_time, edges=set())

    # 4. Missing timestamp within episode
    miss_time = valid.copy()
    miss_time.loc[4, "time"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        discover_graph(miss_time, bootstrap_runs=0)
    with pytest.raises(ValueError, match="missing"):
        fit_causal_twin(miss_time, edges=set())


def test_graph_bookkeeping_and_multilags_and_cycle_resolution():
    rng = np.random.default_rng(123)
    ep_frames = []
    for ep_id in range(2):
        n = 50
        x = rng.normal(0.5, 1.0, size=n)
        y = np.zeros(n)
        for t in range(2, n):
            y[t] = 1.5 * x[t - 1] - 0.8 * x[t - 2] + rng.normal(0.0, 0.005)
        if ep_id == 0:
            x[-1] = 500.0
        ep_frames.append(pd.DataFrame({"time": np.arange(n), "simulation": ep_id, "x": x, "y": y}))
    df = pd.concat(ep_frames, ignore_index=True)

    # Preserve multi-lag (1, 2) and test episode boundary isolation
    twin = fit_causal_twin(
        df,
        edges={("x", "y"), ("x", "x"), ("x", "nonexistent")},
        lags_by_edge={("x", "y"): (1, 2)},
        include_self_lag=False,
        max_lag=1,
        nonlinear=False,
    )
    assert twin.graph_edges == {("x", "y"), ("x", "x"), ("x", "nonexistent")}
    assert twin.effective_edges == {("x", "y")}
    assert twin.max_lag == 2
    specs = twin.mechanisms["y"].feature_specs
    assert ("x", 1) in specs and ("x", 2) in specs
    coef_map = dict(zip(specs, twin.mechanisms["y"].model.coef_))
    assert abs(coef_map[("x", 1)] - 1.5) < 0.05
    assert abs(coef_map[("x", 2)] + 0.8) < 0.05
    assert twin.assumptions["episode_aware"] is True
    assert twin.assumptions["n_episodes"] == 2

    # Confirm naive concatenation without episode_col WOULD be corrupted by the boundary leak
    naive_twin = fit_causal_twin(
        df.drop(columns=["simulation"]),
        edges={("x", "y")},
        lags_by_edge={("x", "y"): (1, 2)},
        include_self_lag=False,
        max_lag=1,
        nonlinear=False,
        episode_col=None,
        time_col=None,
    )
    naive_coefs = dict(zip(naive_twin.mechanisms["y"].feature_specs, naive_twin.mechanisms["y"].model.coef_))
    assert abs(naive_coefs[("x", 1)] - 1.5) > 1.0

    # Contemporaneous cycle: graph_edges stays intact, effective_edges drops 1 cycle edge, no lag=1 fabricated
    cycle_edges = {("x", "y"), ("y", "x")}
    cycle_twin = fit_causal_twin(
        df,
        edges=cycle_edges,
        lags_by_edge={("x", "y"): (0,), ("y", "x"): (0,)},
        include_self_lag=False,
        nonlinear=False,
    )
    assert cycle_twin.graph_edges == cycle_edges
    assert len(cycle_twin.effective_edges) == 1
    assert len(cycle_twin.assumptions["cycle_resolutions"]) == 1
    for node_mech in cycle_twin.mechanisms.values():
        assert all(lag == 0 for _, lag in node_mech.feature_specs)
    u_eff, v_eff = next(iter(cycle_twin.effective_edges))
    assert cycle_twin.topo_order.index(u_eff) < cycle_twin.topo_order.index(v_eff)


def test_uncertainty_properties_and_trajectory_containment_semantics():
    est = estimate_effect({}, n_simulations=16, n_steps=200, seed=19, config=SimulatorConfig(version="v2"))
    expected_q = tuple(float(v) for v in np.quantile(est.samples, [0.025, 0.975]))
    assert est.confidence_interval == expected_q
    expected_se = float(est.samples.std(ddof=1) / np.sqrt(16))
    assert np.isclose(est.mean_standard_error, expected_se)
    low_m, high_m = est.mean_effect_interval
    assert low_m <= est.outcome_rate <= high_m
    assert (high_m - low_m) <= (est.confidence_interval[1] - est.confidence_interval[0]) + 1e-12

    obs = simulate_observational_data(seed=7, n_steps=600, config=SimulatorConfig(version="v2")).data
    summary, df = evaluate_intervention_accuracy(
        obs,
        {("cleaning_frequency", "dust_accumulation"), ("dust_accumulation", "explosion")},
        {("cleaning_frequency", "dust_accumulation"): (1,), ("dust_accumulation", "explosion"): (0,)},
        interventions=[{"cleaning_frequency": 0.85}],
        n_simulations=6,
        n_steps=150,
        seed=19,
    )
    assert hasattr(summary, "trajectory_interval_containment")
    assert summary.ci_coverage == summary.trajectory_interval_containment
    assert "in_predicted_trajectory_interval" in df.columns
    assert "true_mean_se" in df.columns


def test_bootstrap_failure_preserves_point_estimate_pcmci_result(monkeypatch):
    import engine.discovery as disc_mod

    data = simulate_observational_data(seed=4, n_steps=300, config=SimulatorConfig(version="v2")).data
    original_pcmci = disc_mod._pcmci_edges
    call_count = {"n": 0}

    def flaky_bootstrap_pcmci(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise ValueError("simulated bootstrap replicate failure")
        return original_pcmci(*args, **kwargs)

    monkeypatch.setattr(disc_mod, "_pcmci_edges", flaky_bootstrap_pcmci)
    res = discover_graph(data, bootstrap_runs=2, seed=7)
    assert "PCMCI+" in res.method
    assert res.assumptions_checked["bootstrap_failed_runs"] == 1
    assert len(res.edges) > 0
    assert res.stability
