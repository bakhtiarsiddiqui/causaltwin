import numpy as np

from engine.discovery import discover_graph
from engine.evaluation import score_graph
from engine.interventions import compare_to_baseline, estimate_effect, evaluate_intervention_accuracy
from engine.recommender import recommend
from simulator.core import SimulatorConfig, simulate_intervention, simulate_observational_data
from simulator.ground_truth import TRUE_EDGES, TRUE_EDGES_WITH_LAGS


def test_simulator_generates_expected_columns_and_v1_frozen():
    v2 = simulate_observational_data(seed=3, n_steps=400)
    assert {"explosion", "dust_accumulation", "vibration", "temp_alarm_count"}.issubset(v2.data.columns)
    assert len(v2.data) == 400
    assert v2.data["explosion"].sum() > 0

    v1 = simulate_observational_data(seed=3, n_steps=120, config=SimulatorConfig(version="v1"))
    assert len(v1.data) == 120
    assert v1.metadata["version"] == "v1"


def test_pipeline_discovery_recovers_structure_and_lags():
    data = simulate_observational_data(seed=4, n_steps=800).data
    graph = discover_graph(data, bootstrap_runs=3, seed=4)
    metrics = score_graph(
        graph.edges,
        set(TRUE_EDGES),
        learned_lags=graph.lags_by_edge,
        true_lags=TRUE_EDGES_WITH_LAGS,
    )
    assert "PCMCI+" in graph.method
    assert all(u != v for u, v in graph.edges)
    assert metrics.f1 >= 0.75
    assert metrics.lag_accuracy is not None and metrics.lag_accuracy >= 0.9


def test_null_tests_collapse_spurious_edges():
    data = simulate_observational_data(seed=1001, n_steps=600).data
    row_shuf = data.sample(frac=1.0, random_state=1001).reset_index(drop=True)
    row_shuf["time"] = np.arange(len(row_shuf))
    row_res = discover_graph(row_shuf, bootstrap_runs=0)
    assert len(row_res.lagged_edges) <= 1

    rng = np.random.default_rng(1001)
    col_shuf = data.copy()
    for col in col_shuf.columns:
        if col not in ("time", "simulation"):
            col_shuf[col] = rng.permutation(col_shuf[col].to_numpy())
    col_res = discover_graph(col_shuf, bootstrap_runs=0)
    assert len(col_res.edges) <= 1


def test_missing_values_and_outliers_handled_cleanly():
    cfg = SimulatorConfig(version="v2", missing_rate=0.05, outlier_rate=0.01)
    data = simulate_observational_data(seed=8, n_steps=500, config=cfg).data
    assert data.isna().any().any()
    graph = discover_graph(data, bootstrap_runs=0)
    metrics = score_graph(graph.edges, set(TRUE_EDGES))
    assert metrics.f1 >= 0.5


def test_do_intervention_severs_incoming_edges_and_preserves_crn():
    base = simulate_intervention({}, seed=12, n_steps=200, n_simulations=1).data
    do_feed = simulate_intervention({"feed_rate": 0.30}, seed=12, n_steps=200, n_simulations=1).data
    # Unaffected exogenous ancestors must remain identical under matched Common Random Numbers
    assert np.allclose(base["production_rate"], do_feed["production_rate"])
    assert np.allclose(base["ambient_humidity"], do_feed["ambient_humidity"])
    # Intervened variable is clamped exactly and incoming production_rate -> feed_rate edge is severed
    assert np.allclose(do_feed["feed_rate"], 0.30)
    assert do_feed["dust_accumulation"].mean() < base["dust_accumulation"].mean()

    baseline, improved_cleaning = compare_to_baseline({"cleaning_frequency": 0.9}, n_simulations=5, n_steps=200)
    choices = recommend(["cleaning_frequency", "fan_maintenance"], n_simulations=3, n_steps=150)
    assert len(baseline.samples) == 5
    assert len(improved_cleaning.downstream_means) == 6
    assert improved_cleaning.confidence_interval[0] <= improved_cleaning.confidence_interval[1]
    assert choices


def test_learned_causal_twin_intervention_accuracy():
    obs = simulate_observational_data(seed=100, n_steps=1200).data
    graph = discover_graph(obs, bootstrap_runs=0)
    # Orient undirected Markov-equivalent links incident to terminal outcome 'explosion'
    edges = set(graph.edges)
    lags = dict(graph.lags_by_edge)
    for u, v in graph.undirected_edges:
        if v == "explosion":
            edges.add((u, "explosion"))
            lags[(u, "explosion")] = (0,)
        elif u == "explosion":
            edges.add((v, "explosion"))
            lags[(v, "explosion")] = (0,)

    summary, table = evaluate_intervention_accuracy(
        obs,
        edges,
        lags,
        interventions=[
            {"cleaning_frequency": 0.90},
            {"feed_rate": 0.35, "cleaning_frequency": 0.85},
            {"vibration": 0.05},
        ],
        n_simulations=12,
        n_steps=250,
        seed=50,
    )
    assert len(table) == 3
    assert summary.direction_accuracy == 1.0
    assert summary.mae < 0.05
    assert summary.trap_max_abs_ate == 0.0
