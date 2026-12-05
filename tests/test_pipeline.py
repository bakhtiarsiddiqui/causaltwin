from engine.discovery import discover_graph
from engine.evaluation import score_graph
from engine.interventions import estimate_effect
from simulator.core import simulate_observational_data
from simulator.ground_truth import TRUE_EDGES


def test_simulator_generates_expected_columns():
    result = simulate_observational_data(seed=3, n_steps=80)
    assert {"explosion", "dust_accumulation", "vibration"}.issubset(result.data.columns)
    assert len(result.data) == 80


def test_pipeline_interfaces_run():
    data = simulate_observational_data(seed=4, n_steps=160).data
    graph = discover_graph(data, threshold=0.6)
    metrics = score_graph(graph.edges, set(TRUE_EDGES))
    estimate = estimate_effect({"cleaning_frequency": 0.85}, n_simulations=2, n_steps=30)
    assert graph.method
    assert 0 <= metrics.f1 <= 1
    assert 0 <= estimate.outcome_rate <= 1
