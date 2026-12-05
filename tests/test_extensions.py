from contextlib import nullcontext
import pandas as pd
import pytest

from engine.dynamics import compare_windows, rolling_discovery
from engine.events import align_events, event_rows, load_events
from engine.interventions import estimate_effect
from engine.recommender import find_minimum_effective
from simulator.core import simulate_observational_data
from visualization.dashboard import render_dashboard


def test_event_rows_are_aligned_and_affect_the_declared_simulator():
    events = load_events(pd.DataFrame([{"time": 10, "event_type": "production_surge"}]))
    baseline = simulate_observational_data(seed=21, n_steps=30).data
    event_run = simulate_observational_data(seed=21, n_steps=30, events=events.to_dict("records")).data
    aligned = align_events(baseline, events)
    assert aligned.loc[aligned.time == 10, "event_production_surge"].item() == 1
    assert event_run.loc[event_run.time == 10, "feed_rate"].item() > baseline.loc[baseline.time == 10, "feed_rate"].item()


def test_minimum_effective_feasible_infeasible_bounds_and_pairwise():
    feasible = find_minimum_effective(["cleaning_frequency"], target_rate=0.05, n_simulations=6, n_steps=200)
    assert feasible.recommendation is not None
    assert feasible.recommendation.meets_target
    assert "evaluated discrete search space" in feasible.message

    # Impossible strict target when baseline risk > 0 must yield None recommendation
    infeasible = find_minimum_effective(
        ["grounding_quality"],
        target_rate=0.0,
        n_simulations=8,
        n_steps=250,
        bounds={"grounding_quality": (0.60, 0.70)},
    )
    assert infeasible.baseline_rate > 0.0
    assert infeasible.recommendation is None
    assert "No feasible candidate" in infeasible.message

    # Pairwise interaction meets tighter target when single-control bounds are restricted
    pairwise = find_minimum_effective(
        ["cleaning_frequency", "fan_maintenance"],
        target_rate=0.015,
        n_simulations=10,
        n_steps=250,
        bounds={"cleaning_frequency": (0.10, 0.76), "fan_maintenance": (0.10, 0.85)},
    )
    assert pairwise.recommendation is not None
    assert pairwise.recommendation.meets_target

    with pytest.raises(ValueError):
        find_minimum_effective(["unknown_control"], target_rate=0.05)
    with pytest.raises(ValueError):
        find_minimum_effective(["cleaning_frequency"], target_rate=1.5)


def test_correlation_trap_variables_have_zero_intervention_effect():
    base = estimate_effect({}, n_simulations=10, n_steps=250, seed=19)
    vib_zero = estimate_effect({"vibration": 0.0}, n_simulations=10, n_steps=250, seed=19)
    alarm_zero = estimate_effect({"temp_alarm_count": 0.0}, n_simulations=10, n_steps=250, seed=19)
    assert vib_zero.outcome_rate == base.outcome_rate
    assert alarm_zero.outcome_rate == base.outcome_rate


def test_rolling_window_detects_sustained_fault_and_warns_without_stability():
    events = event_rows([{"time": t, "event_type": "cleaning_skipped"} for t in range(350, 700)]).to_dict("records")
    data = simulate_observational_data(seed=15, n_steps=700, events=events).data
    windows = rolling_discovery(data, window=220, step=160, bootstrap_runs=2)
    changes = compare_windows(windows, data=data, shift_z_threshold=1.0)
    assert len(changes) >= 2
    assert any(c.operating_shift_detected for c in changes)

    # Without bootstrap stability, compare_windows must warn against interpreting movement as mechanism shift
    no_boot_windows = rolling_discovery(data, window=220, step=160, bootstrap_runs=0)
    no_boot_changes = compare_windows(no_boot_windows, minimum_stability=0.5, data=data)
    assert all(c.warning is not None for c in no_boot_changes)


class _DummyColumn:
    def __init__(self, parent):
        self._parent = parent

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __getattr__(self, name):
        return getattr(self._parent, name)


class _DummySidebar:
    def __init__(self, scenario_index: int = 0):
        self._scenario_index = scenario_index

    def selectbox(self, label, options, index=0):
        return options[self._scenario_index]

    def slider(self, label, min_val, max_val, value, step=None):
        return 500 if "length" in label.lower() else value

    def number_input(self, label, value=7, step=1):
        return value

    def checkbox(self, label, value=True):
        return value


class _DummyStreamlit:
    def __init__(self, scenario_index: int = 0):
        self.sidebar = _DummySidebar(scenario_index=scenario_index)
        self.calls = []

    def title(self, *a, **k): self.calls.append("title")
    def warning(self, *a, **k): self.calls.append("warning")
    def error(self, *a, **k): self.calls.append("error")
    def info(self, *a, **k): self.calls.append("info")
    def success(self, *a, **k): self.calls.append("success")
    def subheader(self, *a, **k): self.calls.append("subheader")
    def caption(self, *a, **k): self.calls.append("caption")
    def markdown(self, *a, **k): self.calls.append("markdown")
    def metric(self, *a, **k): self.calls.append("metric")
    def json(self, *a, **k): self.calls.append("json")
    def dataframe(self, *a, **k): self.calls.append("dataframe")
    def bar_chart(self, *a, **k): self.calls.append("bar_chart")
    def plotly_chart(self, *a, **k): self.calls.append("plotly_chart")

    def slider(self, label, min_val, max_val, value, step=None):
        return value

    def tabs(self, labels):
        return [_DummyColumn(self) for _ in labels]

    def columns(self, n):
        return [_DummyColumn(self) for _ in range(n)]


def test_dashboard_renders_without_errors():
    dummy_v3 = _DummyStreamlit(scenario_index=0)
    render_dashboard(dummy_v3)
    assert "title" in dummy_v3.calls
    assert "warning" in dummy_v3.calls
    assert dummy_v3.calls.count("plotly_chart") >= 4

    dummy_v2 = _DummyStreamlit(scenario_index=1)
    render_dashboard(dummy_v2)
    assert dummy_v2.calls.count("plotly_chart") >= 3
