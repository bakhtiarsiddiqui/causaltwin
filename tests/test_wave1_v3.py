import numpy as np
import pytest

from engine.discovery import discover_graph
from engine.dynamics import compare_windows, rolling_discovery
from engine.evaluation import score_graph
from engine.interventions import estimate_effect, evaluate_intervention_accuracy
from engine.recommender import find_minimum_effective, recommend
from simulator.core import SimulatorConfig, simulate_intervention, simulate_observational_data
from simulator.ground_truth import (
    CONTROLLABLES,
    VARIABLE_METADATA,
    WAVE1_VARIABLES,
    get_true_edges,
    get_true_lags,
)
from simulator.scenarios import get_scenario


def test_v3_variables_units_bounds_and_reproducibility():
    cfg = SimulatorConfig(version="v3")
    run_a = simulate_observational_data(seed=7, n_steps=300, config=cfg)
    run_b = simulate_observational_data(seed=7, n_steps=300, config=cfg)
    run_c = simulate_observational_data(seed=8, n_steps=300, config=cfg)

    assert run_a.metadata["version"] == "v3"
    assert run_a.data.attrs.get("scenario_version") == "v3"
    assert set(WAVE1_VARIABLES).issubset(run_a.data.columns)
    assert run_a.data.equals(run_b.data)
    assert not run_a.data["dust_concentration"].equals(run_c.data["dust_concentration"])

    assert (run_a.data["raw_material_moisture"].between(0.0, 15.0)).all()
    assert (run_a.data["particle_size_median"].between(1.0, 1000.0)).all()
    assert (run_a.data["dust_concentration"].between(0.0, 150.0)).all()

    assert VARIABLE_METADATA["raw_material_moisture"]["unit"] == "% w/w"
    assert VARIABLE_METADATA["particle_size_median"]["unit"] == "um"
    assert VARIABLE_METADATA["dust_concentration"]["unit"] == "g/m^3"
    assert not VARIABLE_METADATA["raw_material_moisture"]["controllable"]
    assert not VARIABLE_METADATA["particle_size_median"]["controllable"]
    assert not VARIABLE_METADATA["dust_concentration"]["controllable"]


def test_v1_and_v2_baselines_remain_unchanged():
    v1 = simulate_observational_data(seed=17, n_steps=100, config=SimulatorConfig(version="v1"))
    v2 = simulate_observational_data(seed=17, n_steps=100, config=SimulatorConfig(version="v2"))
    assert v1.metadata["version"] == "v1"
    assert v2.metadata["version"] == "v2"
    for col in WAVE1_VARIABLES:
        assert col not in v1.data.columns
        assert col not in v2.data.columns
    assert get_scenario("v1").version == "v1"
    assert get_scenario("v2").version == "v2"
    assert get_scenario("v3").version == "v3"


def test_v3_ground_truth_and_physical_mechanisms():
    edges_v3 = set(get_true_edges("v3"))
    lags_v3 = get_true_lags("v3")
    for expected in (
        ("raw_material_moisture", "dust_concentration"),
        ("particle_size_median", "dust_concentration"),
        ("feed_rate", "dust_concentration"),
        ("airflow", "dust_concentration"),
        ("dust_concentration", "explosion"),
        ("dust_accumulation", "explosion"),
    ):
        assert expected in edges_v3
        assert expected in lags_v3

    cfg = SimulatorConfig(version="v3")
    # Higher moisture suppresses airborne dust concentration
    dry = simulate_intervention({"raw_material_moisture": 0.5}, seed=11, n_steps=200, config=cfg).data
    wet = simulate_intervention({"raw_material_moisture": 14.0}, seed=11, n_steps=200, config=cfg).data
    assert wet["dust_concentration"].mean() < dry["dust_concentration"].mean()

    # Finer particle size produces higher airborne dust concentration
    fine = simulate_intervention({"particle_size_median": 20.0}, seed=11, n_steps=200, config=cfg).data
    coarse = simulate_intervention({"particle_size_median": 600.0}, seed=11, n_steps=200, config=cfg).data
    assert fine["dust_concentration"].mean() > coarse["dust_concentration"].mean()

    # Higher airflow flushes airborne dust concentration
    low_air = simulate_intervention({"airflow": 0.20}, seed=11, n_steps=200, config=cfg).data
    high_air = simulate_intervention({"airflow": 0.95}, seed=11, n_steps=200, config=cfg).data
    assert high_air["dust_concentration"].mean() < low_air["dust_concentration"].mean()

    # Settled dust and airborne dust remain distinct under cleaning intervention
    base = simulate_intervention({}, seed=11, n_steps=200, config=cfg).data
    cleaned = simulate_intervention({"cleaning_frequency": 0.95}, seed=11, n_steps=200, config=cfg).data
    assert cleaned["dust_accumulation"].mean() < base["dust_accumulation"].mean()
    assert np.allclose(cleaned["dust_concentration"], base["dust_concentration"])

    # High airborne dust alone without ignition does not automatically cause explosions
    high_dust_low_ign = simulate_intervention(
        {"dust_concentration": 140.0, "ignition_risk": 0.05},
        seed=11,
        n_steps=200,
        config=cfg,
    ).data
    assert high_dust_low_ign["explosion"].sum() == 0


def test_v3_interventions_traps_controllables_and_learned_twin():
    cfg = SimulatorConfig(version="v3")
    assert set(CONTROLLABLES) == {"feed_rate", "cleaning_frequency", "fan_maintenance", "grounding_quality"}
    for non_ctrl in WAVE1_VARIABLES:
        with pytest.raises(ValueError):
            recommend([non_ctrl], config=cfg)
        with pytest.raises(ValueError):
            find_minimum_effective([non_ctrl], config=cfg)

    base = estimate_effect({}, n_simulations=10, n_steps=250, seed=19, config=cfg)
    clean_eff = estimate_effect({"cleaning_frequency": 0.90}, n_simulations=10, n_steps=250, seed=19, config=cfg)
    fan_eff = estimate_effect({"fan_maintenance": 0.92}, n_simulations=10, n_steps=250, seed=19, config=cfg)
    vib_trap = estimate_effect({"vibration": 0.0}, n_simulations=10, n_steps=250, seed=19, config=cfg)
    alarm_trap = estimate_effect({"temp_alarm_count": 0.0}, n_simulations=10, n_steps=250, seed=19, config=cfg)

    assert clean_eff.outcome_rate < base.outcome_rate
    assert fan_eff.outcome_rate < base.outcome_rate
    assert fan_eff.downstream_means["dust_concentration"] < base.downstream_means["dust_concentration"]
    assert vib_trap.outcome_rate == base.outcome_rate
    assert alarm_trap.outcome_rate == base.outcome_rate

    obs = simulate_observational_data(seed=7, n_steps=1000, config=cfg).data
    summary, _ = evaluate_intervention_accuracy(
        obs,
        set(get_true_edges("v3")),
        get_true_lags("v3"),
        interventions=[
            {"cleaning_frequency": 0.90},
            {"fan_maintenance": 0.92},
            {"feed_rate": 0.35},
            {"vibration": 0.05},
        ],
        n_simulations=10,
        n_steps=250,
        seed=50,
        config=cfg,
    )
    assert summary.direction_accuracy >= 0.75
    assert summary.trap_max_abs_ate == 0.0


def test_v3_data_quality_missing_outliers_drift_noise_constant_and_unseen_shift():
    # Missingness + outliers + sensor drift + noise
    dq_cfg = SimulatorConfig(
        version="v3",
        observation_noise=0.05,
        missing_rate=0.04,
        outlier_rate=0.01,
        drift_rate=0.002,
    )
    dq_data = simulate_observational_data(seed=9, n_steps=600, config=dq_cfg).data
    assert dq_data.isna().any().any()
    assert (dq_data["raw_material_moisture"].dropna().between(0.0, 15.0)).all()
    assert (dq_data["particle_size_median"].dropna().between(1.0, 1000.0)).all()
    assert (dq_data["dust_concentration"].dropna().between(0.0, 150.0)).all()

    disc = discover_graph(dq_data, bootstrap_runs=0)
    m = score_graph(disc.edges, set(get_true_edges("v3")))
    assert m.f1 > 0.4

    # Constant-column exclusion: hold moisture fixed so it is dropped cleanly without crash
    const_data = simulate_intervention({"raw_material_moisture": 6.0}, seed=9, n_steps=400, config=SimulatorConfig(version="v3")).data
    const_disc = discover_graph(const_data, bootstrap_runs=0)
    assert "raw_material_moisture" in const_disc.assumptions_checked["dropped_constant_cols"]

    # Unseen operating condition shift detected by rolling monitor
    shift_cfg = SimulatorConfig(
        version="v3",
        regime_shift={"time": 350, "moisture_offset": -3.0, "size_log_offset": -0.5, "fan_degradation": 0.35},
    )
    shift_data = simulate_observational_data(seed=14, n_steps=700, config=shift_cfg).data
    windows = rolling_discovery(shift_data, window=220, step=160, bootstrap_runs=2)
    changes = compare_windows(windows, data=shift_data, shift_z_threshold=1.0)
    assert any(c.operating_shift_detected for c in changes)
