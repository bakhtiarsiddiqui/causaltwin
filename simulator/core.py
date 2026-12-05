"""Versioned structural causal simulator for synthetic industrial process safety.

The simulator is intentionally explicit: an Intervention replaces a structural
mechanism rather than conditioning on an observed row, implementing do(X = x)
with matched exogenous noise draws across baseline and intervened rollouts.

Versions:
- ``v1``: Frozen original scaffold configuration preserved for regression audit.
- ``v2``: Frozen calibrated model with lag-1 physical state transitions,
  contemporaneous sensing/ignition/hazard, non-zero baseline incident rate,
  stationary AR(1) exogenous drivers, and full-variable do() support.
- ``v3``: Wave 1 expansion of ``v2`` adding ``raw_material_moisture`` (% w/w),
  ``particle_size_median`` (um), and airborne ``dust_concentration`` (g/m^3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .ground_truth import STATE_BOUNDS


@dataclass(frozen=True)
class Intervention:
    variable: str
    value: float


@dataclass(frozen=True)
class SimulatorConfig:
    """Versioned simulator parameters; keep v1 frozen and dev/eval splits separate."""

    version: str = "v2"
    observation_noise: float = 0.0
    missing_rate: float = 0.0
    outlier_rate: float = 0.0
    outlier_scale: float = 0.35
    drift_rate: float = 0.0
    regime_shift: Mapping[str, float] | None = field(default=None)


@dataclass
class SimulationResult:
    data: pd.DataFrame
    metadata: dict[str, object]


EVENT_TYPES: tuple[str, ...] = (
    "equipment_failure",
    "cleaning_completed",
    "cleaning_skipped",
    "maintenance_activity",
    "sensor_outage",
    "production_surge",
    "shutdown",
)

OBSERVATION_COLUMNS: tuple[str, ...] = (
    "production_rate",
    "ambient_humidity",
    "feed_rate",
    "cleaning_frequency",
    "fan_maintenance",
    "grounding_quality",
    "airflow",
    "dust_accumulation",
    "dryer_temp",
    "sensor_drift",
    "static_charge",
    "ignition_risk",
    "reported_dryer_temp",
    "vibration",
    "temp_alarm_count",
)


OBSERVATION_COLUMNS_V3: tuple[str, ...] = (
    "production_rate",
    "ambient_humidity",
    "raw_material_moisture",
    "particle_size_median",
    "feed_rate",
    "cleaning_frequency",
    "fan_maintenance",
    "grounding_quality",
    "airflow",
    "dust_accumulation",
    "dust_concentration",
    "dryer_temp",
    "sensor_drift",
    "static_charge",
    "ignition_risk",
    "reported_dryer_temp",
    "vibration",
    "temp_alarm_count",
)


def _bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(np.clip(value, low, high))


def simulate_observational_data(
    seed: int = 7,
    n_steps: int = 2_000,
    events: Iterable[Mapping[str, object]] | None = None,
    *,
    config: SimulatorConfig | None = None,
) -> SimulationResult:
    """Generate synthetic time-series history from the declared structural model."""
    return _run(seed=seed, n_steps=n_steps, interventions={}, events=events, config=config)


def simulate_intervention(
    interventions: Mapping[str, float] | None = None,
    *,
    seed: int = 7,
    n_steps: int = 1_000,
    n_simulations: int = 1,
    events: Iterable[Mapping[str, object]] | None = None,
    config: SimulatorConfig | None = None,
) -> SimulationResult:
    """Run one or more stochastic SCM rollouts after replacing intervened mechanisms."""
    interventions = interventions or {}
    cfg = config or SimulatorConfig()
    frames = []
    for run in range(n_simulations):
        result = _run(
            seed=seed + run,
            n_steps=n_steps,
            interventions=interventions,
            events=events,
            config=cfg,
        )
        frame = result.data.assign(simulation=run)
        frames.append(frame)
    frame_out = pd.concat(frames, ignore_index=True)
    frame_out.attrs["scenario_version"] = cfg.version
    return SimulationResult(
        frame_out,
        {
            "interventions": dict(interventions),
            "n_simulations": n_simulations,
            "version": cfg.version,
            "simulated": True,
        },
    )


def _run(
    seed: int,
    n_steps: int,
    interventions: Mapping[str, float],
    events: Iterable[Mapping[str, object]] | None = None,
    config: SimulatorConfig | None = None,
) -> SimulationResult:
    cfg = config or SimulatorConfig()
    if cfg.version == "v1":
        res = _run_v1(seed=seed, n_steps=n_steps, interventions=interventions, events=events)
    elif cfg.version == "v2":
        res = _run_v2(seed=seed, n_steps=n_steps, interventions=interventions, events=events, config=cfg)
    elif cfg.version == "v3":
        res = _run_v3(seed=seed, n_steps=n_steps, interventions=interventions, events=events, config=cfg)
    else:
        raise ValueError(f"Unsupported simulator version: {cfg.version!r}")
    res.data.attrs["scenario_version"] = cfg.version
    return res


def _parse_events(events: Iterable[Mapping[str, object]] | None) -> dict[int, list[str]]:
    events_by_time: dict[int, list[str]] = {}
    for event in events or []:
        events_by_time.setdefault(int(event["time"]), []).append(str(event["event_type"]))
    return events_by_time


def _run_v1(
    seed: int,
    n_steps: int,
    interventions: Mapping[str, float],
    events: Iterable[Mapping[str, object]] | None = None,
) -> SimulationResult:
    """Frozen v1 simulator preserved exactly for baseline comparison and audit."""
    rng = np.random.default_rng(seed)
    events_by_time = _parse_events(events)
    rows: list[dict[str, float]] = []
    dust, airflow, temperature, static = 0.25, 0.7, 0.4, 0.2
    for t in range(n_steps):
        active_events = set(events_by_time.get(t, []))
        production = _bounded(0.60 + 0.18 * np.sin(t / 40) + rng.normal(0, 0.06))
        humidity = _bounded(0.50 + 0.22 * np.sin(t / 73) + rng.normal(0, 0.08))
        feed = _bounded(interventions.get("feed_rate", production + rng.normal(0, 0.05)))
        cleaning = _bounded(interventions.get("cleaning_frequency", 0.55 + rng.normal(0, 0.13)))
        maintenance = _bounded(interventions.get("fan_maintenance", 0.65 + rng.normal(0, 0.10)))
        grounding = _bounded(interventions.get("grounding_quality", 0.68 + rng.normal(0, 0.09)))
        if "production_surge" in active_events:
            feed = _bounded(feed + 0.25)
        if "shutdown" in active_events:
            feed = 0.0
        if "cleaning_completed" in active_events:
            cleaning = 1.0
        if "cleaning_skipped" in active_events:
            cleaning = 0.0
        if "maintenance_activity" in active_events:
            maintenance = 1.0
        if "equipment_failure" in active_events:
            maintenance = 0.05
        airflow = _bounded(0.70 * airflow + 0.25 * maintenance + rng.normal(0, 0.04))
        dust = _bounded(0.78 * dust + 0.24 * feed + 0.14 * humidity - 0.32 * cleaning + rng.normal(0, 0.035))
        temperature = _bounded(0.68 * temperature + 0.30 * feed - 0.25 * airflow + rng.normal(0, 0.035))
        static = _bounded(0.58 * static + 0.28 * humidity - 0.34 * grounding + rng.normal(0, 0.04))
        drift = float(rng.normal(0, 0.035) + (0.22 if "sensor_outage" in active_events else 0.0))
        ignition = _bounded(0.62 * temperature + 0.52 * static - 0.18 + rng.normal(0, 0.03))
        vibration = _bounded(0.70 * production + 0.25 * (1 - maintenance) + rng.normal(0, 0.06))
        reported_temp = _bounded(temperature + drift)
        alarms = float((reported_temp > 0.62) + (vibration > 0.72))
        hazard = dust * ignition
        explosion = float(hazard > 0.37)
        row: dict[str, float] = {
            "time": t,
            "production_rate": production,
            "ambient_humidity": humidity,
            "feed_rate": feed,
            "cleaning_frequency": cleaning,
            "fan_maintenance": maintenance,
            "grounding_quality": grounding,
            "airflow": airflow,
            "dust_accumulation": dust,
            "dryer_temp": temperature,
            "sensor_drift": drift,
            "static_charge": static,
            "ignition_risk": ignition,
            "reported_dryer_temp": reported_temp,
            "vibration": vibration,
            "temp_alarm_count": alarms,
            "hazard_index": hazard,
            "explosion": explosion,
        }
        for event_type in EVENT_TYPES:
            row[f"event_{event_type}"] = int(event_type in active_events)
        rows.append(row)
    return SimulationResult(
        pd.DataFrame(rows),
        {"seed": seed, "interventions": dict(interventions), "version": "v1", "simulated": True},
    )


def _run_v2(
    seed: int,
    n_steps: int,
    interventions: Mapping[str, float],
    events: Iterable[Mapping[str, object]] | None,
    config: SimulatorConfig,
) -> SimulationResult:
    """Versioned v2 simulator with lagged accumulation, full do(), and observation realism."""
    rng = np.random.default_rng(seed)
    events_by_time = _parse_events(events)
    shift = config.regime_shift or {}
    shift_time = int(shift.get("time", n_steps + 1))

    # Initial states at t = -1
    production = 0.55
    humidity = 0.50
    feed = 0.56
    cleaning = 0.55
    maintenance = 0.65
    grounding = 0.68
    airflow = 0.70
    dust = 0.45
    temperature = 0.50
    static = 0.42
    drift = 0.0

    rows: list[dict[str, float]] = []
    for t in range(n_steps):
        active_events = set(events_by_time.get(t, []))
        in_shift = t >= shift_time

        # Fixed-order exogenous noise draws ensure matched Common Random Numbers under do().
        eps_prod = float(rng.normal(0.0, 0.09))
        eps_hum = float(rng.normal(0.0, 0.10))
        eps_feed = float(rng.normal(0.0, 0.06))
        eps_clean = float(rng.normal(0.0, 0.12))
        eps_maint = float(rng.normal(0.0, 0.10))
        eps_ground = float(rng.normal(0.0, 0.10))
        eps_airflow = float(rng.normal(0.0, 0.04))
        eps_dust = float(rng.normal(0.0, 0.04))
        eps_temp = float(rng.normal(0.0, 0.04))
        eps_static = float(rng.normal(0.0, 0.04))
        eps_drift = float(rng.normal(0.0, 0.04))
        eps_ign = float(rng.normal(0.0, 0.035))
        eps_vib = float(rng.normal(0.0, 0.05))
        eps_rep_temp = float(rng.normal(0.0, 0.01))

        prev_prod, prev_hum = production, humidity
        prev_feed, prev_clean, prev_maint, prev_ground = feed, cleaning, maintenance, grounding
        prev_airflow, prev_dust, prev_temp, prev_static = airflow, dust, temperature, static

        # Stationary AR(1) exogenous drivers (with optional regime shift offsets)
        prod_offset = float(shift.get("production_offset", 0.0)) if in_shift else 0.0
        hum_offset = float(shift.get("humidity_offset", 0.0)) if in_shift else 0.0
        production = _bounded(0.22 + 0.60 * prev_prod + prod_offset + eps_prod)
        humidity = _bounded(0.20 + 0.60 * prev_hum + hum_offset + eps_hum)

        # Controllables: do() severs incoming edges and overrides operational events.
        if "feed_rate" in interventions:
            feed = _bounded(interventions["feed_rate"])
        else:
            feed = _bounded(0.12 + 0.80 * production + eps_feed)
            if "production_surge" in active_events:
                feed = _bounded(feed + 0.25)
            if "shutdown" in active_events:
                feed = 0.0

        if "cleaning_frequency" in interventions:
            cleaning = _bounded(interventions["cleaning_frequency"])
        else:
            cleaning = _bounded(0.55 + eps_clean)
            if "cleaning_completed" in active_events:
                cleaning = 1.0
            if "cleaning_skipped" in active_events:
                cleaning = 0.0

        if "fan_maintenance" in interventions:
            maintenance = _bounded(interventions["fan_maintenance"])
        else:
            degrade = float(shift.get("fan_degradation", 0.0)) if in_shift else 0.0
            maintenance = _bounded(0.65 - degrade + eps_maint)
            if "maintenance_activity" in active_events:
                maintenance = 1.0
            if "equipment_failure" in active_events:
                maintenance = 0.05

        if "grounding_quality" in interventions:
            grounding = _bounded(interventions["grounding_quality"])
        else:
            ground_drop = float(shift.get("grounding_degradation", 0.0)) if in_shift else 0.0
            grounding = _bounded(0.68 - ground_drop + eps_ground)

        # Lagged (tau = 1) physical state transitions
        airflow_mult = float(shift.get("airflow_efficiency", 1.0)) if in_shift else 1.0
        if "airflow" in interventions:
            airflow = _bounded(interventions["airflow"])
        else:
            airflow = _bounded(airflow_mult * (0.55 * prev_airflow + 0.38 * prev_maint + 0.08) + eps_airflow)

        if "dust_accumulation" in interventions:
            dust = _bounded(interventions["dust_accumulation"])
        else:
            dust = _bounded(
                0.55 * prev_dust + 0.32 * prev_feed + 0.16 * prev_hum - 0.30 * prev_clean + 0.14 + eps_dust
            )

        if "dryer_temp" in interventions:
            temperature = _bounded(interventions["dryer_temp"])
        else:
            temperature = _bounded(
                0.52 * prev_temp + 0.34 * prev_feed - 0.28 * prev_airflow + 0.22 + eps_temp
            )

        if "static_charge" in interventions:
            static = _bounded(interventions["static_charge"])
        else:
            static = _bounded(
                0.48 * prev_static + 0.34 * prev_hum - 0.34 * prev_ground + 0.26 + eps_static
            )

        drift_step = config.drift_rate + (float(shift.get("drift_offset", 0.0)) if in_shift else 0.0)
        if "sensor_drift" in interventions:
            drift = float(interventions["sensor_drift"])
        else:
            drift = float(0.60 * drift + drift_step + eps_drift + (0.22 if "sensor_outage" in active_events else 0.0))

        # Contemporaneous (tau = 0) mechanisms in topological order
        if "ignition_risk" in interventions:
            ignition = _bounded(interventions["ignition_risk"])
        else:
            ignition = _bounded(0.55 * temperature + 0.45 * static + eps_ign)

        if "vibration" in interventions:
            vibration = _bounded(interventions["vibration"])
        else:
            vibration = _bounded(0.65 * production + 0.28 * (1.0 - maintenance) + 0.05 + eps_vib)

        if "reported_dryer_temp" in interventions:
            reported_temp = _bounded(interventions["reported_dryer_temp"])
        else:
            reported_temp = _bounded(temperature + drift + eps_rep_temp)

        if "temp_alarm_count" in interventions:
            alarms = float(max(0.0, interventions["temp_alarm_count"]))
        else:
            alarms = float((reported_temp > 0.50) + (vibration > 0.62))

        hazard = float(dust * ignition)
        hazard_threshold = float(shift.get("hazard_threshold", 0.295)) if in_shift else 0.295
        explosion = float(hazard > hazard_threshold)

        row: dict[str, float] = {
            "time": t,
            "production_rate": production,
            "ambient_humidity": humidity,
            "feed_rate": feed,
            "cleaning_frequency": cleaning,
            "fan_maintenance": maintenance,
            "grounding_quality": grounding,
            "airflow": airflow,
            "dust_accumulation": dust,
            "dryer_temp": temperature,
            "sensor_drift": drift,
            "static_charge": static,
            "ignition_risk": ignition,
            "reported_dryer_temp": reported_temp,
            "vibration": vibration,
            "temp_alarm_count": alarms,
            "hazard_index": hazard,
            "explosion": explosion,
        }
        for event_type in EVENT_TYPES:
            row[f"event_{event_type}"] = int(event_type in active_events)
        rows.append(row)

    frame = pd.DataFrame(rows)

    # Optional measurement noise, transient outliers, and missing sensor values
    obs_cols = [col for col in OBSERVATION_COLUMNS if col != "temp_alarm_count"]
    if config.observation_noise > 0:
        noise = rng.normal(0.0, config.observation_noise, size=(len(frame), len(obs_cols)))
        frame[obs_cols] = np.clip(frame[obs_cols].to_numpy() + noise, 0.0, 1.0)
    if config.outlier_rate > 0:
        mask = rng.random(size=(len(frame), len(obs_cols))) < config.outlier_rate
        spikes = rng.choice([-1.0, 1.0], size=(len(frame), len(obs_cols))) * config.outlier_scale
        values = frame[obs_cols].to_numpy(dtype=float, copy=True)
        values[mask] = np.clip(values[mask] + spikes[mask], 0.0, 1.0)
        frame[obs_cols] = values
    if config.missing_rate > 0:
        miss_mask = rng.random(size=(len(frame), len(obs_cols))) < config.missing_rate
        values = frame[obs_cols].to_numpy(dtype=float, copy=True)
        values[miss_mask] = np.nan
        frame[obs_cols] = values

    return SimulationResult(
        frame,
        {
            "seed": seed,
            "interventions": dict(interventions),
            "version": config.version,
            "observation_noise": config.observation_noise,
            "missing_rate": config.missing_rate,
            "outlier_rate": config.outlier_rate,
            "drift_rate": config.drift_rate,
            "simulated": True,
        },
    )


def _run_v3(
    seed: int,
    n_steps: int,
    interventions: Mapping[str, float],
    events: Iterable[Mapping[str, object]] | None,
    config: SimulatorConfig,
) -> SimulationResult:
    """Wave 1 v3 simulator adding raw_material_moisture, particle_size_median, and dust_concentration."""
    rng = np.random.default_rng(seed)
    events_by_time = _parse_events(events)
    shift = config.regime_shift or {}
    shift_time = int(shift.get("time", n_steps + 1))

    # Initial states at t = -1
    production = 0.55
    humidity = 0.50
    moisture = 6.0
    log_size = float(np.log(140.0))
    particle_size = 140.0
    feed = 0.56
    cleaning = 0.55
    maintenance = 0.65
    grounding = 0.68
    airflow = 0.70
    dust = 0.45
    dust_conc = 28.0
    temperature = 0.50
    static = 0.42
    drift = 0.0

    rows: list[dict[str, float]] = []
    for t in range(n_steps):
        active_events = set(events_by_time.get(t, []))
        in_shift = t >= shift_time

        # Fixed-order exogenous noise draws ensure matched Common Random Numbers under do().
        eps_prod = float(rng.normal(0.0, 0.09))
        eps_hum = float(rng.normal(0.0, 0.10))
        eps_moist = float(rng.normal(0.0, 1.4))
        eps_size = float(rng.normal(0.0, 0.28))
        eps_feed = float(rng.normal(0.0, 0.06))
        eps_clean = float(rng.normal(0.0, 0.12))
        eps_maint = float(rng.normal(0.0, 0.10))
        eps_ground = float(rng.normal(0.0, 0.10))
        eps_airflow = float(rng.normal(0.0, 0.04))
        eps_dust = float(rng.normal(0.0, 0.04))
        eps_conc = float(rng.normal(0.0, 2.2))
        eps_temp = float(rng.normal(0.0, 0.04))
        eps_static = float(rng.normal(0.0, 0.04))
        eps_drift = float(rng.normal(0.0, 0.04))
        eps_ign = float(rng.normal(0.0, 0.035))
        eps_vib = float(rng.normal(0.0, 0.05))
        eps_rep_temp = float(rng.normal(0.0, 0.01))

        prev_prod, prev_hum = production, humidity
        prev_moist, prev_size = moisture, particle_size
        prev_feed, prev_clean, prev_maint, prev_ground = feed, cleaning, maintenance, grounding
        prev_airflow, prev_dust, prev_conc = airflow, dust, dust_conc
        prev_temp, prev_static = temperature, static

        # Exogenous drivers and incoming feedstock properties
        prod_offset = float(shift.get("production_offset", 0.0)) if in_shift else 0.0
        hum_offset = float(shift.get("humidity_offset", 0.0)) if in_shift else 0.0
        moist_offset = float(shift.get("moisture_offset", 0.0)) if in_shift else 0.0
        size_log_offset = float(shift.get("size_log_offset", 0.0)) if in_shift else 0.0

        production = _bounded(0.22 + 0.60 * prev_prod + prod_offset + eps_prod)
        humidity = _bounded(0.20 + 0.60 * prev_hum + hum_offset + eps_hum)

        if "raw_material_moisture" in interventions:
            moisture = _bounded(interventions["raw_material_moisture"], 0.0, 15.0)
        else:
            moisture = _bounded(2.4 + 0.60 * prev_moist + moist_offset + eps_moist, 0.0, 15.0)

        if "particle_size_median" in interventions:
            particle_size = _bounded(interventions["particle_size_median"], 1.0, 1000.0)
            log_size = float(np.log(particle_size))
        else:
            log_size = 0.65 * log_size + 0.35 * np.log(140.0) + size_log_offset + eps_size
            particle_size = _bounded(float(np.exp(log_size)), 1.0, 1000.0)

        # Operator controllables: do() severs incoming edges and overrides events
        if "feed_rate" in interventions:
            feed = _bounded(interventions["feed_rate"])
        else:
            feed = _bounded(0.12 + 0.80 * production + eps_feed)
            if "production_surge" in active_events:
                feed = _bounded(feed + 0.25)
            if "shutdown" in active_events:
                feed = 0.0

        if "cleaning_frequency" in interventions:
            cleaning = _bounded(interventions["cleaning_frequency"])
        else:
            cleaning = _bounded(0.55 + eps_clean)
            if "cleaning_completed" in active_events:
                cleaning = 1.0
            if "cleaning_skipped" in active_events:
                cleaning = 0.0

        if "fan_maintenance" in interventions:
            maintenance = _bounded(interventions["fan_maintenance"])
        else:
            degrade = float(shift.get("fan_degradation", 0.0)) if in_shift else 0.0
            maintenance = _bounded(0.65 - degrade + eps_maint)
            if "maintenance_activity" in active_events:
                maintenance = 1.0
            if "equipment_failure" in active_events:
                maintenance = 0.05

        if "grounding_quality" in interventions:
            grounding = _bounded(interventions["grounding_quality"])
        else:
            ground_drop = float(shift.get("grounding_degradation", 0.0)) if in_shift else 0.0
            grounding = _bounded(0.68 - ground_drop + eps_ground)

        # Lagged (tau = 1) physical state transitions
        airflow_mult = float(shift.get("airflow_efficiency", 1.0)) if in_shift else 1.0
        if "airflow" in interventions:
            airflow = _bounded(interventions["airflow"])
        else:
            airflow = _bounded(airflow_mult * (0.55 * prev_airflow + 0.38 * prev_maint + 0.08) + eps_airflow)

        if "dust_accumulation" in interventions:
            dust = _bounded(interventions["dust_accumulation"])
        else:
            dust = _bounded(
                0.55 * prev_dust + 0.32 * prev_feed + 0.16 * prev_hum - 0.30 * prev_clean + 0.14 + eps_dust
            )

        if "dust_concentration" in interventions:
            dust_conc = _bounded(interventions["dust_concentration"], 0.0, 150.0)
        else:
            # Moisture suppresses dust generation via liquid-bridge saturation; finer particles suspend more easily.
            moisture_factor = 0.25 + 0.75 * float(np.exp(-0.15 * prev_moist))
            size_factor = 1.0 / (1.0 + (prev_size / 120.0) ** 0.8)
            generation = 95.0 * prev_feed * moisture_factor * size_factor
            retention = float(np.clip(0.74 - 0.34 * prev_airflow, 0.25, 0.75))
            dust_conc = _bounded(retention * prev_conc + generation + eps_conc, 0.0, 150.0)

        if "dryer_temp" in interventions:
            temperature = _bounded(interventions["dryer_temp"])
        else:
            temperature = _bounded(
                0.52 * prev_temp + 0.34 * prev_feed - 0.28 * prev_airflow + 0.22 + eps_temp
            )

        if "static_charge" in interventions:
            static = _bounded(interventions["static_charge"])
        else:
            static = _bounded(
                0.48 * prev_static + 0.34 * prev_hum - 0.34 * prev_ground + 0.26 + eps_static
            )

        drift_step = config.drift_rate + (float(shift.get("drift_offset", 0.0)) if in_shift else 0.0)
        if "sensor_drift" in interventions:
            drift = float(interventions["sensor_drift"])
        else:
            drift = float(0.60 * drift + drift_step + eps_drift + (0.22 if "sensor_outage" in active_events else 0.0))

        # Contemporaneous (tau = 0) ignition, traps, and coupled fuel-ignition explosion hazard
        if "ignition_risk" in interventions:
            ignition = _bounded(interventions["ignition_risk"])
        else:
            ignition = _bounded(0.55 * temperature + 0.45 * static + eps_ign)

        if "vibration" in interventions:
            vibration = _bounded(interventions["vibration"])
        else:
            vibration = _bounded(0.65 * production + 0.28 * (1.0 - maintenance) + 0.05 + eps_vib)

        if "reported_dryer_temp" in interventions:
            reported_temp = _bounded(interventions["reported_dryer_temp"])
        else:
            reported_temp = _bounded(temperature + drift + eps_rep_temp)

        if "temp_alarm_count" in interventions:
            alarms = float(max(0.0, interventions["temp_alarm_count"]))
        else:
            alarms = float((reported_temp > 0.50) + (vibration > 0.62))

        airborne_norm = dust_conc / (dust_conc + 28.0)
        fuel_availability = 0.52 * dust + 0.48 * airborne_norm
        hazard = float(fuel_availability * ignition)
        hazard_threshold = float(shift.get("hazard_threshold", 0.285)) if in_shift else 0.285
        explosion = float(hazard > hazard_threshold)

        row: dict[str, float] = {
            "time": t,
            "production_rate": production,
            "ambient_humidity": humidity,
            "raw_material_moisture": moisture,
            "particle_size_median": particle_size,
            "feed_rate": feed,
            "cleaning_frequency": cleaning,
            "fan_maintenance": maintenance,
            "grounding_quality": grounding,
            "airflow": airflow,
            "dust_accumulation": dust,
            "dust_concentration": dust_conc,
            "dryer_temp": temperature,
            "sensor_drift": drift,
            "static_charge": static,
            "ignition_risk": ignition,
            "reported_dryer_temp": reported_temp,
            "vibration": vibration,
            "temp_alarm_count": alarms,
            "hazard_index": hazard,
            "explosion": explosion,
        }
        for event_type in EVENT_TYPES:
            row[f"event_{event_type}"] = int(event_type in active_events)
        rows.append(row)

    frame = pd.DataFrame(rows)
    obs_cols = [col for col in OBSERVATION_COLUMNS_V3 if col != "temp_alarm_count"]
    scales = np.array([
        (STATE_BOUNDS[c][1] - STATE_BOUNDS[c][0]) if STATE_BOUNDS.get(c) is not None else 1.0
        for c in obs_cols
    ])
    lows = np.array([STATE_BOUNDS[c][0] if STATE_BOUNDS.get(c) is not None else -np.inf for c in obs_cols])
    highs = np.array([STATE_BOUNDS[c][1] if STATE_BOUNDS.get(c) is not None else np.inf for c in obs_cols])

    if config.observation_noise > 0:
        noise = rng.normal(0.0, config.observation_noise, size=(len(frame), len(obs_cols))) * scales
        vals = np.clip(frame[obs_cols].to_numpy(dtype=float, copy=True) + noise, lows, highs)
        frame[obs_cols] = vals
    if config.outlier_rate > 0:
        mask = rng.random(size=(len(frame), len(obs_cols))) < config.outlier_rate
        spikes = rng.choice([-1.0, 1.0], size=(len(frame), len(obs_cols))) * config.outlier_scale * scales
        vals = frame[obs_cols].to_numpy(dtype=float, copy=True)
        vals[mask] = np.clip(vals[mask] + spikes[mask], lows[None, :].repeat(len(frame), axis=0)[mask], highs[None, :].repeat(len(frame), axis=0)[mask])
        frame[obs_cols] = vals
    if config.missing_rate > 0:
        miss_mask = rng.random(size=(len(frame), len(obs_cols))) < config.missing_rate
        vals = frame[obs_cols].to_numpy(dtype=float, copy=True)
        vals[miss_mask] = np.nan
        frame[obs_cols] = vals

    return SimulationResult(
        frame,
        {
            "seed": seed,
            "interventions": dict(interventions),
            "version": config.version,
            "observation_noise": config.observation_noise,
            "missing_rate": config.missing_rate,
            "outlier_rate": config.outlier_rate,
            "drift_rate": config.drift_rate,
            "simulated": True,
        },
    )
