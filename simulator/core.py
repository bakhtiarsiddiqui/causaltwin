"""Small structural simulator used to validate proposed interventions.

The simulator is intentionally explicit: an Intervention replaces a mechanism rather
than editing an observed row, approximating do(variable=value) for this MVP.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Intervention:
    variable: str
    value: float


@dataclass
class SimulationResult:
    data: pd.DataFrame
    metadata: dict[str, object]


def _bounded(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def simulate_observational_data(seed: int = 7, n_steps: int = 2_000) -> SimulationResult:
    """Generate lagged noisy history from the declared synthetic structural model."""
    return _run(seed=seed, n_steps=n_steps, interventions={})


def simulate_intervention(
    interventions: Mapping[str, float] | None = None,
    *,
    seed: int = 7,
    n_steps: int = 1_000,
    n_simulations: int = 1,
) -> SimulationResult:
    """Run one or more stochastic SCM rollouts after replacing control mechanisms."""
    interventions = interventions or {}
    frames = []
    for run in range(n_simulations):
        result = _run(seed=seed + run, n_steps=n_steps, interventions=interventions)
        frame = result.data.assign(simulation=run)
        frames.append(frame)
    return SimulationResult(pd.concat(frames, ignore_index=True), {"interventions": dict(interventions), "n_simulations": n_simulations})


def _run(seed: int, n_steps: int, interventions: Mapping[str, float]) -> SimulationResult:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    dust, airflow, temperature, static = 0.25, 0.7, 0.4, 0.2
    for t in range(n_steps):
        production = _bounded(0.60 + 0.18 * np.sin(t / 40) + rng.normal(0, 0.06))
        humidity = _bounded(0.50 + 0.22 * np.sin(t / 73) + rng.normal(0, 0.08))
        feed = _bounded(interventions.get("feed_rate", production + rng.normal(0, 0.05)))
        cleaning = _bounded(interventions.get("cleaning_frequency", 0.55 + rng.normal(0, 0.13)))
        maintenance = _bounded(interventions.get("fan_maintenance", 0.65 + rng.normal(0, 0.10)))
        grounding = _bounded(interventions.get("grounding_quality", 0.68 + rng.normal(0, 0.09)))
        airflow = _bounded(0.70 * airflow + 0.25 * maintenance + rng.normal(0, 0.04))
        dust = _bounded(0.78 * dust + 0.24 * feed + 0.14 * humidity - 0.32 * cleaning + rng.normal(0, 0.035))
        temperature = _bounded(0.68 * temperature + 0.30 * feed - 0.25 * airflow + rng.normal(0, 0.035))
        static = _bounded(0.58 * static + 0.28 * humidity - 0.34 * grounding + rng.normal(0, 0.04))
        drift = float(rng.normal(0, 0.035))
        ignition = _bounded(0.62 * temperature + 0.52 * static - 0.18 + rng.normal(0, 0.03))
        vibration = _bounded(0.70 * production + 0.25 * (1 - maintenance) + rng.normal(0, 0.06))
        reported_temp = _bounded(temperature + drift)
        alarms = float((reported_temp > 0.62) + (vibration > 0.72))
        hazard = dust * ignition
        explosion = float(hazard > 0.37)
        rows.append({"time": t, "production_rate": production, "ambient_humidity": humidity, "feed_rate": feed,
                     "cleaning_frequency": cleaning, "fan_maintenance": maintenance, "grounding_quality": grounding,
                     "airflow": airflow, "dust_accumulation": dust, "dryer_temp": temperature, "sensor_drift": drift,
                     "static_charge": static, "ignition_risk": ignition, "reported_dryer_temp": reported_temp,
                     "vibration": vibration, "temp_alarm_count": alarms, "hazard_index": hazard, "explosion": explosion})
    return SimulationResult(pd.DataFrame(rows), {"seed": seed, "interventions": dict(interventions), "simulated": True})
