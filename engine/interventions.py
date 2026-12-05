"""Engine facade for simulator-verified what-if estimates."""

from dataclasses import dataclass
from typing import Mapping
import pandas as pd

from simulator.core import simulate_intervention


@dataclass
class InterventionEstimate:
    intervention: Mapping[str, float]
    outcome_rate: float
    samples: pd.Series


def estimate_effect(intervention: Mapping[str, float], *, n_simulations: int = 30, n_steps: int = 500, seed: int = 19) -> InterventionEstimate:
    result = simulate_intervention(intervention, seed=seed, n_steps=n_steps, n_simulations=n_simulations)
    rates = result.data.groupby("simulation")["explosion"].mean()
    return InterventionEstimate(dict(intervention), float(rates.mean()), rates)
