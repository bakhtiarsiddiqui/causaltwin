"""Interfaces for per-node mechanism models to be fitted on a learned graph."""

from dataclasses import dataclass
import pandas as pd
from sklearn.linear_model import Ridge


@dataclass
class MechanismModel:
    target: str
    parents: tuple[str, ...]
    model: Ridge


def fit_mechanism(data: pd.DataFrame, target: str, parents: list[str]) -> MechanismModel:
    model = Ridge(alpha=1.0).fit(data[parents], data[target])
    return MechanismModel(target, tuple(parents), model)
