"""Predictive baseline only; feature importance must not be interpreted as causation."""

from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


@dataclass
class BaselineResult:
    model: RandomForestClassifier
    feature_importance: pd.Series


def fit_baseline(data: pd.DataFrame, outcome: str = "explosion") -> BaselineResult:
    features = data.select_dtypes("number").drop(columns=[outcome, "time", "hazard_index", "simulation"], errors="ignore")
    features = features.ffill().bfill()
    model = RandomForestClassifier(n_estimators=100, random_state=0, class_weight="balanced")
    model.fit(features, data[outcome].astype(int))
    return BaselineResult(model, pd.Series(model.feature_importances_, index=features.columns).sort_values(ascending=False))
