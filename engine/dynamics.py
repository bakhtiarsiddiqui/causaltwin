"""Rolling-window graph comparisons for operating-condition and drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .discovery import DiscoveryResult, discover_graph

_MONITOR_COLUMNS: tuple[str, ...] = (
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
)


@dataclass(frozen=True)
class GraphChange:
    window_start: int
    window_end: int
    new_edges: set[tuple[str, str]]
    disappeared_edges: set[tuple[str, str]]
    stability_changes: dict[tuple[str, str], float]
    jaccard_distance: float = 0.0
    distribution_shift_z: float = 0.0
    operating_shift_detected: bool = False
    warning: str | None = None


def rolling_discovery(
    data: pd.DataFrame,
    *,
    window: int = 400,
    step: int = 200,
    bootstrap_runs: int = 5,
    alpha: float = 0.05,
    tau_min: int = 0,
    tau_max: int = 3,
) -> list[tuple[tuple[int, int], DiscoveryResult]]:
    """Estimate graphs on successive windows; changes are monitoring evidence, not proven mechanism shifts."""
    if len(data) < window:
        return []
    results = []
    for start in range(0, len(data) - window + 1, step):
        subset = data.iloc[start:start + window]
        discovered = discover_graph(
            subset,
            alpha=alpha,
            tau_min=tau_min,
            tau_max=tau_max,
            bootstrap_runs=bootstrap_runs,
        )
        results.append(((int(subset.time.iloc[0]), int(subset.time.iloc[-1])), discovered))
    return results


def _window_distribution_shift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> float:
    cols = [c for c in _MONITOR_COLUMNS if c in ref_df.columns and c in cur_df.columns]
    if not cols:
        return 0.0
    max_z = 0.0
    for col in cols:
        ref_vals = ref_df[col].dropna()
        cur_vals = cur_df[col].dropna()
        if len(ref_vals) < 5 or len(cur_vals) < 5:
            continue
        ref_std = float(ref_vals.std())
        if ref_std < 1e-6:
            continue
        z = abs(float(cur_vals.mean()) - float(ref_vals.mean())) / ref_std
        max_z = max(max_z, z)
    return float(max_z)


def compare_windows(
    windows: list[tuple[tuple[int, int], DiscoveryResult]],
    minimum_stability: float = 0.5,
    *,
    data: pd.DataFrame | None = None,
    shift_z_threshold: float = 1.0,
    jaccard_threshold: float = 0.35,
) -> list[GraphChange]:
    """Compare consecutive window graphs and optional sensor distributions against baseline."""
    changes: list[GraphChange] = []
    if len(windows) < 2:
        return changes

    ref_range = windows[0][0]
    ref_df = data[(data["time"] >= ref_range[0]) & (data["time"] <= ref_range[1])] if data is not None else None

    for (previous_range, previous), (current_range, current) in zip(windows, windows[1:]):
        shared = previous.edges | current.edges
        stability_change = {
            edge: current.stability.get(edge, 0.0) - previous.stability.get(edge, 0.0)
            for edge in shared
        }
        union_size = len(shared)
        inter_size = len(previous.edges & current.edges)
        jaccard_distance = 1.0 - (inter_size / union_size) if union_size else 0.0

        dist_z = 0.0
        if data is not None and ref_df is not None:
            cur_df = data[(data["time"] >= current_range[0]) & (data["time"] <= current_range[1])]
            dist_z = _window_distribution_shift(ref_df, cur_df)

        low_support = not current.stability or max(current.stability.values(), default=0.0) < minimum_stability
        # Detect operating-condition change via distributional shift OR high-confidence graph shift
        high_conf_graph_shift = (not low_support) and (jaccard_distance >= jaccard_threshold)
        operating_shift = bool(dist_z >= shift_z_threshold or high_conf_graph_shift)

        warning = None
        if low_support:
            warning = "Insufficient repeated-window support; do not interpret graph movement as a causal mechanism change."
        elif operating_shift:
            warning = (
                "Operating-condition or distributional change detected; graph differences remain observational "
                "estimates rather than proof of physical mechanism rewiring."
            )

        changes.append(
            GraphChange(
                window_start=current_range[0],
                window_end=current_range[1],
                new_edges=current.edges - previous.edges,
                disappeared_edges=previous.edges - current.edges,
                stability_changes=stability_change,
                jaccard_distance=float(jaccard_distance),
                distribution_shift_z=float(dist_z),
                operating_shift_detected=operating_shift,
                warning=warning,
            )
        )
    return changes
