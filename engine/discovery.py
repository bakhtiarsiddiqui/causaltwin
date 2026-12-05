"""Causal-discovery interface with an explicitly labelled correlation fallback."""

from dataclasses import dataclass
import pandas as pd


@dataclass
class DiscoveryResult:
    edges: set[tuple[str, str]]
    method: str
    note: str


def discover_graph(data: pd.DataFrame, threshold: float = 0.25) -> DiscoveryResult:
    """Return a lag-1 correlation screen, never presented as PCMCI+ output.

    Replace this adapter with Tigramite PCMCI+ once the dependency is installed.
    """
    numeric = data.select_dtypes("number").drop(columns=["time", "simulation"], errors="ignore")
    lagged = numeric.shift(1).add_suffix("_lag1")
    joined = pd.concat([lagged, numeric], axis=1).iloc[1:]
    edges: set[tuple[str, str]] = set()
    for source in numeric.columns:
        for target in numeric.columns:
            if source == target:
                continue
            source_values = joined[f"{source}_lag1"]
            target_values = joined[target]
            if source_values.nunique() < 2 or target_values.nunique() < 2:
                continue
            correlation = abs(source_values.corr(target_values))
            if correlation >= threshold:
                edges.add((source, target))
    return DiscoveryResult(edges, "lagged-correlation fallback", "Exploratory fallback only; not causal discovery.")
