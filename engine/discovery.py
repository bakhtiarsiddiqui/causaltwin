"""Causal discovery with PCMCI+ (ParCorr + BH-FDR + moving-block bootstrap)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_MISSING_SENTINEL = -999999.0


@dataclass
class DiscoveryResult:
    edges: set[tuple[str, str]]
    method: str
    note: str
    stability: dict[tuple[str, str], float] = field(default_factory=dict)
    lag_by_edge: dict[tuple[str, str], int] = field(default_factory=dict)
    lags_by_edge: dict[tuple[str, str], tuple[int, ...]] = field(default_factory=dict)
    undirected_edges: set[tuple[str, str]] = field(default_factory=set)
    self_links: set[tuple[str, str]] = field(default_factory=set)
    assumptions_checked: dict[str, object] = field(default_factory=dict)

    @property
    def lagged_edges(self) -> set[tuple[str, str]]:
        """Edges supported by at least one strictly positive time lag (tau >= 1)."""
        return {edge for edge, lags in self.lags_by_edge.items() if any(lag >= 1 for lag in lags)}

    @property
    def contemporaneous_edges(self) -> set[tuple[str, str]]:
        """Directed edges discovered at tau == 0."""
        return {edge for edge, lags in self.lags_by_edge.items() if 0 in lags}


def discover_graph(
    data: pd.DataFrame,
    threshold: float = 0.25,
    *,
    alpha: float = 0.05,
    tau_min: int = 0,
    tau_max: int = 3,
    fdr_method: str = "fdr_bh",
    max_conds_dim: int | None = 4,
    include_events: bool = False,
    bootstrap_runs: int = 0,
    block_size: int = 25,
    seed: int = 11,
) -> DiscoveryResult:
    """Discover directed contemporaneous and lagged edges using PCMCI+.

    Discovery is observational and remains an estimate. The caller must compare it
    against the simulator's declared graph and null tests before treating edges as validated.
    """
    dropped_meta = ["time", "simulation", "hazard_index"]
    numeric = data.select_dtypes("number").drop(columns=dropped_meta, errors="ignore")
    if not include_events:
        numeric = numeric[[col for col in numeric.columns if not col.startswith("event_")]]

    # Drop constant or near-empty columns (e.g., unused event_* flags or zero-incident outcomes)
    kept_cols = [col for col in numeric.columns if numeric[col].nunique(dropna=True) >= 2]
    dropped_const = [col for col in numeric.columns if col not in kept_cols]
    numeric = numeric[kept_cols]
    missing_fraction = float(numeric.isna().mean().mean()) if not numeric.empty else 0.0

    if len(numeric.columns) < 2 or len(numeric) <= tau_max + 2:
        return DiscoveryResult(
            edges=set(),
            method="PCMCI+ (ParCorr)",
            note="Insufficient non-constant variables or samples for causal discovery.",
            assumptions_checked={
                "tau_min": tau_min,
                "tau_max": tau_max,
                "alpha": alpha,
                "fdr_method": fdr_method,
                "max_conds_dim": max_conds_dim,
                "n_rows": len(numeric),
                "n_vars": len(numeric.columns),
                "dropped_constant_cols": dropped_const,
                "missing_fraction": missing_fraction,
                "bootstrap_type": "moving_block" if bootstrap_runs else "none",
            },
        )

    try:
        result = _pcmci_edges(
            numeric,
            alpha=alpha,
            tau_min=tau_min,
            tau_max=tau_max,
            fdr_method=fdr_method,
            max_conds_dim=max_conds_dim,
        )
        result.assumptions_checked.update({
            "dropped_constant_cols": dropped_const,
            "missing_fraction": missing_fraction,
            "bootstrap_type": "moving_block" if bootstrap_runs else "none",
            "block_size": block_size if bootstrap_runs else 0,
        })
        if bootstrap_runs > 0:
            counts: Counter[tuple[str, str]] = Counter()
            rng = np.random.default_rng(seed)
            eff_block = max(tau_max + 2, min(block_size, max(5, len(numeric) // 4)))
            for _ in range(bootstrap_runs):
                sampled = _moving_block_bootstrap(numeric, eff_block, rng)
                boot_res = _pcmci_edges(
                    sampled,
                    alpha=alpha,
                    tau_min=tau_min,
                    tau_max=tau_max,
                    fdr_method=fdr_method,
                    max_conds_dim=max_conds_dim,
                )
                counts.update(boot_res.edges)
            result.stability = {edge: counts[edge] / bootstrap_runs for edge in result.edges}
        return result
    except (ImportError, ValueError, RuntimeError) as error:
        return _correlation_fallback(numeric, threshold, str(error))


def _moving_block_bootstrap(numeric: pd.DataFrame, block_size: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample contiguous temporal blocks with replacement to preserve lag dynamics."""
    n = len(numeric)
    if n <= block_size:
        return numeric.reset_index(drop=True)
    max_start = n - block_size
    blocks = []
    total = 0
    while total < n:
        start = int(rng.integers(0, max_start + 1))
        blocks.append(numeric.iloc[start:start + block_size])
        total += block_size
    return pd.concat(blocks, ignore_index=True).iloc[:n].reset_index(drop=True)


def _pcmci_edges(
    numeric: pd.DataFrame,
    *,
    alpha: float,
    tau_min: int,
    tau_max: int,
    fdr_method: str,
    max_conds_dim: int | None = 4,
) -> DiscoveryResult:
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    has_missing = bool(numeric.isna().any().any())
    if has_missing:
        arr = numeric.fillna(_MISSING_SENTINEL).to_numpy(dtype=float)
        frame = pp.DataFrame(arr, var_names=list(numeric.columns), missing_flag=_MISSING_SENTINEL)
    else:
        frame = pp.DataFrame(numeric.to_numpy(dtype=float), var_names=list(numeric.columns))

    pcmci = PCMCI(dataframe=frame, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    results = pcmci.run_pcmciplus(
        tau_min=tau_min,
        tau_max=tau_max,
        pc_alpha=alpha,
        max_conds_dim=max_conds_dim,
    )
    graph = results["graph"]
    p_matrix = results["p_matrix"]
    if fdr_method and fdr_method != "none":
        q_matrix = pcmci.get_corrected_pvalues(
            p_matrix,
            tau_min=tau_min,
            tau_max=tau_max,
            fdr_method=fdr_method,
            exclude_contemporaneous=(tau_min > 0),
        )
    else:
        q_matrix = p_matrix

    edges: set[tuple[str, str]] = set()
    lags_set: dict[tuple[str, str], set[int]] = {}
    undirected: set[tuple[str, str]] = set()
    self_links: set[tuple[str, str]] = set()
    cols = list(numeric.columns)

    for source_index, source in enumerate(cols):
        for target_index, target in enumerate(cols):
            for lag in range(tau_min, tau_max + 1):
                symbol = str(graph[source_index, target_index, lag])
                if not symbol or float(q_matrix[source_index, target_index, lag]) > alpha:
                    continue
                if source_index == target_index:
                    self_links.add((source, target))
                    continue
                if symbol == "-->":
                    edge = (source, target)
                    edges.add(edge)
                    lags_set.setdefault(edge, set()).add(lag)
                elif lag == 0 and symbol in ("o-o", "x-x"):
                    pair = tuple(sorted((source, target)))
                    undirected.add((pair[0], pair[1]))

    lag_by_edge = {edge: min(lags) for edge, lags in lags_set.items()}
    lags_by_edge = {edge: tuple(sorted(lags)) for edge, lags in lags_set.items()}
    return DiscoveryResult(
        edges=edges,
        method=f"PCMCI+ (ParCorr, {fdr_method})",
        note="Contemporaneous + lagged observational discovery; compare against simulator truth and null tests.",
        lag_by_edge=lag_by_edge,
        lags_by_edge=lags_by_edge,
        undirected_edges=undirected,
        self_links=self_links,
        assumptions_checked={
            "tau_min": tau_min,
            "tau_max": tau_max,
            "alpha": alpha,
            "fdr_method": fdr_method,
            "max_conds_dim": max_conds_dim,
            "n_rows": len(numeric),
            "n_vars": len(cols),
        },
    )


def _correlation_fallback(numeric: pd.DataFrame, threshold: float, reason: str) -> DiscoveryResult:
    lagged = numeric.shift(1).add_suffix("_lag1")
    joined = pd.concat([lagged, numeric], axis=1).iloc[1:]
    edges: set[tuple[str, str]] = set()
    lags: dict[tuple[str, str], int] = {}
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
                edge = (source, target)
                edges.add(edge)
                lags[edge] = 1
    return DiscoveryResult(
        edges=edges,
        method="lagged-correlation fallback",
        note=f"PCMCI+ unavailable ({reason}). Exploratory only; not causal discovery.",
        lag_by_edge=lags,
        lags_by_edge={edge: (1,) for edge in edges},
    )
