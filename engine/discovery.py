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
    episode_col: str | None = "simulation",
    time_col: str | None = "time",
    bootstrap_runs: int = 0,
    block_size: int = 25,
    seed: int = 11,
) -> DiscoveryResult:
    """Discover directed contemporaneous and lagged edges using PCMCI+.

    When ``episode_col`` (default ``"simulation"``) identifies multiple independent
    episodes, Tigramite's ``analysis_mode="multiple"`` and intra-episode block
    sampling are used so lagged pairs and bootstrap blocks never cross episode
    or block boundaries.

    Timestamp and episode policy:
        - Missing values in ``episode_col`` raise ``ValueError`` rather than being silently dropped.
        - When ``time_col`` (default ``"time"``) is present, timestamps within each episode
          must be non-missing and strictly increasing (duplicate or out-of-order timestamps
          raise ``ValueError``). Pass ``time_col=None`` to skip timestamp validation.

    Bootstrap resampling unit and limitations:
        - Resamples contiguous intra-episode blocks of length ``min(T_i, eff_block)``
          with episode draw probability proportional to ``T_i / min(T_i, eff_block)``
          so expected sampled rows match each episode's sample proportion.
        - Sampled blocks are passed as separate sub-series (``analysis_mode="multiple"``),
          eliminating cross-block seam transitions at the cost of ``tau_max`` boundary
          lags per sampled block.
    """
    dropped_meta = ["hazard_index"]
    if time_col:
        dropped_meta.append(time_col)
    if episode_col:
        dropped_meta.append(episode_col)
    numeric = data.select_dtypes("number").drop(columns=dropped_meta, errors="ignore")
    if not include_events:
        numeric = numeric[[col for col in numeric.columns if not col.startswith("event_")]]

    # Drop constant or near-empty columns (e.g., unused event_* flags or zero-incident outcomes)
    kept_cols = [col for col in numeric.columns if numeric[col].nunique(dropna=True) >= 2]
    dropped_const = [col for col in numeric.columns if col not in kept_cols]
    numeric = numeric[kept_cols]
    missing_fraction = float(numeric.isna().mean().mean()) if not numeric.empty else 0.0

    episodes = _split_episodes(data, kept_cols, episode_col, time_col)
    valid_episodes = [ep for ep in episodes if len(ep) > tau_max + 2]
    n_rows_total = sum(len(ep) for ep in episodes)

    if len(kept_cols) < 2 or not valid_episodes:
        return DiscoveryResult(
            edges=set(),
            method="PCMCI+ (ParCorr)",
            note="Insufficient non-constant variables or episode samples for causal discovery.",
            assumptions_checked={
                "tau_min": tau_min,
                "tau_max": tau_max,
                "alpha": alpha,
                "fdr_method": fdr_method,
                "max_conds_dim": max_conds_dim,
                "n_rows": n_rows_total,
                "n_vars": len(kept_cols),
                "n_episodes": len(episodes),
                "episode_aware": True,
                "episode_col": episode_col if (episode_col and episode_col in data.columns) else None,
                "time_col": time_col if (time_col and time_col in data.columns) else None,
                "dropped_constant_cols": dropped_const,
                "missing_fraction": missing_fraction,
                "bootstrap_type": "within_episode_block_multiple" if bootstrap_runs else "none",
                "bootstrap_episode_weighting": "length_proportional_adjusted_for_block_yield" if bootstrap_runs else "none",
            },
        )

    pcmci_input: pd.DataFrame | list[pd.DataFrame] = valid_episodes[0] if len(valid_episodes) == 1 else valid_episodes
    try:
        result = _pcmci_edges(
            pcmci_input,
            alpha=alpha,
            tau_min=tau_min,
            tau_max=tau_max,
            fdr_method=fdr_method,
            max_conds_dim=max_conds_dim,
        )
    except (ImportError, ValueError, RuntimeError) as error:
        return _correlation_fallback(valid_episodes, threshold, str(error))

    result.assumptions_checked.update({
        "n_episodes": len(valid_episodes),
        "episode_aware": True,
        "episode_col": episode_col if (episode_col and episode_col in data.columns) else None,
        "time_col": time_col if (time_col and time_col in data.columns) else None,
        "dropped_constant_cols": dropped_const,
        "missing_fraction": missing_fraction,
        "bootstrap_type": "within_episode_block_multiple" if bootstrap_runs else "none",
        "bootstrap_resampling_unit": "intra_episode_block" if bootstrap_runs else "none",
        "bootstrap_episode_weighting": "length_proportional_adjusted_for_block_yield" if bootstrap_runs else "none",
        "block_size": block_size if bootstrap_runs else 0,
    })

    if bootstrap_runs > 0:
        counts: Counter[tuple[str, str]] = Counter()
        rng = np.random.default_rng(seed)
        max_ep_len = max(len(ep) for ep in valid_episodes)
        eff_block = max(tau_max + 2, min(block_size, max(5, max_ep_len // 4)))
        failed_runs = 0
        for _ in range(bootstrap_runs):
            sampled_blocks = _moving_block_bootstrap_blocks(valid_episodes, eff_block, rng)
            boot_input: pd.DataFrame | list[pd.DataFrame] = (
                sampled_blocks[0] if len(sampled_blocks) == 1 else sampled_blocks
            )
            try:
                boot_res = _pcmci_edges(
                    boot_input,
                    alpha=alpha,
                    tau_min=tau_min,
                    tau_max=tau_max,
                    fdr_method=fdr_method,
                    max_conds_dim=max_conds_dim,
                )
                counts.update(boot_res.edges)
            except (ValueError, RuntimeError):
                failed_runs += 1
        successful_runs = bootstrap_runs - failed_runs
        result.assumptions_checked["bootstrap_failed_runs"] = failed_runs
        if successful_runs > 0:
            result.stability = {edge: counts[edge] / successful_runs for edge in result.edges}
        else:
            result.stability = {}
    return result


def _validate_episode_timestamps(df: pd.DataFrame, time_col: str | None, label: str) -> None:
    """Validate non-missing strictly increasing timestamps within an episode."""
    if not time_col or time_col not in df.columns:
        return
    times = df[time_col]
    if times.isna().any():
        raise ValueError(f"Episode {label!r} contains missing values in time column {time_col!r}.")
    vals = times.to_numpy()
    if len(vals) <= 1:
        return
    diffs = np.diff(vals)
    if np.any(diffs == 0):
        raise ValueError(
            f"Episode {label!r} contains duplicate timestamps in {time_col!r}; timestamps must be strictly increasing."
        )
    if np.any(diffs < 0):
        raise ValueError(
            f"Episode {label!r} has out-of-order timestamps in {time_col!r}; chronological ordering is required."
        )


def _split_episodes(
    data: pd.DataFrame,
    kept_cols: list[str],
    episode_col: str | None,
    time_col: str | None = "time",
) -> list[pd.DataFrame]:
    """Validate and partition data into per-episode DataFrames preserving chronological rows."""
    if episode_col and episode_col in data.columns:
        if data[episode_col].isna().any():
            n_miss = int(data[episode_col].isna().sum())
            raise ValueError(
                f"Episode column {episode_col!r} contains {n_miss} missing identifier(s); cannot silently discard rows."
            )
        episodes: list[pd.DataFrame] = []
        for ep_id, group in data.groupby(episode_col, sort=False):
            _validate_episode_timestamps(group, time_col, str(ep_id))
            episodes.append(group[kept_cols].reset_index(drop=True) if kept_cols else pd.DataFrame(index=range(len(group))))
        return episodes

    _validate_episode_timestamps(data, time_col, "single")
    if not kept_cols:
        return []
    return [data[kept_cols].reset_index(drop=True)]


def _moving_block_bootstrap_blocks(
    episodes: list[pd.DataFrame],
    block_size: int,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    """Sample contiguous intra-episode blocks weighted so expected rows match episode lengths."""
    eligible = [ep for ep in episodes if len(ep) > 0]
    total_target = sum(len(ep) for ep in eligible)
    if not eligible:
        return []

    # Draw probability proportional to T_i / yield_i makes expected sampled rows E[rows_i] proportional to T_i.
    yields = np.array([min(len(ep), block_size) for ep in eligible], dtype=float)
    lengths = np.array([len(ep) for ep in eligible], dtype=float)
    weights = lengths / yields
    probs = weights / weights.sum()

    blocks: list[pd.DataFrame] = []
    total = 0
    while total < total_target:
        ep_idx = int(rng.choice(len(eligible), p=probs))
        ep = eligible[ep_idx]
        if len(ep) <= block_size:
            blocks.append(ep.reset_index(drop=True))
            total += len(ep)
        else:
            max_start = len(ep) - block_size
            start = int(rng.integers(0, max_start + 1))
            blocks.append(ep.iloc[start:start + block_size].reset_index(drop=True))
            total += block_size
    return blocks


def _pcmci_edges(
    numeric_or_episodes: pd.DataFrame | list[pd.DataFrame],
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

    if isinstance(numeric_or_episodes, list):
        episodes = numeric_or_episodes
    else:
        episodes = [numeric_or_episodes]

    cols = list(episodes[0].columns)
    n_rows = sum(len(ep) for ep in episodes)
    has_missing = any(bool(ep.isna().any().any()) for ep in episodes)
    missing_flag = _MISSING_SENTINEL if has_missing else None

    if len(episodes) == 1:
        ep = episodes[0]
        arr = ep.fillna(_MISSING_SENTINEL).to_numpy(dtype=float) if has_missing else ep.to_numpy(dtype=float)
        frame = pp.DataFrame(arr, var_names=cols, missing_flag=missing_flag)
    else:
        ep_dict = {
            idx: (ep.fillna(_MISSING_SENTINEL).to_numpy(dtype=float) if has_missing else ep.to_numpy(dtype=float))
            for idx, ep in enumerate(episodes)
        }
        frame = pp.DataFrame(ep_dict, analysis_mode="multiple", var_names=cols, missing_flag=missing_flag)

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
            "n_rows": n_rows,
            "n_vars": len(cols),
        },
    )


def _correlation_fallback(
    numeric_or_episodes: pd.DataFrame | list[pd.DataFrame],
    threshold: float,
    reason: str,
) -> DiscoveryResult:
    episodes = numeric_or_episodes if isinstance(numeric_or_episodes, list) else [numeric_or_episodes]
    cols = list(episodes[0].columns) if episodes else []
    lagged_parts = []
    for ep in episodes:
        if len(ep) < 2:
            continue
        lagged = ep.shift(1).add_suffix("_lag1")
        lagged_parts.append(pd.concat([lagged, ep], axis=1).iloc[1:])
    if not lagged_parts:
        return DiscoveryResult(
            edges=set(),
            method="lagged-correlation fallback",
            note=f"PCMCI+ unavailable ({reason}). Insufficient samples for fallback.",
        )
    joined = pd.concat(lagged_parts, ignore_index=True)
    edges: set[tuple[str, str]] = set()
    lags: dict[tuple[str, str], int] = {}
    for source in cols:
        for target in cols:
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
