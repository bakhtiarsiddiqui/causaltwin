"""Per-node structural mechanism models fitted on a causal graph for do() estimation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from simulator.ground_truth import OUTCOME, STATE_BOUNDS


@dataclass
class MechanismModel:
    target: str
    parents: tuple[str, ...]
    model: Ridge


@dataclass
class DynamicNodeMechanism:
    """Structural mechanism for a node with optional lagged and contemporaneous parents."""

    target: str
    feature_specs: tuple[tuple[str, int], ...]
    model: object
    residual_std: float
    is_binary: bool = False
    bounds: tuple[float, float] | None = (0.0, 1.0)
    constant_prob: float | None = None


@dataclass
class CausalMechanismTwin:
    """Fitted structural causal twin for observational do() rollout simulation."""

    nodes: tuple[str, ...]
    topo_order: tuple[str, ...]
    mechanisms: dict[str, DynamicNodeMechanism]
    max_lag: int
    initial_means: dict[str, float]
    # Original input edges passed to fit_causal_twin (preserved unmodified).
    graph_edges: set[tuple[str, str]] = field(default_factory=set)
    # Actual edges retained in fitted mechanisms after cycle resolution / column checks.
    effective_edges: set[tuple[str, str]] = field(default_factory=set)
    assumptions: dict[str, object] = field(default_factory=dict)


def fit_mechanism(data: pd.DataFrame, target: str, parents: list[str]) -> MechanismModel:
    model = Ridge(alpha=1.0).fit(data[parents], data[target])
    return MechanismModel(target, tuple(parents), model)


def _node_bounds(node: str) -> tuple[float, float] | None:
    if node in STATE_BOUNDS:
        return STATE_BOUNDS[node]
    return (0.0, 1.0)


_VALID_IMPUTATION_POLICIES: tuple[str, ...] = (
    "causal_ffill_drop_leading",
    "causal_ffill_zero",
    "drop_missing",
)


def _validate_episode_timestamps(df: pd.DataFrame, time_col: str | None, label: str) -> None:
    """Validate strictly increasing non-missing timestamps when ``time_col`` is present."""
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


def _split_clean_episodes(
    data: pd.DataFrame,
    episode_col: str | None,
    time_col: str | None,
    imputation_policy: str,
) -> list[pd.DataFrame]:
    """Partition mechanism training data into per-episode numeric frames using causal imputation."""
    if imputation_policy not in _VALID_IMPUTATION_POLICIES:
        raise ValueError(
            f"Unsupported imputation_policy {imputation_policy!r}; expected one of {_VALID_IMPUTATION_POLICIES}."
        )
    drop_cols = ["hazard_index"]
    if time_col:
        drop_cols.append(time_col)
    if episode_col:
        drop_cols.append(episode_col)

    def _clean_frame(df: pd.DataFrame, ep_label: str) -> pd.DataFrame:
        _validate_episode_timestamps(df, time_col, ep_label)
        cleaned = df.select_dtypes("number").drop(columns=drop_cols, errors="ignore")
        cleaned = cleaned[[col for col in cleaned.columns if not col.startswith("event_")]]
        if imputation_policy == "causal_ffill_drop_leading":
            return cleaned.ffill()
        if imputation_policy == "causal_ffill_zero":
            return cleaned.ffill().fillna(0.0)
        return cleaned

    if episode_col and episode_col in data.columns:
        if data[episode_col].isna().any():
            n_miss = int(data[episode_col].isna().sum())
            raise ValueError(
                f"Episode column {episode_col!r} contains {n_miss} missing identifier(s); cannot silently discard rows."
            )
        return [_clean_frame(group, str(ep_id)) for ep_id, group in data.groupby(episode_col, sort=False)]
    return [_clean_frame(data, "single")]


def fit_causal_twin(
    data: pd.DataFrame,
    edges: set[tuple[str, str]],
    lags_by_edge: Mapping[tuple[str, str], int | tuple[int, ...]] | None = None,
    *,
    include_self_lag: bool = True,
    max_lag: int = 1,
    nonlinear: bool = True,
    episode_col: str | None = "simulation",
    time_col: str | None = "time",
    imputation_policy: str = "causal_ffill_drop_leading",
) -> CausalMechanismTwin:
    """Fit per-node dynamic mechanisms along the causal graph's contemporaneous DAG order.

    Constructs lagged design matrices strictly within each validated episode using a
    causal-only imputation policy (no backward-fill from future steps), preserves all
    valid discovered lags, and keeps ``graph_edges`` distinct from ``effective_edges``.
    """
    lags_by_edge = lags_by_edge or {}
    original_edges = set(edges)
    episodes = _split_clean_episodes(data, episode_col, time_col, imputation_policy)
    if not episodes:
        raise ValueError("No numeric observations available to fit causal twin.")
    nodes = tuple(episodes[0].columns)

    contemp_dag = nx.DiGraph()
    contemp_dag.add_nodes_from(nodes)
    parents_by_node: dict[str, list[tuple[str, int]]] = defaultdict(list)
    max_discovered_lag = 0
    preserved_multi_lags: list[str] = []
    ignored_edges: list[dict[str, object]] = []

    for src, dst in sorted(original_edges):
        if src == dst:
            ignored_edges.append({"edge": (src, dst), "reason": "self_link_excluded"})
            continue
        if src not in nodes or dst not in nodes:
            ignored_edges.append({"edge": (src, dst), "reason": "node_missing_from_observations"})
            continue
        raw_lag = lags_by_edge.get((src, dst), 0)
        if isinstance(raw_lag, (tuple, list, set)):
            lag_list = sorted({max(0, int(val)) for val in raw_lag}) or [0]
        else:
            lag_list = [max(0, int(raw_lag))]
        if len(lag_list) > 1 or max(lag_list) > 1:
            preserved_multi_lags.append(f"{src}->{dst}:{lag_list}")
        for lag in lag_list:
            max_discovered_lag = max(max_discovered_lag, lag)
            parents_by_node[dst].append((src, lag))
            if lag == 0:
                contemp_dag.add_edge(src, dst)

    cycle_resolutions: list[dict[str, object]] = []
    while not nx.is_directed_acyclic_graph(contemp_dag):
        cycle = nx.find_cycle(contemp_dag)
        u, v = cycle[-1][0], cycle[-1][1]
        contemp_dag.remove_edge(u, v)
        parents_by_node[v] = [(src, lag) for src, lag in parents_by_node[v] if not (src == u and lag == 0)]
        cycle_resolutions.append({
            "removed_contemporaneous_edge": (u, v),
            "lag": 0,
            "reason": "Contemporaneous cycle broken for sequential topological rollout without fabricating a lagged edge.",
        })

    topo_order = tuple(nx.topological_sort(contemp_dag))
    effective_edges: set[tuple[str, str]] = {
        (src, dst)
        for dst in nodes
        for src, _ in parents_by_node[dst]
    }
    mechanisms: dict[str, DynamicNodeMechanism] = {}

    effective_max_lag = max(max_lag, max_discovered_lag, 1 if include_self_lag else 0)
    valid_episodes = [ep for ep in episodes if len(ep) > effective_max_lag]
    if not valid_episodes:
        raise ValueError(
            f"All episodes have length <= effective_max_lag ({effective_max_lag}); cannot construct lagged features."
        )

    dropped_missing_samples: dict[str, int] = {}
    for node in nodes:
        specs = list(dict.fromkeys(parents_by_node[node]))
        if include_self_lag and (node, 1) not in specs and node != OUTCOME:
            specs.append((node, 1))
        specs_tuple = tuple(specs)

        y_parts = [ep[node].iloc[effective_max_lag:].to_numpy(dtype=float) for ep in valid_episodes]
        y_all = np.concatenate(y_parts)
        is_binary = node == OUTCOME or set(np.unique(y_all[~np.isnan(y_all)])).issubset({0.0, 1.0})
        bounds = None if is_binary else _node_bounds(node)

        if not specs_tuple:
            valid_y = y_all[~np.isnan(y_all)]
            if len(valid_y) == 0:
                raise ValueError(f"Node {node!r} has no valid non-missing observations after causal imputation.")
            dropped_missing_samples[node] = int(np.isnan(y_all).sum())
            mean_val = float(np.mean(valid_y))
            std_val = float(np.std(valid_y))
            mechanisms[node] = DynamicNodeMechanism(
                target=node,
                feature_specs=(),
                model=None,
                residual_std=std_val,
                is_binary=is_binary,
                bounds=bounds,
                constant_prob=mean_val,
            )
            continue

        X_parts = []
        for ep in valid_episodes:
            cols_X = []
            for parent, lag in specs_tuple:
                start = effective_max_lag - lag
                end = len(ep) - lag
                cols_X.append(ep[parent].iloc[start:end].to_numpy(dtype=float))
            X_parts.append(np.column_stack(cols_X))
        X = np.vstack(X_parts)

        valid_mask = (~np.isnan(y_all)) & (~np.isnan(X).any(axis=1))
        dropped_count = int((~valid_mask).sum())
        if dropped_count > 0:
            dropped_missing_samples[node] = dropped_count
        X = X[valid_mask]
        y_all = y_all[valid_mask]
        if len(y_all) == 0:
            raise ValueError(
                f"Node {node!r} has no complete lagged samples under imputation policy {imputation_policy!r}."
            )

        if is_binary:
            unique_classes = np.unique(y_all)
            if len(unique_classes) < 2:
                mechanisms[node] = DynamicNodeMechanism(
                    target=node,
                    feature_specs=specs_tuple,
                    model=None,
                    residual_std=0.0,
                    is_binary=True,
                    bounds=None,
                    constant_prob=float(unique_classes[0]),
                )
                continue
            if nonlinear:
                clf = make_pipeline(
                    PolynomialFeatures(degree=2, include_bias=False),
                    StandardScaler(),
                    LogisticRegression(C=10.0, max_iter=500, random_state=0),
                )
            else:
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=10.0, max_iter=500, random_state=0),
                )
            clf.fit(X, y_all.astype(int))
            mechanisms[node] = DynamicNodeMechanism(
                target=node,
                feature_specs=specs_tuple,
                model=clf,
                residual_std=0.0,
                is_binary=True,
                bounds=None,
            )
        else:
            if nonlinear and node == "dust_concentration":
                reg = make_pipeline(
                    PolynomialFeatures(degree=2, include_bias=False),
                    StandardScaler(),
                    Ridge(alpha=5.0),
                )
            else:
                reg = Ridge(alpha=0.5)
            reg.fit(X, y_all)
            preds = reg.predict(X)
            res_std = float(np.std(y_all - preds))
            mechanisms[node] = DynamicNodeMechanism(
                target=node,
                feature_specs=specs_tuple,
                model=reg,
                residual_std=res_std,
                is_binary=False,
                bounds=bounds,
            )

    combined_clean = pd.concat(valid_episodes, ignore_index=True)
    initial_means = {col: float(combined_clean[col].dropna().mean()) for col in nodes}
    return CausalMechanismTwin(
        nodes=nodes,
        topo_order=topo_order,
        mechanisms=mechanisms,
        max_lag=effective_max_lag,
        initial_means=initial_means,
        graph_edges=original_edges,
        effective_edges=effective_edges,
        assumptions={
            "episode_aware": True,
            "episode_col": episode_col if (episode_col and episode_col in data.columns) else None,
            "time_col": time_col if (time_col and time_col in data.columns) else None,
            "n_episodes": len(valid_episodes),
            "imputation_policy": imputation_policy,
            "imputation_uses_future": False,
            "dropped_missing_samples_by_node": dropped_missing_samples,
            "max_lag_used": effective_max_lag,
            "preserved_multi_lags": preserved_multi_lags,
            "ignored_edges": ignored_edges,
            "cycle_resolutions": cycle_resolutions,
        },
    )


def rollout_twin_intervention(
    twin: CausalMechanismTwin,
    interventions: Mapping[str, float] | None = None,
    *,
    n_simulations: int = 30,
    n_steps: int = 400,
    seed: int = 19,
    warmup: int = 50,
) -> tuple[float, tuple[float, float], pd.Series, pd.Series]:
    """Simulate do() rollouts using the learned CausalMechanismTwin, vectorized across simulations."""
    interventions = interventions or {}
    downstream_cols = [
        c
        for c in ("dust_accumulation", "dust_concentration", "airflow", "dryer_temp", "static_charge", "ignition_risk")
        if c in twin.nodes
    ]
    eff_warmup = min(warmup, max(0, n_steps - 1))
    total_len = twin.max_lag + n_steps

    history: dict[str, np.ndarray] = {}
    for node in twin.nodes:
        arr = np.empty((n_simulations, total_len), dtype=float)
        arr[:, :twin.max_lag] = twin.initial_means[node]
        history[node] = arr

    rngs = [np.random.default_rng(seed + sim_idx) for sim_idx in range(n_simulations)]

    for t in range(n_steps):
        idx = twin.max_lag + t
        for node in twin.topo_order:
            mech = twin.mechanisms[node]
            sigma = max(mech.residual_std, 1e-6)
            eps = np.array([rng.normal(0.0, sigma) for rng in rngs], dtype=float)
            u_draw = np.array([rng.random() for rng in rngs], dtype=float)

            if node in interventions:
                history[node][:, idx] = float(interventions[node])
                continue

            if mech.model is None:
                base = mech.constant_prob if mech.constant_prob is not None else twin.initial_means[node]
                if mech.is_binary:
                    history[node][:, idx] = (u_draw < base).astype(float)
                else:
                    val = base + eps
                    if mech.bounds is not None:
                        val = np.clip(val, mech.bounds[0], mech.bounds[1])
                    history[node][:, idx] = val
                continue

            X_batch = np.column_stack([
                history[parent][:, idx - lag]
                for parent, lag in mech.feature_specs
            ])
            if mech.is_binary:
                probs = mech.model.predict_proba(X_batch)[:, 1]
                history[node][:, idx] = (u_draw < probs).astype(float)
            else:
                if isinstance(mech.model, Ridge):
                    pred = X_batch @ mech.model.coef_ + mech.model.intercept_
                else:
                    pred = mech.model.predict(X_batch)
                pred = pred + eps
                if node == "temp_alarm_count":
                    history[node][:, idx] = np.clip(np.round(pred), 0.0, 2.0)
                elif mech.bounds is not None:
                    history[node][:, idx] = np.clip(pred, mech.bounds[0], mech.bounds[1])
                else:
                    history[node][:, idx] = pred

    post_slice = slice(twin.max_lag + eff_warmup, total_len)
    if OUTCOME in history:
        rates = history[OUTCOME][:, post_slice].mean(axis=1)
    else:
        rates = np.zeros(n_simulations, dtype=float)
    rate_series = pd.Series(rates)
    interval = (float(np.quantile(rate_series, 0.025)), float(np.quantile(rate_series, 0.975)))
    downstream_means = pd.Series({
        c: float(history[c][:, post_slice].mean())
        for c in downstream_cols
    })
    return float(rate_series.mean()), interval, rate_series, downstream_means
