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
    graph_edges: set[tuple[str, str]] = field(default_factory=set)


def fit_mechanism(data: pd.DataFrame, target: str, parents: list[str]) -> MechanismModel:
    model = Ridge(alpha=1.0).fit(data[parents], data[target])
    return MechanismModel(target, tuple(parents), model)


def _node_bounds(node: str) -> tuple[float, float] | None:
    if node in STATE_BOUNDS:
        return STATE_BOUNDS[node]
    return (0.0, 1.0)


def fit_causal_twin(
    data: pd.DataFrame,
    edges: set[tuple[str, str]],
    lags_by_edge: Mapping[tuple[str, str], int | tuple[int, ...]] | None = None,
    *,
    include_self_lag: bool = True,
    max_lag: int = 1,
    nonlinear: bool = True,
) -> CausalMechanismTwin:
    """Fit per-node dynamic mechanisms along the causal graph's contemporaneous DAG order."""
    lags_by_edge = lags_by_edge or {}
    clean = data.select_dtypes("number").drop(columns=["time", "simulation", "hazard_index"], errors="ignore")
    clean = clean[[col for col in clean.columns if not col.startswith("event_")]]
    clean = clean.ffill().bfill()
    nodes = tuple(clean.columns)

    contemp_dag = nx.DiGraph()
    contemp_dag.add_nodes_from(nodes)
    parents_by_node: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for src, dst in sorted(edges):
        if src not in clean.columns or dst not in clean.columns or src == dst:
            continue
        lag_val = lags_by_edge.get((src, dst), 0)
        lag = min(lag_val) if isinstance(lag_val, (tuple, list, set)) else int(lag_val)
        lag = max(0, min(lag, max_lag))
        parents_by_node[dst].append((src, lag))
        if lag == 0:
            contemp_dag.add_edge(src, dst)

    while not nx.is_directed_acyclic_graph(contemp_dag):
        cycle = nx.find_cycle(contemp_dag)
        u, v = cycle[-1][0], cycle[-1][1]
        contemp_dag.remove_edge(u, v)
        parents_by_node[v] = [(src, 1 if src == u and lag == 0 else lag) for src, lag in parents_by_node[v]]

    topo_order = tuple(nx.topological_sort(contemp_dag))
    mechanisms: dict[str, DynamicNodeMechanism] = {}

    effective_max_lag = max(max_lag, 1 if include_self_lag else 0)
    for node in nodes:
        specs = list(dict.fromkeys(parents_by_node[node]))
        if include_self_lag and (node, 1) not in specs and node != OUTCOME:
            specs.append((node, 1))
        specs_tuple = tuple(specs)

        y_all = clean[node].iloc[effective_max_lag:].to_numpy(dtype=float)
        is_binary = node == OUTCOME or set(np.unique(y_all)).issubset({0.0, 1.0})
        bounds = None if is_binary else _node_bounds(node)

        if not specs_tuple:
            mean_val = float(np.mean(y_all))
            std_val = float(np.std(y_all))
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

        cols_X = []
        for parent, lag in specs_tuple:
            start = effective_max_lag - lag
            end = len(clean) - lag
            cols_X.append(clean[parent].iloc[start:end].to_numpy(dtype=float))
        X = np.column_stack(cols_X)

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

    initial_means = {col: float(clean[col].mean()) for col in nodes}
    return CausalMechanismTwin(
        nodes=nodes,
        topo_order=topo_order,
        mechanisms=mechanisms,
        max_lag=effective_max_lag,
        initial_means=initial_means,
        graph_edges=set(edges),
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
