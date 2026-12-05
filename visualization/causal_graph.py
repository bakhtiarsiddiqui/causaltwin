"""Causal-graph rendering adapter distinguishing discovered, undirected, and ground-truth edges."""

from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go


def graph_figure(
    edges: set[tuple[str, str]],
    stability: dict[tuple[str, str], float] | None = None,
    truth: set[tuple[str, str]] | None = None,
    *,
    undirected_edges: set[tuple[str, str]] | None = None,
    lag_by_edge: dict[tuple[str, str], int] | None = None,
):
    stability = stability or {}
    truth = truth or set()
    undirected_edges = undirected_edges or set()
    lag_by_edge = lag_by_edge or {}

    graph = nx.DiGraph(edges | truth)
    for u, v in undirected_edges:
        graph.add_edge(u, v)

    if len(graph.nodes) == 0:
        return go.Figure().update_layout(title="No graph edges discovered")

    positions = nx.spring_layout(graph, seed=2, k=0.9)
    traces = []

    categories = [
        ("Matched true edge (TP)", "#2ca02c", "solid", edges & truth),
        ("Unmatched discovered edge (FP)", "#d62728", "solid", edges - truth),
        ("Missed declared truth (FN)", "#7f7f7f", "dot", truth - edges),
        ("Undirected Markov-equiv (o-o/x-x)", "#ff7f0e", "dash", undirected_edges),
    ]

    for label, color, dash, edge_set in categories:
        first = True
        for start, end in sorted(edge_set):
            edge = (start, end)
            stab = stability.get(edge, 0.35 if edge in edges else 0.25)
            lag_txt = f"lag={lag_by_edge[edge]}" if edge in lag_by_edge else "declared"
            width = 1.5 + 4.0 * stab if edge in edges else 1.5
            traces.append(
                go.Scatter(
                    x=[positions[start][0], positions[end][0]],
                    y=[positions[start][1], positions[end][1]],
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    showlegend=first,
                    line={"color": color, "width": width, "dash": dash},
                    hovertemplate=(
                        f"{start} -> {end}<br>{label}<br>{lag_txt}"
                        + (f"<br>bootstrap stability={stab:.2f}" if edge in stability else "")
                        + "<extra></extra>"
                    ),
                )
            )
            first = False

    nodes = go.Scatter(
        x=[positions[node][0] for node in graph.nodes],
        y=[positions[node][1] for node in graph.nodes],
        mode="markers+text",
        text=list(graph.nodes),
        textposition="top center",
        name="Variables",
        marker={"size": 12, "color": "#1f77b4"},
    )
    traces.append(nodes)
    return go.Figure(traces).update_layout(
        showlegend=True,
        legend={"orientation": "h", "y": -0.15},
        title="Discovered candidate edges vs declared simulator ground truth",
        margin={"t": 50, "b": 60, "l": 20, "r": 20},
    )
