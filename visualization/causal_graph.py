"""Causal-graph rendering adapter."""

import networkx as nx
import plotly.graph_objects as go


def graph_figure(edges: set[tuple[str, str]]):
    graph = nx.DiGraph(edges)
    positions = nx.spring_layout(graph, seed=2)
    lines = []
    for start, end in graph.edges:
        lines.append(go.Scatter(x=[positions[start][0], positions[end][0]], y=[positions[start][1], positions[end][1]], mode="lines", line={"color": "#7f8c8d"}, hoverinfo="skip"))
    nodes = go.Scatter(x=[positions[node][0] for node in graph.nodes], y=[positions[node][1] for node in graph.nodes], mode="markers+text", text=list(graph.nodes), textposition="top center", marker={"size": 12, "color": "#1f77b4"})
    return go.Figure(lines + [nodes]).update_layout(showlegend=False, title="Exploratory graph")
