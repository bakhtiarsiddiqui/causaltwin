"""Evaluation helpers for honest comparisons against declared simulator truth."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphMetrics:
    precision: float
    recall: float
    f1: float


def score_graph(learned: set[tuple[str, str]], truth: set[tuple[str, str]]) -> GraphMetrics:
    matched = len(learned & truth)
    precision = matched / len(learned) if learned else 0.0
    recall = matched / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return GraphMetrics(precision, recall, f1)
