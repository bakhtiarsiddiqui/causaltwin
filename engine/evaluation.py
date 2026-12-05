"""Evaluation helpers for honest comparisons against declared simulator truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class GraphMetrics:
    precision: float
    recall: float
    f1: float
    shd: int = 0
    lag_accuracy: float | None = None
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    reversals: int = 0


def score_graph(
    learned: set[tuple[str, str]],
    truth: set[tuple[str, str]],
    *,
    learned_lags: Mapping[tuple[str, str], int | tuple[int, ...]] | None = None,
    true_lags: Mapping[tuple[str, str], int] | None = None,
) -> GraphMetrics:
    """Compute precision, recall, F1, directed SHD, and optional lag match accuracy.

    SHD counts each reversed pair ``(u, v) in truth`` and ``(v, u) in learned``
    (where neither correct direction was learned nor reverse was true) as 1 edit,
    plus 1 for each remaining missing or extra directed edge.
    """
    tp_edges = learned & truth
    fp_edges = learned - truth
    fn_edges = truth - learned

    matched = len(tp_edges)
    precision = matched / len(learned) if learned else 0.0
    recall = matched / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    reversals = sum(1 for (u, v) in fn_edges if (v, u) in fp_edges)
    shd = len(fn_edges) + len(fp_edges) - reversals

    lag_accuracy: float | None = None
    if learned_lags is not None and true_lags is not None:
        if tp_edges:
            correct_lags = 0
            for edge in tp_edges:
                if edge not in true_lags or edge not in learned_lags:
                    continue
                val = learned_lags[edge]
                if isinstance(val, (tuple, list, set)):
                    if true_lags[edge] in val:
                        correct_lags += 1
                elif val == true_lags[edge]:
                    correct_lags += 1
            lag_accuracy = correct_lags / len(tp_edges)
        else:
            lag_accuracy = 0.0

    return GraphMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        shd=shd,
        lag_accuracy=lag_accuracy,
        true_positives=matched,
        false_positives=len(fp_edges),
        false_negatives=len(fn_edges),
        reversals=reversals,
    )
