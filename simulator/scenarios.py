"""Scenario metadata shared by the simulator, engine, and dashboard."""

from dataclasses import dataclass

from .ground_truth import CONTROLLABLES, OUTCOME, TRUE_EDGES


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    controllables: tuple[str, ...]
    outcome: str
    true_edges: tuple[tuple[str, str], ...]


POWDER_HANDLING = Scenario(
    name="powder_handling_v1",
    description=(
        "A simulated powder-handling process inspired by publicly reported industrial "
        "risk factors; it is not a reconstruction of an actual incident."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES,
)
