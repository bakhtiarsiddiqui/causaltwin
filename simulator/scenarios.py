"""Versioned scenario metadata shared by the simulator, engine, and dashboard."""

from dataclasses import dataclass

from .ground_truth import (
    CONTROLLABLES,
    OUTCOME,
    TRUE_EDGES_V1,
    TRUE_EDGES_V2,
    TRUE_EDGES_V2_WITH_LAGS,
    TRUE_EDGES_V3,
    TRUE_EDGES_V3_WITH_LAGS,
)


@dataclass(frozen=True)
class Scenario:
    name: str
    version: str
    split: str
    description: str
    controllables: tuple[str, ...]
    outcome: str
    true_edges: tuple[tuple[str, str], ...]
    true_lags: dict[tuple[str, str], int]
    seed_range: tuple[int, ...]


POWDER_HANDLING_V1 = Scenario(
    name="powder_handling_v1",
    version="v1",
    split="frozen_baseline",
    description=(
        "Frozen v1 synthetic powder-handling scenario preserved for historical comparison "
        "only; all cross-variable links were contemporaneous and baseline explosion rate was ~0."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES_V1,
    true_lags={edge: 0 for edge in TRUE_EDGES_V1},
    seed_range=tuple(range(20)),
)

POWDER_HANDLING_V2_DEV = Scenario(
    name="powder_handling_v2_dev",
    version="v2",
    split="development",
    description=(
        "Frozen v2 simulated powder-handling process with true lag-1 physical state "
        "transitions, contemporaneous sensing/ignition, nonlinear hazard, threshold alarms, "
        "and correlation traps. Synthetic only; not a real-incident reconstruction."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES_V2,
    true_lags=TRUE_EDGES_V2_WITH_LAGS,
    seed_range=tuple(range(20)),
)

POWDER_HANDLING_V2_EVAL = Scenario(
    name="powder_handling_v2_eval",
    version="v2",
    split="held_out_eval",
    description=(
        "Held-out evaluation split for powder_handling_v2 using disjoint seeds (1000-1019); "
        "never used for tuning."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES_V2,
    true_lags=TRUE_EDGES_V2_WITH_LAGS,
    seed_range=tuple(range(1000, 1020)),
)

POWDER_HANDLING_V3_DEV = Scenario(
    name="powder_handling_v3_dev",
    version="v3",
    split="development",
    description=(
        "Wave 1 expanded synthetic powder-handling process adding raw_material_moisture (% w/w), "
        "particle_size_median (um), and airborne dust_concentration (g/m^3). Synthetic only; not validated on real plant data."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES_V3,
    true_lags=TRUE_EDGES_V3_WITH_LAGS,
    seed_range=tuple(range(20)),
)

POWDER_HANDLING_V3_EVAL = Scenario(
    name="powder_handling_v3_eval",
    version="v3",
    split="held_out_eval",
    description=(
        "Held-out evaluation split for Wave 1 powder_handling_v3 using disjoint seeds (2000-2019); "
        "never used for tuning."
    ),
    controllables=CONTROLLABLES,
    outcome=OUTCOME,
    true_edges=TRUE_EDGES_V3,
    true_lags=TRUE_EDGES_V3_WITH_LAGS,
    seed_range=tuple(range(2000, 2020)),
)

SCENARIOS_BY_NAME: dict[str, Scenario] = {
    s.name: s
    for s in (
        POWDER_HANDLING_V1,
        POWDER_HANDLING_V2_DEV,
        POWDER_HANDLING_V2_EVAL,
        POWDER_HANDLING_V3_DEV,
        POWDER_HANDLING_V3_EVAL,
    )
}

POWDER_HANDLING = POWDER_HANDLING_V2_DEV


def get_scenario(name_or_version: str) -> Scenario:
    """Resolve a scenario by exact name or version string."""
    if name_or_version in SCENARIOS_BY_NAME:
        return SCENARIOS_BY_NAME[name_or_version]
    aliases = {
        "v1": POWDER_HANDLING_V1,
        "v2": POWDER_HANDLING_V2_DEV,
        "v3": POWDER_HANDLING_V3_DEV,
    }
    if name_or_version in aliases:
        return aliases[name_or_version]
    raise ValueError(f"Unknown scenario: {name_or_version!r}")
