"""Minimal CSV/JSON operational-event ingestion and alignment.

Events are contextual inputs to the synthetic simulator. They are not automatically
interpreted as causal arrows: the scenario explicitly maps only supported event types
to mechanism changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS = {"time", "event_type"}
SUPPORTED_EVENTS = {
    "equipment_failure", "cleaning_completed", "cleaning_skipped",
    "maintenance_activity", "sensor_outage", "production_surge", "shutdown",
}


def load_events(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load timestamped events from CSV, JSON, or a dataframe and validate them."""
    if isinstance(source, pd.DataFrame):
        events = source.copy()
    else:
        path = Path(source)
        events = pd.read_json(path) if path.suffix.lower() == ".json" else pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Event data requires columns: {sorted(REQUIRED_COLUMNS)}; missing {sorted(missing)}")
    events["time"] = pd.to_numeric(events["time"], errors="raise").astype(int)
    unsupported = set(events["event_type"].dropna()) - SUPPORTED_EVENTS
    if unsupported:
        raise ValueError(f"Unsupported event types: {sorted(unsupported)}")
    return events.sort_values("time").reset_index(drop=True)


def align_events(data: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add binary contextual columns to time-series data without inventing effects."""
    aligned = data.copy()
    for event_type in SUPPORTED_EVENTS:
        moments = set(events.loc[events["event_type"] == event_type, "time"])
        aligned[f"event_{event_type}"] = aligned["time"].isin(moments).astype(int)
    return aligned


def event_rows(events: Iterable[dict[str, object]]) -> pd.DataFrame:
    """Convenience constructor for demos and reproducible experiments."""
    return load_events(pd.DataFrame(events))
