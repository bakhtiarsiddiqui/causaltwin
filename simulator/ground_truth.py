"""Declared causal structures and variable metadata for versioned synthetic scenarios."""

from __future__ import annotations

# Frozen v1 declared edges preserved for historical baseline comparison.
TRUE_EDGES_V1: tuple[tuple[str, str], ...] = (
    ("production_rate", "feed_rate"),
    ("production_rate", "vibration"),
    ("ambient_humidity", "dust_accumulation"),
    ("ambient_humidity", "static_charge"),
    ("feed_rate", "dust_accumulation"),
    ("feed_rate", "dryer_temp"),
    ("cleaning_frequency", "dust_accumulation"),
    ("fan_maintenance", "airflow"),
    ("airflow", "dryer_temp"),
    ("grounding_quality", "static_charge"),
    ("dryer_temp", "ignition_risk"),
    ("static_charge", "ignition_risk"),
    ("dust_accumulation", "explosion"),
    ("ignition_risk", "explosion"),
    ("sensor_drift", "reported_dryer_temp"),
    ("dryer_temp", "reported_dryer_temp"),
    ("vibration", "temp_alarm_count"),
    ("reported_dryer_temp", "temp_alarm_count"),
)

# Frozen v2 ground-truth edges with exact structural time lags (tau in {0, 1}).
TRUE_EDGES_V2_WITH_LAGS: dict[tuple[str, str], int] = {
    ("production_rate", "feed_rate"): 0,
    ("production_rate", "vibration"): 0,
    ("fan_maintenance", "vibration"): 0,
    ("fan_maintenance", "airflow"): 1,
    ("feed_rate", "dust_accumulation"): 1,
    ("ambient_humidity", "dust_accumulation"): 1,
    ("cleaning_frequency", "dust_accumulation"): 1,
    ("feed_rate", "dryer_temp"): 1,
    ("airflow", "dryer_temp"): 1,
    ("ambient_humidity", "static_charge"): 1,
    ("grounding_quality", "static_charge"): 1,
    ("dryer_temp", "ignition_risk"): 0,
    ("static_charge", "ignition_risk"): 0,
    ("dryer_temp", "reported_dryer_temp"): 0,
    ("sensor_drift", "reported_dryer_temp"): 0,
    ("vibration", "temp_alarm_count"): 0,
    ("reported_dryer_temp", "temp_alarm_count"): 0,
    ("dust_accumulation", "explosion"): 0,
    ("ignition_risk", "explosion"): 0,
}

TRUE_EDGES_V2: tuple[tuple[str, str], ...] = tuple(TRUE_EDGES_V2_WITH_LAGS.keys())

# Wave 1 v3 ground-truth edges: frozen v2 plus material properties and airborne dust concentration.
TRUE_EDGES_V3_WITH_LAGS: dict[tuple[str, str], int] = {
    **TRUE_EDGES_V2_WITH_LAGS,
    ("raw_material_moisture", "dust_concentration"): 1,
    ("particle_size_median", "dust_concentration"): 1,
    ("feed_rate", "dust_concentration"): 1,
    ("airflow", "dust_concentration"): 1,
    ("dust_concentration", "explosion"): 0,
}

TRUE_EDGES_V3: tuple[tuple[str, str], ...] = tuple(TRUE_EDGES_V3_WITH_LAGS.keys())

# Default exports remain aligned with frozen v2 for backward compatibility.
TRUE_EDGES: tuple[tuple[str, str], ...] = TRUE_EDGES_V2
TRUE_EDGES_WITH_LAGS: dict[tuple[str, str], int] = TRUE_EDGES_V2_WITH_LAGS

CONTROLLABLES: tuple[str, ...] = (
    "feed_rate",
    "cleaning_frequency",
    "fan_maintenance",
    "grounding_quality",
)

CONTROL_DEFAULTS: dict[str, float] = {
    "feed_rate": 0.56,
    "cleaning_frequency": 0.55,
    "fan_maintenance": 0.65,
    "grounding_quality": 0.68,
}

CONTROL_BOUNDS: dict[str, tuple[float, float]] = {
    "feed_rate": (0.15, 0.95),
    "cleaning_frequency": (0.10, 1.00),
    "fan_maintenance": (0.10, 1.00),
    "grounding_quality": (0.10, 1.00),
}

# Physical/simulation bounds for observable variables in v2/v3.
STATE_BOUNDS: dict[str, tuple[float, float] | None] = {
    "production_rate": (0.0, 1.0),
    "ambient_humidity": (0.0, 1.0),
    "raw_material_moisture": (0.0, 15.0),
    "particle_size_median": (1.0, 1000.0),
    "feed_rate": (0.0, 1.0),
    "cleaning_frequency": (0.0, 1.0),
    "fan_maintenance": (0.0, 1.0),
    "grounding_quality": (0.0, 1.0),
    "airflow": (0.0, 1.0),
    "dust_accumulation": (0.0, 1.0),
    "dust_concentration": (0.0, 150.0),
    "dryer_temp": (0.0, 1.0),
    "sensor_drift": None,
    "static_charge": (0.0, 1.0),
    "ignition_risk": (0.0, 1.0),
    "reported_dryer_temp": (0.0, 1.0),
    "vibration": (0.0, 1.0),
    "temp_alarm_count": (0.0, 2.0),
}

WAVE1_VARIABLES: tuple[str, ...] = (
    "raw_material_moisture",
    "particle_size_median",
    "dust_concentration",
)

VARIABLE_METADATA: dict[str, dict[str, object]] = {
    "raw_material_moisture": {
        "unit": "% w/w",
        "bounds": (0.0, 15.0),
        "role": "material_property",
        "observable": True,
        "controllable": False,
        "description": "Incoming feedstock moisture percentage by mass; suppresses airborne dust generation nonlinearly.",
    },
    "particle_size_median": {
        "unit": "um",
        "bounds": (1.0, 1000.0),
        "role": "material_property",
        "observable": True,
        "controllable": False,
        "description": "Median particle diameter (d50) of feedstock; finer particles increase airborne dust potential.",
    },
    "dust_concentration": {
        "unit": "g/m^3",
        "bounds": (0.0, 150.0),
        "role": "process_state",
        "observable": True,
        "controllable": False,
        "description": "Airborne suspended combustible dust concentration, distinct from settled dust_accumulation.",
    },
    "dust_accumulation": {
        "unit": "normalized [0-1]",
        "bounds": (0.0, 1.0),
        "role": "process_state",
        "observable": True,
        "controllable": False,
        "description": "Settled combustible dust load on surfaces/equipment.",
    },
    "hazard_index": {
        "unit": "normalized [0-1]",
        "bounds": (0.0, 1.0),
        "role": "latent_evaluation_summary",
        "observable": False,
        "controllable": False,
        "description": "Internal simulator fuel * ignition_risk summary excluded from causal discovery.",
    },
}

CORRELATION_TRAPS: tuple[str, ...] = ("vibration", "temp_alarm_count")
OUTCOME = "explosion"


def get_true_edges(version: str = "v2") -> tuple[tuple[str, str], ...]:
    """Return declared directed edges for a specific scenario version."""
    if version == "v1":
        return TRUE_EDGES_V1
    if version == "v2":
        return TRUE_EDGES_V2
    if version == "v3":
        return TRUE_EDGES_V3
    raise ValueError(f"Unknown scenario version: {version!r}")


def get_true_lags(version: str = "v2") -> dict[tuple[str, str], int]:
    """Return declared causal lags for a specific scenario version."""
    if version == "v1":
        return {edge: 0 for edge in TRUE_EDGES_V1}
    if version == "v2":
        return dict(TRUE_EDGES_V2_WITH_LAGS)
    if version == "v3":
        return dict(TRUE_EDGES_V3_WITH_LAGS)
    raise ValueError(f"Unknown scenario version: {version!r}")
