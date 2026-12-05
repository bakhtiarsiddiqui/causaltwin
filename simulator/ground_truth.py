"""Declared causal structure for the simulated scenario (not real-incident evidence)."""

TRUE_EDGES: tuple[tuple[str, str], ...] = (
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

CONTROLLABLES = ("feed_rate", "cleaning_frequency", "fan_maintenance", "grounding_quality")
OUTCOME = "explosion"
