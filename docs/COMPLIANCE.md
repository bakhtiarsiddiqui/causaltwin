# Challenge Compliance Matrix

| Requirement | Status | Code Evidence | Verification Status |
| --- | --- | --- | --- |
| Heterogeneous time series & operational event data | Implemented and verified | `engine/events.py`, `simulator/core.py` | Unit tests verify event alignment and V1/V2/V3 simulation; contextual events are excluded from discovery collinearity. |
| Wave 1 material & airborne dust expansion (`v3`) | Implemented and verified | `simulator/core.py`, `simulator/ground_truth.py`, `docs/VARIABLE_DICTIONARY.md` | Verified `raw_material_moisture` (`% w/w`), `particle_size_median` (`um`), and `dust_concentration` (`g/m^3`) bounds, mechanisms, and 5 new causal edges while preserving V1/V2. |
| Dynamic causal representation | Implemented and verified | `engine/dynamics.py` | Tested across clean baseline (0 false alerts) and fault/shift scenarios (`artifacts/rolling_faults.csv`, `v2_vs_v3_summary.json`). |
| Causal-relationship discovery | Implemented and verified on `v2` & `v3` | `engine/discovery.py`, `engine/evaluation.py` | 20 held-out seeds (`2000–2019`) mean F1 `0.9426` (V2) / `0.9038` (V3), lag accuracy `1.000`, temporal & full null tests passed (`null_test.json`, `v3_null_test.json`). |
| Correlation vs intervention (traps) | Implemented and verified | `engine/baseline.py`, `engine/interventions.py` | Verified `do(vibration=0)` and `do(temp_alarm_count=0)` produce `0.0` ATE on both V2 and V3. |
| What-if / downstream effects & learned twin | Implemented and verified | `engine/interventions.py`, `engine/mechanisms.py` | Verified V2 & V3 matched-CRN `do()` rollouts and learned `CausalMechanismTwin` evaluation (`v2_vs_v3_summary.json`, `v3_ablation_summary.json`). |
| Minimum effective intervention | Implemented (bounded discrete grid) | `engine/recommender.py` | Restricted strictly to 4 operator controls; rejects material properties; explicit infeasible (`None`) outcome tested. |
| Simulated working demonstration | Implemented and verified | `app.py`, `visualization/` | Five-tab Streamlit dashboard supports `v3` / `v2` / `v1` and passes end-to-end render tests (`test_dashboard_renders_without_errors`). |

## Honest Interpretation

All claims apply exclusively to the declared synthetic simulators (`v1`, `v2`, `v3`) and have not been validated on real industrial plant data. Bootstrap stability reflects intra-episode block-resample consistency, not causal probability. Stored `confidence_interval` values represent empirical 2.5th–97.5th trajectory quantile intervals across simulated rollouts (trajectory variation), distinct from Monte Carlo mean standard error (`mean_standard_error`) and graph/mechanism estimation uncertainty.
