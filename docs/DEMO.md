# Three-Minute Demo Script

1. **Live plant & scenario selector (30s):** Note that all signals and incidents are synthetic and NOT a reconstruction of any real event. Select `v3 (Wave 1)` in the sidebar and show observed material properties (`raw_material_moisture`, `particle_size_median`), airborne `dust_concentration` (`g/m^3`) separately from settled `dust_accumulation`, and latent internal summaries (`ignition_risk`, `hazard_index`).
2. **Correlation vs causation (30s):** On `Causal graph`, contrast Predictive RF feature importance (highlighting traps `vibration` and `temp_alarm_count`) with PCMCI+ discovered edges.
3. **Expanded causal graph (40s):** Show the 24 V3 ground-truth edges vs PCMCI+ learned edges, lag accuracy (`1.0`), moving-block bootstrap stability, and unoriented `o-o` links.
4. **What-if & learned causal twin (35s):** Adjust the 4 operator controls (`feed_rate`, `cleaning_frequency`, `fan_maintenance`, `grounding_quality`) and show matched-seed simulator `do()` effects propagating into both settled `dust_accumulation` and airborne `dust_concentration`.
5. **Minimum feasible candidate (25s):** On `Recommendations`, show the smallest feasible candidate in the evaluated discrete search space, cost proxy, and explicit infeasibility handling.
6. **Evidence & validation (20s):** Open `Evidence & Validation` to show V2 vs V3 comparison, Wave 1 ablations, null tests, and rolling-window fault monitoring reproduced from `scripts/run_benchmarks.py` and `scripts/run_wave1_benchmarks.py`.
