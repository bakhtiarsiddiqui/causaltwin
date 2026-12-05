# Variable Dictionary, Scenario Specifications & Causal Graph (`powder_handling_v1` / `v2` / `v3`)

All scenarios, variables, structural equations, and outcomes are **100% synthetic** and have **not** been validated against real industrial plant data. CausalTwin does not reconstruct or claim prevention of any real-world industrial accident.

---

## 1. Scenario Version History

| Version | Status | Seeds (Dev / Eval) | Variables | True Directed Edges | Purpose |
| --- | --- | --- | --- | --- | --- |
| `powder_handling_v1` | Frozen | `0–19` | 15 process + 7 event flags | 18 (lag 0) | Preserved original baseline for historical regression audit. |
| `powder_handling_v2` | Frozen | `0–19` / `1000–1019` | 15 process + 7 event flags | 19 (11 lag-0, 8 lag-1) | Frozen calibrated benchmark with lag-1 physical state transitions and matched-CRN `do()`. |
| `powder_handling_v3` | Active (Wave 1) | `0–19` / `2000–2019` | 18 process + 7 event flags | 24 (12 lag-0, 12 lag-1) | Wave 1 expansion adding `raw_material_moisture`, `particle_size_median`, and airborne `dust_concentration`. |

---

## 2. Wave 1 New Variable Specifications

| Variable | Unit | Bounds | Role | Observable? | Operator Controllable? | Physical Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| `raw_material_moisture` | `% w/w` | `[0.0, 15.0]` | Exogenous material property | Yes | **No** | Liquid-bridge cohesion suppresses airborne dust generation nonlinearly as moisture rises. |
| `particle_size_median` | `um` | `[1.0, 1000.0]` | Exogenous material property (`d50` median, not full PSD) | Yes | **No** | Finer particles remain suspended longer and generate higher airborne dust concentration than coarse granules. |
| `dust_concentration` | `g/m^3` | `[0.0, 150.0]` | Airborne combustible dust state | Yes | **No** | Airborne suspended combustible dust; distinct from settled surface `dust_accumulation` (`[0, 1]`). |

### Complete Classification Summary (`v3`)

- **Exogenous drivers / material properties (observable, non-controllable)**: `production_rate` (`[0, 1]`), `ambient_humidity` (`[0, 1]`), `raw_material_moisture` (`[0, 15] % w/w`), `particle_size_median` (`[1, 1000] um`).
- **Operator controllables (observable, controllable)**: `feed_rate` (`[0.15, 0.95]`), `cleaning_frequency` (`[0.10, 1.00]`), `fan_maintenance` (`[0.10, 1.00]`), `grounding_quality` (`[0.10, 1.00]`).
- **Process states (observable, non-controllable)**: `airflow` (`[0, 1]`), `dust_accumulation` (`[0, 1]`, settled), `dust_concentration` (`[0, 150] g/m^3`, airborne), `dryer_temp` (`[0, 1]`), `static_charge` (`[0, 1]`), `sensor_drift` (unbounded sensor offset), `reported_dryer_temp` (`[0, 1]`).
- **Correlation traps (observable, zero `do()` effect on `explosion`)**: `vibration` (`[0, 1]`), `temp_alarm_count` (`{0, 1, 2}`).
- **Latent internal summary (excluded from discovery)**: `hazard_index` (`[0, 1]`).
- **Outcome**: `explosion` (`{0, 1}`).

---

## 3. Structural Equations Added in `powder_handling_v3`

All V1 and V2 equations remain frozen. In `_run_v3` ([simulator/core.py](file:///Users/bakhtiarsiddiqui/Desktop/projects/causaltwin/simulator/core.py)):

1. **Incoming moisture AR(1)**:
   $$\text{moisture}_t = \text{clip}\big(2.4 + 0.60\,\text{moisture}_{t-1} + \epsilon_{\text{moist},t},\; 0,\; 15\big), \quad \epsilon_{\text{moist},t} \sim \mathcal{N}(0, 1.4^2)$$
2. **Incoming median particle size geometric AR(1)**:
   $$\log d_{50,t} = 0.65\,\log d_{50,t-1} + 0.35\,\log(140) + \epsilon_{\text{size},t}, \quad \text{particle\_size\_median}_t = \text{clip}(\exp(\log d_{50,t}), 1, 1000)$$
3. **Airborne dust concentration ($\tau = 1$ suspension & ventilation balance)**:
   $$f_{\text{moist}} = 0.25 + 0.75\,e^{-0.15\,\text{moisture}_{t-1}}, \qquad f_{\text{size}} = \frac{1}{1 + (d_{50,t-1}/120)^{0.8}}$$
   $$r_{\text{ret}} = \text{clip}(0.74 - 0.34\,\text{airflow}_{t-1},\; 0.25,\; 0.75)$$
   $$\text{dust\_concentration}_t = \text{clip}\big(r_{\text{ret}}\,\text{dust\_concentration}_{t-1} + 95\,\text{feed\_rate}_{t-1}\,f_{\text{moist}}\,f_{\text{size}} + \epsilon_{\text{conc},t},\; 0,\; 150\big)$$
4. **Coupled Fuel-Ignition Explosion Hazard ($\tau = 0$, keeping `ignition_risk` separate)**:
   $$\text{fuel\_availability}_t = 0.52\,\text{dust\_accumulation}_t + 0.48\,\frac{\text{dust\_concentration}_t}{\text{dust\_concentration}_t + 28.0}$$
   $$\text{hazard\_index}_t = \text{fuel\_availability}_t \cdot \text{ignition\_risk}_t, \qquad \text{explosion}_t = \mathbb{I}(\text{hazard\_index}_t > 0.285)$$

*Note*: These equations are stylized synthetic safety-model assumptions for algorithm benchmarking, **not** validated physical laws.

---

## 4. Wave 1 Causal Edges Added (`TRUE_EDGES_V3_WITH_LAGS`)

In addition to all 19 frozen V2 edges ([simulator/ground_truth.py](file:///Users/bakhtiarsiddiqui/Desktop/projects/causaltwin/simulator/ground_truth.py)):

| Source | Target | Lag ($\tau$) | Physical Rationale |
| --- | --- | --- | --- |
| `raw_material_moisture` | `dust_concentration` | 1 | Higher feedstock moisture reduces dust entrainment on the next step. |
| `particle_size_median` | `dust_concentration` | 1 | Finer median particle size increases airborne dust generation. |
| `feed_rate` | `dust_concentration` | 1 | Higher powder throughput feeds greater airborne dust loading. |
| `airflow` | `dust_concentration` | 1 | Ventilation airflow dilutes and flushes suspended airborne dust. |
| `dust_concentration` | `explosion` | 0 | Airborne combustible dust contributes to fuel availability alongside settled `dust_accumulation`, interacting with `ignition_risk`. |
