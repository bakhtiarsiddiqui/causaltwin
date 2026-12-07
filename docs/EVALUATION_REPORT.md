# Simulator-Only Scientific & Software Evaluation Report

Generated from actual executions of `PYTHONPATH=. .venv/bin/python -m pytest -v`, `PYTHONPATH=. .venv/bin/python scripts/run_benchmarks.py`, and `PYTHONPATH=. .venv/bin/python scripts/run_wave1_benchmarks.py`. **All measurements apply exclusively to synthetic simulations (`v1`, `v2`, `v3`), not real industrial plant data.**

---

## 1. Root-Cause Diagnosis of Prior Validation Failures (`powder_handling_v1`)

1. **Temporal null test failure (`29` original vs `27` shuffled edges in `v1`)**: `run_pcmciplus(tau_min=1, tau_max=3, pc_alpha=0.05)` ran without Benjamini-Hochberg FDR adjustment (`get_corrected_pvalues` was never called), retained self-links (`8/29`), and included 7 constant `event_*` columns.
2. **Weak graph recovery (`mean F1 = 0.275` in `v1`)**: All `v1` cross-variable links were $\tau = 0$ while PCMCI+ ran with `tau_min=1`, `explosion` saturated at `0.000`, `TRUE_EDGES_V1` omitted `fan_maintenance -> vibration`, and bootstrap used i.i.d. row sampling.

---

## 2. Successful Software Tests

Command: `PYTHONPATH=. .venv/bin/python -m pytest -v` -> **16 passed, 0 failed (90.79s)**.

- `tests/test_pipeline.py` (6/6): `v2`/`v1` structure, PCMCI+ graph + lag recovery, null rejection, missingness/outliers, `do()` edge-cutting + CRN, learned twin accuracy.
- `tests/test_extensions.py` (5/5): event alignment, optimizer feasibility/infeasibility/bounds/pairwise, trap zero-ATE, rolling-window fault detection, V2 & V3 dashboard render smoke tests.
- `tests/test_wave1_v3.py` (5/5): V3 units/bounds/reproducibility, V1/V2 frozen invariance, V3 causal pathways (moisture suppression, particle fineness, airflow flushing, settled vs airborne distinction, non-automatic explosion without ignition), control-space rejection of material properties, and V3 data-quality stress tests.

---

## 3. Frozen V2 Validation Summary (`artifacts/`)

| Benchmark | Measured Result | Status |
| --- | --- | --- |
| **V2 Null Tests** (`null_test.json`, seed `1001`) | Row-shuffled lagged `1` (orig `8`); Col-shuffled total `0` (`temporal_null_passed=true`, `full_null_passed=true`). | Passed |
| **V2 20-Seed Held-Out** (`seed_spread_summary.json`, `1000–1019`) | Precision `0.9756 ± 0.0372`, Recall `0.9184 ± 0.0435`, F1 `0.9456 ± 0.0337`, SHD `1.75 ± 1.02`, Lag Acc `1.0000`. | Passed |
| **V2 Weak Baselines** (`baseline_comparison.csv`, `1000–1004`) | PCMCI+ F1 `0.919–1.000` (`0` traps) vs Random `0.000–0.158`, Lag-1 Corr `0.414–0.466`, Lag-0 Corr `0.280–0.366`, RF top-6 `0.160`. | Passed |
| **V2 Learned Twin `do()`** (`intervention_summary.json`) | Sink-oriented MAE `0.0195`, CI cov `1.000`; Strict unoriented MAE `0.0971`, CI cov `0.417` (`dust o-o explosion` missed). | Conditional |
| **V2 Optimizer & Traps** (`optimizer_benchmark.json`) | Feasible, bounded pairwise, infeasible (`null`), and trap `do(vibration=0)` / `do(temp_alarm=0)` `0.0` ATE. | Passed |
| **V2 Rolling Faults** (`rolling_faults.csv`) | `0` false alerts on clean baseline; `4/4` faults detected (`delay=149` steps, `0` pre-onset alerts). | Passed |

---

## 4. Wave 1 Controlled Comparison: Frozen V2 vs Expanded V3 (`artifacts/v2_vs_v3_summary.json`)

Evaluated on identical disjoint held-out seeds **`2000–2019`** (`n_steps=800`, twin trained on `seed=100`, `n=1200`):

| Metric | Frozen V2 (`2000–2019`) | Wave 1 V3 (`2000–2019`) | Notes |
| --- | --- | --- | --- |
| True edges (`N_edges`) | `19` | `24` | V3 adds 5 edges for moisture, particle size, airborne dust |
| Precision (`mean ± std`) | `0.9713 ± 0.0431` | `0.9721 ± 0.0311` | High precision preserved in V3 |
| Recall (`mean ± std`) | `0.9184 ± 0.0627` | `0.8458 ± 0.0450` | Lower recall in V3 due to nonlinear/saturating airborne equations |
| F1 (`mean ± std`) | `0.9426 ± 0.0403` | `0.9038 ± 0.0303` | Honest accuracy trade-off under nonlinear V3 |
| SHD (`mean`) | `1.90` | `4.10` | Reflects missed nonlinear/threshold edges |
| Lag Accuracy (`mean`) | `1.0000` | `1.0000` | All true positives recovered at exact lag |
| Bootstrap Stability (`seed 2000`, 10 runs) | `0.7778` | `0.8421` | Moving-block bootstrap |
| Twin `do()` MAE / RMSE (`sink-oriented`) | `0.0116` / `0.0245` | `0.0231` / `0.0452` | V3 higher error when `ParCorr` drops `dust_concentration -> explosion` |
| Twin `do()` CI Coverage (`sink-oriented`) | `0.9167` | `0.8333` | 12 single/pairwise/trap interventions |
| Twin `do()` MAE / RMSE (`declared_truth`) | `0.0117` / `0.0245` | `0.0116` / `0.0274` | Parity when structure is given (`CI cov = 0.9167` on both) |
| Missing (`5%`) + Drift (`0.002`) F1 (SHD) | `0.9730` (`1`) | `0.8889` (`5`) | — |
| High Noise (`0.10`) F1 (SHD) | `0.6486` (`12`) | `0.4762` (`21`) | Degraded under 10% mixed-scale sensor noise |
| Unseen Shift RF Brier / Cal Gap | `0.0577` / `-0.2090` | `0.1119` / `-0.3232` | Rolling monitor detected both (`delay = 149` steps) |
| 20-Seed Discovery Runtime | `21.01 s` | `28.98 s` | +38% wall-clock time |
| Single-Run Discovery Peak Memory | `3.82 MB` | `4.75 MB` | +24% traced Python memory (`tracemalloc`) |
| Intervention Eval Runtime | `12.11 s` | `15.79 s` | — |

**V3 Null Test** (`artifacts/v3_null_test.json`, seed `2001`): Original `21` edges (`12` lagged, `9` contemp, F1 `0.9333`) -> Row-shuffled `0` lagged / `13` contemp (`temporal_null_passed=true`) -> Column-shuffled `0` total / `0` undirected (`full_null_passed=true`).

---

## 5. Wave 1 Ablation Results (`artifacts/v3_ablation_summary.json`)

Evaluated on identical V3 ground-truth `do()` targets (`eval_seed=2000`) and discovery seeds `2000–2004`:

| Variant | Observable Edges | Mean F1 (SHD) | Twin `do()` MAE / RMSE | Twin CI Cov | RF Eval Brier |
| --- | --- | --- | --- | --- | --- |
| `v3_full` (all 3 variables) | `24` | `0.9110` (`4.0`) | `0.0123` / `0.0296` | `0.90` | `0.0227` |
| Without `raw_material_moisture` | `23` | `0.8951` (`4.6`) | `0.0068` / `0.0104` | `1.00` | `0.0230` |
| Without `particle_size_median` | `23` | `0.8914` (`4.6`) | `0.0134` / `0.0254` | `1.00` | `0.0232` |
| Without `dust_concentration` | `19` | `0.9221` (`2.8`) | **`0.0319` / `0.0587`** | **`0.80`** | **`0.0271`** |

**Honest Interpretation**:
- Removing **`dust_concentration`** degrades learned-twin `do()` MAE by **2.6x** (`0.0123 -> 0.0319`), lowers CI coverage (`0.90 -> 0.80`), and worsens predictive Brier score (`0.0227 -> 0.0271`), confirming airborne concentration is critical for interventional and predictive accuracy.
- Removing **`particle_size_median`** or **`raw_material_moisture`** lowers graph recovery F1 (`0.911 -> 0.891 / 0.895`, SHD `4.0 -> 4.6`) and slightly worsens observational Brier score (`0.0227 -> 0.0232 / 0.0230`), while the `twin_do_mae` effect of removing `raw_material_moisture` (`0.0123 -> 0.0068`) is **inconclusive/mixed** on operator-control `do()` queries because `raw_material_moisture` is an exogenous upstream parent unaffected by operator controls (so removing it slightly reduces finite-sample Ridge variance).

---

## 6. Failed / Degraded Results & Unverified Claims

- **Unoriented Markov-equivalence links**: Without terminal-outcome sink orientation, `ParCorr` can leave `dust_accumulation o-o explosion` or `dust_concentration o-o explosion` unoriented, degrading learned-twin `do()` accuracy (`MAE=0.0971` in V2 strict, `0.0231` vs `0.0116` in V3 sink vs truth).
- **High noise (`0.10`)**: V3 F1 drops to `0.4762` (`SHD=21`).
- **OOD calibration**: Under unseen compound regime shifts, RF under-predicts risk (`-0.209` V2, `-0.323` V3).
- **Uncertainty interpretation**: `InterventionEstimate.confidence_interval` reports the empirical 2.5th–97.5th trajectory quantile interval across simulated rollouts (variation across trajectories), NOT a confidence interval for expected mean risk (quantified by `mean_standard_error`) and excluding graph/mechanism estimation uncertainty.
- **Multi-episode discovery & mechanism assumptions**: Multi-episode inputs (`simulation` column) are isolated via Tigramite `analysis_mode="multiple"` and intra-episode block bootstrap; `fit_causal_twin` preserves multi-lag sets (`(0, 2)`, etc.) and breaks any noisy contemporaneous cycles transparently in `assumptions["cycle_resolutions"]` rather than fabricating lagged edges.
- **Unverified**: Real-plant physics, unobserved confounding, and nonlinear independence tests (`CMIknn`).
