# CausalTwin

CausalTwin is a Python 3.11 + Streamlit MVP for exploring **simulated** industrial-process safety with causal discovery, structural `do()` interventions, and bounded minimum-feasible-intervention search. It uses synthetic powder-handling scenarios (`powder_handling_v1`, `v2`, and Wave 1 `v3`) inspired by publicly reported industrial risk factors. **It is not a reconstruction of the Sigachi Industries incident or any other real-world event, and makes no claim that it could have prevented any real incident.**

## Wave 1 Status (`powder_handling_v3`)

- **Frozen Baselines Preserved**: `v1` and `v2` equations, ground-truth graphs, and `artifacts/` benchmarks remain intact and loadable.
- **Wave 1 Expansion (`v3`)**: Adds three observed, non-controllable variables to `v2`: `raw_material_moisture` (`% w/w`, `[0, 15]`), `particle_size_median` (`um`, `[1, 1000]`), and airborne `dust_concentration` (`g/m^3`, `[0, 150]`, distinct from settled `dust_accumulation`).
- **Causal Discovery & Mechanisms**: Tigramite PCMCI+ (`ParCorr`, $\tau \in [0, 3]$, BH-FDR, intra-episode moving-block bootstrap; multi-episode isolated via `analysis_mode="multiple"`) plus `CausalMechanismTwin` (`Ridge` + quadratic `PolynomialFeatures` mechanisms with causal forward-only imputation and physical `STATE_BOUNDS`).
- **Learned-Twin Recommendations & Validation**: `engine/recommender.py` ranks bounded discrete single+pairwise interventions over the 4 operator controls (`feed_rate`, `cleaning_frequency`, `fan_maintenance`, `grounding_quality`) strictly using the learned causal twin, then runs independent paired CRN synthetic-simulator validation (`compare_paired_interventions`) with Student-$t$ intervals, abstention gates, explicit domain-constraint orientation audit (`apply_terminal_outcome_constraint`), and held-out calibration diagnostics (`calibration_insufficient` vs `calibrated`). Note: all validation is **synthetic-simulator-only**, not real-world validation.
- **Dashboard (`app.py`)**: Five-tab Streamlit interface (`Live plant`, `Causal graph`, `What-if`, `Recommendations`, `Evidence & Validation`) supporting scenario selection (`v3` / `v2` / `v1`).

## Quick Start & Reproduction

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run complete automated test suite (35 tests across V1, V2, Wave 1 V3, Wave A, and Wave B)
PYTHONPATH=. .venv/bin/python -m pytest -v

# Regenerate frozen V2 benchmark artifacts
PYTHONPATH=. .venv/bin/python scripts/run_benchmarks.py

# Regenerate Wave 1 V2 vs V3 comparison, ablation, and V3 null artifacts
PYTHONPATH=. .venv/bin/python scripts/run_wave1_benchmarks.py

# Launch Streamlit dashboard
PYTHONPATH=. .venv/bin/streamlit run app.py
```

## Documentation Index

- [docs/VARIABLE_DICTIONARY.md](docs/VARIABLE_DICTIONARY.md): Variable units, bounds, observability/controllability, and V3 structural equations & edges.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): System diagram and technical methodology.
- [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md): V2 vs V3 benchmarks, ablation study, null tests, and honest limitations.
- [docs/COMPLIANCE.md](docs/COMPLIANCE.md): Challenge requirement matrix.
- [docs/DEMO.md](docs/DEMO.md): Three-minute demo script.
- [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md): Pre-submission verification checklist.

## Third-Party Dependencies & License Disclosures

- **Tigramite** (`>=5.2`): **GPL-3.0** license — verify compatibility before distribution.
- **NumPy, pandas, scikit-learn, SciPy, NetworkX**: BSD-3-Clause.
- **Plotly, Streamlit, PyYAML, pytest, XGBoost (optional)**: MIT / Apache-2.0.

## Synthetic-Data Disclaimer

All datasets, equations, causal graphs, and intervention estimates are **synthetic** and **have not been validated against real industrial plant data**.
