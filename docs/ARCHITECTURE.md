# Architecture & Technical Methodology

```mermaid
flowchart LR
  E["CSV/JSON Operational Events"] --> I["Event Ingestion & Alignment (engine/events.py)"]
  C["Versioned Scenario Config (v1 frozen / v2 frozen / v3 Wave 1)"] --> S["Structural Causal Simulator (simulator/core.py)"]
  I --> S
  S --> T["Synthetic Time Series (v3 adds moisture, particle size, dust_concentration)"]
  T --> B["Predictive Baseline: RandomForest (engine/baseline.py)"]
  T --> D["PCMCI+ Discovery: ParCorr + BH-FDR + Moving-Block Bootstrap (engine/discovery.py)"]
  D --> W["Rolling-Window & Distribution Shift Monitor (engine/dynamics.py)"]
  D --> M["Learned CausalMechanismTwin: Ridge + Poly-2 Logistic/Ridge (engine/mechanisms.py)"]
  S --> X["Matched-CRN do() Simulator Rollouts (engine/interventions.py)"]
  M --> X
  X --> R["Bounded Discrete Minimum-Feasible Optimizer over 4 Controls (engine/recommender.py)"]
  B --> UI["Streamlit 5-Tab Dashboard (visualization/dashboard.py)"]
  D --> UI
  W --> UI
  X --> UI
  R --> UI
  G["Versioned Ground Truth + Lags (simulator/ground_truth.py)"] --> V["Benchmark & Ablation Suite (engine/benchmarks.py -> artifacts/)"]
  D --> V
  X --> V
  B --> V
```

## Methodology Summary

1. **Versioned Structural Simulator (`v1`, `v2`, `v3`)**:
   - `v1` and `v2` remain frozen baselines. `v3` (Wave 1) extends `v2` with `raw_material_moisture` (`% w/w`), `particle_size_median` (`um`), and airborne `dust_concentration` (`g/m^3`), separating airborne vs settled combustible fuel while preserving `ignition_risk` as temperature + static charge.
   - `do(X = x)` cuts incoming causal edges to `X`, applies fixed-order Common Random Numbers (CRN) exogenous draws, and propagates descendants in topological and temporal order.
2. **Causal Discovery (`PCMCI+`)**:
   - Searches $\tau \in [0, 3]$ with `ParCorr` (`alpha=0.05`, `max_conds_dim=4`), applies Benjamini-Hochberg FDR via `get_corrected_pvalues(..., fdr_method="fdr_bh")`, filters constant columns and contextual `event_*` indicators, handles `NaN`s with `missing_flag`, removes self-links, separates unoriented Markov-equivalent links (`o-o`/`x-x`), and computes stability via moving-block bootstrap.
3. **Learned Causal Twin (`engine/mechanisms.py`)**:
   - Uses `Ridge` for standard continuous nodes, `PolynomialFeatures(2) -> StandardScaler -> Ridge` for nonlinear `dust_concentration`, and `PolynomialFeatures(2) -> StandardScaler -> LogisticRegression` for binary `explosion`, respecting physical `STATE_BOUNDS` during vectorized `do()` rollouts.
4. **Control Boundary**:
   - Only the 4 operator controls (`feed_rate`, `cleaning_frequency`, `fan_maintenance`, `grounding_quality`) are exposed to the recommender; material properties and process states cannot be recommended as operator interventions.
