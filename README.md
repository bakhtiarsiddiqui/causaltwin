<div align="center">

# CausalTwin

### A causal digital twin that finds *why* a system is failing and recommends the smallest fix that actually works

Spray-dryer dust-safety simulator · SpectoV National Hackathon SNH'26 · Challenge **SNH-AI-01**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/Python%20tests-38%20passing-2EA44F)
![Data](https://img.shields.io/badge/data-100%25%20synthetic-F5A623)
![LLM](https://img.shields.io/badge/LLM%20calls-none-5DD6F0)

**[Live demo]([FILL: live URL])** · **[Demo video]([FILL: video link])** · **[Judge Q&A](docs/JUDGE_QA.md)** · **[Claims audit](docs/CLAIMS_AUDIT.md)**

![Control room](docs/screenshots/stage_a_control_room.png)

</div>

> **All data in this repository is synthetic.** It comes from our own spray-dryer and dust-handling simulator, inspired by publicly reported industrial safety factors. CausalTwin makes **no claim** about any real plant, any real incident, or that it would have prevented one. See [What CausalTwin does *not* claim](#what-causaltwin-does-not-claim).

---

## Contents

- [The problem](#the-problem)
- [What CausalTwin does](#what-causaltwin-does)
- [Results at a glance](#results-at-a-glance)
- [A worked example](#a-worked-example)
- [Screens](#screens)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Reproducing the numbers](#reproducing-the-numbers)
- [Testing](#testing)
- [Mapping to SNH-AI-01](#mapping-to-snh-ai-01)
- [What CausalTwin does *not* claim](#what-causaltwin-does-not-claim)
- [Known limitations](#known-limitations)
- [Tech stack and licenses](#tech-stack-and-licenses)
- [AI-assisted development disclosure](#ai-assisted-development-disclosure)
- [Documentation index](#documentation-index)
- [Author and license](#author-and-license)

---

## The problem

Predictive models can say *"risk is high."* They cannot say **what to change**.

A model trained on plant logs ranks whatever co-occurs with failures: vibration, alarm counts, reported temperatures. Many of those are *symptoms*. Forcing a symptom to a different value may do nothing to the real risk, so operators can spend effort on levers that do nothing.

Dust-handling plants carry explosion hazards, so the useful question is not "what predicts failure?" but **"what is the smallest change that actually lowers risk, and how sure are we?"**

## What CausalTwin does

CausalTwin learns a causal model of a plant from observational data, then tests interventions on it:

1. **Discovers** a time-lagged causal graph from telemetry and events (PCMCI+, FDR-controlled, bootstrap-stability scored).
2. **Separates correlation from intervention effects** by comparing a predictive Random Forest with paired `do()` simulations.
3. **Fits a learned twin** (per-variable mechanisms within physical bounds) and uses it to rank candidate fixes over the four operator controls.
4. **Validates the shortlist independently** with paired common-random-number (CRN) `do()` runs against a separate simulator, with 95% intervals.
5. **Recommends the smallest fix, or abstains**, and always shows its calibration status and limits.
6. **Monitors for drift** with rolling windows and benchmarks fault detection.

The engine never reads the simulator's hidden ground truth. Ground truth is used only in evaluation.

## Results at a glance

Everything below comes from recorded runs in [`artifacts/`](artifacts/) on **synthetic** data. No numbers are rounded up or extrapolated.

### Discovery beats correlation baselines (held-out synthetic seeds)

| Method | Precision | Recall | F1 | Mean SHD | False trap → explosion edges |
|---|---:|---:|---:|---:|---:|
| **PCMCI+ (ParCorr, BH-FDR)** | 0.979 | 0.947 | **0.962** | 1.4 | 0 |
| Lag-1 correlation (\|r\| ≥ 0.25) | 0.292 | 0.916 | 0.441 | 44.2 | 3 |
| Lag-0 Pearson correlation (\|r\| ≥ 0.25) | 0.216 | 0.705 | 0.328 | 55.8 | 2 |
| Random Forest importance (top 6 → explosion) | 0.333 | 0.105 | 0.160 | 21.0 | 2 |
| Random graph (matched density) | 0.084 | 0.084 | 0.084 | 33.6 | 0 |

### 20 held-out seeds (2000–2019): v2 (14 variables) vs v3 (18 variables)

| Metric | v2 | v3 |
|---|---:|---:|
| Precision | 0.971 | 0.972 |
| Recall | 0.918 | 0.846 |
| F1 | 0.943 | 0.904 |
| Mean structural Hamming distance | 1.9 | 4.1 |
| Twin sink MAE / RMSE | 0.0116 / 0.0245 | 0.0231 / 0.0452 |

### Null tests
Destroying all dependencies (column shuffle) gives **0 edges** in both versions. Shuffling time order removes the lagged edges (v2: 8 → 1, v3: 12 → 0) while contemporaneous edges remain, as expected.

### Noise sensitivity (we report this honestly)
Discovery degrades with sensor noise. At observation noise 0.10, F1 is about **0.43 to 0.62** depending on history length (300 / 800 / 1,600 steps).

### Drift and faults
After an unseen shift at t = 400, the simulated incident rate rises to **0.995** while the Random Forest still predicts **0.755** (calibration gap −0.240). The rolling-window detector flags the shift **149 steps** after onset with **0 false alerts**. Fault replays for fan degradation, skipped cleaning, feed-rate surge and sensor drift are included, and the clean baseline stays quiet.

## A worked example

Scenario **v3, seed 7** (recorded):

> Changing **feed rate from 0.56 to 0.50 (−10.7%)** is predicted, with independent simulator validation, to reduce the simulated incident rate from **0.0763 to 0.0033** (95% paired reduction interval **0.0548 to 0.0912**). The learned twin ranked this fix first of 48 candidates.

Two calibration statuses are shown, because they answer different questions:

| Check | Status | Detail |
|---|---|---|
| Selected fix | calibrated | twin vs simulator error 0.0193 (threshold 0.05) |
| All 48 candidates | `calibration_insufficient` | rate error 0.0623, reduction error 0.0922 (threshold 0.05) |

**Why the ML model gets fooled.** In the same run, the Random Forest ranks three variables highly that have **no causal effect** when intervened on:

| Variable | ML importance rank | `do()` change in risk |
|---|---:|---:|
| Reported dryer temperature | #4 (0.096) | 0.0000 |
| Temperature alarm count | #8 (0.019) | 0.0000 |
| Fan vibration sensor | #11 (0.012) | 0.0000 |

All four operator controls (feed rate, cleaning frequency, fan maintenance, grounding quality) reduce risk when moved in their safe direction. We searched v3 for a "backfire" lever and **found none**, and we report that rather than invent one. Ignition risk is a genuine cause, but it is not an operator control.

> **Declared constraint.** On this seed, linear partial correlation omitted the fuel-to-explosion edge, so the outcome edge `ignition_risk → explosion` is a **declared domain constraint, not a discovered one**. It is logged separately and shown in the UI.

## Screens

| Control room | Evidence |
|:--:|:--:|
| ![Control room](docs/screenshots/stage_a_control_room.png) | ![Evidence](docs/screenshots/stage_c_evidence.png) |
| Spray-dryer flowsheet, recommended fix, timeline | Baselines, noise sweeps, null tests, calibration |

| Correlation vs causation | Fault replay |
|:--:|:--:|
| ![Pruned correlations](docs/screenshots/stage_d_pruned_correlations.png) | ![Fault replay](docs/screenshots/stage_d_fault_replay.png) |
| Raw correlations and pruned spurious links | Rolling-window drift and fault detection |

The React console has five screens: **Plant**, **Causes**, **What-If**, **Evidence**, **Method**. A six-step **Walk me through it** story overlay explains the Plant screen. A **Recorded engine output** / **Live engine** badge always shows where the numbers come from.

## How it works

```mermaid
flowchart LR
    A[Synthetic plant simulator<br/>hidden ground truth · v1 / v2 / v3] --> B[Observational data<br/>telemetry + events]
    B --> C[Causal discovery<br/>PCMCI+ · lags 0 to 3 · FDR · bootstrap]
    C --> D[Learned causal twin<br/>per-variable mechanisms · physical bounds]
    D --> E[Candidate fixes<br/>4 operator controls ranked by the twin]
    E --> F[Independent simulator check<br/>paired CRN do&#40;&#41; runs · 95% intervals]
    F --> G[Recommendation or abstention<br/>with confidence and limits]
    G --> H[React control room<br/>recorded or live]
    B --> I[Rolling-window drift<br/>and fault detection]
    I --> H
```

**The four operator controls:** `feed_rate`, `cleaning_frequency`, `fan_maintenance`, `grounding_quality`.
**Observed but not controllable:** raw material moisture, particle size, airborne dust.
**Outcome:** explosion (simulated).

**Safety behaviour.** The recommender abstains rather than guesses when evidence is weak (too few evaluation seeds, fallback graphs, missing outcome parents, infeasible targets), and it surfaces `calibration_insufficient` whenever the twin is not accurate enough.

## Quick start

Requires **Python 3.11**. Node 18+ is needed only for the React console.

```bash
git clone https://github.com/bakhtiarsiddiqui/causaltwin.git
cd causaltwin

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option A: React control room (recorded mode, no backend)

```bash
cd web
npm install
npm run dev          # development server
# or
npm run build && npm run preview
```

Replay mode reads recorded engine output from `web/public/fixtures/`, so it needs no backend.

### Option B: Live engine (React + FastAPI)

```bash
pip install -r api/requirements.txt
PYTHONPATH=. uvicorn api.main:app --reload     # terminal 1
cd web && npm run dev                          # terminal 2
```

Then switch the header badge to **Live engine**. The API computes scenarios and what-ifs on demand and caches results by version, seed, history length and settings.

### Option C: Streamlit dashboard (original interface)

```bash
python -m streamlit run app.py
```

## Repository layout

```text
causaltwin/
├── simulator/        Synthetic plant: core.py, ground_truth.py, scenarios.py (v1, v2, v3)
├── engine/           Causal engine: discovery, mechanisms (learned twin), interventions,
│                     recommender, dynamics (rolling windows), events, baseline, evaluation, benchmarks
├── api/              Optional FastAPI adapter (reuses the engine, adds no new logic)
├── web/              React + TypeScript + Vite control room (recorded and live modes)
├── visualization/    Streamlit dashboard components
├── scripts/          Benchmark runners and fixture recorder
├── tests/            Engine, discovery, twin, CRN, calibration and dashboard tests
├── artifacts/        Recorded benchmark outputs (CSV / JSON)
├── config/           scenarios.yaml
├── docs/             Architecture, evaluation report, compliance, claims audit, demo script, Q&A
└── app.py            Streamlit entry point
```

The engine never imports `simulator/ground_truth.py`. Only evaluation and scripts do.

## Reproducing the numbers

All randomness is seeded. To regenerate the recorded artifacts and web fixtures:

```bash
PYTHONPATH=. python scripts/run_benchmarks.py          # core and V2 suite
PYTHONPATH=. python scripts/run_wave1_benchmarks.py    # V3 suite
PYTHONPATH=. python scripts/record_fixtures.py         # fixtures for the React replay mode
```

Every figure in this README maps to a file in `artifacts/` or `web/public/fixtures/`. [`docs/CLAIMS_AUDIT.md`](docs/CLAIMS_AUDIT.md) lists each claim and its evidence.

## Testing

```bash
# Python engine, twin, CRN, calibration, dashboard and API: 38 tests
PYTHONPATH=. python -m pytest -v tests/ api/test_api.py

# React console: unit tests, build, browser smoke tests
cd web
npm test              # 5 Vitest tests
npm run build
npm run test:e2e      # 2 Playwright runs (1440 and 1024 widths), zero console errors
```

The tests enforce, among other things, deterministic seeds, valid `do()` semantics, abstention rules, and that the engine does not read ground truth.

## Mapping to SNH-AI-01

| Requirement (CausalTwin brief) | Where it lives |
|---|---|
| Discover causal relationships from time-series and event data | `engine/discovery.py`, `engine/events.py` |
| Separate correlation from intervention-based causality | `engine/baseline.py`, `engine/interventions.py`, **Causes** screen |
| Dynamic causal graph | `engine/dynamics.py` (rolling windows), fault replay |
| What-if simulator and downstream effects | `engine/mechanisms.py`, `simulator/core.py`, **What-If** screen |
| Smallest-intervention recommendation | `engine/recommender.py`, **Plant** screen |
| Confidence and explanation | bootstrap stability, paired intervals, calibration chips, **Method** screen |
| Demonstration on a simulated dataset | `simulator/` (v1, v2, v3), recorded and live console |

## What CausalTwin does *not* claim

- It does **not** claim any causal discovery about a real industrial incident or any real plant.
- It does **not** validate twin predictions against real sensor logs or chemical assays. Everything is synthetic.
- It does **not** guarantee calibrated probabilities where `calibration_insufficient` is shown.
- It does **not** imply that zero-effect variables (vibration, alarm counts, reported temperature) are harmless in real plants. Only that setting them in this simulator causes no change.
- It does **not** claim real-world prevention of any incident.

## Known limitations

- **Synthetic only.** No validation on real plant data.
- **Causal sufficiency is assumed** over the observed channels. Hidden confounding is not tested.
- **Sensor noise hurts discovery** (see the noise table above).
- **Twin calibration** is limited across the full candidate set (`calibration_insufficient`), even though the selected fix is calibrated.
- **Linear partial correlation** can miss sparse threshold links (for example fuel → explosion on some seeds), which is why the outcome edge is a declared constraint.
- **Replay mode** shows recorded configurations; other seeds and history lengths need the live API.
- **No bring-your-own-data upload** in this version.

## Tech stack and licenses

| Area | Tools |
|---|---|
| Engine | Python 3.11, NumPy, pandas, SciPy, scikit-learn, NetworkX, **Tigramite** (PCMCI+) |
| API | FastAPI |
| Web | React, TypeScript, Vite, Tailwind CSS, `@xyflow/react` with **elkjs**, Framer Motion, Recharts |
| Testing | pytest, Vitest, Playwright |
| Deployment files | `api/Dockerfile`, `render.yaml` |

Notable licenses: **Tigramite is GPL-3.0**, **elkjs is EPL-2.0**. The full list is in [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).

**Compute.** CPU only, no GPU, and **no LLM or external AI API calls** at runtime. Measured on [FILL: chip and RAM]: [FILL: median end-to-end time for v3, seed 7, 1,200 steps].

## AI-assisted development disclosure

This project was built with AI coding assistance: [FILL: list every AI tool and model used, for example IDE agent, chat assistant, slide tool]. The author reviewed the results and can explain the design and every figure reported here.

## Documentation index

| Document | What it covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System design |
| [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) | Benchmarks and results |
| [`docs/CALIBRATION_NOTES.md`](docs/CALIBRATION_NOTES.md) | The twin calibration investigation |
| [`docs/CLAIMS_AUDIT.md`](docs/CLAIMS_AUDIT.md) | Every claim mapped to its evidence |
| [`docs/JUDGE_QA.md`](docs/JUDGE_QA.md) | Anticipated questions and honest answers |
| [`docs/DEMO.md`](docs/DEMO.md) | Three-minute demo script |
| [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) | Mapping to the challenge requirements |
| [`docs/VARIABLE_DICTIONARY.md`](docs/VARIABLE_DICTIONARY.md) | Every simulated variable |
| [`docs/UI_DESIGN.md`](docs/UI_DESIGN.md) | Console design notes and screenshots |
| [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md) | Third-party libraries and licenses |
| [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md) | Submission items |

## Author and license

**Bakhtiar Siddiqui** · B.Tech CSE (AI/ML) · Built for SpectoV National Hackathon SNH'26, AI Track.

License: [FILL: choose a license, see the note below]. Because the engine depends on Tigramite (GPL-3.0), choose a license that is compatible with it.
