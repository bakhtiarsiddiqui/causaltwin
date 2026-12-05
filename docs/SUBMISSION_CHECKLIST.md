# Submission Checklist

- [x] Run complete automated test suite: `PYTHONPATH=. .venv/bin/python -m pytest -v` (16/16 passed).
- [x] Retain frozen V2 benchmark artifacts (`scripts/run_benchmarks.py`) in `artifacts/`.
- [x] Generate Wave 1 V2 vs V3 comparison, ablation, and V3 null artifacts (`scripts/run_wave1_benchmarks.py`) in `artifacts/`.
- [x] Confirm dashboard displays simulated-data warnings, scenario selector (`v3` / `v2` / `v1`), distinct observed vs latent metrics, and dynamic validation banners.
- [ ] Record 3-minute demonstration following `docs/DEMO.md`.
- [x] Verify `README.md`, `docs/VARIABLE_DICTIONARY.md`, `docs/COMPLIANCE.md`, `docs/ARCHITECTURE.md`, and `docs/EVALUATION_REPORT.md` match actual code and artifacts.
- [x] Confirm no claims of recreating, explaining, or preventing any real-world industrial incident.
