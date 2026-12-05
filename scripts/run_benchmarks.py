"""Run all reproducible simulator-only validity checks and export evidence files."""

from __future__ import annotations

import json
from pathlib import Path

from engine.benchmarks import (
    intervention_and_optimizer_benchmark,
    noise_sweep,
    null_test,
    rolling_fault_evaluation,
    seed_spread,
    surprise_incident_evaluation,
    weak_baselines,
)


def main() -> None:
    output = Path("artifacts")
    output.mkdir(exist_ok=True)

    noise_df = noise_sweep()
    noise_df.to_csv(output / "noise_sweep.csv", index=False)

    null_res = null_test()
    (output / "null_test.json").write_text(json.dumps(null_res, indent=2) + "\n")

    baselines_df = weak_baselines()
    baselines_df.to_csv(output / "baseline_comparison.csv", index=False)

    seed_df, seed_summary = seed_spread()
    seed_df.to_csv(output / "seed_spread.csv", index=False)
    (output / "seed_spread_summary.json").write_text(json.dumps(seed_summary, indent=2) + "\n")

    surprise_res = surprise_incident_evaluation()
    (output / "surprise_incident.json").write_text(json.dumps(surprise_res, indent=2) + "\n")

    rolling_df = rolling_fault_evaluation()
    rolling_df.to_csv(output / "rolling_faults.csv", index=False)

    int_opt = intervention_and_optimizer_benchmark()
    int_opt["per_intervention_df"].to_csv(output / "intervention_accuracy.csv", index=False)
    (output / "intervention_summary.json").write_text(json.dumps(int_opt["intervention_summary"], indent=2) + "\n")
    (output / "optimizer_benchmark.json").write_text(json.dumps(int_opt["optimizer"], indent=2) + "\n")

    print(f"Wrote full simulator-only benchmark outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
