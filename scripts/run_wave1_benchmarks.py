"""Run Wave 1 (V2 vs V3, ablation, and V3 null) benchmarks without altering V1/V2 artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from engine.benchmarks import v2_vs_v3_comparison, v3_ablation_study, v3_null_test


def main() -> None:
    output = Path("artifacts")
    output.mkdir(exist_ok=True)

    comp_df, comp_summary = v2_vs_v3_comparison()
    comp_df.to_csv(output / "v2_vs_v3_comparison.csv", index=False)
    (output / "v2_vs_v3_summary.json").write_text(json.dumps(comp_summary, indent=2) + "\n")

    abl_df, abl_summary = v3_ablation_study()
    abl_df.to_csv(output / "v3_ablation.csv", index=False)
    (output / "v3_ablation_summary.json").write_text(json.dumps(abl_summary, indent=2) + "\n")

    null_v3 = v3_null_test()
    (output / "v3_null_test.json").write_text(json.dumps(null_v3, indent=2) + "\n")

    print(f"Wrote Wave 1 benchmark outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
