"""CLI runner to execute and save CausalTwin reproducible benchmark metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_twin.evaluation.benchmarks import run_full_benchmark_suite


def main() -> None:
    report = run_full_benchmark_suite()
    out_path = ROOT / "artifacts" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
