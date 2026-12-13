"""Standalone offline verification script for E08-v1 paired.csv.

Verifies:
1. Strict expected key-set completeness ((deadline_id, route_id, seed) from config)
   on both E08 paired.csv and frozen E07 paired.csv (rejects truncated/missing rows).
2. Line-by-line identity of both_timely against frozen E07 both_visible.
3. Three-arm offline public observation replay from E05-v1.1 selection_observations.jsonl.

Example:
    python scripts/verify_e08_control_timing.py --config configs/scenarios/e08.yaml --paired-csv docs/experiments/results/E08/paired.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maritime_uav.experiments.e08_control_timing import (
    load_e08_config,
    verify_e08_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify E08-v1 paired.csv key-set completeness, E07 both_visible regression, and offline public replay."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e08.yaml",
        help="Path to configs/scenarios/e08.yaml.",
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        default=REPO_ROOT / "docs" / "experiments" / "results" / "E08" / "paired.csv",
        help="Path to E08 paired.csv to verify.",
    )
    parser.add_argument(
        "--observations-jsonl",
        type=Path,
        default=None,
        help="Optional override path to E05-v1.1 selection_observations.jsonl.",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=None,
        help="Optional override for seed count (for smoke-test CSV verification only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e08_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
    )
    result = verify_e08_outputs(
        config,
        args.paired_csv,
        repo_root=REPO_ROOT,
        e05_observations_jsonl_path=args.observations_jsonl,
        float_tol=config.float_tolerance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
