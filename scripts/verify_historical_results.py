"""Verify archived historical E01–E08 experiment evidence and cleaned commit mappings.

Example:
    python scripts/verify_historical_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maritime_uav.reproducibility.history_verifier import verify_all_historical_results

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify archived E01–E08 results, foreign keys, packet ledgers, key metrics, and SHA mappings."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    report = verify_all_historical_results(args.repo_root)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
