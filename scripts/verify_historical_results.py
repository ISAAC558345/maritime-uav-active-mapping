"""Verify archived historical E01–E08 experiment evidence and cleaned commit mappings.

Separates offline data verification from Git-object history verification.

Example:
    python scripts/verify_historical_results.py
    python scripts/verify_historical_results.py --skip-git
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maritime_uav.reproducibility.history_verifier import verify_all_historical_results

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify archived E01–E08 results, foreign-key content, ledgers, nested SHAs, and Git history."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--skip-git",
        action="store_true",
        help="Run offline data verification only (skip Git object and frozen-commit blob hash checks).",
    )
    args = parser.parse_args(argv)
    report = verify_all_historical_results(args.repo_root, verify_git=not args.skip_git)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
