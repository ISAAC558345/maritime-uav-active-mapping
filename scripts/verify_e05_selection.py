"""Standalone offline verifier for E05-v1.1 public observations and 16 s selections.

Reconstructs the 16 s belief state and 30 s predicted scores for candidate cells
P=(1,8) and Q=(2,9) strictly from ``selection_observations.jsonl`` and the public
prior in ``configs/scenarios/e05.yaml``, then compares all 2,000 route decisions
against ``paired.csv``.

Example:
    python scripts/verify_e05_selection.py \
        --config configs/scenarios/e05.yaml \
        --paired-csv docs/experiments/results/E05/paired.csv \
        --observations-jsonl docs/experiments/results/E05/selection_observations.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maritime_uav.experiments.e05_detour_delivery import (
    load_e05_config,
    verify_e05_offline_selection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline replay verification of E05-v1.1 service-cell selections."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e05.yaml",
        help="Path to configs/scenarios/e05.yaml.",
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        default=REPO_ROOT / "docs" / "experiments" / "results" / "E05" / "paired.csv",
        help="Path to E05 paired.csv.",
    )
    parser.add_argument(
        "--observations-jsonl",
        type=Path,
        default=REPO_ROOT / "docs" / "experiments" / "results" / "E05" / "selection_observations.jsonl",
        help="Path to E05 selection_observations.jsonl.",
    )
    parser.add_argument(
        "--float-tol",
        type=float,
        default=1e-12,
        help="Maximum allowed absolute difference in dB between replayed and recorded scores.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the verification summary as strict JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e05_config(args.config, repo_root=REPO_ROOT)
    report = verify_e05_offline_selection(
        config,
        args.paired_csv,
        args.observations_jsonl,
        float_tol=args.float_tol,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"E05 offline selection verification: matched={report['matched']} "
        f"pairs={report['total_pairs_checked']} decisions={report['total_decisions_checked']} "
        f"score_max_abs_diff_db={report['score_max_abs_diff_db']:.3e} "
        f"selection_mismatches={report['selection_mismatch_count']} "
        f"used_id_mismatches={report['used_obs_id_mismatch_count']} "
        f"missing_pilot_violations={report['missing_pilot_empty_field_violations']} "
        f"noisy_vs_diag_max_db={report['pilot_noisy_vs_diag_max_abs_diff_db']:.6f}"
    )
    return 0 if report["matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
