"""Standalone offline verifier for E06-v1 visible baseline alignment and masked replay.

Verifies:
1. All 2,000 visible-arm rows against frozen E05-v1.1 ``paired.csv`` using the
   exact 52-column mapping (including foreign keys, packet collect/delivery
   completion timestamps, SNRs, rewards, and all energy items).
2. All 2,000 masked-arm rows by replaying public filtered step-0 observations
   strictly from E05-v1.1 ``selection_observations.jsonl``, enforcing strict
   foreign-key ``(seed, route_id, deadline_id)`` binding and case uniqueness.

Example:
    python scripts/verify_e06_ablation.py \
        --config configs/scenarios/e06.yaml \
        --paired-csv docs/experiments/results/E06/paired.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from maritime_uav.experiments.e05_detour_delivery import load_git_file_text
from maritime_uav.experiments.e06_selection_ablation import (
    load_e06_config,
    verify_e06_masked_offline_replay,
    verify_e06_visible_csv_against_e05_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline verification of E06-v1 masked replay and full 52-column E05-v1.1 visible alignment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e06.yaml",
        help="Path to configs/scenarios/e06.yaml.",
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        default=REPO_ROOT / "docs" / "experiments" / "results" / "E06" / "paired.csv",
        help="Path to E06 paired.csv.",
    )
    parser.add_argument(
        "--e05-observations-jsonl",
        type=Path,
        default=None,
        help="Optional override path to E05 selection_observations.jsonl.",
    )
    parser.add_argument(
        "--float-tol",
        type=float,
        default=1e-12,
        help="Float tolerance in dB / J for baseline and score comparison.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e06_config(args.config, repo_root=REPO_ROOT)
    jsonl_path = (
        args.e05_observations_jsonl
        if args.e05_observations_jsonl is not None
        else REPO_ROOT / config.e05_observations_jsonl_relpath
    )
    masked = verify_e06_masked_offline_replay(
        config,
        args.paired_csv,
        jsonl_path,
        float_tol=args.float_tol,
    )
    e05_text = load_git_file_text(
        REPO_ROOT, config.e05_baseline_commit, config.e05_paired_csv_relpath
    )
    if e05_text is None:
        e05_text = (REPO_ROOT / config.e05_paired_csv_relpath).read_text(encoding="utf-8")
    with args.paired_csv.open("r", encoding="utf-8", newline="") as handle:
        e06_rows = list(csv.DictReader(handle))

    vis = verify_e06_visible_csv_against_e05_baseline(
        e05_text,
        e06_rows,
        baseline_commit=config.e05_baseline_commit,
        float_tol=args.float_tol,
    )

    ok = bool(masked["matched"] and vis["matched"])
    print(
        f"E06 offline verification: ok={ok} "
        f"masked_matched={masked['matched']} rows={masked['rows_checked']} "
        f"fk_mismatches={masked['foreign_key_mismatch_count']} "
        f"masked_score_max_diff={masked['score_max_abs_diff_db']:.3e} "
        f"target_leaks={masked['target_obs_leak_count']} "
        f"direct_other_retained={masked['direct_buoy_other_radar_retained_rows']} "
        f"visible_vs_e05_matched={vis['matched']} vis_rows={vis['rows_matched']}/{vis['rows_checked']} "
        f"vis_cols={vis['columns_checked_per_row']} vis_mismatches={vis['mismatch_count']} "
        f"vis_max_diff={vis['max_abs_diff']:.3e}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
