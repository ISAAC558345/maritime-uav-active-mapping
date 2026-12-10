"""Standalone offline verifier for E06-v1 visible baseline alignment and masked replay.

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
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline verification of E06-v1 masked replay and E05-v1.1 visible alignment."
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
        help="Float tolerance in dB for score comparison.",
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
    # Also verify visible arm directly from CSV vs frozen E05-v1.1 paired.csv
    e05_text = load_git_file_text(
        REPO_ROOT, config.e05_baseline_commit, config.e05_paired_csv_relpath
    )
    if e05_text is None:
        e05_text = (REPO_ROOT / config.e05_paired_csv_relpath).read_text(encoding="utf-8")
    e05_rows = {
        (r["deadline_id"], int(r["seed"])): r
        for r in csv.DictReader(e05_text.splitlines())
    }
    e06_rows = list(csv.DictReader(args.paired_csv.open("r", encoding="utf-8", newline="")))
    vis_mismatches = 0
    vis_max_diff = 0.0
    for row in e06_rows:
        ref = e05_rows[(row["deadline_id"], int(row["seed"]))]
        p = row["route_id"]
        if row["visible_chosen_label"] != ref[f"{p}_chosen_label"]:
            vis_mismatches += 1
        for col_e06, col_e05 in (
            ("visible_score_P_db", f"{p}_score_P_db"),
            ("visible_score_Q_db", f"{p}_score_Q_db"),
            ("visible_J_team", f"{p}_J_team"),
            ("visible_team_total_energy_j", f"{p}_team_total_energy_j"),
        ):
            diff = abs(float(row[col_e06]) - float(ref[col_e05]))
            vis_max_diff = max(vis_max_diff, diff)
            if diff > args.float_tol:
                vis_mismatches += 1

    ok = masked["matched"] and vis_mismatches == 0
    print(
        f"E06 offline verification: ok={ok} "
        f"masked_matched={masked['matched']} rows={masked['rows_checked']} "
        f"masked_score_max_diff={masked['score_max_abs_diff_db']:.3e} "
        f"target_leaks={masked['target_obs_leak_count']} "
        f"direct_other_retained={masked['direct_buoy_other_radar_retained_rows']} "
        f"visible_vs_e05_mismatches={vis_mismatches} vis_max_diff={vis_max_diff:.3e}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
