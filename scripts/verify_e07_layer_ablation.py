"""Standalone offline verifier for E07-v1 new arms (radar_only, pilot_only) and frozen E06 links.

Example:
    python scripts/verify_e07_layer_ablation.py \
        --config configs/scenarios/e07.yaml \
        --paired-csv docs/experiments/results/E07/paired.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e07_layer_ablation import (
    load_e07_config,
    verify_e07_offline_replay,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline replay verification of E07-v1 radar_only and pilot_only selections."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e07.yaml",
        help="Path to configs/scenarios/e07.yaml.",
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        default=REPO_ROOT / "docs" / "experiments" / "results" / "E07" / "paired.csv",
        help="Path to E07 paired.csv.",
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
        help="Float tolerance in dB for score, baseline, and innovation replay.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e07_config(args.config, repo_root=REPO_ROOT)
    jsonl_path = (
        args.e05_observations_jsonl
        if args.e05_observations_jsonl is not None
        else REPO_ROOT / config.e05_observations_jsonl_relpath
    )
    rep = verify_e07_offline_replay(
        config, args.paired_csv, jsonl_path, float_tol=args.float_tol
    )
    ro = rep["arms"]["radar_only"]
    po = rep["arms"]["pilot_only"]
    print(
        f"E07 offline verification: matched={rep['matched']} "
        f"fk_mismatches={rep['foreign_key_mismatch_count']} "
        f"radar_only(rows={ro['rows_checked']}, score_max={ro['score_max_abs_diff_db']:.3e}, leaks={ro['masked_layer_leak_count']}) "
        f"pilot_only(rows={po['rows_checked']}, score_max={po['score_max_abs_diff_db']:.3e}, "
        f"base_max={po['probe_baseline_max_abs_diff_db']:.3e}, leaks={po['masked_layer_leak_count']})"
    )
    return 0 if rep["matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
