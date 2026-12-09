"""Headless CLI runner for E01-v1 cross-UAV measurement reuse experiment.

Example:
    python scripts/run_e01.py --config configs/scenarios/e01.yaml --output outputs/e01
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e01_cross_uav_reuse import (
    E01RunResult,
    compare_e01_runs,
    load_e01_config,
    render_report_md,
    run_e01,
    write_paired_csv,
    write_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E01-v1 cross-UAV measurement reuse paired prediction experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e01.yaml",
        help="Path to the E01 YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e01",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E01) to write the exact same artifacts.",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=None,
        help="Optional override to run only the first N seeds (for smoke testing).",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=None,
        help="Optional override for bootstrap resamples (for smoke testing).",
    )
    parser.add_argument(
        "--verify-rerun",
        action="store_true",
        help="Execute the full experiment a second time and verify numerical reproducibility.",
    )
    parser.add_argument(
        "--pytest-summary",
        type=str,
        default="not_recorded_in_cli",
        help="Optional test suite summary string recorded in report.md.",
    )
    return parser.parse_args(argv)


def _display_command(config_rel: str, output_rel: str, verify_rerun: bool) -> str:
    cmd = f"python scripts/run_e01.py --config {config_rel} --output {output_rel}"
    if verify_rerun:
        cmd += " --verify-rerun"
    return cmd


def _rel_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e01_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e01(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)
    if args.verify_rerun:
        second = run_e01(config, repo_root=REPO_ROOT)
        consistency = compare_e01_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E01 rerun consistency check failed: {consistency}")
    final_result = E01RunResult(config=first.config, cases=first.cases, summary=summary)

    reproduce_cmd = _display_command(
        config.config_relpath,
        _rel_display(args.output),
        args.verify_rerun,
    )
    report_text = render_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_paired_csv(final_result.cases, directory / "paired.csv")
        write_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    matched = final_result.summary["regimes"]["matched"]
    print(f"E01 completed: status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"total_cases={final_result.summary['sample_counts']['total_paired_cases']} "
        f"failed={final_result.summary['sample_counts']['total_failed_cases']} "
        f"missing_pilot={final_result.summary['sample_counts']['total_missing_pilot_cases']} "
        f"missing_radar={final_result.summary['sample_counts']['total_missing_radar_cases']}"
    )
    pos = matched["buoy_position_unique_seeds"]["buoy_position_rmse_m"]
    print(
        f"matched buoy_position_rmse_m: masked={pos['masked']:.4f} shared={pos['shared']:.4f} "
        f"delta={pos['improvement_masked_minus_shared']:+.4f} "
        f"ci=[{pos['ci_95_low']:+.4f}, {pos['ci_95_high']:+.4f}]"
    )
    for dist_id, dist_data in matched["distances"].items():
        snr = dist_data["metrics"]["snr_rmse_db"]
        res = dist_data["metrics"]["residual_rmse_db"]
        print(
            f"matched {dist_id:10s} (d={dist_data['distance_ab_m']:5.1f}m): "
            f"snr_rmse masked={snr['masked']:.4f} shared={snr['shared']:.4f} "
            f"delta={snr['improvement_masked_minus_shared']:+.4f} "
            f"ci=[{snr['ci_95_low']:+.4f}, {snr['ci_95_high']:+.4f}] | "
            f"res_delta={res['improvement_masked_minus_shared']:+.4f}"
        )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(f"rerun_consistency: matched={rc['matched']} max_abs_diff={rc['max_abs_diff']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
