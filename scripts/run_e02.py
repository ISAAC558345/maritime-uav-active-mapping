"""Headless CLI runner for E02-v1 temporal aging of shared measurements.

Example:
    python scripts/run_e02.py --config configs/scenarios/e02.yaml --output outputs/e02 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e02_time_aging import (
    E02RunResult,
    compare_e02_runs,
    load_e02_config,
    render_e02_report_md,
    run_e02,
    write_e02_paired_csv,
    write_e02_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E02-v1 temporal aging of shared cross-UAV measurements experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e02.yaml",
        help="Path to the E02 YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e02",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E02) for final artifacts.",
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


def _rel_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_e02_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e02(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)
    if args.verify_rerun:
        second = run_e02(config, repo_root=REPO_ROOT)
        consistency = compare_e02_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E02 rerun consistency check failed: {consistency}")
    final_result = E02RunResult(config=first.config, cases=first.cases, summary=summary)

    reproduce_cmd = (
        f"python scripts/run_e02.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e02_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e02_paired_csv(final_result.cases, directory / "paired.csv")
        write_e02_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    dec = final_result.summary["decay_tests"]
    print(f"E02 completed: status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"total_rows={sc['total_paired_rows']} failed={sc['total_failed_rows']} "
        f"missing_pilot_rows={sc['total_missing_pilot_rows']} "
        f"missing_pilot_worlds={sc['unique_missing_pilot_regime_worlds']} "
        f"missing_radar_rows={sc['total_missing_radar_rows']}"
    )
    print(
        f"e01_30s_alignment: checked={ver['e01_30s_alignment']['checked']} "
        f"matched={ver['e01_30s_alignment']['matched']} "
        f"compared={ver['e01_30s_alignment']['compared_rows']} "
        f"max_diff={ver['e01_30s_alignment']['max_abs_diff']}"
    )
    print(
        f"delayed_control_audit: compared={ver['delayed_control_audit']['compared_rows']} "
        f"max_diff={ver['delayed_control_audit']['max_abs_diff']} "
        f"anomalies={ver['delayed_control_audit']['anomaly_count']}"
    )
    print(
        f"decay_30_minus_222 same_point_snr_rmse: "
        f"{dec['same_point_snr_rmse_db']['decay_early_minus_late']:+.4f} "
        f"[{dec['same_point_snr_rmse_db']['ci_95_low']:+.4f}, "
        f"{dec['same_point_snr_rmse_db']['ci_95_high']:+.4f}]"
    )
    print(
        f"decay_30_minus_222 buoy_position_rmse: "
        f"{dec['buoy_position_rmse_m']['decay_early_minus_late']:+.4f} "
        f"[{dec['buoy_position_rmse_m']['ci_95_low']:+.4f}, "
        f"{dec['buoy_position_rmse_m']['ci_95_high']:+.4f}]"
    )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(f"rerun_consistency: matched={rc['matched']} max_abs_diff={rc['max_abs_diff']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
