"""Headless CLI runner for E03-v1 storage grid scale and origin sensitivity experiment.

Example:
    python scripts/run_e03.py --config configs/scenarios/e03.yaml --output outputs/e03 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e03_grid_scale import (
    E03RunResult,
    compare_e03_runs,
    load_e03_config,
    render_e03_report_md,
    run_e03,
    write_e03_paired_csv,
    write_e03_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E03-v1 storage grid cell size and origin sensitivity experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e03.yaml",
        help="Path to the E03 YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e03",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E03) for final artifacts.",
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
    config = load_e03_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e03(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)
    if args.verify_rerun:
        second = run_e03(config, repo_root=REPO_ROOT)
        consistency = compare_e03_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E03 rerun consistency check failed: {consistency}")
    final_result = E03RunResult(config=first.config, cases=first.cases, summary=summary)

    reproduce_cmd = (
        f"python scripts/run_e03.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e03_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e03_paired_csv(final_result.cases, directory / "paired.csv")
        write_e03_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    prim = final_result.summary["primary_comparison_near"]
    print(f"E03 completed: status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"total_rows={sc['total_paired_rows']} failed={sc['total_failed_rows']} "
        f"missing_pilot={sc['total_missing_pilot_rows']} missing_radar={sc['total_missing_radar_rows']}"
    )
    print(
        f"e01_100m_alignment: checked={ver['e01_100m_alignment']['checked']} "
        f"matched={ver['e01_100m_alignment']['matched']} "
        f"compared={ver['e01_100m_alignment']['compared_rows']} "
        f"max_diff={ver['e01_100m_alignment']['max_abs_diff']}"
    )
    print(
        f"cross_grid_invariance: exact={ver['cross_grid_invariance']['exact_invariant']} "
        f"max_diff={ver['cross_grid_invariance']['max_abs_diff']}"
    )
    print(
        f"equivalence_50m_100m: equivalent={ver['equivalence_50m_100m']['equivalent']} "
        f"max_diff={ver['equivalence_50m_100m']['max_abs_diff']}"
    )
    for label, key in (
        ("near 50m-100m", "h50_minus_h100_snr_rmse_db"),
        ("near 200m-100m", "h200_minus_h100_snr_rmse_db"),
        ("near 400m-100m", "h400_minus_h100_snr_rmse_db"),
    ):
        item = prim[key]
        print(
            f"{label:15s}: diff={item['diff_left_minus_right']:+.4f} "
            f"[{item['ci_95_low']:+.4f}, {item['ci_95_high']:+.4f}] "
            f"left={item['left']:.4f} right={item['right']:.4f}"
        )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(f"rerun_consistency: matched={rc['matched']} max_abs_diff={rc['max_abs_diff']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
