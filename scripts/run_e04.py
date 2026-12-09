"""Headless CLI runner for E04-v1 same-frame radar scanning and receive beam alignment.

Example:
    python scripts/run_e04.py --config configs/scenarios/e04.yaml --output outputs/e04 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e04_same_frame_alignment import (
    E04RunResult,
    compare_e04_runs,
    load_e04_config,
    render_e04_report_md,
    run_e04,
    write_e04_paired_csv,
    write_e04_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E04-v1 same-frame radar scanning and beam alignment evaluation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e04.yaml",
        help="Path to the E04 YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e04",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E04) for final artifacts.",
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
        help="Execute the full experiment a second time and verify every row field and summary entry.",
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
    config = load_e04_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e04(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)
    if args.verify_rerun:
        second = run_e04(config, repo_root=REPO_ROOT)
        consistency = compare_e04_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E04 rerun consistency check failed: {consistency}")
    final_result = E04RunResult(config=first.config, cases=first.cases, summary=summary)

    reproduce_cmd = (
        f"python scripts/run_e04.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e04_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e04_paired_csv(final_result.cases, directory / "paired.csv")
        write_e04_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    bnd = final_result.summary["anchor_pointing_loss_upper_bound"]
    print(f"E04 completed: status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"cases={sc['total_planned_cases']} valid={sc['total_valid_cases']} failed={sc['total_failed_cases']} "
        f"anchor_loss_upper_bound_db={bnd['max_anchor_pointing_loss_disk_db']:.6f}"
    )
    print(
        f"verifications: A_vs_env={ver['group_A_vs_env_anchor']['matched']} "
        f"e01_align={ver['e01_truth_and_group_B_alignment']['matched']} "
        f"delayed_vs_C={ver['delayed_control_vs_group_C']['exact_match']} "
        f"loss_identity={ver['snr_gain_equals_loss_reduction_identity']['exact_identity']}"
    )
    for dist_id, dd in final_result.summary["distances"].items():
        dc = dd["snr_contrasts_db"]["D_minus_C_primary"]
        ba = dd["snr_contrasts_db"]["B_minus_A_without_local"]
        att = dd["snr_contrasts_db"]["attenuation_BA_minus_DC"]
        tr = dd["threshold_transitions_C_to_D"]
        print(
            f"{dist_id:10s}: D-C={dc['mean']:+.6f} [{dc['ci_95_low']:+.6f}, {dc['ci_95_high']:+.6f}] | "
            f"B-A={ba['mean']:+.6f} | (B-A)-(D-C)={att['mean']:+.6f} | "
            f"C->D up={tr['crossed_up']} down={tr['crossed_down']}"
        )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(
            f"rerun_consistency: matched={rc['matched']} "
            f"row_max_diff={rc['row_max_abs_diff']} summary_max_diff={rc['summary_max_abs_diff']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
