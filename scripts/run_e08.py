"""Headless CLI runner for E08-v1 control message timing study.

Example:
    python scripts/run_e08.py --config configs/scenarios/e08.yaml --output outputs/e08 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e08_control_timing import (
    E08RunResult,
    compare_e08_runs,
    load_e08_config,
    render_e08_report_md,
    run_e08,
    verify_e08_outputs,
    write_e08_paired_csv,
    write_e08_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E08-v1 three-arm control message timing study (both_timely, uplink_late, downlink_late)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e08.yaml",
        help="Path to configs/scenarios/e08.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e08",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E08) for final artifacts.",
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
        help="Execute the full E08 experiment a second time and verify every row field and summary entry.",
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
    config = load_e08_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e08(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)

    if args.verify_rerun:
        second = run_e08(config, repo_root=REPO_ROOT)
        consistency = compare_e08_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E08 rerun consistency check failed: {consistency}")

    args.output.mkdir(parents=True, exist_ok=True)
    primary_csv = args.output / "paired.csv"
    write_e08_paired_csv(first.cases, primary_csv)

    formal_ver = verify_e08_outputs(
        config,
        primary_csv,
        repo_root=REPO_ROOT,
        float_tol=config.float_tolerance,
    )
    summary["formal_offline_verification"] = formal_ver
    if not formal_ver["matched"]:
        raise RuntimeError(f"E08 formal offline verification failed: {formal_ver}")

    final_result = E08RunResult(config=first.config, cases=first.cases, summary=summary)
    reproduce_cmd = (
        f"python scripts/run_e08.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e08_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e08_paired_csv(final_result.cases, directory / "paired.csv")
        write_e08_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    print(
        f"E08 completed: version={final_result.summary['task_version']} "
        f"status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}"
    )
    print(
        f"units={sc['total_paired_units']} valid={sc['valid_units']} rollouts={sc['total_rollouts_executed']} "
        f"pre_id={ver['pre_selection_identity_all_three_arms']['matched']} "
        f"world_ok={ver['exogenous_world_aligned']['matched']} "
        f"ul_zero={ver['uplink_late_zero_step0_obs_consumed']['all_zero']} "
        f"dl_shore={ver['downlink_late_shore_matches_timely']['all_matched']} "
        f"late_eq={ver['late_arms_same_flown_outcome_and_energy']['all_exact']} "
        f"formal_ver={formal_ver['matched']}"
    )
    for d in final_result.config.e05_config.deadlines:
        ds = final_result.summary["deadlines"][d.deadline_id]
        for rt in final_result.config.routes:
            rs = ds["routes"][rt.route_id]
            for ckey in (
                "uplink_late_minus_both_timely",
                "downlink_late_minus_both_timely",
            ):
                c = rs["contrasts"][ckey]
                jt = c["delta_J_team"]
                print(
                    f"{d.deadline_id} {rt.route_id:6s} {ckey:33s}: "
                    f"shore_chg={c['shore_reassignment_vs_timely_count']:3d} "
                    f"cmd_neq_flown={c['shore_vs_flown_mismatch_count']:3d} "
                    f"flown_chg={c['flown_changed_vs_timely_count']:3d} "
                    f"deliv_chg={c['delivery_changed_count']:2d} "
                    f"dJ={jt['mean']:+.4f} [{jt['ci_low']:+.4f}, {jt['ci_high']:+.4f}] "
                    f"dSNR={c['delta_target_collect_snr_db']['mean']:+.4f}"
                )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(
            f"rerun_consistency: matched={rc['matched']} rows={rc['rows_checked']}x{rc['fields_per_row_checked']} "
            f"row_max_diff={rc['row_max_abs_diff']} summary_max_diff={rc['summary_max_abs_diff']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
