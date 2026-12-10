"""Headless CLI runner for E07-v1 target radar vs link pilot layer ablation.

Example:
    python scripts/run_e07.py --config configs/scenarios/e07.yaml --output outputs/e07 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e07_layer_ablation import (
    E07RunResult,
    compare_e07_runs,
    load_e07_config,
    render_e07_report_md,
    run_e07,
    verify_e07_offline_replay,
    write_e07_paired_csv,
    write_e07_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E07-v1 four-arm target radar vs link pilot layer ablation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e07.yaml",
        help="Path to configs/scenarios/e07.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e07",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E07) for final artifacts.",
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
        help="Execute the full E07 experiment a second time and verify every row field and summary entry.",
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
    config = load_e07_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e07(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)

    if args.verify_rerun:
        second = run_e07(config, repo_root=REPO_ROOT)
        consistency = compare_e07_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E07 rerun consistency check failed: {consistency}")

    args.output.mkdir(parents=True, exist_ok=True)
    primary_csv = args.output / "paired.csv"
    write_e07_paired_csv(first.cases, primary_csv)

    e05_jsonl = REPO_ROOT / config.e05_observations_jsonl_relpath
    offline_replay = verify_e07_offline_replay(
        config, primary_csv, e05_jsonl, float_tol=config.float_tolerance
    )
    summary["offline_new_arms_replay"] = offline_replay
    if not offline_replay["matched"]:
        raise RuntimeError(f"E07 offline replay verification failed: {offline_replay}")

    final_result = E07RunResult(config=first.config, cases=first.cases, summary=summary)
    reproduce_cmd = (
        f"python scripts/run_e07.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e07_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e07_paired_csv(final_result.cases, directory / "paired.csv")
        write_e07_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    print(f"E07 completed: version={final_result.summary['task_version']} status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"units={sc['total_four_arm_units']} valid={sc['valid_units']} new_rollouts={sc['new_rollouts_executed']} "
        f"e06_audit={ver['frozen_e06_archive_audit']['all_verified']} "
        f"pre_id={ver['pre_selection_identity_all_four_arms']['matched']} "
        f"same_sel={ver['same_selection_outcome_and_energy_all_four_arms']['all_exact']} "
        f"offline={offline_replay['matched']}"
    )
    for d in final_result.config.e05_config.deadlines:
        ds = final_result.summary["deadlines"][d.deadline_id]
        for rt in final_result.config.routes:
            rs = ds["routes"][rt.route_id]
            for ckey in (
                "pilot_only_minus_both_masked",
                "both_visible_minus_pilot_only",
                "radar_only_minus_both_masked",
                "both_visible_minus_radar_only",
            ):
                c = rs["contrasts"][ckey]
                jt = c["delta_J_team"]
                print(
                    f"{d.deadline_id} {rt.route_id:6s} {ckey:30s}: "
                    f"dJ={jt['mean']:+.4f} [{jt['ci_low']:+.4f}, {jt['ci_high']:+.4f}] "
                    f"sel_chg={c['selection_changed_count']} deliv_chg={c['delivery_changed_count']} "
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
