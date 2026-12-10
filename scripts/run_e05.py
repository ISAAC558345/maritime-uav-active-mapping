"""Headless CLI runner for E05-v1.1 direct vs detour on-time weighted delivery study.

Example:
    python scripts/run_e05.py --config configs/scenarios/e05.yaml --output outputs/e05 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e05_detour_delivery import (
    E05_V1_BASELINE_COMMIT,
    E05RunResult,
    compare_against_e05_v1_baseline,
    compare_e05_runs,
    load_e05_config,
    load_git_file_text,
    render_e05_report_md,
    run_e05,
    verify_e05_offline_selection,
    write_e05_paired_csv,
    write_e05_selection_observations_jsonl,
    write_e05_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E05-v1.1 direct vs detour delivery study with public observation export."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e05.yaml",
        help="Path to the E05 YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e05",
        help="Output directory for paired.csv, selection_observations.jsonl, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E05) for final artifacts.",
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
        help="Execute the full experiment a second time and verify CSV, JSONL, and summary consistency.",
    )
    parser.add_argument(
        "--v1-baseline-commit",
        type=str,
        default=E05_V1_BASELINE_COMMIT,
        help="Frozen E05-v1 commit SHA for line-by-line delivery/selection/energy verification.",
    )
    parser.add_argument(
        "--skip-v1-baseline",
        action="store_true",
        help="Skip line-by-line comparison against frozen E05-v1 git commit.",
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
    config = load_e05_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e05(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)

    if args.verify_rerun:
        second = run_e05(config, repo_root=REPO_ROOT)
        consistency = compare_e05_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E05 rerun consistency check failed: {consistency}")

    # Write paired.csv & selection_observations.jsonl first to primary output dir,
    # then run the strict offline public-observation selection replay verifier on disk!
    args.output.mkdir(parents=True, exist_ok=True)
    primary_csv = args.output / "paired.csv"
    primary_jsonl = args.output / "selection_observations.jsonl"
    write_e05_paired_csv(first.cases, primary_csv)
    write_e05_selection_observations_jsonl(first.selection_records, primary_jsonl)

    offline_replay = verify_e05_offline_selection(
        config,
        primary_csv,
        primary_jsonl,
        float_tol=1e-12,
    )
    summary["offline_selection_replay"] = offline_replay
    if not offline_replay["matched"]:
        raise RuntimeError(f"E05 offline selection replay verification failed: {offline_replay}")

    if not args.skip_v1_baseline and args.v1_baseline_commit:
        v1_text = load_git_file_text(
            REPO_ROOT,
            args.v1_baseline_commit,
            "docs/experiments/results/E05/paired.csv",
        )
        if v1_text is not None:
            v1_cmp = compare_against_e05_v1_baseline(
                v1_text,
                first.cases,
                baseline_commit=args.v1_baseline_commit,
            )
            summary["v1_baseline_comparison"] = v1_cmp

    final_result = E05RunResult(
        config=first.config,
        cases=first.cases,
        selection_records=first.selection_records,
        summary=summary,
    )

    reproduce_cmd = (
        f"python scripts/run_e05.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e05_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e05_paired_csv(final_result.cases, directory / "paired.csv")
        write_e05_selection_observations_jsonl(
            final_result.selection_records, directory / "selection_observations.jsonl"
        )
        write_e05_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    print(f"E05 completed: version={final_result.summary['task_version']} status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"cases={sc['total_planned_cases']} valid={sc['total_valid_cases']} failed={sc['total_failed_cases']} "
        f"jsonl_records={sc['selection_observation_records']} "
        f"world_aligned={ver['exogenous_world_aligned']['matched']} "
        f"missing_audit={ver['missing_pilot_public_fields_audit']['all_public_fields_empty_on_missing']}"
    )
    print(
        f"offline_replay: matched={offline_replay['matched']} "
        f"decisions={offline_replay['total_decisions_checked']} "
        f"score_max_diff={offline_replay['score_max_abs_diff_db']:.3e} "
        f"sel_mismatches={offline_replay['selection_mismatch_count']} "
        f"noisy_vs_diag_max={offline_replay['pilot_noisy_vs_diag_max_abs_diff_db']:.6f}"
    )
    if "v1_baseline_comparison" in summary:
        vc = summary["v1_baseline_comparison"]
        print(
            f"v1_baseline ({vc['baseline_commit'][:7]}): matched={vc['matched']} "
            f"rows={vc['rows_checked']}x{vc['columns_checked_per_row']} "
            f"max_diff={vc['max_abs_diff']:.3e} mismatches={vc['mismatch_count']}"
        )
    for d in final_result.config.deadlines:
        ds = final_result.summary["deadlines"][d.deadline_id]
        dt = ds["paired_delta_J"]["team_detour_minus_direct"]
        d1 = ds["paired_delta_J"]["target_uav1_detour_minus_direct"]
        d0 = ds["paired_delta_J"]["other_uav0_detour_minus_direct"]
        wtl = ds["win_tie_loss"]["team"]
        sp = ds["selection_and_probing"]
        print(
            f"{d.deadline_id:10s}: dJ_team={dt['mean']:+.4f} [{dt['ci_low']:+.4f}, {dt['ci_high']:+.4f}] "
            f"(dJ_uav1={d1['mean']:+.4f}, dJ_uav0={d0['mean']:+.4f}) "
            f"W/T/L={wtl['detour_wins']}/{wtl['ties']}/{wtl['detour_losses']} "
            f"sel_chg={sp['selection_changed_count']} sel_uav1_chg={sp['selection_changed_and_uav1_delivery_changed_count']}"
        )
    if args.verify_rerun:
        rc = final_result.summary["rerun_consistency"]
        print(
            f"rerun_consistency: matched={rc['matched']} "
            f"row_max_diff={rc['row_max_abs_diff']} obs_max_diff={rc['observation_record_max_abs_diff']} "
            f"summary_max_diff={rc['summary_max_abs_diff']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
