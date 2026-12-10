"""Headless CLI runner for E06-v1 fixed-route selection visibility ablation.

Example:
    python scripts/run_e06.py --config configs/scenarios/e06.yaml --output outputs/e06 --verify-rerun
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maritime_uav.experiments.e05_detour_delivery import load_git_file_text
from maritime_uav.experiments.e06_selection_ablation import (
    E06RunResult,
    compare_e06_runs,
    load_e06_config,
    render_e06_report_md,
    run_e06,
    verify_e06_masked_offline_replay,
    verify_e06_visible_against_e05_baseline,
    write_e06_paired_csv,
    write_e06_summary_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E06-v1 fixed-route visible vs masked 16 s selection ablation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "e06.yaml",
        help="Path to configs/scenarios/e06.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "e06",
        help="Output directory for paired.csv, summary.json, and report.md.",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=None,
        help="Optional second directory (e.g. docs/experiments/results/E06) for final artifacts.",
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
    config = load_e06_config(
        args.config,
        repo_root=REPO_ROOT,
        seed_count_override=args.seed_count,
        bootstrap_resamples_override=args.bootstrap_resamples,
    )
    first = run_e06(config, repo_root=REPO_ROOT)
    summary = dict(first.summary)

    if args.verify_rerun:
        second = run_e06(config, repo_root=REPO_ROOT)
        consistency = compare_e06_runs(first, second)
        summary["rerun_consistency"] = consistency
        if not consistency["matched"]:
            raise RuntimeError(f"E06 rerun consistency check failed: {consistency}")

    # Write paired.csv to primary output dir, then run both external verifications:
    # 1. visible arm vs frozen E05-v1.1 paired.csv (commit a1ea2ad...)
    # 2. masked arm offline replay strictly from E05-v1.1 selection_observations.jsonl
    args.output.mkdir(parents=True, exist_ok=True)
    primary_csv = args.output / "paired.csv"
    write_e06_paired_csv(first.cases, primary_csv)

    e05_csv_text = load_git_file_text(
        REPO_ROOT, config.e05_baseline_commit, config.e05_paired_csv_relpath
    )
    if e05_csv_text is None:
        e05_local_csv = REPO_ROOT / config.e05_paired_csv_relpath
        if e05_local_csv.exists():
            e05_csv_text = e05_local_csv.read_text(encoding="utf-8")
    if e05_csv_text is not None:
        vis_cmp = verify_e06_visible_against_e05_baseline(
            e05_csv_text,
            first.cases,
            baseline_commit=config.e05_baseline_commit,
            float_tol=config.e05_float_tolerance,
        )
        summary["visible_vs_e05_baseline"] = vis_cmp
        if not vis_cmp["matched"]:
            raise RuntimeError(f"E06 visible vs E05-v1.1 baseline failed: {vis_cmp}")

    e05_jsonl_path = REPO_ROOT / config.e05_observations_jsonl_relpath
    if e05_jsonl_path.exists():
        masked_replay = verify_e06_masked_offline_replay(
            config,
            primary_csv,
            e05_jsonl_path,
            float_tol=config.e05_float_tolerance,
        )
        summary["masked_offline_replay"] = masked_replay
        if not masked_replay["matched"]:
            raise RuntimeError(f"E06 masked offline replay failed: {masked_replay}")

    final_result = E06RunResult(config=first.config, cases=first.cases, summary=summary)
    reproduce_cmd = (
        f"python scripts/run_e06.py --config {config.config_relpath} --output {_rel_display(args.output)}"
        + (" --verify-rerun" if args.verify_rerun else "")
    )
    report_text = render_e06_report_md(
        final_result,
        reproduce_command=reproduce_cmd,
        pytest_summary=args.pytest_summary,
    )

    targets = [args.output]
    if args.publish_dir is not None:
        targets.append(args.publish_dir)

    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        write_e06_paired_csv(final_result.cases, directory / "paired.csv")
        write_e06_summary_json(final_result.summary, directory / "summary.json")
        (directory / "report.md").write_text(report_text, encoding="utf-8")

    sc = final_result.summary["sample_counts"]
    ver = final_result.summary["verifications"]
    print(f"E06 completed: version={final_result.summary['task_version']} status={final_result.summary['status']} code_sha={final_result.summary['code_sha']}")
    print(
        f"rows={sc['total_paired_rows']} valid={sc['total_valid_rows']} rollouts={sc['total_rollouts']} "
        f"pre_id={ver['pre_selection_identity']['matched']} "
        f"world_id={ver['exogenous_world_aligned']['matched']} "
        f"same_sel_id={ver['same_selection_outcome_and_energy_identity']['all_exact_match']} "
        f"local_align={ver['collection_same_frame_alignment_active']['all_arms_used_local_same_frame_radar']}"
    )
    if "visible_vs_e05_baseline" in summary:
        vc = summary["visible_vs_e05_baseline"]
        print(
            f"visible_vs_e05 ({vc['baseline_commit'][:7]}): matched={vc['matched']} "
            f"rows={vc['rows_matched']}/{vc['rows_checked']} max_diff={vc['max_abs_diff']:.3e}"
        )
    if "masked_offline_replay" in summary:
        mr = summary["masked_offline_replay"]
        print(
            f"masked_offline_replay: matched={mr['matched']} rows={mr['rows_checked']} "
            f"score_max_diff={mr['score_max_abs_diff_db']:.3e} leaks={mr['target_obs_leak_count']} "
            f"direct_other_retained={mr['direct_buoy_other_radar_retained_rows']}"
        )
    for d in final_result.config.e05_config.deadlines:
        ds = final_result.summary["deadlines"][d.deadline_id]
        for rt in final_result.config.routes:
            rs = ds["routes"][rt.route_id]
            dt = rs["paired_delta_J_visible_minus_masked"]["team"]
            wtl = rs["win_tie_loss"]["team"]
            se = rs["selection_and_delivery_effects"]
            print(
                f"{d.deadline_id:10s} {rt.route_id:6s}: dJ_team={dt['mean']:+.4f} [{dt['ci_low']:+.4f}, {dt['ci_high']:+.4f}] "
                f"W/T/L={wtl['visible_wins']}/{wtl['ties']}/{wtl['visible_losses']} "
                f"sel_chg={se['selection_changed_count']} deliv_chg={se['selection_changed_and_target_delivery_changed_count']}"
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
