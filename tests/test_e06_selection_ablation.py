"""Automated verification suite for E06-v1 fixed-route selection visibility ablation."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.core.types import MapLayerKind, ObservationSource, format_buoy_subject
from maritime_uav.experiments.e05_detour_delivery import load_git_file_text, run_e05_group
from maritime_uav.experiments.e06_selection_ablation import (
    E06RunResult,
    compare_e06_runs,
    evaluate_e06_pair,
    load_e06_config,
    mask_step0_target_observations,
    run_e06,
    verify_e06_masked_offline_replay,
    verify_e06_visible_against_e05_baseline,
    write_e06_paired_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
E06_CONFIG_PATH = REPO_ROOT / "configs" / "scenarios" / "e06.yaml"


def _load_small_e06_config(seed_count: int = 3, resamples: int = 200):
    return load_e06_config(
        E06_CONFIG_PATH,
        repo_root=REPO_ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=resamples,
    )


def test_mask_removes_step0_target_obs_and_preserves_buoy_other_radar() -> None:
    """Mask removes uav_0 step-0 buoy_target radar & pilot while retaining buoy_other radar in direct."""

    config = _load_small_e06_config(seed_count=1)
    d5 = config.e05_config.deadlines[0]

    # Direct at (3,8) observes buoy_target radar, buoy_other radar, and buoy_target pilot
    rec_direct = run_e05_group(config.e05_config, d5, seed=100, group_id="direct")
    kept_d, masked_d = mask_step0_target_observations(rec_direct.step0_emitted_observations)
    assert len(masked_d) == 2  # buoy_target radar + buoy_target pilot
    assert len(kept_d) >= 1
    assert any(
        o.source is ObservationSource.RADAR
        and o.subject_id == format_buoy_subject("buoy_other")
        for o in kept_d
    )
    assert not any(o.subject_id == format_buoy_subject("buoy_target") for o in kept_d)
    assert not any(
        o.layer is MapLayerKind.LINK and o.transmitter_id == "buoy_target"
        for o in kept_d
    )

    # Detour seed 132 has naturally missing pilot -> only buoy_target radar is emitted and masked
    rec_132 = run_e05_group(config.e05_config, d5, seed=132, group_id="detour")
    assert rec_132.step0_pilot_obs_received is False
    kept_132, masked_132 = mask_step0_target_observations(rec_132.step0_emitted_observations)
    assert len(masked_132) == 1
    assert kept_132 == ()


def test_pre_selection_identity_world_alignment_same_selection_and_arm_order() -> None:
    """Verify pre-selection equality, step-end world alignment, same-selection identity, local align, and arm-order invariance."""

    config = _load_small_e06_config(seed_count=4)
    d5 = config.e05_config.deadlines[0]

    saw_same_selection = False
    saw_changed_selection = False
    for route in config.routes:
        for seed in (100, 101, 102, 132):
            fwd = evaluate_e06_pair(
                config, d5, route, seed=seed, arm_order=("visible", "masked")
            )
            rev = evaluate_e06_pair(
                config, d5, route, seed=seed, arm_order=("masked", "visible")
            )
            assert fwd == rev
            assert fwd.status == "ok"
            assert fwd.pre_selection_obs_identical is True
            assert fwd.pre_selection_energy_max_diff_j <= 1e-12
            assert fwd.exogenous_world_max_diff <= 1e-12
            assert fwd.delta_identity_residual <= 1e-12
            # Both arms must still use local same-frame radar during collection
            assert fwd.visible_target_align_local_radar_used is True
            assert fwd.masked_target_align_local_radar_used is True
            assert fwd.visible_other_align_local_radar_used is True
            assert fwd.masked_other_align_local_radar_used is True
            # Masked arm always sees zero residual -> P == Q -> tie picks P
            assert fwd.masked_chosen_label == "P"
            assert abs(fwd.masked_residual_mean_P_db) <= 1e-12
            assert abs(fwd.masked_residual_mean_Q_db) <= 1e-12
            if not fwd.selection_changed:
                saw_same_selection = True
                assert fwd.same_selection_exact_match is True
                assert fwd.same_selection_outcome_and_energy_max_diff <= 1e-12
                assert fwd.delta_J_team == 0.0
                assert abs(fwd.delta_team_total_energy_j) <= 1e-12
            else:
                saw_changed_selection = True

    assert saw_same_selection and saw_changed_selection


def test_visible_matches_e05_baseline_and_masked_offline_replay_catches_tamper(
    tmp_path: Path,
) -> None:
    """Visible matches frozen E05-v1.1; masked offline replay from E05 JSONL passes and detects tamper."""

    config = _load_small_e06_config(seed_count=3)
    res = run_e06(config, repo_root=REPO_ROOT)

    # 1. Visible vs frozen E05-v1.1 baseline
    e05_csv_text = load_git_file_text(
        REPO_ROOT, config.e05_baseline_commit, config.e05_paired_csv_relpath
    )
    if e05_csv_text is None:
        e05_csv_text = (REPO_ROOT / config.e05_paired_csv_relpath).read_text(encoding="utf-8")
    vis_cmp = verify_e06_visible_against_e05_baseline(
        e05_csv_text,
        res.cases,
        baseline_commit=config.e05_baseline_commit,
        float_tol=1e-12,
    )
    assert vis_cmp["matched"] is True
    assert vis_cmp["rows_matched"] == len(res.cases)
    assert vis_cmp["max_abs_diff"] <= 1e-12

    # 2. Masked offline replay strictly from E05 JSONL
    csv_path = tmp_path / "paired.csv"
    write_e06_paired_csv(res.cases, csv_path)
    e05_jsonl = REPO_ROOT / config.e05_observations_jsonl_relpath
    replay = verify_e06_masked_offline_replay(config, csv_path, e05_jsonl, float_tol=1e-12)
    assert replay["matched"] is True
    assert replay["rows_checked"] == len(res.cases)
    assert replay["target_obs_leak_count"] == 0
    assert replay["direct_buoy_other_radar_retained_rows"] == 6  # 3 seeds x 2 deadlines
    assert replay["score_max_abs_diff_db"] <= 1e-12

    # 3. Tamper one masked score in CSV -> offline verifier must fail
    tampered_cases = list(res.cases)
    tampered_cases[0] = replace(
        tampered_cases[0], masked_score_P_db=tampered_cases[0].masked_score_P_db + 1.0
    )
    bad_csv = tmp_path / "bad_paired.csv"
    write_e06_paired_csv(tampered_cases, bad_csv)
    bad_replay = verify_e06_masked_offline_replay(config, bad_csv, e05_jsonl, float_tol=1e-12)
    assert bad_replay["matched"] is False
    assert bad_replay["score_max_abs_diff_db"] >= 0.9


def test_rerun_consistency_tamper_and_cli_end_to_end(tmp_path: Path) -> None:
    """compare_e06_runs detects row & summary tampering; CLI and standalone verifier pass end-to-end."""

    from scripts.run_e06 import main as run_e06_main
    from scripts.verify_e06_ablation import main as verify_e06_main

    config = _load_small_e06_config(seed_count=2, resamples=200)
    first = run_e06(config, repo_root=REPO_ROOT)
    second = run_e06(config, repo_root=REPO_ROOT)
    assert compare_e06_runs(first, second)["matched"] is True

    # Row tamper
    bad_cases = list(second.cases)
    bad_cases[0] = replace(
        bad_cases[0], delta_team_total_energy_j=bad_cases[0].delta_team_total_energy_j + 1e-4
    )
    assert compare_e06_runs(first, E06RunResult(second.config, tuple(bad_cases), second.summary))["matched"] is False

    # Nested summary tamper
    bad_sum = copy.deepcopy(second.summary)
    bad_sum["deadlines"]["deadline_5"]["routes"]["detour"]["selection_and_delivery_effects"]["selection_changed_count"] += 1
    assert compare_e06_runs(first, E06RunResult(second.config, second.cases, bad_sum))["matched"] is False

    # End-to-end CLI + standalone offline verifier
    out_dir = tmp_path / "e06_smoke"
    rc = run_e06_main(
        [
            "--config",
            str(E06_CONFIG_PATH),
            "--output",
            str(out_dir),
            "--seed-count",
            "3",
            "--bootstrap-resamples",
            "200",
            "--verify-rerun",
            "--pytest-summary",
            "smoke_test",
        ]
    )
    assert rc == 0

    csv_path = out_dir / "paired.csv"
    json_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"
    assert csv_path.exists() and json_path.exists() and md_path.exists()

    rc_ver = verify_e06_main(
        ["--config", str(E06_CONFIG_PATH), "--paired-csv", str(csv_path)]
    )
    assert rc_ver == 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12  # 3 seeds x 2 deadlines x 2 routes
    assert len({r["case_id"] for r in rows}) == 12

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["task_version"] == "E06-v1"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["visible_vs_e05_baseline"]["matched"] is True
    assert summary["masked_offline_replay"]["matched"] is True

    report = md_path.read_text(encoding="utf-8")
    for heading in ("测试内容", "主要发现", "对应问题", "证据边界"):
        assert heading in report
    for forbidden in ("C:\\", "E:\\", "srdp"):
        assert forbidden not in report
