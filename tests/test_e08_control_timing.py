"""Automated tests for E08-v1 control message timing study."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from maritime_uav.experiments.e08_control_timing import (
    ControlTimingArmSpec,
    compare_e08_runs,
    evaluate_e08_unit,
    expected_e08_keys,
    load_e08_config,
    run_e08,
    run_e08_arm,
    verify_e08_outputs,
    write_e08_paired_csv,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior

REPO_ROOT = Path(__file__).resolve().parents[1]
E08_CONFIG_PATH = REPO_ROOT / "configs" / "scenarios" / "e08.yaml"


def _setup_mapper(config):
    prior = MapPrior.from_mission(config.e05_config.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    return prior, mapper, mapper.initial_belief()


def _find_q_seed(config, route_idx: int) -> int:
    """Find a small seed where timely shore selection chooses Q on the given route."""
    prior, mapper, init_b = _setup_mapper(config)
    dl = config.e05_config.deadlines[0]
    rt = config.routes[route_idx]
    timely = config.arms["both_timely"]
    for seed in range(100, 130):
        rec = run_e08_arm(
            config,
            dl,
            rt,
            timely,
            seed=seed,
            prior=prior,
            mapper=mapper,
            initial_belief=init_b,
        )
        if rec.shore_decision.chosen_label == "Q":
            return seed
    raise AssertionError("No seed in 100..129 selected Q under timely control.")


def test_e08_boundary_order_uplink_and_downlink_16s_cutoff() -> None:
    """Exact 16.0 s arrival is usable; strictly > 16.0 s misses the 16.0 s boundary."""
    config = load_e08_config(E08_CONFIG_PATH, repo_root=REPO_ROOT, seed_count_override=5)
    prior, mapper, init_b = _setup_mapper(config)
    dl = config.e05_config.deadlines[0]

    # Test both detour (route 0) and direct (route 1, which observes buoy_other radar on step 0)
    for route_idx in (0, 1):
        rt = config.routes[route_idx]
        q_seed = _find_q_seed(config, route_idx)

        timely = ControlTimingArmSpec("timely", "timely", uplink_delay_s=0.0, downlink_delay_s=0.0)
        ul_eps = ControlTimingArmSpec("ul_eps", "ul_eps", uplink_delay_s=1e-4, downlink_delay_s=0.0)
        ul_1s = config.arms["uplink_late"]
        dl_eps = ControlTimingArmSpec("dl_eps", "dl_eps", uplink_delay_s=0.0, downlink_delay_s=1e-4)
        dl_1s = config.arms["downlink_late"]

        r_timely = run_e08_arm(config, dl, rt, timely, seed=q_seed, prior=prior, mapper=mapper, initial_belief=init_b)
        r_ul_eps = run_e08_arm(config, dl, rt, ul_eps, seed=q_seed, prior=prior, mapper=mapper, initial_belief=init_b)
        r_ul_1s = run_e08_arm(config, dl, rt, ul_1s, seed=q_seed, prior=prior, mapper=mapper, initial_belief=init_b)
        r_dl_eps = run_e08_arm(config, dl, rt, dl_eps, seed=q_seed, prior=prior, mapper=mapper, initial_belief=init_b)
        r_dl_1s = run_e08_arm(config, dl, rt, dl_1s, seed=q_seed, prior=prior, mapper=mapper, initial_belief=init_b)

        # Timely: arrives at exactly 16.0 s, shore chooses Q, UAV-1 flies Q via shore_cmd
        assert r_timely.summary_shore_arrival_time_s == 16.0
        assert r_timely.summary_received_by_16s is True
        assert r_timely.cmd_uav1_arrival_time_s == 16.0
        assert r_timely.shore_decision.chosen_label == "Q"
        assert r_timely.flown_label == "Q"
        assert r_timely.cmd_applied_at_16s is True
        assert r_timely.exec_source == "shore_command"
        assert len(r_timely.shore_used_obs_ids) > 0

        # Uplink late (both +1e-4 s and +1.0 s): ENTIRE step-0 summary (including direct's buoy_other radar)
        # is unavailable at shore at 16.0 s -> zero obs consumed, shore chooses tie-break P, UAV-1 flies P.
        for rec, expected_arr in ((r_ul_eps, 16.0001), (r_ul_1s, 17.0)):
            assert abs(rec.summary_shore_arrival_time_s - expected_arr) <= 1e-12
            assert rec.summary_received_by_16s is False
            assert rec.cmd_uav1_arrival_time_s == 16.0
            assert rec.shore_received_at_16s_obs_ids == ()
            assert rec.shore_used_obs_ids == ()
            assert rec.shore_decision.chosen_label == "P"
            assert rec.flown_label == "P"
            assert rec.cmd_applied_at_16s is True
            assert rec.exec_source == "shore_command"

        # Downlink late (both +1e-4 s and +1.0 s): shore computes the exact same Q decision as timely,
        # command arrives onboard strictly after 16.0 s, UAV-1 executes fallback P while logging late receipt.
        for rec, expected_arr in ((r_dl_eps, 16.0001), (r_dl_1s, 17.0)):
            assert rec.summary_shore_arrival_time_s == 16.0
            assert rec.summary_received_by_16s is True
            assert abs(rec.cmd_uav1_arrival_time_s - expected_arr) <= 1e-12
            assert rec.shore_used_obs_ids == r_timely.shore_used_obs_ids
            assert abs(rec.shore_decision.score_p_db - r_timely.shore_decision.score_p_db) <= 1e-12
            assert abs(rec.shore_decision.score_q_db - r_timely.shore_decision.score_q_db) <= 1e-12
            assert rec.shore_decision.chosen_label == "Q"
            assert rec.flown_label == "P"
            assert rec.cmd_received_onboard is True
            assert rec.cmd_applied_at_16s is False
            assert rec.exec_source == "preloaded_fallback_P"
            assert rec.fallback_reason == "downlink_command_late"


def test_e08_shared_radar_delayed_past_28s_excluded_at_alignment() -> None:
    """Forwarded step-0 radar arriving past step-1 sense end (28.0 s) must NOT be used for alignment."""
    config = load_e08_config(E08_CONFIG_PATH, repo_root=REPO_ROOT, seed_count_override=5)
    prior, mapper, init_b = _setup_mapper(config)
    dl = config.e05_config.deadlines[0]
    detour = config.routes[0]  # detour observes target buoy radar on step 0
    seed = 100

    # Standard E08 arms: forwarded radar arrives at 16.0 s or 17.0 s (<= 28.0 s) -> used alongside local 26.0 s radar
    for arm_id, expected_avail in (("both_timely", 16.0), ("uplink_late", 17.0), ("downlink_late", 17.0)):
        rec = run_e08_arm(
            config, dl, detour, config.arms[arm_id], seed=seed, prior=prior, mapper=mapper, initial_belief=init_b
        )
        assert rec.shared_radar_uav1_avail_time_s == expected_avail
        assert rec.target_align_used_shared_radar is True
        assert rec.target_align_used_local_radar is True
        assert len(rec.target_align_obs_ids) == 2

    # Targeted late-radar case A: uplink_delay=13.0 s -> shore receives at 29.0 s -> forwarded radar arrives at 29.0 s > 28.0 s
    late_up_radar = ControlTimingArmSpec("late_up_29s", "late_up_29s", uplink_delay_s=13.0, downlink_delay_s=0.0)
    r_29 = run_e08_arm(config, dl, detour, late_up_radar, seed=seed, prior=prior, mapper=mapper, initial_belief=init_b)
    assert r_29.shared_radar_uav1_avail_time_s == 29.0
    assert r_29.target_align_used_shared_radar is False
    assert r_29.target_align_used_local_radar is True
    assert len(r_29.target_align_obs_ids) == 1
    assert all("uav_1" in oid or "step1" in oid for oid in r_29.target_align_obs_ids)

    # Targeted late-radar case B: downlink_delay=12.1 s -> forwarded radar arrives at 28.1 s > 28.0 s
    late_dn_radar = ControlTimingArmSpec("late_dn_28_1s", "late_dn_28_1s", uplink_delay_s=0.0, downlink_delay_s=12.1)
    r_28_1 = run_e08_arm(config, dl, detour, late_dn_radar, seed=seed, prior=prior, mapper=mapper, initial_belief=init_b)
    assert abs((r_28_1.shared_radar_uav1_avail_time_s or 0.0) - 28.1) <= 1e-12
    assert r_28_1.target_align_used_shared_radar is False
    assert r_28_1.target_align_used_local_radar is True
    assert len(r_28_1.target_align_obs_ids) == 1

    # Targeted boundary-exact case C: downlink_delay=12.0 s -> forwarded radar arrives at exactly 28.0 s <= 28.0 s -> usable
    exact_28 = ControlTimingArmSpec("exact_28s", "exact_28s", uplink_delay_s=0.0, downlink_delay_s=12.0)
    r_28 = run_e08_arm(config, dl, detour, exact_28, seed=seed, prior=prior, mapper=mapper, initial_belief=init_b)
    assert r_28.shared_radar_uav1_avail_time_s == 28.0
    assert r_28.target_align_used_shared_radar is True
    assert r_28.target_align_used_local_radar is True
    assert len(r_28.target_align_obs_ids) == 2


def test_e08_verification_keyset_truncation_tamper_and_rerun(tmp_path: Path) -> None:
    """Verify full E07 regression, offline replay, 1-row truncation rejection, tamper detection, and rerun identity."""
    config = load_e08_config(
        E08_CONFIG_PATH,
        repo_root=REPO_ROOT,
        seed_count_override=3,
        bootstrap_resamples_override=200,
    )
    first = run_e08(config, repo_root=REPO_ROOT)
    second = run_e08(config, repo_root=REPO_ROOT)

    # 3 seeds x 2 routes x 2 deadlines = 12 paired units
    assert len(first.cases) == 12
    assert first.summary["sample_counts"]["total_rollouts_executed"] == 36
    ver = first.summary["verifications"]
    assert ver["pre_selection_identity_all_three_arms"]["matched"] is True
    assert ver["exogenous_world_aligned"]["matched"] is True
    assert ver["uplink_late_zero_step0_obs_consumed"]["all_zero"] is True
    assert ver["downlink_late_shore_matches_timely"]["all_matched"] is True
    assert ver["late_arms_same_flown_outcome_and_energy"]["all_exact"] is True

    # Rerun consistency exact match
    rc = compare_e08_runs(first, second)
    assert rc["matched"] is True
    assert rc["row_max_abs_diff"] == 0.0
    assert rc["summary_max_abs_diff"] == 0.0

    # Rerun tamper detection
    tampered_cases = list(second.cases)
    tampered_cases[0] = replace(tampered_cases[0], uplink_late_J_team=tampered_cases[0].uplink_late_J_team + 1.0)
    rc_bad = compare_e08_runs(first, replace(second, cases=tuple(tampered_cases)))
    assert rc_bad["matched"] is False
    assert rc_bad["row_mismatch_count"] >= 1

    # Write full paired.csv and verify against frozen E07 + E05 JSONL
    full_csv = tmp_path / "paired_full.csv"
    write_e08_paired_csv(first.cases, full_csv)
    v_ok = verify_e08_outputs(config, full_csv, repo_root=REPO_ROOT, float_tol=config.float_tolerance)
    assert v_ok["matched"] is True
    assert v_ok["e08_keyset_complete"] is True
    assert v_ok["both_timely_vs_e07_visible"]["matched"] is True
    assert v_ok["offline_three_arm_replay"]["matched"] is True

    # CRITICAL CHECK: 1-valid-row truncated CSV MUST FAIL against both 3-seed config and full 500-seed config
    with full_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0].keys())

    one_row_csv = tmp_path / "paired_one_row.csv"
    with one_row_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(rows[0])

    v_trunc_small = verify_e08_outputs(config, one_row_csv, repo_root=REPO_ROOT, float_tol=config.float_tolerance)
    assert v_trunc_small["matched"] is False
    assert v_trunc_small["e08_keyset_complete"] is False
    assert v_trunc_small["actual_e08_row_count"] == 1
    assert v_trunc_small["e08_missing_key_count"] == len(expected_e08_keys(config)) - 1

    full_500_config = load_e08_config(E08_CONFIG_PATH, repo_root=REPO_ROOT)
    v_trunc_500 = verify_e08_outputs(full_500_config, one_row_csv, repo_root=REPO_ROOT, float_tol=1e-12)
    assert v_trunc_500["matched"] is False
    assert v_trunc_500["e08_keyset_complete"] is False
    assert v_trunc_500["expected_key_count"] == 2000
    assert v_trunc_500["e08_missing_key_count"] == 1999

    # Tamper detection on paired.csv: mutate uplink_late shore label -> replay fails
    tampered_csv = tmp_path / "paired_tampered.csv"
    rows_tampered = [dict(r) for r in rows]
    rows_tampered[0]["uplink_late_shore_chosen_label"] = "Q"
    with tampered_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_tampered)
    v_tamper = verify_e08_outputs(config, tampered_csv, repo_root=REPO_ROOT, float_tol=config.float_tolerance)
    assert v_tamper["matched"] is False
    assert v_tamper["offline_three_arm_replay"]["matched"] is False


def test_e08_cli_runner_and_verifier_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test of scripts/run_e08.py and scripts/verify_e08_control_timing.py."""
    out_dir = tmp_path / "e08_out"
    pub_dir = tmp_path / "e08_pub"

    run_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_e08.py"),
            "--config",
            str(E08_CONFIG_PATH),
            "--output",
            str(out_dir),
            "--publish-dir",
            str(pub_dir),
            "--seed-count",
            "2",
            "--bootstrap-resamples",
            "200",
            "--verify-rerun",
            "--pytest-summary",
            "smoke_test",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"run_e08 failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}"

    for folder in (out_dir, pub_dir):
        assert (folder / "paired.csv").exists()
        assert (folder / "summary.json").exists()
        assert (folder / "report.md").exists()

    summary = json.loads((pub_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_version"] == "E08-v1"
    assert summary["sample_counts"]["total_paired_units"] == 8
    assert summary["sample_counts"]["total_rollouts_executed"] == 24
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["formal_offline_verification"]["matched"] is True

    report = (pub_dir / "report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. 核心结论摘要",
        "### 测试内容",
        "### 主要发现（分别解释仅上行迟到与仅下行迟到）",
        "### 对应问题",
        "### 证据边界与设定影响说明",
        "## 2. 代码追溯与完整核验",
        "## 3. 两种迟到相对双向及时的配对对比",
        "## 4. 三组原值表现、站选/实飞分布与分项能耗",
        "## 5. 到岸结局改变的种子消息时间线明细",
    ):
        assert heading in report

    # Ensure no absolute Windows local paths leaked into published artifacts
    for name in ("report.md", "summary.json", "paired.csv"):
        text = (pub_dir / name).read_text(encoding="utf-8")
        assert "E:\\" not in text and "C:\\" not in text and "srdp" not in text

    # Standalone verifier CLI must pass for matching seed-count 2, and MUST FAIL for full 500-seed config
    ver_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_e08_control_timing.py"),
            "--config",
            str(E08_CONFIG_PATH),
            "--paired-csv",
            str(pub_dir / "paired.csv"),
            "--seed-count",
            "2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_ok.returncode == 0, f"verify_e08 failed:\n{ver_ok.stdout}\n{ver_ok.stderr}"

    ver_fail_incomplete = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_e08_control_timing.py"),
            "--config",
            str(E08_CONFIG_PATH),
            "--paired-csv",
            str(pub_dir / "paired.csv"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_fail_incomplete.returncode == 1
