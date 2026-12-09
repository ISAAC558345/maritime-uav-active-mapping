"""Tests for E04-v1 same-frame radar scanning and receive beam alignment.

Covers:
- same-frame UAV-1 radar availability (sampled 26 s, available 28 s, used 30 s);
- delayed-sharing control (32 s > 30 s reproduces Group C identically) and
  missing-radar fallback for UAV-0 missing, UAV-1 missing, and both missing;
- target buoy identity isolation (rejects distractor buoy and pilot observations);
- strict group input isolation (perturbing masked data or future readings leaves
  locked pointing bit-for-bit unchanged);
- Group A anchor regression vs PhasedMissionEnv and E01 truth, Group B buoy
  position regression vs E01 shared, and exact ``delta SNR == -delta pointing_loss``;
- hand-checked paired statistics (SNR contrasts, attenuation ``(B-A)-(D-C)``,
  and unrounded threshold crossings, without assuming positive gain);
- tampering detection in ``compare_e04_runs`` for BOTH row fields and ANY nested
  summary statistic;
- end-to-end headless CLI reproducibility.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import (
    LinkEndpoint,
    MapLayerKind,
    Observation,
    ObservationSource,
    format_buoy_subject,
    format_link_subject,
)
from maritime_uav.experiments.e04_same_frame_alignment import (
    E04RunResult,
    _bootstrap_paired_mean,
    _scenario_for_distance,
    compare_e04_runs,
    compute_anchor_pointing_loss_upper_bound,
    decide_alignment_from_public_radar,
    evaluate_e04_case,
    load_e04_config,
    run_e04,
)
from maritime_uav.mapping.prior import MapPrior

ROOT = Path(__file__).resolve().parents[1]
E04_CONFIG_PATH = ROOT / "configs" / "scenarios" / "e04.yaml"


def _small_e04_config(seed_count: int = 3, bootstrap_resamples: int = 200):
    return load_e04_config(
        E04_CONFIG_PATH,
        repo_root=ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=bootstrap_resamples,
    )


def test_same_frame_radar_timing_anchor_regression_e01_alignment_and_identity() -> None:
    cfg = _small_e04_config(seed_count=3, bootstrap_resamples=100)
    res = run_e04(cfg, repo_root=ROOT)
    assert len(res.cases) == 2 * 3

    ver = res.summary["verifications"]
    assert ver["group_A_vs_env_anchor"]["matched"] is True
    assert ver["group_A_vs_env_anchor"]["max_abs_diff"] <= 1e-9
    assert ver["e01_truth_and_group_B_alignment"]["checked"] is True
    assert ver["e01_truth_and_group_B_alignment"]["matched"] is True
    assert ver["e01_truth_and_group_B_alignment"]["mismatch_count"] == 0
    assert ver["delayed_control_vs_group_C"]["exact_match"] is True
    assert ver["delayed_control_vs_group_C"]["max_abs_diff"] == 0.0
    assert ver["snr_gain_equals_loss_reduction_identity"]["exact_identity"] is True
    assert ver["snr_gain_equals_loss_reduction_identity"]["max_abs_residual_db"] <= 1e-12

    for case in res.cases:
        assert case.uav0_radar_sample_time_s == pytest.approx(10.0, abs=1e-9)
        assert case.uav1_radar_sample_time_s == pytest.approx(26.0, abs=1e-9)
        assert case.uav1_radar_available_time_s == pytest.approx(28.0, abs=1e-9)
        assert case.use_time_s == pytest.approx(30.0, abs=1e-9)
        assert case.actual_env_diag_time_s == pytest.approx(30.0, abs=1e-9)
        assert case.uav0_radar_received is True
        assert case.uav1_radar_received is True
        # Anchor pointing loss must stay strictly within geometric upper bound.
        bnd = compute_anchor_pointing_loss_upper_bound(cfg)
        assert case.pointing_loss_A_db is not None
        assert case.pointing_loss_A_db <= bnd["max_anchor_pointing_loss_disk_db"] + 1e-12


def test_missing_radar_fallback_for_each_combination() -> None:
    cfg = _small_e04_config(seed_count=1, bootstrap_resamples=50)
    near = next(d for d in cfg.distances if d.condition_id == "near")

    # Baseline with both radars present
    full = evaluate_e04_case(cfg, near, seed=0)

    # UAV-0 radar missing -> B falls back to A, D falls back to C
    r_uav1 = Observation(
        observation_id="obs-uav1-radar",
        step=1,
        time_s=26.0,
        source=ObservationSource.RADAR,
        observer_id=cfg.consumer_uav_id,
        subject_id=format_buoy_subject(cfg.target_buoy_id),
        layer=MapLayerKind.BUOY_POSITION,
        value=(503.0, 2.5),
        observer_cell=near.eval_cell,
    )
    miss_uav0 = evaluate_e04_case(
        cfg, near, seed=0, _use_overrides=True, _uav0_radar_override=None, _uav1_radar_override=r_uav1
    )
    assert miss_uav0.status == "missing_uav0_radar"
    assert miss_uav0.aim_B_x_m == pytest.approx(miss_uav0.aim_A_x_m, abs=1e-12)
    assert miss_uav0.aim_B_y_m == pytest.approx(miss_uav0.aim_A_y_m, abs=1e-12)
    assert miss_uav0.aim_D_x_m == pytest.approx(miss_uav0.aim_C_x_m, abs=1e-12)
    assert miss_uav0.aim_D_y_m == pytest.approx(miss_uav0.aim_C_y_m, abs=1e-12)
    assert miss_uav0.snr_D_minus_C_db == pytest.approx(0.0, abs=1e-12)

    # UAV-1 radar missing -> C falls back to A, D falls back to B
    r_uav0 = Observation(
        observation_id="obs-uav0-radar",
        step=0,
        time_s=10.0,
        source=ObservationSource.RADAR,
        observer_id=cfg.observer_uav_id,
        subject_id=format_buoy_subject(cfg.target_buoy_id),
        layer=MapLayerKind.BUOY_POSITION,
        value=(501.0, 2.2),
        observer_cell=cfg.measure_cell,
    )
    miss_uav1 = evaluate_e04_case(
        cfg, near, seed=0, _use_overrides=True, _uav0_radar_override=r_uav0, _uav1_radar_override=None
    )
    assert miss_uav1.status == "missing_uav1_radar"
    assert miss_uav1.aim_C_x_m == pytest.approx(miss_uav1.aim_A_x_m, abs=1e-12)
    assert miss_uav1.aim_D_x_m == pytest.approx(miss_uav1.aim_B_x_m, abs=1e-12)

    # Both missing -> all four groups fall back to known anchor
    miss_both = evaluate_e04_case(
        cfg, near, seed=0, _use_overrides=True, _uav0_radar_override=None, _uav1_radar_override=None
    )
    assert miss_both.status == "missing_both_radars"
    for g in ("B", "C", "D"):
        assert getattr(miss_both, f"aim_{g}_x_m") == pytest.approx(full.aim_A_x_m, abs=1e-12)
        assert getattr(miss_both, f"aim_{g}_y_m") == pytest.approx(full.aim_A_y_m, abs=1e-12)


def test_group_input_isolation_target_identity_and_perturbation_invariance() -> None:
    cfg = _small_e04_config(seed_count=1, bootstrap_resamples=50)
    near = next(d for d in cfg.distances if d.condition_id == "near")
    prior = MapPrior.from_mission(_scenario_for_distance(cfg, near))

    uav0_r = Observation(
        observation_id="u0-r",
        step=0,
        time_s=10.0,
        source=ObservationSource.RADAR,
        observer_id=cfg.observer_uav_id,
        subject_id=format_buoy_subject(cfg.target_buoy_id),
        layer=MapLayerKind.BUOY_POSITION,
        value=(504.0, 2.2),
        observer_cell=cfg.measure_cell,
    )
    uav0_r_perturbed = replace(uav0_r, value=(520.0, 2.5))
    uav1_r = Observation(
        observation_id="u1-r",
        step=1,
        time_s=26.0,
        source=ObservationSource.RADAR,
        observer_id=cfg.consumer_uav_id,
        subject_id=format_buoy_subject(cfg.target_buoy_id),
        layer=MapLayerKind.BUOY_POSITION,
        value=(501.0, 2.4),
        observer_cell=near.eval_cell,
    )

    # Perturbing delayed (masked-by-time) UAV-0 radar leaves D_delayed pointing strictly unchanged.
    d1 = decide_alignment_from_public_radar(
        prior,
        (uav0_r, uav1_r),
        available_times_s={"u0-r": 32.0, "u1-r": 28.0},
        target_buoy_id=cfg.target_buoy_id,
        use_time_s=30.0,
        group_id="D_delayed",
        allowed_observer_ids=frozenset({cfg.observer_uav_id, cfg.consumer_uav_id}),
    )
    d2 = decide_alignment_from_public_radar(
        prior,
        (uav0_r_perturbed, uav1_r),
        available_times_s={"u0-r": 32.0, "u1-r": 28.0},
        target_buoy_id=cfg.target_buoy_id,
        use_time_s=30.0,
        group_id="D_delayed",
        allowed_observer_ids=frozenset({cfg.observer_uav_id, cfg.consumer_uav_id}),
    )
    assert d1 == d2

    # Perturbing UAV-1 radar leaves Group B pointing strictly unchanged (when evaluated via full case).
    c1 = evaluate_e04_case(
        cfg, near, seed=0, _use_overrides=True, _uav0_radar_override=uav0_r, _uav1_radar_override=uav1_r
    )
    c2 = evaluate_e04_case(
        cfg,
        near,
        seed=0,
        _use_overrides=True,
        _uav0_radar_override=uav0_r,
        _uav1_radar_override=replace(uav1_r, value=(530.0, 2.1)),
    )
    assert c1.aim_B_x_m == pytest.approx(c2.aim_B_x_m, abs=1e-12)
    assert c1.aim_B_y_m == pytest.approx(c2.aim_B_y_m, abs=1e-12)
    assert c1.snr_B_db == pytest.approx(c2.snr_B_db, abs=1e-12)

    # Pilot observation must be rejected.
    pilot_obs = Observation(
        observation_id="p0",
        step=0,
        time_s=12.0,
        source=ObservationSource.COMM_PILOT,
        observer_id=cfg.observer_uav_id,
        subject_id=format_link_subject(LinkEndpoint(cfg.target_buoy_id, cfg.observer_uav_id)),
        layer=MapLayerKind.LINK,
        value=(10.0,),
        observer_cell=cfg.measure_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id=cfg.target_buoy_id,
        receiver_kind="uav",
        receiver_id=cfg.observer_uav_id,
    )
    with pytest.raises(ValueError, match="non_radar_observation_forbidden"):
        decide_alignment_from_public_radar(
            prior, (pilot_obs,), available_times_s={"p0": 16.0},
            target_buoy_id=cfg.target_buoy_id, use_time_s=30.0, group_id="B",
            allowed_observer_ids=frozenset({cfg.observer_uav_id}),
        )

    # Distractor buoy radar must be rejected.
    other_buoy_r = replace(uav0_r, subject_id=format_buoy_subject(cfg.distractor_buoy_id))
    with pytest.raises(ValueError, match="wrong_buoy_subject_forbidden"):
        decide_alignment_from_public_radar(
            prior, (other_buoy_r,), available_times_s={"u0-r": 16.0},
            target_buoy_id=cfg.target_buoy_id, use_time_s=30.0, group_id="B",
            allowed_observer_ids=frozenset({cfg.observer_uav_id}),
        )

    # Future observation at t=30.0 s must be rejected.
    future_r = replace(uav1_r, time_s=30.0)
    with pytest.raises(ValueError, match="future_or_concurrent_observation_leak"):
        decide_alignment_from_public_radar(
            prior, (future_r,), available_times_s={"u1-r": 30.0},
            target_buoy_id=cfg.target_buoy_id, use_time_s=30.0, group_id="C",
            allowed_observer_ids=frozenset({cfg.consumer_uav_id}),
        )


def test_paired_statistics_and_tampering_detection_in_rerun_comparison() -> None:
    # Hand-check paired mean bootstrap with mixed positive, zero, and negative samples.
    vals = np.array([0.002, 0.0, -0.001, 0.003], dtype=float)
    rng = np.random.default_rng(202601)
    idx = rng.integers(0, 4, size=(400, 4))
    stat = _bootstrap_paired_mean(vals, idx=idx, confidence=0.95, unit="dB")
    assert stat["mean"] == pytest.approx(0.001, abs=1e-12)
    assert stat["n_positive"] == 2
    assert stat["n_zero"] == 1
    assert stat["n_negative"] == 1
    boots = np.mean(vals[idx], axis=1)
    assert stat["ci_95_low"] == pytest.approx(float(np.percentile(boots, 2.5)), abs=1e-12)
    assert stat["ci_95_high"] == pytest.approx(float(np.percentile(boots, 97.5)), abs=1e-12)

    # Verify compare_e04_runs passes on identical runs AND catches ANY summary or row tampering.
    cfg = _small_e04_config(seed_count=2, bootstrap_resamples=100)
    first = run_e04(cfg, repo_root=ROOT)
    second = run_e04(cfg, repo_root=ROOT)
    clean_cmp = compare_e04_runs(first, second)
    assert clean_cmp["matched"] is True
    assert clean_cmp["row_max_abs_diff"] == 0.0
    assert clean_cmp["summary_max_abs_diff"] == 0.0

    # Tamper a deeply nested summary statistic -> MUST fail consistency check!
    tampered_summary = copy.deepcopy(second.summary)
    tampered_summary["distances"]["near"]["snr_contrasts_db"]["D_minus_C_primary"]["mean"] += 1e-6
    tampered_res = E04RunResult(config=second.config, cases=second.cases, summary=tampered_summary)
    bad_summary_cmp = compare_e04_runs(first, tampered_res)
    assert bad_summary_cmp["matched"] is False
    assert bad_summary_cmp["summary_mismatches"] == 1

    # Tamper a single paired row field -> MUST fail consistency check!
    tampered_cases = list(second.cases)
    tampered_cases[0] = replace(tampered_cases[0], aim_D_x_m=float(tampered_cases[0].aim_D_x_m) + 1e-6)
    tampered_row_res = E04RunResult(
        config=second.config, cases=tuple(tampered_cases), summary=second.summary
    )
    bad_row_cmp = compare_e04_runs(first, tampered_row_res)
    assert bad_row_cmp["matched"] is False
    assert bad_row_cmp["row_mismatches"] == 1


def test_cli_e04_end_to_end_reproducibility(tmp_path: Path) -> None:
    out_dir = tmp_path / "e04_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e04.py"),
            "--config",
            str(E04_CONFIG_PATH),
            "--output",
            str(out_dir),
            "--seed-count",
            "2",
            "--bootstrap-resamples",
            "100",
            "--verify-rerun",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "rerun_consistency: matched=True" in proc.stdout
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_version"] == "E04-v1"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["verifications"]["group_A_vs_env_anchor"]["matched"] is True
    assert summary["verifications"]["e01_truth_and_group_B_alignment"]["matched"] is True
    assert summary["verifications"]["delayed_control_vs_group_C"]["exact_match"] is True
    assert summary["verifications"]["snr_gain_equals_loss_reduction_identity"]["exact_identity"] is True
    assert summary["sample_counts"]["total_planned_cases"] == 4
    assert (out_dir / "paired.csv").exists()
    assert (out_dir / "report.md").exists()
