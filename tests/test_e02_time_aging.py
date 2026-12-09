"""Tests for E02-v1 temporal aging of shared cross-UAV measurements.

Covers:
- regression alignment at t=30 s against docs/experiments/results/E01/paired.csv;
- genuine physical progression to t=222 s (step 13) with UAV-1 remaining at B
  and exact diagnostic alignment;
- reuse of a single step-0 radar & pilot observation across all 6 timestamps;
- exact-zero delayed control (delivery=224 s) at all 6 timestamps;
- strict isolation rejecting UAV-1 local pilots and future/concurrent obs;
- independence of generator vs estimator residual time constants (tau_s);
- buoy deduplication and hand-checked paired decay bootstrap (without requiring
  positive gain or monotonic decay);
- end-to-end headless CLI reproducibility.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import (
    LinkEndpoint,
    MapLayerKind,
    Observation,
    ObservationSource,
    format_link_subject,
)
from maritime_uav.experiments.e01_cross_uav_reuse import predict_from_public_history
from maritime_uav.experiments.e02_time_aging import (
    audit_delayed_control,
    compare_e02_runs,
    evaluate_e02_trajectory,
    load_e02_config,
    paired_decay_comparison,
    run_e02,
    scenario_for_e02,
    verify_against_e01_paired_csv,
)
from maritime_uav.mapping.prior import MapPrior

ROOT = Path(__file__).resolve().parents[1]
E02_CONFIG_PATH = ROOT / "configs" / "scenarios" / "e02.yaml"


def _small_e02_config(seed_count: int = 3, bootstrap_resamples: int = 200):
    return load_e02_config(
        E02_CONFIG_PATH,
        repo_root=ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=bootstrap_resamples,
    )


def test_first_eval_time_30s_matches_e01_paired_csv() -> None:
    cfg = _small_e02_config(seed_count=3, bootstrap_resamples=100)
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    cases = []
    for dist in cfg.distances:
        for seed in cfg.seeds:
            cases.extend(evaluate_e02_trajectory(cfg, matched, dist, seed))
    alignment = verify_against_e01_paired_csv(cfg, cases, repo_root=ROOT)
    assert alignment["checked"] is True
    assert alignment["compared_rows"] == 2 * len(cfg.seeds)
    assert alignment["mismatch_count"] == 0
    assert alignment["matched"] is True
    assert alignment["max_abs_diff"] <= cfg.e01_ref_float_tolerance


def test_final_eval_time_222s_advances_world_and_keeps_uav1_at_b() -> None:
    cfg = _small_e02_config(seed_count=2, bootstrap_resamples=100)
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    same = next(d for d in cfg.distances if d.condition_id == "same_point")
    traj = evaluate_e02_trajectory(cfg, matched, same, seed=0)
    assert len(traj) == 6
    times = [c.use_time_s for c in traj]
    steps = [c.use_step for c in traj]
    assert times == [30.0, 46.0, 62.0, 94.0, 158.0, 222.0]
    assert steps == [1, 2, 3, 5, 9, 13]

    first, last = traj[0], traj[-1]
    assert last.use_step == 13
    assert last.actual_world_time_s == pytest.approx(222.0, abs=1e-9)
    assert last.actual_env_diag_time_s == pytest.approx(222.0, abs=1e-9)
    assert last.actual_uav1_cell == "2,1"
    assert last.clock_and_cell_verified is True
    assert last.env_diag_max_diff_db is not None and last.env_diag_max_diff_db <= 1e-9
    # World state must genuinely evolve between 30 s and 222 s (not reuse initial truth).
    assert last.true_residual_db != pytest.approx(first.true_residual_db, abs=1e-6)
    assert (last.true_buoy_x_m, last.true_buoy_y_m) != pytest.approx(
        (first.true_buoy_x_m, first.true_buoy_y_m), abs=1e-6
    )
    if last.uav2_pilot_received:
        assert last.actual_uav2_pilot_time_s == pytest.approx(222.0, abs=1e-9)


def test_same_seed_reuses_single_step0_measurement_across_all_timestamps() -> None:
    cfg = _small_e02_config(seed_count=2, bootstrap_resamples=100)
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    near = next(d for d in cfg.distances if d.condition_id == "near")
    traj = evaluate_e02_trajectory(cfg, matched, near, seed=1)

    for item in traj:
        assert item.radar_sample_time_s == pytest.approx(10.0, abs=1e-9)
        assert item.pilot_sample_time_s == pytest.approx(12.0, abs=1e-9)
        assert item.radar_age_s == pytest.approx(item.use_time_s - 10.0, abs=1e-9)
        assert item.pilot_age_s == pytest.approx(item.use_time_s - 12.0, abs=1e-9)

    # Under OU decay with map tau=60 s and NO new measurements, predicted residual
    # mean must follow exact exponential decay exp(-(t2 - t1)/60) from step 0's posterior.
    r30 = traj[0].shared_pred_residual_db
    assert r30 is not None
    for item in traj[1:]:
        expected_r = r30 * math.exp(-(item.use_time_s - 30.0) / 60.0)
        assert item.shared_pred_residual_db == pytest.approx(expected_r, abs=1e-9)


def test_delayed_control_is_exact_zero_at_all_timestamps() -> None:
    cfg = _small_e02_config(seed_count=3, bootstrap_resamples=100)
    delayed = next(r for r in cfg.regimes if r.regime_id == "delayed_control")
    cases = []
    for dist in cfg.distances:
        for seed in cfg.seeds:
            cases.extend(evaluate_e02_trajectory(cfg, delayed, dist, seed))
    audit = audit_delayed_control(cases)
    assert audit["total_rows"] == 2 * 6 * len(cfg.seeds)
    assert audit["compared_rows"] == audit["total_rows"]
    assert audit["anomaly_count"] == 0
    assert audit["max_abs_diff"] == 0.0
    assert audit["exact_match"] is True


def test_predictor_rejects_local_and_future_observations_at_later_times() -> None:
    cfg = _small_e02_config(seed_count=1, bootstrap_resamples=50)
    same = next(d for d in cfg.distances if d.condition_id == "same_point")
    scenario = scenario_for_e02(cfg, same, buoy_to_uav_residual_tau_s=60.0)
    prior = MapPrior.from_mission(scenario)

    uav1_step1_pilot = Observation(
        observation_id="obs-uav1-t30",
        step=1,
        time_s=30.0,
        source=ObservationSource.COMM_PILOT,
        observer_id=cfg.consumer_uav_id,
        subject_id=format_link_subject(LinkEndpoint(cfg.target_buoy_id, cfg.consumer_uav_id)),
        layer=MapLayerKind.LINK,
        value=(11.0,),
        observer_cell=same.eval_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id=cfg.target_buoy_id,
        receiver_kind="uav",
        receiver_id=cfg.consumer_uav_id,
    )
    with pytest.raises(ValueError, match="forbidden_observer_leak"):
        predict_from_public_history(
            prior,
            (uav1_step1_pilot,),
            delivery_times_s={"obs-uav1-t30": 32.0},
            eval_cell=same.eval_cell,
            target_buoy_id=cfg.target_buoy_id,
            use_time_s=46.0,
            forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
        )

    future_uav0 = Observation(
        observation_id="obs-future-t222",
        step=13,
        time_s=222.0,
        source=ObservationSource.COMM_PILOT,
        observer_id=cfg.observer_uav_id,
        subject_id=format_link_subject(LinkEndpoint(cfg.target_buoy_id, cfg.observer_uav_id)),
        layer=MapLayerKind.LINK,
        value=(9.0,),
        observer_cell=same.eval_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id=cfg.target_buoy_id,
        receiver_kind="uav",
        receiver_id=cfg.observer_uav_id,
    )
    with pytest.raises(ValueError, match="future_or_concurrent_observation_leak"):
        predict_from_public_history(
            prior,
            (future_uav0,),
            delivery_times_s={"obs-future-t222": 222.0},
            eval_cell=same.eval_cell,
            target_buoy_id=cfg.target_buoy_id,
            use_time_s=222.0,
            forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
        )


def test_generator_and_estimator_tau_are_independent() -> None:
    cfg = _small_e02_config(seed_count=1, bootstrap_resamples=50)
    fast = next(r for r in cfg.regimes if r.regime_id == "fast_fading")
    slow = next(r for r in cfg.regimes if r.regime_id == "slow_fading")
    same = next(d for d in cfg.distances if d.condition_id == "same_point")

    traj_fast = evaluate_e02_trajectory(cfg, fast, same, seed=0)
    traj_slow = evaluate_e02_trajectory(cfg, slow, same, seed=0)

    # Generator tau differs -> true residuals at t=30 s and t=222 s must differ.
    assert traj_fast[0].true_residual_tau_s == pytest.approx(20.0)
    assert traj_slow[0].true_residual_tau_s == pytest.approx(120.0)
    assert traj_fast[0].true_residual_db != pytest.approx(traj_slow[0].true_residual_db, abs=1e-6)
    assert traj_fast[-1].true_residual_db != pytest.approx(traj_slow[-1].true_residual_db, abs=1e-6)

    # Buoy drift process is untouched across regimes -> true buoy position is identical.
    for cf, cs in zip(traj_fast, traj_slow, strict=True):
        assert cf.true_buoy_x_m == pytest.approx(cs.true_buoy_x_m, abs=1e-12)
        assert cf.true_buoy_y_m == pytest.approx(cs.true_buoy_y_m, abs=1e-12)
        assert cf.map_residual_tau_s == pytest.approx(60.0)
        assert cs.map_residual_tau_s == pytest.approx(60.0)

    # Both estimators use map tau=60 s to decay their respective step-0 posteriors.
    ratio_fast = traj_fast[-1].shared_pred_residual_db / traj_fast[0].shared_pred_residual_db
    ratio_slow = traj_slow[-1].shared_pred_residual_db / traj_slow[0].shared_pred_residual_db
    expected_ratio = math.exp(-(222.0 - 30.0) / 60.0)
    assert ratio_fast == pytest.approx(expected_ratio, abs=1e-9)
    assert ratio_slow == pytest.approx(expected_ratio, abs=1e-9)


def test_buoy_deduplication_and_paired_decay_bootstrap_hand_check() -> None:
    # Hand-check paired decay comparison (including negative / non-monotonic synthetic data).
    early_m = [4.0, 2.0, 3.0, 5.0]
    early_s = [2.0, 2.0, 1.0, 3.0]
    late_m = [4.0, 2.0, 3.0, 5.0]
    late_s = [4.0, 3.0, 3.0, 5.0]  # late has negative gain (shared worse than masked)

    def _rmse_np(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr * arr)))

    comp = paired_decay_comparison(
        metric="snr_rmse_decay_30_minus_222",
        unit="dB",
        early_use_time_s=30.0,
        late_use_time_s=222.0,
        early_masked=early_m,
        early_shared=early_s,
        late_masked=late_m,
        late_shared=late_s,
        stat_fn=_rmse_np,
        resamples=400,
        confidence=0.95,
        bootstrap_seed=202601,
    )
    expected_early = _rmse_np(np.array(early_m)) - _rmse_np(np.array(early_s))
    expected_late = _rmse_np(np.array(late_m)) - _rmse_np(np.array(late_s))
    assert comp.early_improvement == pytest.approx(expected_early, abs=1e-12)
    assert comp.late_improvement == pytest.approx(expected_late, abs=1e-12)
    assert comp.decay_early_minus_late == pytest.approx(expected_early - expected_late, abs=1e-12)

    # Verify exact shared-index bootstrap reproduction.
    rng = np.random.default_rng(202601)
    idx = rng.integers(0, 4, size=(400, 4))
    em, es = np.array(early_m), np.array(early_s)
    lm, ls = np.array(late_m), np.array(late_s)
    deltas = (
        np.sqrt(np.mean(em[idx] ** 2, axis=1)) - np.sqrt(np.mean(es[idx] ** 2, axis=1))
    ) - (
        np.sqrt(np.mean(lm[idx] ** 2, axis=1)) - np.sqrt(np.mean(ls[idx] ** 2, axis=1))
    )
    assert comp.ci_95_low == pytest.approx(float(np.percentile(deltas, 2.5)), abs=1e-12)
    assert comp.ci_95_high == pytest.approx(float(np.percentile(deltas, 97.5)), abs=1e-12)

    # Verify deduplication count in run_e02 summary equals unique seed count (not 2x across distances).
    cfg = _small_e02_config(seed_count=2, bootstrap_resamples=100)
    res = run_e02(cfg, repo_root=ROOT)
    bp_30 = res.summary["regimes"]["matched"]["buoy_position_unique_seeds_by_time"]["30"]
    assert bp_30["counts"]["n_unique_seeds"] == 2
    assert bp_30["buoy_position_rmse_m"]["n_evaluated"] == 2

    # Verify batch run_e02 matches standalone evaluate_e02_trajectory and swapped group order.
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    near = next(d for d in cfg.distances if d.condition_id == "near")
    standalone = evaluate_e02_trajectory(cfg, matched, near, seed=0, group_order=("masked", "shared"))
    from_batch = tuple(
        c
        for c in res.cases
        if c.regime_id == "matched" and c.distance_id == "near" and c.seed == 0
    )
    assert from_batch == standalone


def test_cli_e02_end_to_end_reproducibility(tmp_path: Path) -> None:
    out_dir = tmp_path / "e02_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e02.py"),
            "--config",
            str(E02_CONFIG_PATH),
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
    assert "e01_30s_alignment: checked=True matched=True" in proc.stdout
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_version"] == "E02-v1"
    assert summary["status"] == "completed"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["verifications"]["e01_30s_alignment"]["matched"] is True
    assert summary["verifications"]["delayed_control_audit"]["exact_match"] is True
    assert summary["sample_counts"]["total_paired_rows"] == 4 * 2 * 6 * 2
    assert (out_dir / "paired.csv").exists()
    assert (out_dir / "report.md").exists()
