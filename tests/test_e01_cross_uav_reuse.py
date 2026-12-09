"""Tests for E01-v1 cross-UAV measurement reuse experiment.

Covers:
- deterministic same-seed replay and alignment with PhasedMissionEnv diagnostics;
- invariance to swapping group execution order (shared vs masked);
- zero effect of delayed observations (negative control);
- cross-buoy isolation (observations of another buoy never alter target link/buoy);
- strict isolation between ground truth / future observations and predictor inputs;
- hand-checked RMSE, MAE, horizontal position RMSE, paired differences, and
  seed-paired bootstrap confidence intervals (without assuming positive effect);
- separation of generator vs estimator spatial correlation length;
- missing-pilot fallback retention and end-to-end headless CLI reproducibility.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import (
    GridCoord,
    LinkEndpoint,
    MapLayerKind,
    Observation,
    ObservationSource,
    format_buoy_subject,
    format_link_subject,
)
from maritime_uav.experiments.e01_cross_uav_reuse import (
    compare_e01_runs,
    compute_mae,
    compute_position_rmse,
    compute_rmse,
    evaluate_paired_case,
    load_e01_config,
    paired_metric_comparison,
    predict_from_public_history,
    run_e01,
    scenario_for_condition,
)
from maritime_uav.mapping.prior import MapPrior

ROOT = Path(__file__).resolve().parents[1]
E01_CONFIG_PATH = ROOT / "configs" / "scenarios" / "e01.yaml"


def _small_config(seed_count: int = 4, bootstrap_resamples: int = 200):
    return load_e01_config(
        E01_CONFIG_PATH,
        repo_root=ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=bootstrap_resamples,
    )


def test_same_seed_replay_is_identical() -> None:
    cfg = _small_config(seed_count=3, bootstrap_resamples=100)
    first = run_e01(cfg, repo_root=ROOT)
    second = run_e01(cfg, repo_root=ROOT)
    comparison = compare_e01_runs(first, second)
    assert comparison["matched"] is True
    assert comparison["max_abs_diff"] == 0.0
    assert first.cases == second.cases
    # Verify batch run_e01 matches standalone evaluate_paired_case bit-for-bit.
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    near = next(d for d in cfg.distances if d.condition_id == "near")
    standalone = evaluate_paired_case(cfg, matched, near, seed=1)
    from_batch = next(c for c in first.cases if c.case_id == standalone.case_id)
    assert from_batch == standalone


def test_swapping_group_execution_order_does_not_change_results() -> None:
    cfg = _small_config(seed_count=3, bootstrap_resamples=100)
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    for dist in cfg.distances:
        for seed in cfg.seeds:
            forward = evaluate_paired_case(
                cfg, matched, dist, seed, group_order=("shared", "masked")
            )
            swapped = evaluate_paired_case(
                cfg, matched, dist, seed, group_order=("masked", "shared")
            )
            assert forward == swapped


def test_delayed_message_has_zero_effect() -> None:
    cfg = _small_config(seed_count=5, bootstrap_resamples=200)
    delayed = next(r for r in cfg.regimes if r.regime_id == "delayed_control")
    for dist in cfg.distances:
        for seed in cfg.seeds:
            case = evaluate_paired_case(cfg, delayed, dist, seed)
            assert case.status != "failed"
            assert case.radar_delivered_before_use is False
            assert case.pilot_delivered_before_use is False
            assert case.shared_pred_snr_db == pytest.approx(case.masked_pred_snr_db, abs=1e-12)
            assert case.shared_pred_residual_db == pytest.approx(
                case.masked_pred_residual_db, abs=1e-12
            )
            assert case.shared_pred_buoy_x_m == pytest.approx(
                case.masked_pred_buoy_x_m, abs=1e-12
            )
            assert case.shared_pred_buoy_y_m == pytest.approx(
                case.masked_pred_buoy_y_m, abs=1e-12
            )
    result = run_e01(cfg, repo_root=ROOT)
    delayed_summary = result.summary["regimes"]["delayed_control"]
    pos_metric = delayed_summary["buoy_position_unique_seeds"]["buoy_position_rmse_m"]
    assert pos_metric["improvement_masked_minus_shared"] == 0.0
    assert pos_metric["ci_95_low"] == 0.0
    assert pos_metric["ci_95_high"] == 0.0
    assert pos_metric["assessment"] == "exact_zero"
    for dist in cfg.distances:
        metrics = delayed_summary["distances"][dist.condition_id]["metrics"]
        for key in ("snr_rmse_db", "snr_mae_db", "residual_rmse_db"):
            assert metrics[key]["improvement_masked_minus_shared"] == 0.0
            assert metrics[key]["ci_95_low"] == 0.0
            assert metrics[key]["ci_95_high"] == 0.0
            assert metrics[key]["assessment"] == "exact_zero"


def test_other_buoy_observations_do_not_update_target_link_or_buoy() -> None:
    cfg = _small_config(seed_count=1, bootstrap_resamples=50)
    near = next(d for d in cfg.distances if d.condition_id == "near")
    scenario = scenario_for_condition(cfg, near, buoy_to_uav_residual_length_m=200.0)
    prior = MapPrior.from_mission(scenario)

    other_radar = Observation(
        observation_id="obs-other-radar",
        step=0,
        time_s=10.0,
        source=ObservationSource.RADAR,
        observer_id=cfg.observer_uav_id,
        subject_id=format_buoy_subject(cfg.distractor_buoy_id),
        layer=MapLayerKind.BUOY_POSITION,
        value=(1065.0, 2.3),
        observer_cell=cfg.measure_cell,
    )
    other_pilot = Observation(
        observation_id="obs-other-pilot",
        step=0,
        time_s=12.0,
        source=ObservationSource.COMM_PILOT,
        observer_id=cfg.observer_uav_id,
        subject_id=format_link_subject(LinkEndpoint(cfg.distractor_buoy_id, cfg.observer_uav_id)),
        layer=MapLayerKind.LINK,
        value=(18.5,),
        observer_cell=cfg.measure_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id=cfg.distractor_buoy_id,
        receiver_kind="uav",
        receiver_id=cfg.observer_uav_id,
        received_time_s=12.4,
    )

    baseline = predict_from_public_history(
        prior,
        (),
        delivery_times_s={},
        eval_cell=near.eval_cell,
        target_buoy_id=cfg.target_buoy_id,
        use_time_s=cfg.use_time_s,
        forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
    )
    with_other = predict_from_public_history(
        prior,
        (other_radar, other_pilot),
        delivery_times_s={"obs-other-radar": 16.0, "obs-other-pilot": 16.0},
        eval_cell=near.eval_cell,
        target_buoy_id=cfg.target_buoy_id,
        use_time_s=cfg.use_time_s,
        forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
    )

    assert with_other.pred_snr_db == pytest.approx(baseline.pred_snr_db, abs=1e-12)
    assert with_other.pred_residual_db == pytest.approx(baseline.pred_residual_db, abs=1e-12)
    assert with_other.pred_buoy_x_m == pytest.approx(baseline.pred_buoy_x_m, abs=1e-12)
    assert with_other.pred_buoy_y_m == pytest.approx(baseline.pred_buoy_y_m, abs=1e-12)
    assert with_other.residual_variance_db2 == pytest.approx(
        baseline.residual_variance_db2, abs=1e-12
    )
    assert with_other.buoy_cov_trace_m2 == pytest.approx(baseline.buoy_cov_trace_m2, abs=1e-12)


def test_truth_and_future_observations_are_isolated_from_predictor() -> None:
    cfg = _small_config(seed_count=1, bootstrap_resamples=50)
    near = next(d for d in cfg.distances if d.condition_id == "near")
    scenario = scenario_for_condition(cfg, near, buoy_to_uav_residual_length_m=200.0)
    prior = MapPrior.from_mission(scenario)

    # Consumer UAV observation at use_time_s must be rejected immediately.
    uav2_local_pilot = Observation(
        observation_id="obs-uav1-local",
        step=1,
        time_s=29.0,
        source=ObservationSource.COMM_PILOT,
        observer_id=cfg.consumer_uav_id,
        subject_id=format_link_subject(LinkEndpoint(cfg.target_buoy_id, cfg.consumer_uav_id)),
        layer=MapLayerKind.LINK,
        value=(12.0,),
        observer_cell=near.eval_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id=cfg.target_buoy_id,
        receiver_kind="uav",
        receiver_id=cfg.consumer_uav_id,
    )
    with pytest.raises(ValueError, match="forbidden_observer_leak"):
        predict_from_public_history(
            prior,
            (uav2_local_pilot,),
            delivery_times_s={"obs-uav1-local": 29.0},
            eval_cell=near.eval_cell,
            target_buoy_id=cfg.target_buoy_id,
            use_time_s=cfg.use_time_s,
            forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
        )

    # Future or concurrent observation at t >= use_time_s must be rejected immediately.
    future_pilot = replace(
        uav2_local_pilot,
        observation_id="obs-future",
        observer_id=cfg.observer_uav_id,
        time_s=cfg.use_time_s,
    )
    with pytest.raises(ValueError, match="future_or_concurrent_observation_leak"):
        predict_from_public_history(
            prior,
            (future_pilot,),
            delivery_times_s={"obs-future": cfg.use_time_s},
            eval_cell=near.eval_cell,
            target_buoy_id=cfg.target_buoy_id,
            use_time_s=cfg.use_time_s,
            forbidden_observer_ids=frozenset({cfg.consumer_uav_id}),
        )

    # Masked prediction must depend ONLY on public prior (not on seed/truth realization).
    matched = next(r for r in cfg.regimes if r.regime_id == "matched")
    case_seed0 = evaluate_paired_case(cfg, matched, near, seed=0)
    case_seed1 = evaluate_paired_case(cfg, matched, near, seed=1)
    assert case_seed0.true_snr_db != case_seed1.true_snr_db
    assert case_seed0.masked_pred_snr_db == pytest.approx(case_seed1.masked_pred_snr_db, abs=1e-12)
    assert case_seed0.masked_pred_residual_db == pytest.approx(0.0, abs=1e-12)
    assert case_seed0.masked_pred_buoy_x_m == pytest.approx(550.0, abs=1e-12)
    assert case_seed0.masked_pred_buoy_y_m == pytest.approx(-550.0, abs=1e-12)


def test_metrics_and_paired_bootstrap_match_hand_calculation() -> None:
    # Include positive, zero, and negative per-seed error differences.
    masked_errs = [4.0, -2.0, 1.0, -3.0]
    shared_errs = [2.0, -2.0, 2.0, -1.0]

    expected_rmse_m = math.sqrt((16.0 + 4.0 + 1.0 + 9.0) / 4.0)
    expected_rmse_s = math.sqrt((4.0 + 4.0 + 4.0 + 1.0) / 4.0)
    expected_mae_m = (4.0 + 2.0 + 1.0 + 3.0) / 4.0
    expected_mae_s = (2.0 + 2.0 + 2.0 + 1.0) / 4.0

    assert compute_rmse(masked_errs) == pytest.approx(expected_rmse_m, abs=1e-12)
    assert compute_rmse(shared_errs) == pytest.approx(expected_rmse_s, abs=1e-12)
    assert compute_mae(masked_errs) == pytest.approx(expected_mae_m, abs=1e-12)
    assert compute_mae(shared_errs) == pytest.approx(expected_mae_s, abs=1e-12)

    # Buoy horizontal position RMSE = sqrt(mean(dx^2 + dy^2))
    euclid = [math.hypot(3.0, 4.0), math.hypot(0.0, 0.0)]
    assert compute_position_rmse(euclid) == pytest.approx(math.sqrt(25.0 / 2.0), abs=1e-12)

    # Hand-check paired bootstrap with fixed seed and negative/mixed deltas.
    def _rmse_np(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr * arr)))

    comp = paired_metric_comparison(
        metric="snr_rmse",
        unit="dB",
        masked_errors=masked_errs,
        shared_errors=shared_errs,
        stat_fn=_rmse_np,
        resamples=500,
        confidence=0.95,
        bootstrap_seed=42,
    )
    assert comp.masked == pytest.approx(expected_rmse_m, abs=1e-12)
    assert comp.shared == pytest.approx(expected_rmse_s, abs=1e-12)
    assert comp.improvement_masked_minus_shared == pytest.approx(
        expected_rmse_m - expected_rmse_s, abs=1e-12
    )
    assert comp.n_seed_improved == 2
    assert comp.n_seed_zero_diff == 1
    assert comp.n_seed_worsened == 1

    # Recompute bootstrap percentiles independently from the exact same RNG sequence.
    rng = np.random.default_rng(42)
    idx = rng.integers(0, 4, size=(500, 4))
    m_arr = np.asarray(masked_errs, dtype=float)
    s_arr = np.asarray(shared_errs, dtype=float)
    deltas = np.sqrt(np.mean(m_arr[idx] ** 2, axis=1)) - np.sqrt(np.mean(s_arr[idx] ** 2, axis=1))
    assert comp.ci_95_low == pytest.approx(float(np.percentile(deltas, 2.5)), abs=1e-12)
    assert comp.ci_95_high == pytest.approx(float(np.percentile(deltas, 97.5)), abs=1e-12)

    # Also verify negative-effect case is faithfully reported without asserting positivity.
    neg_comp = paired_metric_comparison(
        metric="snr_rmse",
        unit="dB",
        masked_errors=[1.0, 1.0, 1.0, 1.0],
        shared_errors=[3.0, 3.0, 3.0, 3.0],
        stat_fn=_rmse_np,
        resamples=200,
        confidence=0.95,
        bootstrap_seed=7,
    )
    assert neg_comp.improvement_masked_minus_shared == pytest.approx(-2.0, abs=1e-12)
    assert neg_comp.assessment == "negative_gain"


def test_missing_pilot_falls_back_to_prior_and_is_retained() -> None:
    cfg = _small_config(seed_count=1, bootstrap_resamples=50)
    # Raise SNR threshold well above nominal SNR so UAV-0's pilot is reliably missed.
    hard_mission = replace(cfg.base_scenario, snr_threshold_db=100.0)
    hard_cfg = replace(cfg, base_scenario=hard_mission)
    matched = next(r for r in hard_cfg.regimes if r.regime_id == "matched")
    same = next(d for d in hard_cfg.distances if d.condition_id == "same_point")
    case = evaluate_paired_case(hard_cfg, matched, same, seed=0)
    assert case.status == "missing_pilot"
    assert case.pilot_received is False
    assert case.pilot_missing_reason == "pilot_channel_failure"
    assert case.radar_received is True
    # Without pilot, residual prediction falls back cleanly to prior (0 dB), while radar still updates buoy.
    assert case.shared_pred_residual_db == pytest.approx(0.0, abs=1e-12)
    assert case.masked_pred_residual_db == pytest.approx(0.0, abs=1e-12)
    assert case.shared_pred_buoy_x_m != case.masked_pred_buoy_x_m


def test_spatial_mismatch_separates_generator_and_estimator_priors() -> None:
    cfg = _small_config(seed_count=2, bootstrap_resamples=50)
    short = next(r for r in cfg.regimes if r.regime_id == "mismatch_short")
    near = next(d for d in cfg.distances if d.condition_id == "near")
    assert short.true_residual_length_m != short.map_residual_length_m
    case = evaluate_paired_case(cfg, short, near, seed=0)
    assert case.true_residual_length_m == pytest.approx(80.0)
    assert case.map_residual_length_m == pytest.approx(200.0)
    # Buoy anchor distances must be strictly equal (500.0 m) across all four B positions.
    for dist in cfg.distances:
        c = evaluate_paired_case(cfg, short, dist, seed=0)
        assert c.distance_b_anchor_m == pytest.approx(500.0, abs=1e-9)


def test_cli_end_to_end_reproducibility(tmp_path: Path) -> None:
    out_dir = tmp_path / "e01_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e01.py"),
            "--config",
            str(E01_CONFIG_PATH),
            "--output",
            str(out_dir),
            "--seed-count",
            "3",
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
    assert summary["task_version"] == "E01-v1"
    assert summary["status"] == "completed"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["sample_counts"]["total_paired_cases"] == 4 * 4 * 3
    assert (out_dir / "paired.csv").exists()
    assert (out_dir / "report.md").exists()
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "E01-v1" in report_text
    assert "delayed_control" in report_text
    assert "mismatch_short" in report_text
