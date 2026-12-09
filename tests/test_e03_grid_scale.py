"""Tests for E03-v1 storage grid scale and origin sensitivity experiment.

Covers:
- half-open boundary membership, full-domain coverage without clipping, and
  explicit out-of-bounds rejection;
- exact origin-offset and same-cell checkpoints specified in E03.md
  (same_point=0 m everywhere; zero-offset near at 100/200/400 m -> 141.4/282.8/0 m;
  200 m with dx=100, dy=100 -> near shares cell with A);
- exact 50 m / 100 m equivalence on 100 m-multiple physical points;
- exact alignment of 100 m baseline with docs/experiments/results/E01/paired.csv;
- invariance of input fingerprints, masked predictions, buoy positions, and
  propagation baselines across all 22 grid configurations;
- within-seed origin averaging and seed-level paired bootstrap deduplication
  (hand-checked without presupposing which grid size wins);
- identical same-seed replay and end-to-end headless CLI reproducibility.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import GridCoord
from maritime_uav.experiments.e03_grid_scale import (
    _bootstrap_mae_diff,
    _bootstrap_rmse_diff,
    audit_50m_100m_equivalence,
    audit_cross_grid_invariance,
    build_storage_grid_spec,
    compare_e03_runs,
    load_e03_config,
    predict_link_residual_on_storage_grid,
    run_e03,
    verify_100m_against_e01,
)

ROOT = Path(__file__).resolve().parents[1]
E03_CONFIG_PATH = ROOT / "configs" / "scenarios" / "e03.yaml"


def _small_e03_config(seed_count: int = 3, bootstrap_resamples: int = 200):
    return load_e03_config(
        E03_CONFIG_PATH,
        repo_root=ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=bootstrap_resamples,
    )


def test_half_open_boundaries_and_no_clipping() -> None:
    grid = build_storage_grid_spec(
        cell_size_m=200.0,
        purpose="test",
        dx_m=100.0,
        dy_m=100.0,
        physical_width_m=1100.0,
        physical_height_m=1100.0,
    )
    # Northwest origin is (-100, +100); covers [0, 1100) x (-1100, 0] with 6x6 cells.
    assert grid.origin_x_m == pytest.approx(-100.0)
    assert grid.origin_y_m == pytest.approx(100.0)
    assert grid.grid_cols == 6
    assert grid.grid_rows == 6

    # x uses [left, right): x=100 belongs to col 1 (not col 0).
    cell_x_edge, _ = grid.quantize(100.0, -50.0)
    assert cell_x_edge == GridCoord(0, 1)
    cell_x_left, _ = grid.quantize(100.0 - 1e-9, -50.0)
    assert cell_x_left == GridCoord(0, 0)

    # y uses (bottom, top]: y=-100 belongs to row 1 via floor((100 - (-100))/200)=1,
    # matching coordinates.py half-open semantics.
    cell_y_edge, _ = grid.quantize(50.0, -100.0)
    assert cell_y_edge == GridCoord(1, 0)
    cell_y_above, _ = grid.quantize(50.0, -100.0 + 1e-9)
    assert cell_y_above == GridCoord(0, 0)

    # Out-of-bounds must raise ValueError instead of clipping to an edge cell.
    with pytest.raises(ValueError, match="outside storage grid"):
        grid.quantize(-150.0, -50.0)
    with pytest.raises(ValueError, match="outside storage grid"):
        grid.quantize(1150.0, -50.0)


def test_origin_offset_and_same_cell_checkpoints() -> None:
    cfg = _small_e03_config(seed_count=1, bootstrap_resamples=50)
    assert len(cfg.grid_specs) == 22

    a_xy = (150.0, -250.0)
    near_xy = (250.0, -150.0)
    by_id = {g.grid_id: g for g in cfg.grid_specs}

    # Same physical point maps to zero grid-centre distance for EVERY grid config.
    for g in cfg.grid_specs:
        ca, c_a = g.quantize(*a_xy)
        cb, c_b = g.quantize(*a_xy)
        assert ca == cb
        assert math.hypot(c_b[0] - c_a[0], c_b[1] - c_a[1]) == pytest.approx(0.0, abs=1e-12)

    # Zero-offset near point at 50, 100, 200, 400 m -> 141.42, 141.42, 282.84, 0.0 m.
    for gid, expected_dist, expected_same in (
        ("h50_dx0_dy0", math.hypot(100.0, 100.0), False),
        ("h100_dx0_dy0", math.hypot(100.0, 100.0), False),
        ("h200_dx0_dy0", math.hypot(200.0, 200.0), False),
        ("h400_dx0_dy0", 0.0, True),
        ("h200_dx100_dy100", 0.0, True),
    ):
        g = by_id[gid]
        ca, c_a = g.quantize(*a_xy)
        cb, c_b = g.quantize(*near_xy)
        assert (ca == cb) is expected_same
        assert math.hypot(c_b[0] - c_a[0], c_b[1] - c_a[1]) == pytest.approx(expected_dist, abs=1e-9)

    # Same-cell reuse uses rho=1.0 -> exact scalar Kalman update + OU decay.
    _, _, _, _, gdist, same_cell, pred_res = predict_link_residual_on_storage_grid(
        storage_grid=by_id["h200_dx100_dy100"],
        measure_xy=a_xy,
        eval_xy=near_xy,
        pilot_snr_db=14.0,
        pilot_baseline_at_a_db=10.0,
        pilot_sample_time_s=12.0,
        delivery_time_s=16.0,
        use_time_s=30.0,
        residual_sigma_db=4.0,
        residual_length_m=200.0,
        residual_tau_s=60.0,
        pilot_noise_db=1.0,
    )
    assert same_cell is True
    assert gdist == pytest.approx(0.0, abs=1e-12)
    expected_scalar = (16.0 / (16.0 + 1.0)) * 4.0 * math.exp(-18.0 / 60.0)
    assert pred_res == pytest.approx(expected_scalar, abs=1e-12)


def test_50m_100m_equivalence_e01_alignment_and_invariance() -> None:
    cfg = _small_e03_config(seed_count=3, bootstrap_resamples=100)
    first = run_e03(cfg, repo_root=ROOT)
    second = run_e03(cfg, repo_root=ROOT)

    assert len(first.cases) == 3 * 4 * 22
    assert compare_e03_runs(first, second)["matched"] is True
    assert compare_e03_runs(first, second)["max_abs_diff"] == 0.0

    e01_ver = verify_100m_against_e01(cfg, first.cases, repo_root=ROOT)
    assert e01_ver["checked"] is True
    assert e01_ver["compared_rows"] == 3 * 4
    assert e01_ver["mismatch_count"] == 0
    assert e01_ver["matched"] is True

    inv_ver = audit_cross_grid_invariance(first.cases)
    assert inv_ver["exact_invariant"] is True
    assert inv_ver["fingerprint_mismatches"] == 0
    assert inv_ver["numeric_anomalies"] == 0

    eq_ver = audit_50m_100m_equivalence(first.cases)
    assert eq_ver["equivalent"] is True
    assert eq_ver["compared_rows"] == 3 * 4
    assert eq_ver["max_abs_diff"] <= 1e-12


def test_within_seed_origin_averaging_and_bootstrap_deduplication() -> None:
    # Two independent seeds, two origins per seed for coarse grid h, one origin for 100 m.
    # Seed 0 coarse errors: [2.0, 4.0] -> within-seed mean sq err = (4+16)/2 = 10.0, mean abs = 3.0.
    # Seed 1 coarse errors: [-1.0, 3.0] -> within-seed mean sq err = (1+9)/2 = 5.0, mean abs = 2.0.
    coarse_mse = np.array([10.0, 5.0], dtype=float)
    coarse_mae = np.array([3.0, 2.0], dtype=float)
    base_mse = np.array([9.0, 4.0], dtype=float)  # errors [3.0, 2.0]
    base_mae = np.array([3.0, 2.0], dtype=float)

    rng = np.random.default_rng(202601)
    idx = rng.integers(0, 2, size=(500, 2))
    rmse_diff = _bootstrap_rmse_diff(coarse_mse, base_mse, idx=idx, confidence=0.95)
    mae_diff = _bootstrap_mae_diff(coarse_mae, base_mae, idx=idx, confidence=0.95)

    assert rmse_diff["n_seeds"] == 2
    assert rmse_diff["left"] == pytest.approx(math.sqrt(7.5), abs=1e-12)
    assert rmse_diff["right"] == pytest.approx(math.sqrt(6.5), abs=1e-12)
    assert rmse_diff["diff_left_minus_right"] == pytest.approx(
        math.sqrt(7.5) - math.sqrt(6.5), abs=1e-12
    )
    assert mae_diff["diff_left_minus_right"] == pytest.approx(0.0, abs=1e-12)
    assert mae_diff["assessment"] == "exact_zero"

    # Also verify negative diff (coarse error smaller than 100 m) is faithfully preserved.
    neg_diff = _bootstrap_rmse_diff(base_mse, coarse_mse, idx=idx, confidence=0.95)
    assert neg_diff["diff_left_minus_right"] == pytest.approx(
        math.sqrt(6.5) - math.sqrt(7.5), abs=1e-12
    )
    assert neg_diff["assessment"] == "negative_diff"


def test_cli_e03_end_to_end_reproducibility(tmp_path: Path) -> None:
    out_dir = tmp_path / "e03_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e03.py"),
            "--config",
            str(E03_CONFIG_PATH),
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
    assert "e01_100m_alignment: checked=True matched=True" in proc.stdout
    assert "cross_grid_invariance: exact=True" in proc.stdout
    assert "equivalence_50m_100m: equivalent=True" in proc.stdout
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_version"] == "E03-v1"
    assert summary["sample_counts"]["total_paired_rows"] == 2 * 4 * 22
    assert summary["sample_counts"]["n_independent_seeds"] == 2
    assert (out_dir / "paired.csv").exists()
    assert (out_dir / "report.md").exists()
