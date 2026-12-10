"""Automated tests for strengthened E06 offline verifier and E07-v1 four-arm layer ablation."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.experiments.e05_detour_delivery import (
    deserialize_public_observation,
    read_e05_selection_observations_jsonl,
)
from maritime_uav.experiments.e06_selection_ablation import mask_step0_target_observations
from maritime_uav.experiments.e07_layer_ablation import (
    E07RunResult,
    compare_e07_runs,
    compute_probe_baseline_and_innovation,
    load_e07_config,
    run_e07,
    verify_e07_offline_replay,
    write_e07_paired_csv,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior

REPO_ROOT = Path(__file__).resolve().parents[1]
E06_CONFIG_PATH = REPO_ROOT / "configs" / "scenarios" / "e06.yaml"
E07_CONFIG_PATH = REPO_ROOT / "configs" / "scenarios" / "e07.yaml"
E06_ARCHIVED_CSV = REPO_ROOT / "docs" / "experiments" / "results" / "E06" / "paired.csv"
E05_ARCHIVED_JSONL = REPO_ROOT / "docs" / "experiments" / "results" / "E05" / "selection_observations.jsonl"


def _write_csv_rows(rows: list[dict[str, str]], fieldnames: list[str], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_strengthened_e06_verifier_passes_archive_and_catches_fk_swap_and_delivery_tamper(
    tmp_path: Path,
) -> None:
    """Strengthened verify_e06_ablation passes real E06 archive and detects swapped FKs or tampered delivery time."""

    from scripts.verify_e06_ablation import main as verify_e06_main

    # 1. Must pass on a small subset of real E06 archive (avoiding slow 2,000-row replay inside unit test)
    with E06_ARCHIVED_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        sample_rows = [row for row in reader if int(row["seed"]) in {100, 101, 132}]
    assert len(sample_rows) == 12  # 3 seeds x 2 routes x 2 deadlines

    clean_csv = tmp_path / "e06_subset_clean.csv"
    _write_csv_rows(sample_rows, fieldnames, clean_csv)
    assert verify_e06_main(["--config", str(E06_CONFIG_PATH), "--paired-csv", str(clean_csv)]) == 0

    # 2. Swap e05_selection_record_key between seed 100 and seed 101 -> MUST FAIL!
    swapped_rows = copy.deepcopy(sample_rows)
    idx_100 = next(
        i
        for i, r in enumerate(swapped_rows)
        if r["deadline_id"] == "deadline_5" and r["route_id"] == "detour" and int(r["seed"]) == 100
    )
    idx_101 = next(
        i
        for i, r in enumerate(swapped_rows)
        if r["deadline_id"] == "deadline_5" and r["route_id"] == "detour" and int(r["seed"]) == 101
    )
    swapped_rows[idx_100]["e05_selection_record_key"], swapped_rows[idx_101]["e05_selection_record_key"] = (
        swapped_rows[idx_101]["e05_selection_record_key"],
        swapped_rows[idx_100]["e05_selection_record_key"],
    )
    swapped_csv = tmp_path / "e06_subset_fk_swapped.csv"
    _write_csv_rows(swapped_rows, fieldnames, swapped_csv)
    assert verify_e06_main(["--config", str(E06_CONFIG_PATH), "--paired-csv", str(swapped_csv)]) == 1

    # 3. Tamper one visible_target_delivery_complete_time_s -> MUST FAIL!
    tampered_rows = copy.deepcopy(sample_rows)
    tampered_rows[idx_100]["visible_target_delivery_complete_time_s"] = "48.000000000000"
    tampered_csv = tmp_path / "e06_subset_delivery_tampered.csv"
    _write_csv_rows(tampered_rows, fieldnames, tampered_csv)
    assert verify_e06_main(["--config", str(E06_CONFIG_PATH), "--paired-csv", str(tampered_csv)]) == 1


def test_probe_baseline_changes_with_radar_and_missing_pilot_returns_none() -> None:
    """Target radar shifts probe propagation baseline at 12 s relative to pilot_only; missing pilot returns None."""

    config = load_e07_config(E07_CONFIG_PATH, repo_root=REPO_ROOT, seed_count_override=1)
    prior = MapPrior.from_mission(config.e05_config.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    init_belief = mapper.initial_belief()
    obs_records = read_e05_selection_observations_jsonl(E05_ARCHIVED_JSONL)

    # Seed 100 detour has both radar and pilot
    raw_100 = tuple(
        deserialize_public_observation(item) for item in obs_records["seed0100_detour"]["observations"]
    )
    po_100, _ = mask_step0_target_observations(
        raw_100, mask_target_radar=True, mask_target_uplink_pilot=False
    )
    ro_100, _ = mask_step0_target_observations(
        raw_100, mask_target_radar=False, mask_target_uplink_pilot=True
    )

    vis_base, vis_noisy, vis_innov = compute_probe_baseline_and_innovation(
        mapper, init_belief, raw_100, target_buoy_id="buoy_target"
    )
    po_base, po_noisy, po_innov = compute_probe_baseline_and_innovation(
        mapper, init_belief, po_100, target_buoy_id="buoy_target"
    )
    ro_base, ro_noisy, ro_innov = compute_probe_baseline_and_innovation(
        mapper, init_belief, ro_100, target_buoy_id="buoy_target"
    )
    assert vis_base is not None and po_base is not None
    assert vis_noisy == po_noisy
    # Radar updated buoy position before 12 s pilot -> baseline genuinely differs!
    assert abs(vis_base - po_base) > 1e-6
    assert abs((vis_innov - po_innov) + (vis_base - po_base)) <= 1e-12
    # radar_only has no pilot -> None
    assert ro_base is None and ro_noisy is None and ro_innov is None

    # Seed 132 detour has natural missing pilot -> None even for both_visible and pilot_only
    raw_132 = tuple(
        deserialize_public_observation(item) for item in obs_records["seed0132_detour"]["observations"]
    )
    assert compute_probe_baseline_and_innovation(
        mapper, init_belief, raw_132, target_buoy_id="buoy_target"
    ) == (None, None, None)


def test_e07_four_arm_run_offline_replay_tamper_and_cli(tmp_path: Path) -> None:
    """Verify E07 four-arm pairing, radar_only==both_masked, missing pilot seed 132, rerun tamper, and CLI."""

    from scripts.run_e07 import main as run_e07_main
    from scripts.verify_e07_layer_ablation import main as verify_e07_main

    base_cfg = load_e07_config(
        E07_CONFIG_PATH,
        repo_root=REPO_ROOT,
        seed_count_override=2,
        bootstrap_resamples_override=200,
    )
    # Include seed 132 (natural missing pilot) alongside 100 and 101
    cfg_with_132 = replace(
        base_cfg,
        e05_config=replace(base_cfg.e05_config, seeds=(100, 101, 132)),
    )
    first = run_e07(cfg_with_132, repo_root=REPO_ROOT)
    second = run_e07(cfg_with_132, repo_root=REPO_ROOT)
    assert len(first.cases) == 12  # 3 seeds x 2 routes x 2 deadlines
    assert compare_e07_runs(first, second)["matched"] is True

    # Verify structural invariants across all 12 units
    ver = first.summary["verifications"]
    assert ver["pre_selection_identity_all_four_arms"]["matched"] is True
    assert ver["exogenous_world_aligned_new_arms"]["matched"] is True
    assert ver["same_selection_outcome_and_energy_all_four_arms"]["all_exact"] is True
    assert ver["new_arms_local_same_frame_alignment_active"]["all_used_local_same_frame_radar"] is True
    assert ver["natural_missing_pilot_worlds_audit"]["all_missing_pilot_and_chose_P"] is True
    assert ver["natural_missing_pilot_worlds_audit"]["checked_rows"] == 2  # seed 132 across 2 deadlines

    # Verify radar_only matches both_masked identically under anchor-baseline rule
    for c in first.cases:
        assert c.radar_only_chosen_label == c.both_masked_chosen_label == "P"
        assert abs(c.radar_only_score_P_db - c.both_masked_score_P_db) <= 1e-12
        assert abs(c.radar_only_score_Q_db - c.both_masked_score_Q_db) <= 1e-12
        assert c.delta_J_team_radar_minus_masked == 0.0

    # Tamper detection in compare_e07_runs
    bad_cases = list(second.cases)
    bad_cases[0] = replace(bad_cases[0], pilot_only_score_P_db=bad_cases[0].pilot_only_score_P_db + 1e-3)
    assert compare_e07_runs(first, E07RunResult(second.config, tuple(bad_cases), second.summary))["matched"] is False

    # Offline replay + tamper detection
    csv_path = tmp_path / "e07_paired.csv"
    write_e07_paired_csv(first.cases, csv_path)
    off = verify_e07_offline_replay(cfg_with_132, csv_path, E05_ARCHIVED_JSONL, float_tol=1e-12)
    assert off["matched"] is True
    assert off["arms"]["radar_only"]["masked_layer_leak_count"] == 0
    assert off["arms"]["pilot_only"]["masked_layer_leak_count"] == 0

    bad_csv = tmp_path / "e07_bad.csv"
    write_e07_paired_csv(bad_cases, bad_csv)
    assert verify_e07_offline_replay(cfg_with_132, bad_csv, E05_ARCHIVED_JSONL, float_tol=1e-12)["matched"] is False

    # End-to-end CLI smoke test + standalone offline verifier
    out_dir = tmp_path / "e07_cli"
    rc = run_e07_main(
        [
            "--config",
            str(E07_CONFIG_PATH),
            "--output",
            str(out_dir),
            "--seed-count",
            "2",
            "--bootstrap-resamples",
            "200",
            "--verify-rerun",
            "--pytest-summary",
            "smoke_test",
        ]
    )
    assert rc == 0
    assert verify_e07_main(["--config", str(E07_CONFIG_PATH), "--paired-csv", str(out_dir / "paired.csv")]) == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_version"] == "E07-v1"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["offline_new_arms_replay"]["matched"] is True
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    for heading in ("测试内容", "主要发现", "对应问题", "证据边界"):
        assert heading in report
    for forbidden in ("C:\\", "E:\\", "srdp"):
        assert forbidden not in report
