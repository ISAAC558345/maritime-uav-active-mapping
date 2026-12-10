"""Automated verification suite for E05-v1 direct vs detour delivery study."""

from __future__ import annotations

import copy
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.core.types import (
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    Observation,
    ObservationBatch,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    UAVAction,
    format_buoy_subject,
)
from maritime_uav.envs.mission_env import PhasedMissionEnv
from maritime_uav.experiments.e05_detour_delivery import (
    E05_V1_BASELINE_COMMIT,
    E05RunResult,
    align_buoy_from_public_radars,
    build_e05_scenario,
    compare_against_e05_v1_baseline,
    compare_e05_runs,
    deserialize_public_observation,
    evaluate_e05_pair,
    load_e05_config,
    load_git_file_text,
    paired_bootstrap_ci,
    run_e05,
    run_e05_group,
    select_service_cell_public,
    serialize_public_observation,
    verify_e05_offline_selection,
    write_e05_paired_csv,
    write_e05_selection_observations_jsonl,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.sensing.transfer import RESULT_CHANNEL, RESULT_SUCCESS

REPO_ROOT = Path(__file__).resolve().parents[1]
E05_CONFIG_PATH = REPO_ROOT / "configs" / "scenarios" / "e05.yaml"


def _load_small_config(seed_count: int = 3, resamples: int = 200):
    return load_e05_config(
        E05_CONFIG_PATH,
        repo_root=REPO_ROOT,
        seed_count_override=seed_count,
        bootstrap_resamples_override=resamples,
    )


def _act(
    uav_id: str,
    move: Move,
    sense: SenseRequest = SenseRequest.NONE,
    *,
    task_packet_id: str | None = None,
    pilot_buoy_id: str | None = None,
    upload_packet_ids: tuple[str, ...] = (),
) -> UAVAction:
    return UAVAction(
        uav_id=uav_id,
        move=move,
        task_packet_id=task_packet_id,
        sense=sense,
        pilot_buoy_id=pilot_buoy_id,
        upload_packet_ids=upload_packet_ids,
    )


def test_rx_aim_resolver_changes_live_slot_snr_events_and_cache() -> None:
    """Changing rx_aim_resolver must genuinely alter live propagation, CommEvent, cache, and reward."""

    config = _load_small_config(seed_count=1)
    deadline = config.deadlines[0]
    scenario = build_e05_scenario(config, deadline, seed=100)

    def _run_two_steps(resolver):
        env = PhasedMissionEnv(scenario)
        env.reset(seed=100)
        # Step 0: both stay passive
        env.step(
            JointAction(
                (
                    _act("uav_0", Move.STAY, SenseRequest.NONE),
                    _act("uav_1", Move.STAY, SenseRequest.NONE),
                )
            )
        )
        # Step 1: uav_1 moves to Q=(2,9) and attempts collect with radar
        step1 = env.step(
            JointAction(
                (
                    _act("uav_0", Move.STAY, SenseRequest.NONE),
                    _act(
                        "uav_1",
                        Move.SOUTH,
                        SenseRequest.RADAR,
                        task_packet_id="pkt_target",
                    ),
                )
            ),
            rx_aim_resolver=resolver,
        )
        return env, step1

    # 1. Default resolver=None vs explicit anchor resolver must be bit-for-bit identical
    prior = MapPrior.from_mission(scenario)
    buoy_spec = next(b for b in prior.buoys if b.buoy_id == "buoy_target")
    anchor_xyz = (buoy_spec.anchor_x_m, buoy_spec.anchor_y_m, buoy_spec.antenna_height_m)
    env_default, step1_default = _run_two_steps(None)
    env_anchor, step1_anchor = _run_two_steps(
        lambda uav_id, buoy_id, cell, t_s, local_obs: anchor_xyz
    )
    links_def = env_default.link_report()
    links_anc = env_anchor.link_report()
    assert len(links_def) == 1 and len(links_anc) == 1
    assert abs(links_def[0].snr_db - links_anc[0].snr_db) <= 1e-12
    assert env_default.comm_events() == env_anchor.comm_events()

    # 2. Severely mispointed resolver (90 deg off boresight -> max -20 dB attenuation)
    # must actually lower live SNR, flip CommEvent to channel_failure, and leave packet AT_BUOY
    bad_aim = (250.0, 950.0, 5000.0)  # pointing straight up instead of down at buoy
    env_bad, step1_bad = _run_two_steps(
        lambda uav_id, buoy_id, cell, t_s, local_obs: bad_aim
    )
    links_bad = env_bad.link_report()
    assert len(links_bad) == 1
    assert links_bad[0].snr_db < links_def[0].snr_db - 10.0

    ev_def = next(e for e in env_default.comm_events() if e.kind == "collect")
    ev_bad = next(e for e in env_bad.comm_events() if e.kind == "collect")
    assert ev_bad.snr_db == pytest.approx(links_bad[0].snr_db, abs=1e-12)
    assert ev_def.result == RESULT_SUCCESS
    assert ev_bad.result == RESULT_CHANNEL

    pkt_def = next(p for p in step1_default.view.resources.packets if p.packet_id == "pkt_target")
    pkt_bad = next(p for p in step1_bad.view.resources.packets if p.packet_id == "pkt_target")
    assert pkt_def.location is PacketLocation.IN_UAV_CACHE
    assert pkt_bad.location is PacketLocation.AT_BUOY

    # And pilot links must NOT invoke rx_aim_resolver (pilots stay anchor-aimed)
    called_for_pilot: list[str] = []
    env_p = PhasedMissionEnv(scenario)
    env_p.reset(seed=100)
    env_p.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.RADAR, pilot_buoy_id="buoy_target"),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        ),
        rx_aim_resolver=lambda u, b, c, t, obs: (called_for_pilot.append(f"{u}:{b}"), bad_aim)[1],
    )
    assert called_for_pilot == []


def test_align_buoy_matches_spatiotemporal_belief_map_exactly() -> None:
    """Fast 2x2 buoy EKF alignment must match SpatiotemporalBeliefMap to 1e-12."""

    config = _load_small_config(seed_count=1)
    scenario = build_e05_scenario(config, config.deadlines[0], seed=100)
    prior = MapPrior.from_mission(scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    init_belief = mapper.initial_belief()

    env = PhasedMissionEnv(scenario)
    env.reset(seed=100)
    s0 = env.step(
        JointAction(
            (
                _act("uav_0", Move.NORTH, SenseRequest.RADAR, pilot_buoy_id="buoy_target"),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    s1 = env.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.NONE),
                _act("uav_1", Move.WEST, SenseRequest.RADAR),
            )
        )
    )
    radars = tuple(
        obs
        for obs in (s0.observations.observations + s1.observations.observations)
        if obs.layer is MapLayerKind.BUOY_POSITION
        and obs.source is ObservationSource.RADAR
        and obs.subject_id == format_buoy_subject("buoy_target")
    )
    assert len(radars) == 2

    aim_fast, used_ids = align_buoy_from_public_radars(
        prior, "buoy_target", radars, target_time_s=30.0
    )
    assert len(used_ids) == 2

    belief_after = mapper.update(init_belief, ObservationBatch(radars))
    belief_30 = mapper.predict_time(belief_after, 30.0)
    spec = next(b for b in prior.buoys if b.buoy_id == "buoy_target")
    rec = next(b for b in belief_30.buoys if b.buoy_id == "buoy_target")
    ref_x, ref_y = reported_buoy_xy(
        spec.anchor_x_m,
        spec.anchor_y_m,
        (rec.position.mean[0], rec.position.mean[1]),
        spec.radius_m,
    )
    assert abs(aim_fast[0] - ref_x) <= 1e-12
    assert abs(aim_fast[1] - ref_y) <= 1e-12
    assert abs(aim_fast[2] - spec.antenna_height_m) <= 1e-12

    # Fallback to anchor when no radars exist
    aim_anchor, used_empty = align_buoy_from_public_radars(
        prior, "buoy_target", (), target_time_s=30.0
    )
    assert used_empty == ()
    assert aim_anchor == (spec.anchor_x_m, spec.anchor_y_m, spec.antenna_height_m)


def test_exogenous_world_alignment_and_group_order_invariance() -> None:
    """Direct and detour share bit-for-bit identical exogenous worlds and are order-invariant."""

    config = _load_small_config(seed_count=4)
    prior = MapPrior.from_mission(config.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    init_belief = mapper.initial_belief()

    for deadline in config.deadlines:
        for seed in config.seeds[:3]:
            fwd = evaluate_e05_pair(
                config,
                deadline,
                seed=seed,
                group_order=("direct", "detour"),
                prior=prior,
                mapper=mapper,
                initial_belief=init_belief,
            )
            rev = evaluate_e05_pair(
                config,
                deadline,
                seed=seed,
                group_order=("detour", "direct"),
                prior=prior,
                mapper=mapper,
                initial_belief=init_belief,
            )
            assert fwd.status == "ok"
            assert fwd.exogenous_world_max_diff <= 1e-12
            assert fwd == rev


def test_16s_selector_isolation_tie_break_and_sense_end_visibility() -> None:
    """Post-16s observations cannot affect 16s choice; ties choose P; sense-end obs stays isolated."""

    config = _load_small_config(seed_count=1)
    scenario = build_e05_scenario(config, config.deadlines[0], seed=100)
    prior = MapPrior.from_mission(scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    init_belief = mapper.initial_belief()

    # 1. Tie-breaking with empty observations picks P
    dec_empty = select_service_cell_public(
        mapper,
        init_belief,
        (),
        target_buoy_id=config.target_buoy_id,
        candidate_p=config.candidate_p_cell,
        candidate_q=config.candidate_q_cell,
        selection_time_s=16.0,
        predict_time_s=30.0,
    )
    assert dec_empty.chosen_label == "P"
    assert dec_empty.chosen_cell == config.candidate_p_cell
    assert abs(dec_empty.score_p_db - dec_empty.score_q_db) <= 1e-12

    # 2. Perturbing / adding observations after 16 s must NOT change the 16 s decision
    env = PhasedMissionEnv(scenario)
    env.reset(seed=100)
    s0 = env.step(
        JointAction(
            (
                _act("uav_0", Move.NORTH, SenseRequest.RADAR, pilot_buoy_id="buoy_target"),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    dec_base = select_service_cell_public(
        mapper,
        init_belief,
        s0.observations.observations,
        target_buoy_id=config.target_buoy_id,
        candidate_p=config.candidate_p_cell,
        candidate_q=config.candidate_q_cell,
    )
    future_obs = Observation(
        observation_id="future_link_obs_30s",
        step=1,
        time_s=30.0,
        source=ObservationSource.COMM_PILOT,
        observer_id="uav_1",
        subject_id="link:buoy_target->uav_1",
        layer=MapLayerKind.LINK,
        value=(99.0,),
        observer_cell=config.candidate_q_cell,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id="buoy_target",
        receiver_kind="uav",
        receiver_id="uav_1",
        received_time_s=30.4,
    )
    delayed_receipt_obs = replace(
        future_obs,
        observation_id="delayed_receipt_12s_arrives_18s",
        step=0,
        time_s=12.0,
        received_time_s=18.0,
    )
    dec_perturbed = select_service_cell_public(
        mapper,
        init_belief,
        s0.observations.observations + (future_obs, delayed_receipt_obs),
        target_buoy_id=config.target_buoy_id,
        candidate_p=config.candidate_p_cell,
        candidate_q=config.candidate_q_cell,
    )
    assert dec_perturbed == dec_base

    # 3. Same-step cross-UAV isolation inside PhasedMissionEnv: when BOTH uav_0 and uav_1
    # scan radar in step 1, uav_1's rx_aim_resolver must see ONLY uav_1's own sense radar,
    # NEVER uav_0's same-step radar (which isn't broadcast until step end).
    seen_observers: list[tuple[str, ...]] = []
    env2 = PhasedMissionEnv(scenario)
    env2.reset(seed=100)
    env2.step(
        JointAction(
            (
                _act("uav_0", Move.NORTH, SenseRequest.NONE),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    env2.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.RADAR),
                _act(
                    "uav_1",
                    Move.WEST,
                    SenseRequest.RADAR,
                    task_packet_id="pkt_target",
                ),
            )
        ),
        rx_aim_resolver=lambda u, b, c, t, local_obs: (
            seen_observers.append(tuple(o.observer_id for o in local_obs)),
            None,
        )[1],
    )
    assert len(seen_observers) == 1
    assert seen_observers[0] != ()
    assert all(obs_uav == "uav_1" for obs_uav in seen_observers[0])

    # 4. End-of-step / communicate-phase events (e.g. uav_0 running a pilot at 28 s
    # before uav_1's 30 s slot) must NOT appear in local_sense_obs or alter uav_1's locked aim.
    def _run_uav1_aim(uav0_runs_pilot: bool) -> tuple[tuple[float, float, float], tuple[Observation, ...]]:
        captured_aim: list[tuple[float, float, float]] = []
        captured_obs: list[tuple[Observation, ...]] = []
        env_iso = PhasedMissionEnv(scenario)
        env_iso.reset(seed=100)
        s0_iso = env_iso.step(
            JointAction(
                (
                    _act("uav_0", Move.NORTH, SenseRequest.RADAR, pilot_buoy_id="buoy_target"),
                    _act("uav_1", Move.STAY, SenseRequest.NONE),
                )
            )
        )
        prior_radars = tuple(
            o for o in s0_iso.observations.observations if o.source is ObservationSource.RADAR
        )

        def _resolver(u, b, c, t, local_obs):
            captured_obs.append(local_obs)
            aim, _ = align_buoy_from_public_radars(prior, b, prior_radars + local_obs, target_time_s=t)
            captured_aim.append(aim)
            return aim

        env_iso.step(
            JointAction(
                (
                    _act(
                        "uav_0",
                        Move.SOUTH,
                        SenseRequest.NONE,
                        pilot_buoy_id="buoy_target" if uav0_runs_pilot else None,
                    ),
                    _act(
                        "uav_1",
                        Move.WEST,
                        SenseRequest.RADAR,
                        task_packet_id="pkt_target",
                    ),
                )
            ),
            rx_aim_resolver=_resolver,
        )
        return captured_aim[0], captured_obs[0]

    aim_no_pilot, obs_no_pilot = _run_uav1_aim(False)
    aim_with_pilot, obs_with_pilot = _run_uav1_aim(True)
    assert aim_no_pilot == aim_with_pilot
    assert obs_no_pilot == obs_with_pilot
    assert all(o.source is ObservationSource.RADAR and o.observer_id == "uav_1" for o in obs_with_pilot)
    assert all(o.time_s is not None and o.time_s <= 28.0 for o in obs_with_pilot)


def test_deadlines_expiry_ownership_dedup_retry_and_energy_accounting() -> None:
    """Verify distances, arrival timing, deadline/expiry/ownership/dedup/retry, and energy ledgers."""

    config = _load_small_config(seed_count=3)
    d5 = config.deadlines[0]
    pair = evaluate_e05_pair(config, d5, seed=100)

    # Exact distances and timing
    assert pair.direct_uav0_flight_distance_m == pytest.approx(300.0)
    assert pair.detour_uav0_flight_distance_m == pytest.approx(500.0)
    assert pair.delta_uav0_distance_m == pytest.approx(200.0)
    assert pair.direct_uav1_flight_distance_m == pytest.approx(100.0)
    assert pair.detour_uav1_flight_distance_m == pytest.approx(100.0)
    assert pair.direct_uav0_flight_time_s == pytest.approx(30.0)
    assert pair.detour_uav0_flight_time_s == pytest.approx(50.0)
    assert pair.delta_uav0_flight_time_s == pytest.approx(20.0)
    assert pair.direct_uav0_arrival_step == 2
    assert pair.detour_uav0_arrival_step == 4
    assert pair.delta_uav0_arrival_time_s == pytest.approx(32.0)

    # Ledger, propulsion, waiting-energy, and delta decomposition identities
    assert pair.direct_ledger_reconciled
    assert pair.detour_ledger_reconciled
    assert pair.direct_propulsion_reconciled
    assert pair.detour_propulsion_reconciled
    assert pair.delta_identity_residual <= 1e-12
    assert pair.direct_team_total_energy_j == pytest.approx(
        pair.direct_team_active_energy_j + pair.direct_team_waiting_energy_j, abs=1e-6
    )
    assert pair.detour_team_total_energy_j == pytest.approx(
        pair.detour_team_active_energy_j + pair.detour_team_waiting_energy_j, abs=1e-6
    )
    assert pair.direct_team_total_energy_j == pytest.approx(
        pair.direct_team_propulsion_j
        + pair.direct_team_sensor_j
        + pair.direct_team_comm_device_j
        + pair.direct_team_rf_j
        + pair.direct_team_buoy_tx_j,
        abs=1e-6,
    )

    # Direct PhasedMissionEnv checks for: retry, deadline-step scoring, expiry=0, ownership, dedup
    scenario = build_e05_scenario(config, d5, seed=100)
    env = PhasedMissionEnv(scenario)
    env.reset(seed=100)
    # Move uav_0 directly to (5,8) over steps 0,1,2; uav_1 collects on step 1, uploads on step 2 (deadline=2)
    env.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.NONE),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    s1 = env.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.NONE),
                _act("uav_1", Move.WEST, SenseRequest.RADAR, task_packet_id="pkt_target"),
            )
        )
    )
    assert any(
        p.packet_id == "pkt_target" and p.location is PacketLocation.IN_UAV_CACHE
        for p in s1.view.resources.packets
    )

    # Cross-UAV upload must be rejected (cache ownership)
    cross_reasons = env.check_action(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.NONE, upload_packet_ids=("pkt_target",)),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    assert any("cross_upload" in r for r in cross_reasons)

    # Step 2: uav_1 uploads pkt_target on deadline_step=2 (must score 100);
    # uav_0 reaches (5,8) and fails collect due to mispointed aim (tests retry!)
    bad_aim = (550.0, 850.0, 5000.0)
    s2 = env.step(
        JointAction(
            (
                _act("uav_0", Move.SOUTH, SenseRequest.RADAR, task_packet_id="pkt_other"),
                _act("uav_1", Move.STAY, SenseRequest.NONE, upload_packet_ids=("pkt_target",)),
            )
        ),
        rx_aim_resolver=lambda u, b, c, t, obs: bad_aim,
    )
    assert s2.reward == pytest.approx(100.0)
    assert s2.delivered_bits == 100
    assert next(p for p in s2.view.resources.packets if p.packet_id == "pkt_other").location is PacketLocation.AT_BUOY

    # Duplicate upload of already-delivered pkt_target must be rejected
    dup_reasons = env.check_action(
        JointAction(
            (
                _act("uav_0", Move.STAY, SenseRequest.NONE),
                _act("uav_1", Move.STAY, SenseRequest.NONE, upload_packet_ids=("pkt_target",)),
            )
        )
    )
    assert any("not_owned" in r for r in dup_reasons)

    # Step 3: uav_0 retries collect with proper alignment -> succeeds
    s3 = env.step(
        JointAction(
            (
                _act("uav_0", Move.STAY, SenseRequest.RADAR, task_packet_id="pkt_other"),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        ),
        rx_aim_resolver=None,
    )
    assert next(p for p in s3.view.resources.packets if p.packet_id == "pkt_other").location is PacketLocation.IN_UAV_CACHE
    assert s3.reward == 0.0  # collected but not yet uploaded -> 0 reward

    # Hold pkt_other without uploading through steps 4 and 5 (deadline=5) -> must expire with 0 reward
    s4 = env.step(
        JointAction(
            (
                _act("uav_0", Move.STAY, SenseRequest.NONE),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    s5 = env.step(
        JointAction(
            (
                _act("uav_0", Move.STAY, SenseRequest.NONE),
                _act("uav_1", Move.STAY, SenseRequest.NONE),
            )
        )
    )
    assert s4.reward == 0.0 and s5.reward == 0.0
    assert next(p for p in s5.view.resources.packets if p.packet_id == "pkt_other").location is PacketLocation.EXPIRED


def test_paired_bootstrap_and_rerun_tamper_detection() -> None:
    """Bootstrap handles zeros/mixed values deterministically; compare_e05_runs catches any tamper."""

    # All-zero edge case
    zero_ci = paired_bootstrap_ci([0.0, 0.0, 0.0, 0.0], resamples=500, confidence=0.95, seed=202601)
    assert zero_ci["all_zero"] is True
    assert zero_ci["mean"] == 0.0
    assert zero_ci["ci_low"] == 0.0
    assert zero_ci["ci_high"] == 0.0

    # Mixed values: deterministic and bounded by [min, max]
    vals = [-100.0, 0.0, 0.0, 100.0, -100.0]
    ci_a = paired_bootstrap_ci(vals, resamples=2000, confidence=0.95, seed=202601)
    ci_b = paired_bootstrap_ci(vals, resamples=2000, confidence=0.95, seed=202601)
    assert ci_a == ci_b
    assert ci_a["all_zero"] is False
    assert ci_a["mean"] == pytest.approx(-20.0)
    assert -100.0 <= ci_a["ci_low"] <= ci_a["mean"] <= ci_a["ci_high"] <= 100.0

    # Tamper detection in compare_e05_runs
    config = _load_small_config(seed_count=2, resamples=200)
    first = run_e05(config, repo_root=REPO_ROOT)
    second = run_e05(config, repo_root=REPO_ROOT)
    clean = compare_e05_runs(first, second)
    assert clean["matched"] is True

    # Tamper one CSV row field
    bad_cases = list(second.cases)
    bad_cases[0] = replace(bad_cases[0], delta_team_total_energy_j=bad_cases[0].delta_team_total_energy_j + 1e-4)
    tampered_row = E05RunResult(
        config=second.config,
        cases=tuple(bad_cases),
        selection_records=second.selection_records,
        summary=second.summary,
    )
    res_row = compare_e05_runs(first, tampered_row)
    assert res_row["matched"] is False
    assert res_row["row_mismatch_count"] >= 1

    # Tamper one selection_observations JSONL record
    bad_obs_records = copy.deepcopy(list(second.selection_records))
    bad_obs_records[0]["observations"][0]["value"][0] += 1e-4
    tampered_obs = E05RunResult(
        config=second.config,
        cases=second.cases,
        selection_records=tuple(bad_obs_records),
        summary=second.summary,
    )
    res_obs = compare_e05_runs(first, tampered_obs)
    assert res_obs["matched"] is False
    assert res_obs["observation_record_mismatch_count"] >= 1

    # Tamper one nested summary field
    bad_summary = copy.deepcopy(second.summary)
    bad_summary["deadlines"]["deadline_5"]["selection_and_probing"]["selection_changed_count"] += 1
    tampered_sum = E05RunResult(
        config=second.config,
        cases=second.cases,
        selection_records=second.selection_records,
        summary=bad_summary,
    )
    res_sum = compare_e05_runs(first, tampered_sum)
    assert res_sum["matched"] is False
    assert res_sum["summary_mismatch_count"] >= 1


def test_public_noisy_vs_diag_missing_pilot_roundtrip_offline_and_v1_alignment(
    tmp_path: Path,
) -> None:
    """Verify E05-v1.1 noisy vs diagnostic separation, empty missing-pilot fields, radar round-trip, offline replay, and v1 baseline alignment."""

    config = _load_small_config(seed_count=1)
    d5 = config.deadlines[0]

    # 1. Seed 100 (successful pilot in detour): noisy pilot SNR != physical diag SNR;
    # pilot received_time_s=12.4 vs shore_summary_available_time_s=16.0; radar received_time_s=None
    rec_100 = run_e05_group(config, d5, seed=100, group_id="detour")
    assert rec_100.step0_pilot_attempt_result == RESULT_SUCCESS
    assert rec_100.step0_pilot_diag_snr_db is not None
    assert rec_100.step0_pilot_obs_received is True
    assert rec_100.step0_pilot_obs_noisy_snr_db is not None
    assert abs(rec_100.step0_pilot_obs_noisy_snr_db - rec_100.step0_pilot_diag_snr_db) > 1e-6
    assert rec_100.step0_pilot_obs_sample_time_s == pytest.approx(12.0)
    assert rec_100.step0_pilot_obs_received_time_s == pytest.approx(12.4)
    assert rec_100.step0_shore_summary_available_time_s == pytest.approx(16.0)
    assert rec_100.step0_target_radar_obs_received is True
    assert rec_100.step0_target_radar_sample_time_s == pytest.approx(10.0)
    assert rec_100.step0_target_radar_received_time_s is None
    assert rec_100.step0_target_radar_noisy_slant_range_m is not None
    assert rec_100.step0_target_radar_noisy_azimuth_rad is not None

    # 2. Lossless serialization round-trip for every emitted step-0 observation (radar & pilot)
    for obs in rec_100.step0_emitted_observations:
        encoded = serialize_public_observation(obs, shore_summary_available_time_s=16.0)
        if obs.source is ObservationSource.RADAR:
            assert encoded["received_time_s"] is None
            assert encoded["value_units"] == ["m", "rad"]
            assert set(encoded["value_fields"].keys()) == {"slant_range_m", "azimuth_rad"}
        elif obs.source is ObservationSource.COMM_PILOT:
            assert encoded["received_time_s"] == pytest.approx(12.4)
            assert encoded["value_units"] == ["dB"]
            assert set(encoded["value_fields"].keys()) == {"noisy_snr_db"}
        decoded = deserialize_public_observation(encoded)
        assert decoded == obs

    # 3. Seed 132 (known missing pilot in detour): physical diag preserved, ALL public pilot fields empty
    rec_132 = run_e05_group(config, d5, seed=132, group_id="detour")
    assert rec_132.step0_pilot_attempt_result == RESULT_CHANNEL
    assert rec_132.step0_pilot_diag_snr_db == pytest.approx(-1.520671, abs=1e-5)
    assert rec_132.step0_pilot_attempt_start_s == pytest.approx(12.0)
    assert rec_132.step0_pilot_attempt_end_s == pytest.approx(12.4)
    assert rec_132.step0_pilot_obs_received is False
    assert rec_132.step0_pilot_obs_id == ""
    assert rec_132.step0_pilot_obs_noisy_snr_db is None
    assert rec_132.step0_pilot_obs_sample_time_s is None
    assert rec_132.step0_pilot_obs_received_time_s is None
    assert rec_132.step0_target_radar_obs_received is True
    assert rec_132.decision.chosen_label == "P"
    assert abs(rec_132.decision.score_p_db - rec_132.decision.score_q_db) <= 1e-12

    pair_132 = evaluate_e05_pair(config, d5, seed=132)
    row_132 = pair_132.to_csv_row()
    assert row_132["detour_step0_pilot_obs_received"] == "false"
    assert row_132["detour_step0_pilot_obs_id"] == ""
    assert row_132["detour_step0_pilot_obs_noisy_snr_db"] == ""
    assert row_132["detour_step0_pilot_obs_sample_time_s"] == ""
    assert row_132["detour_step0_pilot_obs_received_time_s"] == ""
    assert row_132["detour_step0_pilot_attempt_result"] == RESULT_CHANNEL
    assert float(row_132["detour_step0_pilot_diag_snr_db"]) == pytest.approx(-1.520671, abs=1e-5)

    # 4. Offline selection replay strictly from JSONL + tamper detection
    two_seed_cfg = replace(config, seeds=(100, 132))
    res = run_e05(two_seed_cfg, repo_root=REPO_ROOT)
    csv_path = tmp_path / "paired.csv"
    jsonl_path = tmp_path / "selection_observations.jsonl"
    write_e05_paired_csv(res.cases, csv_path)
    write_e05_selection_observations_jsonl(res.selection_records, jsonl_path)

    offline = verify_e05_offline_selection(two_seed_cfg, csv_path, jsonl_path, float_tol=1e-12)
    assert offline["matched"] is True
    assert offline["total_decisions_checked"] == 8  # 2 seeds x 2 deadlines x 2 groups
    assert offline["score_max_abs_diff_db"] <= 1e-12
    assert offline["selection_mismatch_count"] == 0
    assert offline["missing_pilot_empty_field_violations"] == 0
    assert offline["missing_pilot_decisions"] == 2  # seed 132 detour across 2 deadlines
    assert offline["examples"]["successful_probe"] is not None
    assert offline["examples"]["missing_pilot"] is not None

    # Tamper one noisy pilot reading in JSONL -> offline replay must fail!
    tampered_records = copy.deepcopy(list(res.selection_records))
    for rec in tampered_records:
        for obs in rec["observations"]:
            if obs["source"] == "comm_pilot":
                obs["value"][0] += 5.0
                break
        else:
            continue
        break
    tampered_jsonl = tmp_path / "tampered.jsonl"
    write_e05_selection_observations_jsonl(tampered_records, tampered_jsonl)
    offline_bad = verify_e05_offline_selection(two_seed_cfg, csv_path, tampered_jsonl, float_tol=1e-12)
    assert offline_bad["matched"] is False
    assert offline_bad["score_max_abs_diff_db"] > 0.1

    # 5. Historical E05-v1 baseline alignment (when frozen commit 5828057 is in git history)
    v1_text = load_git_file_text(
        REPO_ROOT, E05_V1_BASELINE_COMMIT, "docs/experiments/results/E05/paired.csv"
    )
    if v1_text is not None:
        v1_cmp = compare_against_e05_v1_baseline(v1_text, res.cases)
        assert v1_cmp["matched"] is True
        assert v1_cmp["rows_checked"] == 4
        assert v1_cmp["max_abs_diff"] <= 1e-12


def test_cli_end_to_end_smoke_with_verify_rerun(tmp_path: Path) -> None:
    """CLI writes paired.csv, strict summary.json, and clean Chinese report.md with --verify-rerun."""

    from scripts.run_e05 import main as run_e05_main
    from scripts.verify_e05_selection import main as verify_e05_main

    out_dir = tmp_path / "e05_smoke"
    rc = run_e05_main(
        [
            "--config",
            str(E05_CONFIG_PATH),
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
    jsonl_path = out_dir / "selection_observations.jsonl"
    json_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"
    assert csv_path.exists() and jsonl_path.exists() and json_path.exists() and md_path.exists()

    # Standalone offline verifier CLI must exit 0
    rc_verify = verify_e05_main(
        [
            "--config",
            str(E05_CONFIG_PATH),
            "--paired-csv",
            str(csv_path),
            "--observations-jsonl",
            str(jsonl_path),
        ]
    )
    assert rc_verify == 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6  # 3 seeds x 2 deadlines
    assert len({r["case_id"] for r in rows}) == 6

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["task_version"] == "E05-v1.1"
    assert summary["rerun_consistency"]["matched"] is True
    assert summary["offline_selection_replay"]["matched"] is True
    assert summary["verifications"]["exogenous_world_aligned"]["matched"] is True
    assert summary["verifications"]["delta_J_decomposition_identity"]["exact_identity"] is True
    assert summary["verifications"]["independent_ledger_reconciled"]["all_matched"] is True
    assert summary["verifications"]["propulsion_energy_reconciled"]["all_matched"] is True
    assert summary["verifications"]["missing_pilot_public_fields_audit"]["all_public_fields_empty_on_missing"] is True
    if "v1_baseline_comparison" in summary:
        assert summary["v1_baseline_comparison"]["matched"] is True

    report = md_path.read_text(encoding="utf-8")
    for heading in ("测试内容", "主要发现", "对应问题", "证据边界"):
        assert heading in report
    for forbidden in ("C:\\", "E:\\", "srdp"):
        assert forbidden not in report
