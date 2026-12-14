"""Executable regression tests for all 9 Stage-2 audit findings and Batch A–F guarantees."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from maritime_uav.core.types import Point2D
from maritime_uav.env.config import load_event_mission_config
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.features import (
    candidate_feature_dim,
    extract_candidate_features,
    extract_shore_state_features,
    shore_state_feature_dim,
)
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic
from maritime_uav.learning.ppo import PPOConfig, RecurrentPPOTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml"


def test_audit_01_unreleased_future_orders_do_not_leak_into_features_candidates_or_policy() -> None:
    """Audit #1: Removing or altering unreleased Round-2 orders must leave prior inputs and policy probs identical."""
    cfg_full = load_event_mission_config(DEFAULT_SCENARIO)
    cfg_r1_only = replace(cfg_full, packets=tuple(p for p in cfg_full.packets if p.round_index == 1))
    cfg_r2_mut = replace(
        cfg_full,
        packets=tuple(
            replace(p, release_time_s=p.release_time_s + 15.0, deadline_time_s=p.deadline_time_s + 25.0, importance=4.0)
            if p.round_index == 2
            else p
            for p in cfg_full.packets
        ),
    )

    torch.manual_seed(101)
    net = SharedRecurrentActorCritic(
        NetworkConfig(
            state_dim=shore_state_feature_dim(cfg_full),
            candidate_dim=candidate_feature_dim(cfg_full),
            hidden_dim=32,
        )
    )
    net.eval()

    envs = [EventDrivenMissionEnv(c) for c in (cfg_full, cfg_r1_only, cfg_r2_mut)]
    views = [e.reset(seed=7) for e in envs]
    hiddens = [net.init_hidden(1) for _ in envs]

    # Check across multiple decision steps strictly before t = 55.0 s (Round-2 release)
    for _step in range(3):
        if any(v.time_s >= 55.0 - 1e-9 for v in views):
            break
        feats = [extract_shore_state_features(v, e.config, e.mapper) for v, e in zip(views, envs)]
        cands_list = [e.legal_candidates() for e in envs]
        for i in (1, 2):
            assert np.array_equal(feats[0], feats[i]), f"Feature leaked future order count/attributes at t={views[0].time_s}"
            assert [c.candidate_id for c in cands_list[0]] == [c.candidate_id for c in cands_list[i]]

        probs_list = []
        next_hiddens = []
        chosen_cid = None
        for idx, (e, f_s, cands, h) in enumerate(zip(envs, feats, cands_list, hiddens)):
            c_np, m_np = extract_candidate_features(
                cands, max_candidates=e.config.max_candidates, horizon_s=e.config.horizon_end_s, config=e.config
            )
            a_idx, _, _, h_new, probs = net.act_single(f_s, c_np, m_np, h, deterministic=True)
            probs_list.append(probs)
            next_hiddens.append(h_new)
            if idx == 0:
                chosen_cid = cands[a_idx].candidate_id
        assert np.array_equal(probs_list[0], probs_list[1])
        assert np.array_equal(probs_list[0], probs_list[2])
        assert chosen_cid is not None
        views = [e.step(chosen_cid).view for e in envs]
        hiddens = next_hiddens


def test_audit_02_legal_candidates_have_distinct_semantic_feature_rows() -> None:
    """Audit #2: Default 12 legal candidates and larger probe pools must yield unique per-UAV semantic feature rows."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    env.reset(seed=7)
    cands = env.legal_candidates()
    assert len(cands) == 12

    feat_mat, mask = extract_candidate_features(
        cands,
        max_candidates=cfg.max_candidates,
        horizon_s=cfg.horizon_end_s,
        config=cfg,
    )
    assert feat_mat.shape == (cfg.max_candidates, candidate_feature_dim(cfg))
    assert int(mask.sum()) == len(cands)

    rows = [tuple(round(float(x), 6) for x in feat_mat[i]) for i in range(len(cands))]
    assert len(set(rows)) == len(cands), "Distinct legal candidates collapsed to identical feature vectors"

    # Also verify across a wider pool that dedicated_probe candidates with swapped observers/buoys stay distinct
    cfg_wide = replace(cfg, max_candidates=80)
    env_w = EventDrivenMissionEnv(cfg_wide)
    env_w.reset(seed=7)
    cands_w = env_w.legal_candidates()
    f_w, _ = extract_candidate_features(cands_w, max_candidates=cfg_wide.max_candidates, horizon_s=cfg_wide.horizon_end_s, config=cfg_wide)
    ded_indices = [i for i, c in enumerate(cands_w) if c.category == "dedicated_probe"]
    assert len(ded_indices) >= 2
    ded_rows = {tuple(round(float(x), 6) for x in f_w[i]) for i in ded_indices}
    assert len(ded_rows) == len(ded_indices)


def test_audit_03_exogenous_physics_is_event_partition_invariant() -> None:
    """Audit #3: Stepping ContinuousPhysicalWorld over [2.0], [1.0, 1.0], or [0.3, 1.7] must produce identical states."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    e_single = EventDrivenMissionEnv(cfg)
    e_half = EventDrivenMissionEnv(cfg)
    e_uneven = EventDrivenMissionEnv(cfg)
    e_single.reset(seed=7)
    e_half.reset(seed=7)
    e_uneven.reset(seed=7)
    w_single = e_single._world
    w_half = e_half._world
    w_uneven = e_uneven._world
    assert w_single is not None and w_half is not None and w_uneven is not None

    w_single.advance(2.0)

    w_half.advance(1.0)
    w_half.advance(1.0)

    w_uneven.advance(0.3)
    w_uneven.advance(1.7)

    for buoy_spec in cfg.buoys:
        p1 = w_single.buoy_truth(buoy_spec.buoy_id).position_m()
        p2 = w_half.buoy_truth(buoy_spec.buoy_id).position_m()
        p3 = w_uneven.buoy_truth(buoy_spec.buoy_id).position_m()
        assert p1 == p2 == p3

    pt_a = Point2D(420.0, 560.0)
    pt_b = Point2D(820.0, 620.0)
    assert w_single.wind.vector_at_xy(pt_a.x_m, pt_a.y_m) == w_half.wind.vector_at_xy(pt_a.x_m, pt_a.y_m) == w_uneven.wind.vector_at_xy(pt_a.x_m, pt_a.y_m)
    assert w_single.wind.vector_at_xy(pt_b.x_m, pt_b.y_m) == w_half.wind.vector_at_xy(pt_b.x_m, pt_b.y_m) == w_uneven.wind.vector_at_xy(pt_b.x_m, pt_b.y_m)

    for field_a, field_b, field_c in zip(w_single.residuals, w_half.residuals, w_uneven.residuals):
        assert np.array_equal(field_a.values_db, field_b.values_db)
        assert np.array_equal(field_a.values_db, field_c.values_db)

    # Distinct spatial locations must still yield distinct link diagnostics
    d_a = w_single.evaluate_buoy_link(uav_id="uav_0", uav_xy=pt_a, buoy_id="buoy_alpha")
    d_b = w_single.evaluate_buoy_link(uav_id="uav_0", uav_xy=pt_b, buoy_id="buoy_alpha")
    assert d_a.snr_db != d_b.snr_db


def test_audit_04_late_command_fallback_has_zero_leak_and_lead_time_allows_timely_positive_delay() -> None:
    """Audit #4: Late command fallback ignores unarrived packet; positive delay <= lead_time arrives on time."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    cfg_late = replace(cfg_base, downlink_command_delay_s=1.0, command_lead_time_s=0.0)

    def _run_late_for_packet(pkt_id: str):
        env = EventDrivenMissionEnv(cfg_late)
        env.reset(seed=7)
        cands = env.legal_candidates()
        chosen = next(
            c
            for c in cands
            if any(a.uav_id == "uav_0" and a.packet_id == pkt_id for a in c.assignments)
        )
        tr = env.step(chosen.candidate_id)
        return (
            tr.command_record.applied_on_time[0],
            tr.command_record.executed_sources[0],
            tr.command_record.executed_action_kinds[0],
            tr.command_record.executed_targets[0],
            tr.command_record.executed_packet_ids[0],
        )

    out_alpha = _run_late_for_packet("r1_pkt_alpha")
    out_beta = _run_late_for_packet("r1_pkt_beta")
    assert out_alpha[0] == ("uav_0", False)
    assert out_alpha[1] == ("uav_0", "preloaded_fallback")
    assert out_alpha == out_beta, f"Late fallback leaked unarrived packet: {out_alpha} vs {out_beta}"

    # Verify positive downlink delay <= command_lead_time_s arrives on time (timely shore command!)
    cfg_lead_ok = replace(cfg_base, command_lead_time_s=1.0, downlink_command_delay_s=0.5)
    env_ok = EventDrivenMissionEnv(cfg_lead_ok)
    env_ok.reset(seed=7)
    cid_ok = env_ok.legal_candidates()[0].candidate_id
    tr_ok = env_ok.step(cid_ok)
    assert all(ok for _, ok in tr_ok.command_record.applied_on_time)
    assert all(src == "shore_command" for _, src in tr_ok.command_record.executed_sources)
    assert tr_ok.command_record.sent_time_s == pytest.approx(0.0)
    assert all(arr == pytest.approx(0.5) for _, arr in tr_ok.command_record.arrival_times_s)
    assert all(dep == pytest.approx(1.0) for _, dep in tr_ok.command_record.departure_times_s)

    # Positive downlink delay > command_lead_time_s triggers onboard fallback at departure time
    cfg_lead_late = replace(cfg_base, command_lead_time_s=1.0, downlink_command_delay_s=1.5)
    env_late2 = EventDrivenMissionEnv(cfg_lead_late)
    env_late2.reset(seed=7)
    cid_late = env_late2.legal_candidates()[0].candidate_id
    tr_late2 = env_late2.step(cid_late)
    assert all(not ok for _, ok in tr_late2.command_record.applied_on_time)
    assert all(src == "preloaded_fallback" for _, src in tr_late2.command_record.executed_sources)


def test_audit_05_multi_uav_joint_probe_tracks_each_message_independently() -> None:
    """Audit #5: Two simultaneous probes generate two distinct ProbeSpecs and can be masked independently."""
    cfg = replace(load_event_mission_config(DEFAULT_SCENARIO), uplink_summary_delay_s=0.5)
    env = EventDrivenMissionEnv(cfg)
    env.reset(seed=7)

    joint = next(
        c
        for c in env.legal_candidates()
        if sum(1 for a in c.assignments if a.probe_buoy_id is not None) == 2
    )
    assert len(joint.probe_specs) == 2
    assert len({s.probe_id for s in joint.probe_specs}) == 2
    assert {s.observer_id for s in joint.probe_specs} == {"uav_0", "uav_1"}

    # Step forward and collect all summaries arriving from these two probes
    tr = env.step(joint.candidate_id)
    assert all(ok for _, ok in tr.command_record.applied_on_time)
    seen_probe_ids: dict[str, str] = {}
    for s in tr.view.arrived_summaries:
        if s.probe_id is not None:
            seen_probe_ids[s.probe_id] = s.message_id
    while len(seen_probe_ids) < 2 and not env._terminated and not env._truncated:
        tr = env.step(env.legal_candidates()[0].candidate_id)
        for s in tr.view.arrived_summaries:
            if s.probe_id is not None:
                seen_probe_ids[s.probe_id] = s.message_id
    assert set(seen_probe_ids.keys()) == {s.probe_id for s in joint.probe_specs}
    assert len(set(seen_probe_ids.values())) == 2

    # Masking only the first message must leave the second message intact at shore
    first_msg, second_msg = list(seen_probe_ids.values())
    env_mask1 = EventDrivenMissionEnv(cfg)
    env_mask1.reset(seed=7)
    env_mask1.set_blocked_summary_messages({first_msg})
    tr_m = env_mask1.step(joint.candidate_id)
    arrived_ids = {s.message_id for s in tr_m.view.arrived_summaries}
    while second_msg not in arrived_ids and not env_mask1._terminated and not env_mask1._truncated:
        tr_m = env_mask1.step(env_mask1.legal_candidates()[0].candidate_id)
        arrived_ids.update(s.message_id for s in tr_m.view.arrived_summaries)
    assert first_msg not in arrived_ids
    assert second_msg in arrived_ids


def test_audit_06_pre_arrival_counterfactual_mask_is_causally_concealed() -> None:
    """Audit #6: Before SUMMARY_ARRIVAL, z=1 and z=0 branches must be bit-identical in counts, features, and probs."""
    cfg = replace(load_event_mission_config(DEFAULT_SCENARIO), uplink_summary_delay_s=10.0)
    env1 = EventDrivenMissionEnv(cfg)
    env0 = EventDrivenMissionEnv(cfg)
    env1.reset(seed=7)
    env0.reset(seed=7)

    c0 = next(c for c in env1.legal_candidates() if c.category == "direct_probe")
    env1.step(c0.candidate_id)
    env0.step(c0.candidate_id)

    # Identify the scheduled summary message ID before it arrives
    scheduled_ids = env1.next_summary_arrival_message_ids()
    assert len(scheduled_ids) >= 1
    target_msg_id = scheduled_ids[0]

    # Block ONLY target_msg_id on env0 while it is still in flight
    env0.set_blocked_summary_messages({target_msg_id})

    v1 = env1.current_view()
    v0 = env0.current_view()
    assert v1.pending_summary_count == v0.pending_summary_count == len(scheduled_ids)
    f1 = extract_shore_state_features(v1, cfg, env1.mapper)
    f0 = extract_shore_state_features(v0, cfg, env0.mapper)
    assert np.array_equal(f1, f0)
    assert f1[7] == pytest.approx(f0[7])

    cands1 = env1.legal_candidates()
    cands0 = env0.legal_candidates()
    assert [c.candidate_id for c in cands1] == [c.candidate_id for c in cands0]

    torch.manual_seed(7)
    net = SharedRecurrentActorCritic(
        NetworkConfig(state_dim=shore_state_feature_dim(cfg), candidate_dim=candidate_feature_dim(cfg), hidden_dim=32)
    )
    h0 = net.init_hidden(1)
    cf1, m1 = extract_candidate_features(cands1, max_candidates=cfg.max_candidates, horizon_s=cfg.horizon_end_s, config=cfg)
    cf0, m0 = extract_candidate_features(cands0, max_candidates=cfg.max_candidates, horizon_s=cfg.horizon_end_s, config=cfg)
    _, _, _, _, p1 = net.act_single(f1, cf1, m1, h0, deterministic=True)
    _, _, _, _, p0 = net.act_single(f0, cf0, m0, h0, deterministic=True)
    assert np.array_equal(p1, p0)


def test_audit_07_cross_event_dedicated_probe_persists_across_hold_and_binds_to_origin_decision() -> None:
    """Audit #7: Dedicated probe + hold finishes hold at t=12 s first, yet later arrival binds to origin_decision_index=0."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    cfg_wide = replace(cfg_base, max_candidates=200)
    env = EventDrivenMissionEnv(cfg_wide)
    env.reset(seed=7)

    c0 = next(
        c
        for c in env.legal_candidates()
        if c.category == "dedicated_probe" and any(a.action_kind == "hold" for a in c.assignments)
    )
    assert len(c0.probe_specs) == 1
    origin_probe_id = c0.probe_specs[0].probe_id

    tr0 = env.step(c0.candidate_id)
    # First intermediate event is the other UAV's hold finishing at t=12.0 s before the probe finishes!
    assert tr0.view.time_s == pytest.approx(12.0)
    assert len(tr0.view.arrived_summaries) == 0

    # Advancing across intermediate events delivers the summary with origin_decision_index == 0 intact
    found_origin_summary = None
    while found_origin_summary is None and not env._terminated and not env._truncated:
        tr = env.step(env.legal_candidates()[0].candidate_id)
        for s in tr.new_arrived_summaries:
            if s.probe_id == origin_probe_id:
                found_origin_summary = s
                break
    assert found_origin_summary is not None
    assert found_origin_summary.origin_decision_index == 0
    assert found_origin_summary.shore_arrival_time_s > 12.0

    # Also verify RecurrentPPOTrainer binds every generated counterfactual label strictly to its true origin_decision_index
    trainer = RecurrentPPOTrainer(
        cfg_base,
        PPOConfig(
            hidden_dim=32,
            candidate_embed_dim=16,
            use_aux_head=True,
            max_branches_per_episode=4,
            ppo_epochs=1,
        ),
        torch_seed=42,
    )
    ep = trainer.collect_episode(world_seed=7, deterministic=False, collect_counterfactuals=True)
    assert ep.ledger_reconciled is True
    for lbl in ep.counterfactual_labels:
        assert 0 <= lbl.origin_decision_index < len(ep.steps)
        assert lbl.summary_arrival_time_s > lbl.origin_decision_time_s
        assert lbl.probe_id.startswith(f"probe:d{lbl.origin_decision_index}:")


def test_audit_08_submetre_service_points_have_unique_ids_and_exact_execution() -> None:
    """Audit #8: Sub-metre distinct targets (420.1, 560.1) vs (420.2, 560.2) must never collide in candidate_id."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    pt1 = Point2D(420.1, 560.1)
    pt2 = Point2D(420.2, 560.2)
    cfg_sub = replace(
        cfg_base,
        max_candidates=200,
        buoy_service_points={
            "buoy_alpha": (pt1, pt2),
            "buoy_beta": cfg_base.buoy_service_points["buoy_beta"],
        },
    )
    env = EventDrivenMissionEnv(cfg_sub)
    env.reset(seed=7)
    cands = env.legal_candidates()
    ids = [c.candidate_id for c in cands]
    assert len(cands) == len(set(ids)), f"Sub-metre candidate_id collision: {len(cands)} vs {len(set(ids))}"

    # Pick two candidates targeting pt1 vs pt2 on uav_0 and verify exact sub-metre coordinate execution
    c_pt1 = next(
        c
        for c in cands
        if any(a.uav_id == "uav_0" and a.action_kind == "service_collect" and a.target_point == pt1 for a in c.assignments)
    )
    c_pt2 = next(
        c
        for c in cands
        if any(a.uav_id == "uav_0" and a.action_kind == "service_collect" and a.target_point == pt2 for a in c.assignments)
    )
    assert c_pt1.candidate_id != c_pt2.candidate_id
    e1 = EventDrivenMissionEnv(cfg_sub)
    e2 = EventDrivenMissionEnv(cfg_sub)
    e1.reset(seed=7)
    e2.reset(seed=7)
    tr1 = e1.step(c_pt1.candidate_id)
    tr2 = e2.step(c_pt2.candidate_id)
    assert tr1.command_record.executed_targets[0] == ("uav_0", pt1)
    assert tr2.command_record.executed_targets[0] == ("uav_0", pt2)


def test_audit_09_exact_time_batch_upload_settlement_and_boundary_cases() -> None:
    """Audit #9: Batch uploads settle each packet at its own true completion timestamp, unaffected by mid-batch events."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)

    def _run_batch(
        r2_release: float, *, horizon_end_s: float = 20.0, pkt1_deadline: float = 7.0
    ) -> tuple[float, list[tuple[str, float | None]], list[tuple[str, float, str]], bool]:
        p, q = cfg_base.packets[:2]
        pkts = (
            replace(p, deadline_time_s=pkt1_deadline),
            replace(q, packet_id="q", source_buoy_id="buoy_alpha", deadline_time_s=90.0),
            replace(cfg_base.packets[3], release_time_s=r2_release),
        )
        start = replace(cfg_base.uavs[0], start_point=cfg_base.buoy_service_points["buoy_alpha"][0])
        cfg = replace(
            cfg_base,
            uavs=(start, cfg_base.uavs[1]),
            packets=pkts,
            snr_threshold_db=-100.0,
            max_candidates=1024,
            demand_cues=(),
            horizon_end_s=horizon_end_s,
            uplink_summary_delay_s=0.0,
            downlink_command_delay_s=0.0,
        )
        env = EventDrivenMissionEnv(cfg)
        env.reset(seed=7)
        total_r = 0.0
        for kind, pid in (("service_collect", p.packet_id), ("service_collect", "q"), ("upload_shore", None)):
            cmd = next(
                c
                for c in env.legal_candidates()
                if c.assignments[0].action_kind == kind
                and c.assignments[0].estimated_travel_s < 1e-8
                and (pid is None or c.assignments[0].packet_id == pid)
                and c.assignments[1].action_kind in ("hold", "locked_continue")
            )
            tr = env.step(cmd.candidate_id)
            total_r += tr.reward
        while not env._terminated and not env._truncated and env.current_view().time_s < min(horizon_end_s, 8.0) - 1e-8:
            cands = env.legal_candidates()
            locked = next(
                (c for c in cands if all(a.action_kind == "locked_continue" for a in c.assignments)),
                None,
            )
            hold = next((c for c in cands if c.category == "hold"), cands[0])
            tr = env.step((locked or hold).candidate_id)
            total_r += tr.reward
        delivered = [
            (entry.packet_id, entry.first_delivered_time_s)
            for entry in env.ledger_entries()
            if entry.packet_id in ("r1_pkt_alpha", "q")
        ]
        xfer = [
            (x.packet_id, x.complete_time_s, x.status)
            for x in env.transfer_events()
            if x.event_kind == "upload"
        ]
        return total_r, delivered, xfer, env.ledger_reconciled()

    # Case 1: release=8.5 vs release=7.5 (mid-batch event at 7.5 must NOT cancel packet completed at 7.0!)
    r_85, del_85, xfer_85, rec_85 = _run_batch(8.5)
    r_75, del_75, xfer_75, rec_75 = _run_batch(7.5)
    assert rec_85 and rec_75
    assert r_85 == pytest.approx(200.0)
    assert r_75 == pytest.approx(200.0)
    assert del_85 == [("r1_pkt_alpha", 7.0), ("q", 8.0)]
    assert del_75 == [("r1_pkt_alpha", 7.0), ("q", 8.0)]
    assert xfer_75 == [("r1_pkt_alpha", 7.0, "success"), ("q", 8.0, "success")]

    # Case 2: horizon ends between two packets (t=7.5) -> only first packet settles on time (100.0)
    r_hor, del_hor, _, rec_hor = _run_batch(8.5, horizon_end_s=7.5)
    assert rec_hor is True
    assert r_hor == pytest.approx(100.0)
    assert del_hor == [("r1_pkt_alpha", 7.0), ("q", None)]

    # Case 3: first packet would miss deadline by 1 ms (deadline=6.999) -> serial deadline screening
    # skips doomed pkt1 and immediately uploads q at t=6.0..7.0 (reward=100.0, pkt1=None, q=7.0)
    r_late, del_late, _, rec_late = _run_batch(8.5, pkt1_deadline=6.999)
    assert rec_late is True
    assert r_late == pytest.approx(100.0)
    assert del_late == [("r1_pkt_alpha", None), ("q", 7.0)]

    # Case 4: zero-battery UAV cannot accept non-hold flight leg
    cfg_zero_bat = replace(
        cfg_base,
        uavs=(
            replace(cfg_base.uavs[0], battery_capacity_j=0.0),
            cfg_base.uavs[1],
        ),
    )
    env_zb = EventDrivenMissionEnv(cfg_zero_bat)
    env_zb.reset(seed=7)
    for c in env_zb.legal_candidates():
        u0_leg = next(a for a in c.assignments if a.uav_id == "uav_0")
        assert u0_leg.action_kind == "hold"


def test_extra_e_main_trajectory_rng_isolation_and_truncation_bootstrapping() -> None:
    """Batch E: Toggling counterfactuals preserves bit-identical main trajectory; truncation bootstraps V(h_T)."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    ppo_cfg = PPOConfig(
        hidden_dim=32,
        candidate_embed_dim=16,
        use_aux_head=True,
        max_branches_per_episode=4,
        ppo_epochs=1,
    )
    trainer_a = RecurrentPPOTrainer(cfg, ppo_cfg, torch_seed=42)
    trainer_b = RecurrentPPOTrainer(cfg, ppo_cfg, torch_seed=42)

    ep_no_cf = trainer_a.collect_episode(world_seed=19, deterministic=False, collect_counterfactuals=False)
    ep_with_cf = trainer_b.collect_episode(world_seed=19, deterministic=False, collect_counterfactuals=True)

    assert len(ep_no_cf.steps) == len(ep_with_cf.steps)
    assert ep_no_cf.total_reward == pytest.approx(ep_with_cf.total_reward, abs=0.0)
    for s1, s2 in zip(ep_no_cf.steps, ep_with_cf.steps):
        assert s1.decision_index == s2.decision_index
        assert s1.sampled_candidate_id == s2.sampled_candidate_id
        assert s1.sampled_action_idx == s2.sampled_action_idx
        assert s1.reward == pytest.approx(s2.reward, abs=0.0)
        assert np.array_equal(s1.hidden_in, s2.hidden_in)

    # Truncation bootstrapping on non-terminal max_decisions=1
    cfg_trunc = replace(cfg, max_decisions=1)
    trainer_t = RecurrentPPOTrainer(cfg_trunc, ppo_cfg, torch_seed=42)
    ep_t = trainer_t.collect_episode(world_seed=7, deterministic=False, collect_counterfactuals=True)
    assert ep_t.truncated is True
    assert ep_t.terminated is False
    assert len(ep_t.steps) == 1
    assert ep_t.bootstrap_value != 0.0
    # Verify update() actually uses ep_t.bootstrap_value (comparing against zero-bootstrap baseline)
    trainer_boot = RecurrentPPOTrainer(cfg_trunc, replace(ppo_cfg, ppo_epochs=1), torch_seed=42)
    trainer_zero = RecurrentPPOTrainer(cfg_trunc, replace(ppo_cfg, ppo_epochs=1), torch_seed=42)
    stats_boot = trainer_boot.update([ep_t])
    stats_zero = trainer_zero.update([replace(ep_t, bootstrap_value=0.0)])
    assert stats_boot.truncated_episode_count == 1
    assert stats_boot.value_loss != pytest.approx(stats_zero.value_loss, abs=1e-9)
    # Truncated counterfactual pairs are never fed into aux loss
    assert all(lbl.completed_to_common_horizon for lbl in ep_t.counterfactual_labels)
