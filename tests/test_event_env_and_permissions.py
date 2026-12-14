"""Deterministic tests for event-driven continuity, deadlines, control timing, screening, and information isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.errors import InvalidActionError
from maritime_uav.core.types import ObservationStatus, PacketLocation, Point2D
from maritime_uav.env.config import PacketSpec, load_event_mission_config
from maritime_uav.env.ledger import PacketLedger
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.features import extract_candidate_features, extract_shore_state_features, shore_state_feature_dim
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic
from maritime_uav.learning.rules import DirectProbeRule

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml"


def test_packet_ledger_inclusive_deadline_late_and_duplicate_delivery() -> None:
    """Reward credits T_p <= D_p once only; T_p > D_p and duplicates credit 0."""
    specs = (
        PacketSpec("p_exact", 1, "buoy_alpha", 100, 1.5, 0.0, 50.0),
        PacketSpec("p_late", 1, "buoy_alpha", 100, 2.0, 0.0, 50.0),
    )
    ledger = PacketLedger(specs)

    # Exact deadline hit (inclusive): credits 150.0
    r1, b1 = ledger.record_shore_delivery("p_exact", 50.0)
    assert r1 == pytest.approx(150.0)
    assert b1 == 100

    # Duplicate delivery of same packet across/within rounds: strictly 0.0
    r_dup, b_dup = ledger.record_shore_delivery("p_exact", 51.0)
    assert r_dup == 0.0 and b_dup == 0

    # Late delivery by 1 ms: strictly 0.0
    r_late, b_late = ledger.record_shore_delivery("p_late", 50.001)
    assert r_late == 0.0 and b_late == 0

    assert ledger.recompute_total_reward() == pytest.approx(150.0)
    assert ledger.is_reconciled() is True


def test_two_round_order_release_and_state_continuity() -> None:
    """Round-2 orders are hidden prior to release_time_s and releasing them never resets state."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    view0 = env.reset(seed=21)

    # Before t=55 s, Round-2 packets MUST NOT appear in ShoreDecisionView
    r0_ids = {p.packet_id for p in view0.released_packets}
    assert r0_ids == {"r1_pkt_alpha", "r1_pkt_beta"}
    assert "r2_pkt_alpha" not in r0_ids
    assert "r2_pkt_beta" not in r0_ids

    rule = DirectProbeRule()
    saw_r2 = False
    prev_time = view0.time_s
    prev_energy = env.total_energy_summary_j()["total_uav_j"]

    view = view0
    total_r = 0.0
    while not env._terminated and not env._truncated:
        cands = env.legal_candidates()
        assert len(cands) >= 1
        assert len(cands) <= cfg.max_candidates
        tr = env.step(rule.select_candidate(view, cands))
        total_r += tr.reward
        view = tr.view
        # Monotonic clock & energy continuity across round boundary
        assert view.time_s >= prev_time - 1e-12
        curr_energy = env.total_energy_summary_j()["total_uav_j"]
        assert curr_energy >= prev_energy - 1e-9
        prev_time = view.time_s
        prev_energy = curr_energy

        released_ids = {p.packet_id for p in view.released_packets}
        if view.time_s < 55.0 - 1e-9:
            assert "r2_pkt_alpha" not in released_ids
        if view.time_s >= 55.0 - 1e-9:
            assert "r2_pkt_alpha" in released_ids
            assert "r2_pkt_beta" in released_ids
            saw_r2 = True

    assert saw_r2 is True
    assert env.ledger_reconciled() is True
    assert total_r == pytest.approx(env.recompute_total_reward(), abs=1e-12)


def test_command_timing_timely_vs_late_fallback_and_locked_leg_protection() -> None:
    """On-time command applies shore plan; late command uses preloaded fallback without falsifying sampled candidate."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    # Reproduce parameterized boundary (e.g. 0 s timely vs 1.0 s late downlink; no hardcoded 16/17 s)
    cfg_timely = replace(cfg_base, downlink_command_delay_s=0.0)
    cfg_late = replace(cfg_base, downlink_command_delay_s=1.0)

    env_t = EventDrivenMissionEnv(cfg_timely)
    env_l = EventDrivenMissionEnv(cfg_late)
    env_t.reset(seed=5)
    env_l.reset(seed=5)

    cand_id = env_t.legal_candidates()[0].candidate_id
    tr_t = env_t.step(cand_id)
    tr_l = env_l.step(cand_id)

    # Both record the exact sampled candidate_id; late arm logs preloaded_fallback instead of rewriting policy action
    assert tr_t.command_record.candidate_id == cand_id
    assert tr_l.command_record.candidate_id == cand_id
    assert all(applied for _uid, applied in tr_t.command_record.applied_on_time)
    assert all(src == "shore_command" for _uid, src in tr_t.command_record.executed_sources)
    assert all(not applied for _uid, applied in tr_l.command_record.applied_on_time)
    assert all(src == "preloaded_fallback" for _uid, src in tr_l.command_record.executed_sources)

    # Illegal candidate ID raises InvalidActionError
    with pytest.raises(InvalidActionError):
        env_t.step("nonexistent_candidate_id")


def test_deterministic_same_timestamp_order_and_parameterized_16s_17s_boundary() -> None:
    """Same-timestamp events follow EVENT_PRIORITY strictly, and 16 s vs 17 s boundaries are reproducible via config."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    # Parameterized 16.0 s order release window (not hardcoded in env):
    # delay=0.0 -> command arrives at 16.0 s (applied); delay=1.0 -> arrives at 17.0 s (fallback)
    p1 = PacketSpec("p_r1", 1, "buoy_alpha", 100, 1.0, 0.0, 90.0)
    p2 = PacketSpec("p_r2_16s", 2, "buoy_beta", 100, 1.0, 16.0, 120.0)
    # Preload onboard fallback_action_kind="hold" so t=0 late fallback legitimately holds to t=16 s
    # without ever reading the unarrived t=0 shore command.
    uavs_hold_fb = tuple(replace(u, fallback_action_kind="hold") for u in cfg_base.uavs)
    cfg_16 = replace(cfg_base, uavs=uavs_hold_fb, packets=(p1, p2), hold_step_s=16.0, downlink_command_delay_s=0.0)
    cfg_17 = replace(cfg_base, uavs=uavs_hold_fb, packets=(p1, p2), hold_step_s=16.0, downlink_command_delay_s=1.0)

    env16 = EventDrivenMissionEnv(cfg_16)
    env17 = EventDrivenMissionEnv(cfg_17)
    env16.reset(seed=3)
    env17.reset(seed=3)

    hold16 = next(c for c in env16.legal_candidates() if c.category == "hold")
    hold17 = next(c for c in env17.legal_candidates() if c.category == "hold")
    tr16 = env16.step(hold16.candidate_id)
    tr17 = env17.step(hold17.candidate_id)

    # In env17, t=0's late command arrives at t=1.0 s while both UAVs are locked in hold until 16.0 s;
    # advancing one more locked_continue step brings env17 cleanly to t=16.0 s without overwriting the lock.
    assert tr17.view.time_s == pytest.approx(1.0)
    assert all(a.action_kind == "locked_continue" for a in env17.legal_candidates()[0].assignments)
    tr17 = env17.step(env17.legal_candidates()[0].candidate_id)
    assert tr17.view.time_s == pytest.approx(16.0)

    # At exactly t = 16.0 s, LEG_COMPLETE fires before ORDER_RELEASE deterministically
    assert tr16.view.time_s == pytest.approx(16.0)
    t16_events = [kind for t, kind, _eid in env16.event_trace() if abs(t - 16.0) < 1e-9]
    assert "leg_complete" in t16_events and "order_release" in t16_events
    assert t16_events.index("leg_complete") < t16_events.index("order_release")

    # Decision at t = 16.0 s: command arrival is 16.0 s (timely) vs 17.0 s (late -> fallback)
    c16 = env16.legal_candidates()[0]
    c17 = env17.legal_candidates()[0]
    tr16_2 = env16.step(c16.candidate_id)
    tr17_2 = env17.step(c17.candidate_id)
    assert tr16_2.command_record.decision_time_s == pytest.approx(16.0)
    assert all(t == pytest.approx(16.0) for _, t in tr16_2.command_record.arrival_times_s)
    assert all(ok for _, ok in tr16_2.command_record.applied_on_time)
    assert tr17_2.command_record.decision_time_s == pytest.approx(16.0)
    assert all(t == pytest.approx(17.0) for _, t in tr17_2.command_record.arrival_times_s)
    assert all(not ok for _, ok in tr17_2.command_record.applied_on_time)
    assert all(src == "preloaded_fallback" for _, src in tr17_2.command_record.executed_sources)


def test_three_state_summary_and_no_future_truth_or_unarrived_summary_leakage() -> None:
    """Mutating hidden future truth or unarrived orders/summaries must NOT alter prior inputs, candidates, or policy probs."""
    cfg_a = load_event_mission_config(DEFAULT_SCENARIO)
    # Change unreleased Round-2 packet deadline/importance and high uplink delay
    pkts_b = tuple(
        replace(p, deadline_time_s=p.deadline_time_s + 20.0, importance=3.0)
        if p.round_index == 2
        else p
        for p in cfg_a.packets
    )
    cfg_a = replace(cfg_a, uplink_summary_delay_s=10.0)
    cfg_b = replace(cfg_a, packets=pkts_b)

    env_a = EventDrivenMissionEnv(cfg_a)
    env_b = EventDrivenMissionEnv(cfg_b)
    view_a = env_a.reset(seed=13)
    view_b = env_b.reset(seed=13)

    # Also perturb hidden future buoy/link residuals inside env_b._world!
    assert env_b._world is not None
    for field in env_b._world.residuals:
        field.additive_offset_db += 12.0
        field.set_time(field.time_s)

    # Prior to any measurement arriving, shore inputs, candidates, and policy probabilities MUST be bit-identical
    s_a = extract_shore_state_features(view_a, cfg_a, env_a.mapper)
    s_b = extract_shore_state_features(view_b, cfg_b, env_b.mapper)
    assert np.array_equal(s_a, s_b)
    assert [c.candidate_id for c in env_a.legal_candidates()] == [c.candidate_id for c in env_b.legal_candidates()]

    net = SharedRecurrentActorCritic(NetworkConfig(state_dim=shore_state_feature_dim(cfg_a), hidden_dim=32))
    h0 = net.init_hidden(1)
    c_a, m_a = extract_candidate_features(env_a.legal_candidates(), max_candidates=cfg_a.max_candidates, horizon_s=cfg_a.horizon_end_s)
    c_b, m_b = extract_candidate_features(env_b.legal_candidates(), max_candidates=cfg_b.max_candidates, horizon_s=cfg_b.horizon_end_s)
    _, _, _, _, probs_a = net.act_single(s_a, c_a, m_a, h0, deterministic=True)
    _, _, _, _, probs_b = net.act_single(s_b, c_b, m_b, h0, deterministic=True)
    assert np.allclose(probs_a, probs_b, atol=0.0)

    # Confirm three-state summary: when buoy_to_uav has extreme loss, pilot attempt yields CONFIRMED_NO_PILOT (not 0 dB)
    cfg_no_pilot = replace(
        cfg_a,
        uplink_summary_delay_s=0.0,
        buoy_to_uav=replace(cfg_a.buoy_to_uav, other_loss_db=120.0),
    )
    env_np = EventDrivenMissionEnv(cfg_no_pilot)
    env_np.reset(seed=13)
    probe_cand = next(
        (c for c in env_np.legal_candidates() if c.category in ("dedicated_probe", "direct_probe")),
        None,
    )
    assert probe_cand is not None
    tr = env_np.step(probe_cand.candidate_id)
    # Advance until summary arrives if needed
    all_arrived = list(tr.view.arrived_summaries)
    while not all_arrived and not env_np._terminated and not env_np._truncated:
        tr = env_np.step(env_np.legal_candidates()[0].candidate_id)
        all_arrived = list(tr.view.arrived_summaries)
    assert any(s.status is ObservationStatus.CONFIRMED_NO_PILOT for s in all_arrived)
    # Ensure no 0.0 dB pilot observation was fabricated
    for s in all_arrived:
        if s.status is ObservationStatus.CONFIRMED_NO_PILOT:
            assert not any(obs.source.value == "comm_pilot" for obs in s.observations)
