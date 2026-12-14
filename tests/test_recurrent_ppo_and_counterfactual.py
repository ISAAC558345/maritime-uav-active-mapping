"""Deterministic tests for recurrent PPO, counterfactual supervision, aux stripping, and fixed rules."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from maritime_uav.core.types import Point2D, ProbeSpec
from maritime_uav.env.config import PacketSpec, UAVSpec, load_event_mission_config
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.counterfactual import (
    ProbeDispatchRecord,
    decompose_route_value_I_and_Delta,
    evaluate_designated_message_counterfactual,
)
from maritime_uav.learning.features import (
    candidate_feature_dim,
    extract_candidate_features,
    extract_probe_target_features,
    extract_shore_state_features,
    shore_state_feature_dim,
)
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic
from maritime_uav.learning.ppo import (
    PPOConfig,
    RecurrentPPOTrainer,
    load_ppo_config,
    run_pure_inference,
)
from maritime_uav.learning.rules import (
    AgeVarianceRefreshRule,
    DirectProbeRule,
    MarginThresholdRule,
    evaluate_rule_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml"
DEFAULT_PPO_CFG = REPO_ROOT / "configs" / "learning" / "recurrent_ppo.yaml"


def _make_switcher_policy(
    cfg,
    *,
    state_dim: int,
    cand_dim: int,
    prefer_point_when_unseen_xy: tuple[float, float],
    prefer_point_when_seen_xy: tuple[float, float],
) -> SharedRecurrentActorCritic:
    """Build a tiny deterministic public-only policy whose choice reacts to buoy_beta observation age.

    Zero hidden truth is used: it reads only ``state_feat`` (buoy_beta link age / summary arrival
    count) and ``cand_feats`` (uav_1 target coordinates).
    """

    net = SharedRecurrentActorCritic(
        NetworkConfig(
            state_dim=state_dim,
            candidate_dim=cand_dim,
            hidden_dim=16,
            candidate_embed_dim=16,
            use_aux_head=True,
        )
    )
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        # We construct a minimal linear-like response inside the standard architecture:
        # In state_feat, index 5 is valid_summaries/10 and index 6 is no_pilot_summaries/10.
        # Channel 0 outputs tanh(20 * ((f[5] + f[6]) - 0.05)):
        # => negative (~ -0.76) when no summary arrived (z=0), positive (~ +0.76) when 1 summary arrived (z=1).
        net.state_encoder[0].weight[0, 5] = 20.0
        net.state_encoder[0].weight[0, 6] = 20.0
        net.state_encoder[0].bias[0] = -1.0
        # Configure GRUCell so hidden[0] tracks input[0]:
        # PyTorch GRUCell gate order is (r, z, n); setting b_z = -6 gives z ~ 0 => h' ~ n.
        H = net.config.hidden_dim
        net.gru.bias_ih[H : 2 * H] = -6.0
        net.gru.weight_ih[2 * H + 0, 0] = 4.0

        # Exact cand_feats layout from features.py (base=11, per-UAV stride=13):
        #   +0: hold, +1: locked_continue, +2: service_collect, +3: direct_with_probe,
        #   +4: dedicated_probe, +5: upload_shore, +6: tx, +7: ty = (origin_y - y) / height_m
        u0 = 11
        u1 = 11 + 13
        # Channel 0 of candidate_encoder: +1 if candidate is a service leg (collect or direct_probe) for uav_1
        net.candidate_encoder[0].weight[0, u1 + 2] = 4.0
        net.candidate_encoder[0].weight[0, u1 + 3] = 4.0
        net.candidate_encoder[0].bias[0] = -2.0
        # Channel 1 of candidate_encoder: +1 near prefer_point_when_seen, -1 near prefer_point_when_unseen along ty
        ty_unseen = (cfg.origin_y_m - prefer_point_when_unseen_xy[1]) / max(1.0, cfg.domain_height_m)
        ty_seen = (cfg.origin_y_m - prefer_point_when_seen_xy[1]) / max(1.0, cfg.domain_height_m)
        mid_ty = 0.5 * (ty_seen + ty_unseen)
        sign = 1.0 if (ty_seen - ty_unseen) >= 0.0 else -1.0
        net.candidate_encoder[0].weight[1, u1 + 7] = sign * 25.0
        net.candidate_encoder[0].bias[1] = -sign * 25.0 * mid_ty
        # Channel 2 of candidate_encoder: +1 if candidate is upload_shore for uav_1 (u1 + 5)
        net.candidate_encoder[0].weight[2, u1 + 5] = 4.0
        net.candidate_encoder[0].bias[2] = -2.0
        # Channel 3 of candidate_encoder: +1 if uav_0 is hold or locked_continue (u0 + 0 / u0 + 1)
        net.candidate_encoder[0].weight[3, u0 + 0] = 4.0
        net.candidate_encoder[0].weight[3, u0 + 1] = 4.0
        net.candidate_encoder[0].bias[3] = -2.0

        # policy_head: joint = [u_hidden (16), cand_embed (16)] -> hidden (8) -> 1
        # Unit 0: reward service legs for uav_1 strongly
        net.policy_head[0].weight[0, H + 0] = 3.0
        net.policy_head[2].weight[0, 0] = 4.0
        # Unit 1: reward upload legs for uav_1 strongly (so once uav_1 has cached pkt, it uploads immediately!)
        net.policy_head[0].weight[1, H + 2] = 4.0
        net.policy_head[2].weight[0, 1] = 8.0
        # Unit 2 & 3 implement product-like sign(h[0] * c[1]):
        net.policy_head[0].weight[2, 0] = 3.0
        net.policy_head[0].weight[2, H + 1] = 3.0
        net.policy_head[0].bias[2] = -2.0
        net.policy_head[0].weight[3, 0] = -3.0
        net.policy_head[0].weight[3, H + 1] = -3.0
        net.policy_head[0].bias[3] = -2.0
        net.policy_head[2].weight[0, 2] = 3.0
        net.policy_head[2].weight[0, 3] = 3.0
        # Unit 4: strongly prefer uav_0 holding after completing its probe
        net.policy_head[0].weight[4, H + 3] = 4.0
        net.policy_head[2].weight[0, 4] = 6.0
    net.eval()
    return net


def _run_real_counterfactual_case(
    *,
    point_p: Point2D,
    point_q: Point2D,
    other_loss_db: float,
    prefer_unseen: tuple[float, float],
    prefer_seen: tuple[float, float],
):
    """Run a genuine end-to-end designated-message counterfactual branch pair and return the record."""

    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    tiny_pkts = (PacketSpec("pkt_beta", 1, "buoy_beta", 100, 1.0, 0.0, 60.0),)
    # Place uav_0 right next to point_p so dedicated_probe completes quickly (~3 s) before uav_1 finishes hold (12 s);
    # Place uav_1 symmetrically at (620, 500) so both near_pt (820, 710) and far_pt (820, 290) are ~290 m (~24 s) away.
    uavs = (
        replace(cfg_base.uavs[0], start_point=Point2D(point_p.x_m - 20.0, point_p.y_m)),
        replace(cfg_base.uavs[1], start_point=Point2D(620.0, 500.0)),
    )
    cfg = replace(
        cfg_base,
        uavs=uavs,
        packets=tiny_pkts,
        demand_cues=(),
        buoy_service_points={
            "buoy_alpha": cfg_base.buoy_service_points["buoy_alpha"],
            "buoy_beta": (point_p, point_q),
        },
        hold_step_s=12.0,
        uplink_summary_delay_s=1.0,
        downlink_command_delay_s=0.0,
        buoy_to_uav=replace(cfg_base.buoy_to_uav, other_loss_db=other_loss_db, residual_sigma_db=0.0),
        uav_to_shore=replace(cfg_base.uav_to_shore, other_loss_db=10.0, residual_sigma_db=0.0),
        horizon_end_s=65.0,
        max_candidates=200,
        max_decisions=24,
    )
    env = EventDrivenMissionEnv(cfg)
    env.reset(seed=7)
    cands0 = env.legal_candidates()
    # Select dedicated_probe by uav_0 on buoy_beta at point_p while uav_1 holds until t=12 s
    probe_cand = next(
        c
        for c in cands0
        if c.category == "dedicated_probe"
        and any(
            a.uav_id == "uav_0"
            and a.probe_buoy_id == "buoy_beta"
            and abs(a.target_point.x_m - point_p.x_m) < 1e-3
            and abs(a.target_point.y_m - point_p.y_m) < 1e-3
            for a in c.assignments
        )
        and any(a.uav_id == "uav_1" and a.action_kind == "hold" for a in c.assignments)
    )
    probe_idx = cands0.index(probe_cand)
    policy = _make_switcher_policy(
        cfg,
        state_dim=shore_state_feature_dim(cfg),
        cand_dim=candidate_feature_dim(cfg),
        prefer_point_when_unseen_xy=prefer_unseen,
        prefer_point_when_seen_xy=prefer_seen,
    )
    h0 = policy.init_hidden(1)
    s0 = extract_shore_state_features(env.current_view(), cfg, env.mapper)
    with torch.no_grad():
        h_after_0 = policy.encode_step(torch.as_tensor(s0, dtype=torch.float32).unsqueeze(0), h0)

    pre_env0 = env.clone()
    tr0 = env.step(probe_cand.candidate_id)
    assert probe_cand.probe_specs
    spec: ProbeSpec = probe_cand.probe_specs[0]
    dispatch = ProbeDispatchRecord(
        probe_spec=spec,
        origin_decision_index=0,
        origin_decision_time_s=0.0,
        origin_action_index=probe_idx,
        origin_candidate_id=probe_cand.candidate_id,
        origin_candidate_category=probe_cand.category,
        probe_target_feat=extract_probe_target_features(spec, cfg),
    )

    # Check if summary already arrived during step 0; otherwise advance until the step that delivers it
    for s in tr0.new_arrived_summaries:
        if s.probe_id == spec.probe_id:
            return evaluate_designated_message_counterfactual(
                pre_arrival_env=pre_env0,
                pre_arrival_hidden=h0,
                step_candidate_id=probe_cand.candidate_id,
                prefix_reward_before_fork=0.0,
                dispatch=dispatch,
                target_message_id=s.message_id,
                summary_arrival_time_s=s.shore_arrival_time_s,
                policy_snapshot=policy,
                world_seed=7,
                deterministic_policy=True,
            )

    cur_hidden = h_after_0
    prefix_r = tr0.reward
    while not env._terminated and not env._truncated:
        view = env.current_view()
        cands = env.legal_candidates()
        s_np = extract_shore_state_features(view, cfg, env.mapper)
        c_np, m_np = extract_candidate_features(cands, max_candidates=cfg.max_candidates, horizon_s=cfg.horizon_end_s, config=cfg)
        a_idx, _, _, next_hidden, _ = policy.act_single(s_np, c_np, m_np, cur_hidden, deterministic=True)
        cid = cands[a_idx].candidate_id
        pre_env = env.clone()
        pre_h = cur_hidden.detach().clone()
        tr = env.step(cid)
        for s in tr.new_arrived_summaries:
            if s.probe_id == spec.probe_id:
                return evaluate_designated_message_counterfactual(
                    pre_arrival_env=pre_env,
                    pre_arrival_hidden=pre_h,
                    step_candidate_id=cid,
                    prefix_reward_before_fork=prefix_r,
                    dispatch=dispatch,
                    target_message_id=s.message_id,
                    summary_arrival_time_s=s.shore_arrival_time_s,
                    policy_snapshot=policy,
                    world_seed=7,
                    deterministic_policy=True,
                )
        cur_hidden = next_hidden
        prefix_r += tr.reward

    raise AssertionError("Probe summary never reached shore before episode end")


def test_strip_aux_head_preserves_exact_policy_and_value_outputs() -> None:
    """Removing aux_head for deployment must yield bit-identical logits, probs, and V(h)."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    view = env.reset(seed=3)
    cands = env.legal_candidates()

    s_np = extract_shore_state_features(view, cfg, env.mapper)
    c_np, m_np = extract_candidate_features(cands, max_candidates=cfg.max_candidates, horizon_s=cfg.horizon_end_s, config=cfg)

    torch.manual_seed(123)
    net_aux = SharedRecurrentActorCritic(
        NetworkConfig(
            state_dim=shore_state_feature_dim(cfg),
            candidate_dim=candidate_feature_dim(cfg),
            hidden_dim=32,
            candidate_embed_dim=16,
            use_aux_head=True,
        )
    )
    net_aux.eval()
    net_inf = net_aux.strip_aux_head()
    assert net_aux.aux_head is not None
    assert net_inf.aux_head is None

    h0 = net_aux.init_hidden(1)
    a1, lp1, v1, h1, p1 = net_aux.act_single(s_np, c_np, m_np, h0, deterministic=True)
    a2, lp2, v2, h2, p2 = net_inf.act_single(s_np, c_np, m_np, h0, deterministic=True)
    assert a1 == a2
    assert lp1 == pytest.approx(lp2, abs=0.0)
    assert v1 == pytest.approx(v2, abs=0.0)
    assert np.array_equal(p1, p2)
    assert torch.equal(h1, h2)


def test_counterfactual_state_isolation_and_I_Delta_identity() -> None:
    """Counterfactual branching must not mutate main env, and Eq. (5) Delta = R + I_m - I_d holds identically."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    env.reset(seed=9)
    snap_before = env.physical_snapshot()

    cands = env.legal_candidates()
    direct_cand = next(c for c in cands if c.category in ("direct_probe", "service"))
    detour_cand = next(c for c in cands if c.category == "dedicated_probe")

    torch.manual_seed(7)
    net = SharedRecurrentActorCritic(
        NetworkConfig(
            state_dim=shore_state_feature_dim(cfg),
            candidate_dim=candidate_feature_dim(cfg),
            hidden_dim=32,
            use_aux_head=True,
        )
    ).clone_frozen_snapshot()
    h0 = net.init_hidden(1)

    decomp = decompose_route_value_I_and_Delta(
        env,
        direct_candidate_id=direct_cand.candidate_id,
        detour_candidate_id=detour_cand.candidate_id,
        policy_snapshot=net,
        hidden_before_route=h0,
        world_seed=9,
        deterministic_policy=True,
    )
    # Main environment must remain completely untouched after branching
    assert env.physical_snapshot() == snap_before
    # Exact algebraic identity Delta(h) = R(h) + I(h, m) - I(h, d)
    assert abs(decomp.identity_residual) <= 1e-12
    assert isinstance(decomp.direct_avail_deliveries, tuple)
    assert isinstance(decomp.detour_avail_deliveries, tuple)


def test_constructible_real_positive_zero_and_negative_counterfactual_labels() -> None:
    """End-to-end real physical branches must deterministically produce Y = +100, 0, and -100."""
    # Buoy beta anchor is at (820, 740).
    # Far point (820, 290) is ~460 m slant range (SNR ~ -6.3 dB at other_loss_db=40 -> fails)
    # vs near point (820, 710) is ~101.5 m slant range (SNR ~ +6.8 dB at other_loss_db=40 -> succeeds).
    near_pt = Point2D(820.0, 710.0)
    far_pt = Point2D(820.0, 290.0)

    # 1. Positive Y = +100.0: unseen policy sends uav_1 to far_pt (fails), seen policy redirects to near_pt (succeeds)
    rec_pos = _run_real_counterfactual_case(
        point_p=far_pt,
        point_q=near_pt,
        other_loss_db=40.0,
        prefer_unseen=(far_pt.x_m, far_pt.y_m),
        prefer_seen=(near_pt.x_m, near_pt.y_m),
    )
    assert rec_pos.completed_to_common_horizon is True
    assert rec_pos.return_available == pytest.approx(100.0)
    assert rec_pos.return_masked == pytest.approx(0.0)
    assert rec_pos.label_y == pytest.approx(100.0)
    assert rec_pos.first_divergence_time_s is not None
    assert rec_pos.first_divergence_time_s >= rec_pos.summary_arrival_time_s - 1e-9

    # 2. Zero Y = 0.0: both near_pt and far_pt comfortably pass -> G^1 == G^0 == 100.0
    rec_zero = _run_real_counterfactual_case(
        point_p=far_pt,
        point_q=near_pt,
        other_loss_db=10.0,
        prefer_unseen=(far_pt.x_m, far_pt.y_m),
        prefer_seen=(near_pt.x_m, near_pt.y_m),
    )
    assert rec_zero.completed_to_common_horizon is True
    assert rec_zero.return_available == pytest.approx(100.0)
    assert rec_zero.return_masked == pytest.approx(100.0)
    assert rec_zero.label_y == pytest.approx(0.0)

    # 3. Negative Y = -100.0: unseen policy sends uav_1 to near_pt (succeeds), seen policy redirects to far_pt (fails)
    rec_neg = _run_real_counterfactual_case(
        point_p=near_pt,
        point_q=far_pt,
        other_loss_db=40.0,
        prefer_unseen=(near_pt.x_m, near_pt.y_m),
        prefer_seen=(far_pt.x_m, far_pt.y_m),
    )
    assert rec_neg.completed_to_common_horizon is True
    assert rec_neg.return_available == pytest.approx(0.0)
    assert rec_neg.return_masked == pytest.approx(100.0)
    assert rec_neg.label_y == pytest.approx(-100.0)
    assert rec_neg.first_divergence_time_s is not None
    assert rec_neg.first_divergence_time_s >= rec_neg.summary_arrival_time_s - 1e-9


def test_two_round_plain_and_aux_ppo_smoke_and_checkpoint_inference(tmp_path: Path) -> None:
    """Small-sample end-to-end verification of plain recurrent PPO and aux-head PPO plus checkpoint reload."""
    mission_cfg = load_event_mission_config(DEFAULT_SCENARIO)
    plain_cfg = load_ppo_config(DEFAULT_PPO_CFG, use_aux_head_override=False)
    aux_cfg = load_ppo_config(DEFAULT_PPO_CFG, use_aux_head_override=True)

    # 1. Plain recurrent PPO: zero extra branches, ratio ~ 1.0 on epoch 0, finite losses, params updated
    plain_trainer = RecurrentPPOTrainer(mission_cfg, plain_cfg, torch_seed=42)
    plain_eps = [plain_trainer.collect_episode(world_seed=42 + i) for i in range(2)]
    assert all(ep.ledger_reconciled for ep in plain_eps)
    assert all(ep.extra_branch_sim_steps == 0 for ep in plain_eps)
    plain_stats = plain_trainer.update(plain_eps)
    assert plain_stats.extra_branch_sim_steps == 0
    assert abs(plain_stats.first_epoch_ratio_mean - 1.0) < 1e-4
    assert np.isfinite(plain_stats.total_loss)
    assert plain_stats.param_delta_l2 > 0.0

    # 2. Auxiliary-head recurrent PPO: shares same main rollout pipeline, runs real counterfactual branches
    aux_trainer = RecurrentPPOTrainer(mission_cfg, aux_cfg, torch_seed=42)
    aux_eps = [aux_trainer.collect_episode(world_seed=42 + i) for i in range(2)]
    assert all(ep.ledger_reconciled for ep in aux_eps)
    aux_stats = aux_trainer.update(aux_eps)
    assert abs(aux_stats.first_epoch_ratio_mean - 1.0) < 1e-4
    assert np.isfinite(aux_stats.total_loss)
    assert np.isfinite(aux_stats.aux_loss)
    assert aux_stats.param_delta_l2 > 0.0
    assert aux_stats.total_sim_steps == aux_stats.main_sim_steps + aux_stats.extra_branch_sim_steps

    # 3. Checkpoint save -> reload stripped inference network -> identical deterministic episode outcome
    ckpt = tmp_path / "aux_smoke.pt"
    aux_trainer.save_checkpoint(ckpt)
    live_inf = run_pure_inference(mission_cfg, aux_trainer.network, world_seed=42, deterministic=True)
    loaded_net = RecurrentPPOTrainer.load_inference_network(ckpt, strip_aux_head=True)
    reloaded_inf = run_pure_inference(mission_cfg, loaded_net, world_seed=42, deterministic=True)
    assert reloaded_inf["aux_head_present"] is False
    assert reloaded_inf["ledger_reconciled"] is True
    assert reloaded_inf["total_reward"] == pytest.approx(live_inf["total_reward"])
    assert reloaded_inf["chosen_candidate_ids"] == live_inf["chosen_candidate_ids"]
    assert reloaded_inf["decision_latency_p95_ms"] >= 0.0


def test_fixed_baseline_rules_share_canonical_env() -> None:
    """All three baseline rules execute cleanly on the canonical two-round environment with reconciled ledgers."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    for rule in (DirectProbeRule(), AgeVarianceRefreshRule(), MarginThresholdRule()):
        res = evaluate_rule_episode(EventDrivenMissionEnv(cfg), rule, world_seed=17)
        assert res["steps"] > 0
        assert res["ledger_reconciled"] is True
        assert res["total_reward"] == pytest.approx(res["recomputed_ledger_reward"])


def test_aux_loss_gradient_flows_to_shared_encoder_and_only_main_trajectory_updates_ppo() -> None:
    """Verify aux MSE backpropagates through shared GRU encoder while stop-grad labels stay detached."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    trainer = RecurrentPPOTrainer(
        cfg,
        PPOConfig(hidden_dim=32, candidate_embed_dim=16, use_aux_head=True, aux_loss_coef=1.0, ppo_epochs=1),
        torch_seed=11,
    )
    ep = trainer.collect_episode(world_seed=11, deterministic=False, collect_counterfactuals=False)
    st = ep.steps[0]

    trainer.network.zero_grad()
    s_t = torch.as_tensor(st.state_feat, dtype=torch.float32).unsqueeze(0)
    c_t = torch.as_tensor(st.cand_feats, dtype=torch.float32).unsqueeze(0)
    m_t = torch.as_tensor(st.cand_mask, dtype=torch.bool).unsqueeze(0)
    h0 = torch.as_tensor(st.hidden_in, dtype=torch.float32).unsqueeze(0)
    _, _, h1, c_emb = trainer.network.forward_step(s_t, c_t, m_t, h0)
    act_t = torch.tensor([st.sampled_action_idx], dtype=torch.long)
    pred_y = trainer.network.predict_aux_value(h1, c_emb, act_t)
    target_y = torch.tensor([1.0], dtype=torch.float32).detach()
    aux_mse = ((pred_y - target_y) ** 2).mean()
    aux_mse.backward()

    # Shared state_encoder, GRU, candidate_encoder, and aux_head receive gradients; value_head/policy_head do not
    assert trainer.network.state_encoder[0].weight.grad is not None
    assert float(trainer.network.state_encoder[0].weight.grad.abs().sum().item()) > 0.0
    assert trainer.network.gru.weight_ih.grad is not None
    assert float(trainer.network.gru.weight_ih.grad.abs().sum().item()) > 0.0
    assert trainer.network.aux_head is not None
    assert trainer.network.value_head[0].weight.grad is None
    assert trainer.network.policy_head[0].weight.grad is None
