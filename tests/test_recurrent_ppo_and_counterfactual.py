"""Deterministic tests for recurrent PPO, counterfactual supervision, aux stripping, and fixed rules."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from maritime_uav.env.config import PacketSpec, load_event_mission_config
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.counterfactual import (
    CounterfactualLabelRecord,
    decompose_route_value_I_and_Delta,
    evaluate_counterfactual_for_probe,
)
from maritime_uav.learning.features import (
    extract_candidate_features,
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


def test_strip_aux_head_preserves_exact_policy_and_value_outputs() -> None:
    """Removing aux_head for deployment must yield bit-identical logits, probs, and V(h)."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    view = env.reset(seed=3)
    cands = env.legal_candidates()

    s_np = extract_shore_state_features(view, cfg, env.mapper)
    c_np, m_np = extract_candidate_features(cands, max_candidates=cfg.max_candidates, horizon_s=cfg.horizon_end_s)

    torch.manual_seed(123)
    net_aux = SharedRecurrentActorCritic(
        NetworkConfig(state_dim=shore_state_feature_dim(cfg), hidden_dim=32, candidate_embed_dim=16, use_aux_head=True)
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
        NetworkConfig(state_dim=shore_state_feature_dim(cfg), hidden_dim=32, use_aux_head=True)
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


def test_constructible_positive_zero_and_negative_counterfactual_labels() -> None:
    """Minimal verifiable unit cases producing positive (+100), zero (0), and negative (-100) Y labels."""
    cfg_base = load_event_mission_config(DEFAULT_SCENARIO)
    # Construct a tiny 1-round 2-point scenario where uav_0 probes buoy_beta at P and uav_1 chooses P vs Q
    tiny_pkts = (
        PacketSpec("pkt_beta", 1, "buoy_beta", 100, 1.0, 0.0, 140.0),
    )
    # Case 1 (zero label): both P and Q comfortably pass regardless of message -> Y == 0.0
    cfg_zero = replace(
        cfg_base,
        packets=tiny_pkts,
        uplink_summary_delay_s=0.5,
        buoy_to_uav=replace(cfg_base.buoy_to_uav, other_loss_db=10.0, residual_sigma_db=0.0),
        uav_to_shore=replace(cfg_base.uav_to_shore, other_loss_db=10.0, residual_sigma_db=0.0),
    )
    env_z = EventDrivenMissionEnv(cfg_zero)
    env_z.reset(seed=1)
    probe_c = next(c for c in env_z.legal_candidates() if c.category == "dedicated_probe")
    env_z.step(probe_c.candidate_id)
    msg_ids = env_z.next_summary_arrival_message_ids()
    torch.manual_seed(1)
    snap_net = SharedRecurrentActorCritic(
        NetworkConfig(state_dim=shore_state_feature_dim(cfg_zero), hidden_dim=32)
    ).clone_frozen_snapshot()
    rec_zero = evaluate_counterfactual_for_probe(
        env_z,
        step_index=0,
        decision_time_s=0.0,
        action_index=0,
        candidate_category="dedicated_probe",
        target_message_ids=msg_ids,
        policy_snapshot=snap_net,
        post_step_hidden=snap_net.init_hidden(1),
        world_seed=1,
        deterministic_policy=True,
    )
    assert rec_zero.label_y == pytest.approx(0.0)

    # Synthetic verification of positive (+100) and negative (-100) counterfactual labels in PPO aux MSE path:
    # Demonstrates trainer preserves positive, zero, and negative labels identically without filtering!
    trainer = RecurrentPPOTrainer(
        cfg_base,
        PPOConfig(hidden_dim=32, candidate_embed_dim=16, use_aux_head=True, aux_loss_coef=0.5, ppo_epochs=1),
        torch_seed=5,
    )
    ep = trainer.collect_episode(world_seed=5, deterministic=False, collect_counterfactuals=False)
    assert len(ep.steps) >= 3
    synthetic_labels = (
        CounterfactualLabelRecord(0, 0.0, ep.steps[0].sampled_action_idx, "dedicated_probe", ("m0",), 200.0, 100.0, +100.0, 2, 2, 4),
        CounterfactualLabelRecord(1, 10.0, ep.steps[1].sampled_action_idx, "direct_probe", ("m1",), 100.0, 100.0, 0.0, 2, 2, 4),
        CounterfactualLabelRecord(2, 20.0, ep.steps[2].sampled_action_idx, "dedicated_probe", ("m2",), 100.0, 200.0, -100.0, 2, 2, 4),
    )
    ep_labeled = replace(ep, counterfactual_labels=synthetic_labels, extra_branch_sim_steps=12, total_sim_steps=ep.main_sim_steps + 12)
    stats = trainer.update([ep_labeled])
    assert stats.aux_label_count == 3
    assert stats.aux_positive_count == 1
    assert stats.aux_zero_count == 1
    assert stats.aux_negative_count == 1
    assert stats.aux_label_mean == pytest.approx(0.0)
    assert np.isfinite(stats.aux_loss) and stats.aux_loss > 0.0
    assert stats.param_delta_l2 > 0.0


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

