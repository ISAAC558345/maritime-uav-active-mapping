"""Centralized recurrent PPO trainer with optional counterfactual auxiliary supervision.

Guarantees:
- Standard recurrent PPO (``use_aux_head=False``) and auxiliary-head PPO
  (``use_aux_head=True``) share the exact same environment, candidate screening,
  feature extractor, GRU backbone, masked policy head, and rollout loop.
- Without the auxiliary head, zero counterfactual branches are spawned.
- Only real main-trajectory transitions enter the PPO policy/value loss;
  counterfactual branches supply strictly stop-gradient labels ``Y = G^1 - G^0``
  for ``lambda * MSE(f(u_k, a), sg(Y))``.
- Preserves GRU hidden states continuously across chunks and across rounds.
- Records actual policy-sampled actions/log-probs separately from onboard
  late-command fallback execution.
- Supports checkpoint save/load and aux-stripped pure inference with identical
  policy outputs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.distributions import Categorical

from maritime_uav.core.types import CandidateScreeningStats, CommandRecord
from maritime_uav.env.config import EventMissionConfig
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.counterfactual import (
    CounterfactualLabelRecord,
    evaluate_counterfactual_for_probe,
)
from maritime_uav.learning.features import (
    CANDIDATE_FEATURE_DIM,
    extract_candidate_features,
    extract_shore_state_features,
    shore_state_feature_dim,
)
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic


@dataclass(frozen=True, slots=True)
class PPOConfig:
    hidden_dim: int = 64
    candidate_embed_dim: int = 32
    use_aux_head: bool = False
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    aux_loss_coef: float = 0.25
    learning_rate: float = 1e-3
    max_grad_norm: float = 1.0
    ppo_epochs: int = 2
    chunk_length: int = 16
    max_branches_per_episode: int = 2
    reward_scale: float = 100.0


def load_ppo_config(path: str | Path, *, use_aux_head_override: bool | None = None) -> PPOConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    net = raw.get("network", {})
    ppo = raw.get("ppo", {})
    cf = raw.get("counterfactual", {})
    use_aux = bool(net.get("use_aux_head", False)) if use_aux_head_override is None else bool(use_aux_head_override)
    return PPOConfig(
        hidden_dim=int(net.get("hidden_dim", 64)),
        candidate_embed_dim=int(net.get("candidate_embed_dim", 32)),
        use_aux_head=use_aux,
        gamma=float(ppo.get("gamma", 1.0)),
        gae_lambda=float(ppo.get("gae_lambda", 0.95)),
        clip_epsilon=float(ppo.get("clip_epsilon", 0.2)),
        value_loss_coef=float(ppo.get("value_loss_coef", 0.5)),
        entropy_coef=float(ppo.get("entropy_coef", 0.01)),
        aux_loss_coef=float(ppo.get("aux_loss_coef", 0.25)) if use_aux else 0.0,
        learning_rate=float(ppo.get("learning_rate", 1e-3)),
        max_grad_norm=float(ppo.get("max_grad_norm", 1.0)),
        ppo_epochs=int(ppo.get("ppo_epochs", 2)),
        chunk_length=int(ppo.get("chunk_length", 16)),
        max_branches_per_episode=int(cf.get("max_branches_per_episode", 2)),
        reward_scale=float(cf.get("reward_scale", 100.0)),
    )


@dataclass(frozen=True, slots=True)
class StepRecord:
    decision_index: int
    decision_time_s: float
    state_feat: np.ndarray
    cand_feats: np.ndarray
    cand_mask: np.ndarray
    candidate_ids: tuple[str, ...]
    hidden_in: np.ndarray
    sampled_action_idx: int
    sampled_candidate_id: str
    old_log_prob: float
    value_pred: float
    reward: float
    terminated: bool
    truncated: bool
    command_record: CommandRecord
    screening_stats: CandidateScreeningStats
    decision_latency_ms: float


@dataclass(frozen=True, slots=True)
class EpisodeRollout:
    world_seed: int
    steps: tuple[StepRecord, ...]
    total_reward: float
    recomputed_ledger_reward: float
    ledger_reconciled: bool
    counterfactual_labels: tuple[CounterfactualLabelRecord, ...]
    main_sim_steps: int
    extra_branch_sim_steps: int
    total_sim_steps: int


@dataclass(frozen=True, slots=True)
class UpdateStats:
    total_loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    aux_loss: float
    first_epoch_ratio_min: float
    first_epoch_ratio_max: float
    first_epoch_ratio_mean: float
    param_delta_l2: float
    grad_norm: float
    aux_label_count: int
    aux_positive_count: int
    aux_zero_count: int
    aux_negative_count: int
    aux_label_mean: float
    main_sim_steps: int
    extra_branch_sim_steps: int
    total_sim_steps: int
    train_elapsed_s: float
    decision_latency_p95_ms: float


class RecurrentPPOTrainer:
    """Centralized recurrent PPO trainer supporting both plain and aux-head modes."""

    def __init__(
        self,
        mission_config: EventMissionConfig,
        ppo_config: PPOConfig,
        *,
        torch_seed: int = 0,
    ) -> None:
        self.mission_config = mission_config
        self.ppo_config = ppo_config
        torch.manual_seed(int(torch_seed))
        np.random.seed(int(torch_seed) & 0xFFFFFFFF)

        net_cfg = NetworkConfig(
            state_dim=shore_state_feature_dim(mission_config),
            candidate_dim=CANDIDATE_FEATURE_DIM,
            hidden_dim=ppo_config.hidden_dim,
            candidate_embed_dim=ppo_config.candidate_embed_dim,
            use_aux_head=ppo_config.use_aux_head,
        )
        self.network = SharedRecurrentActorCritic(net_cfg)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=ppo_config.learning_rate)

    def collect_episode(
        self,
        world_seed: int,
        *,
        deterministic: bool = False,
        collect_counterfactuals: bool | None = None,
    ) -> EpisodeRollout:
        """Roll out one full two-round episode on the canonical event-driven environment."""

        env = EventDrivenMissionEnv(self.mission_config)
        view = env.reset(seed=world_seed)
        hidden = self.network.init_hidden(batch_size=1)

        do_cf = (
            self.ppo_config.use_aux_head
            if collect_counterfactuals is None
            else bool(collect_counterfactuals and self.ppo_config.use_aux_head)
        )
        policy_snap = self.network.clone_frozen_snapshot() if do_cf else None

        steps: list[StepRecord] = []
        cf_labels: list[CounterfactualLabelRecord] = []
        branches_used = 0
        extra_branch_steps = 0

        self.network.eval()
        while not env._terminated and not env._truncated:
            cands = env.legal_candidates()
            if not cands:
                break
            stats = env.screening_stats()
            t0 = time.perf_counter()
            state_np = extract_shore_state_features(view, self.mission_config, env.mapper)
            cand_np, mask_np = extract_candidate_features(
                cands,
                max_candidates=self.mission_config.max_candidates,
                horizon_s=self.mission_config.horizon_end_s,
            )
            h_in_np = hidden.squeeze(0).detach().cpu().numpy().copy()
            action_idx, log_prob, val_pred, next_hidden, _probs = self.network.act_single(
                state_np,
                cand_np,
                mask_np,
                hidden,
                deterministic=deterministic,
            )
            dec_ms = (time.perf_counter() - t0) * 1000.0
            chosen_cand = cands[action_idx]

            # Snapshot BEFORE stepping if this is a probe action eligible for counterfactual labeling
            env_before_step = (
                env.clone()
                if (
                    do_cf
                    and policy_snap is not None
                    and chosen_cand.probe_message_key is not None
                    and branches_used < self.ppo_config.max_branches_per_episode
                )
                else None
            )
            existing_msg_ids = (
                set(env.next_summary_arrival_message_ids())
                | {s.message_id for s in view.arrived_summaries}
                if env_before_step is not None
                else set()
            )

            tr = env.step(chosen_cand.candidate_id)

            # Evaluate paired (z=1 vs z=0) counterfactual continuation without polluting main env
            if env_before_step is not None and policy_snap is not None:
                after_msg_ids = (
                    set(env.next_summary_arrival_message_ids())
                    | {s.message_id for s in tr.view.arrived_summaries}
                )
                new_msg_ids = tuple(sorted(after_msg_ids - existing_msg_ids))
                if new_msg_ids:
                    # Clone right after the probe step when messages are still pending, OR from before-step
                    # if summary arrived instantaneously (uplink_delay == 0) so z=0 truly masks it!
                    if any(mid in {s.message_id for s in tr.new_arrived_summaries} for mid in new_msg_ids):
                        # Re-apply the exact probe action on both z=1 and z=0 clones so masking applies
                        # before the target message ever enters the shore scheduler.
                        cf_env_z1 = env_before_step.clone()
                        cf_env_z0 = env_before_step.clone()
                        cf_env_z1.set_blocked_summary_messages(set())
                        cf_env_z0.set_blocked_summary_messages(set(new_msg_ids))
                        tr_z1 = cf_env_z1.step(chosen_cand.candidate_id)
                        tr_z0 = cf_env_z0.step(chosen_cand.candidate_id)
                        from maritime_uav.learning.counterfactual import _rollout_continuation_paired

                        rem1, s1 = _rollout_continuation_paired(
                            cf_env_z1,
                            policy_snap,
                            next_hidden,
                            world_seed=world_seed,
                            branch_tag=f"step{len(steps)}",
                            deterministic=deterministic,
                        )
                        rem0, s0 = _rollout_continuation_paired(
                            cf_env_z0,
                            policy_snap,
                            next_hidden,
                            world_seed=world_seed,
                            branch_tag=f"step{len(steps)}",
                            deterministic=deterministic,
                        )
                        g1 = tr_z1.reward + rem1
                        g0 = tr_z0.reward + rem0
                        cf_rec = CounterfactualLabelRecord(
                            step_index=len(steps),
                            decision_time_s=view.time_s,
                            action_index=action_idx,
                            candidate_category=chosen_cand.category,
                            target_message_ids=new_msg_ids,
                            return_available=g1,
                            return_masked=g0,
                            label_y=g1 - g0,
                            avail_branch_steps=s1 + 1,
                            masked_branch_steps=s0 + 1,
                            total_extra_sim_steps=s1 + s0 + 2,
                        )
                    else:
                        cf_rec = evaluate_counterfactual_for_probe(
                            env.clone(),
                            step_index=len(steps),
                            decision_time_s=view.time_s,
                            action_index=action_idx,
                            candidate_category=chosen_cand.category,
                            target_message_ids=new_msg_ids,
                            policy_snapshot=policy_snap,
                            post_step_hidden=next_hidden,
                            world_seed=world_seed,
                            deterministic_policy=deterministic,
                        )
                    cf_labels.append(cf_rec)
                    extra_branch_steps += cf_rec.total_extra_sim_steps
                    branches_used += 1

            steps.append(
                StepRecord(
                    decision_index=view.decision_index,
                    decision_time_s=view.time_s,
                    state_feat=state_np,
                    cand_feats=cand_np,
                    cand_mask=mask_np,
                    candidate_ids=tuple(c.candidate_id for c in cands),
                    hidden_in=h_in_np,
                    sampled_action_idx=action_idx,
                    sampled_candidate_id=chosen_cand.candidate_id,
                    old_log_prob=log_prob,
                    value_pred=val_pred,
                    reward=tr.reward,
                    terminated=tr.terminated,
                    truncated=tr.truncated,
                    command_record=tr.command_record,
                    screening_stats=stats,
                    decision_latency_ms=dec_ms,
                )
            )
            hidden = next_hidden
            view = tr.view
            if tr.terminated or tr.truncated:
                break

        total_reward = sum(s.reward for s in steps)
        return EpisodeRollout(
            world_seed=world_seed,
            steps=tuple(steps),
            total_reward=float(total_reward),
            recomputed_ledger_reward=env.recompute_total_reward(),
            ledger_reconciled=env.ledger_reconciled(),
            counterfactual_labels=tuple(cf_labels),
            main_sim_steps=len(steps),
            extra_branch_sim_steps=extra_branch_steps,
            total_sim_steps=len(steps) + extra_branch_steps,
        )

    def update(self, rollouts: Sequence[EpisodeRollout]) -> UpdateStats:
        """Perform recurrent PPO update strictly on main trajectories plus stop-grad aux MSE."""

        t0 = time.perf_counter()
        cfg = self.ppo_config
        self.network.train()

        # Precompute GAE advantages and returns per episode (gamma = 1.0 undiscounted)
        ep_advantages: list[np.ndarray] = []
        ep_returns: list[np.ndarray] = []
        all_advs: list[float] = []
        all_latencies: list[float] = []
        all_labels: list[float] = []
        main_steps = 0
        extra_steps = 0

        for ep in rollouts:
            main_steps += ep.main_sim_steps
            extra_steps += ep.extra_branch_sim_steps
            for s in ep.steps:
                all_latencies.append(s.decision_latency_ms)
            for cf in ep.counterfactual_labels:
                all_labels.append(cf.label_y)

            n = len(ep.steps)
            adv = np.zeros(n, dtype=np.float32)
            ret = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in range(n - 1, -1, -1):
                st = ep.steps[t]
                next_val = 0.0 if (t == n - 1 or st.terminated) else ep.steps[t + 1].value_pred
                non_term = 0.0 if st.terminated else 1.0
                scaled_r = st.reward / max(1.0, cfg.reward_scale)
                delta = scaled_r + cfg.gamma * next_val * non_term - st.value_pred
                gae = delta + cfg.gamma * cfg.gae_lambda * non_term * gae
                adv[t] = gae
                ret[t] = gae + st.value_pred
            ep_advantages.append(adv)
            ep_returns.append(ret)
            all_advs.extend(adv.tolist())

        adv_arr = np.asarray(all_advs, dtype=np.float32)
        adv_mean = float(adv_arr.mean()) if adv_arr.size else 0.0
        adv_std = float(adv_arr.std()) + 1e-8 if adv_arr.size else 1.0

        before_params = torch.cat([p.detach().clone().reshape(-1) for p in self.network.parameters()])

        first_ratios: list[float] = []
        last_total_loss = 0.0
        last_policy_loss = 0.0
        last_value_loss = 0.0
        last_entropy = 0.0
        last_aux_loss = 0.0
        last_grad_norm = 0.0

        for epoch in range(cfg.ppo_epochs):
            self.optimizer.zero_grad()
            policy_losses: list[torch.Tensor] = []
            value_losses: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            aux_losses: list[torch.Tensor] = []

            for ep, adv, ret in zip(rollouts, ep_advantages, ep_returns, strict=True):
                if not ep.steps:
                    continue
                cf_by_step = {cf.step_index: cf for cf in ep.counterfactual_labels}
                n = len(ep.steps)
                # Process episode sequentially in chunks while preserving true recurrent hidden state
                for chunk_start in range(0, n, cfg.chunk_length):
                    chunk_end = min(n, chunk_start + cfg.chunk_length)
                    h = torch.as_tensor(ep.steps[chunk_start].hidden_in, dtype=torch.float32).unsqueeze(0)
                    for idx in range(chunk_start, chunk_end):
                        st = ep.steps[idx]
                        s_t = torch.as_tensor(st.state_feat, dtype=torch.float32).unsqueeze(0)
                        c_t = torch.as_tensor(st.cand_feats, dtype=torch.float32).unsqueeze(0)
                        m_t = torch.as_tensor(st.cand_mask, dtype=torch.bool).unsqueeze(0)

                        logits, val, h, cand_embed = self.network.forward_step(s_t, c_t, m_t, h)
                        dist = Categorical(logits=logits.squeeze(0))
                        act_t = torch.tensor(st.sampled_action_idx, dtype=torch.long)
                        new_lp = dist.log_prob(act_t)
                        old_lp = torch.tensor(st.old_log_prob, dtype=torch.float32)
                        ratio = torch.exp(new_lp - old_lp)
                        if epoch == 0:
                            first_ratios.append(float(ratio.detach().item()))

                        norm_adv = torch.tensor((float(adv[idx]) - adv_mean) / adv_std, dtype=torch.float32)
                        surr1 = ratio * norm_adv
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * norm_adv
                        policy_losses.append(-torch.min(surr1, surr2))
                        value_losses.append(0.5 * (val.squeeze(0) - torch.tensor(float(ret[idx]), dtype=torch.float32)) ** 2)
                        entropies.append(dist.entropy())

                        if cfg.use_aux_head and idx in cf_by_step:
                            pred_y = self.network.predict_aux_value(h, cand_embed, act_t.unsqueeze(0)).squeeze(0)
                            # Stop-gradient counterfactual target Y = (G^1 - G^0) / reward_scale
                            target_y = torch.tensor(
                                cf_by_step[idx].label_y / max(1.0, cfg.reward_scale),
                                dtype=torch.float32,
                            ).detach()
                            aux_losses.append((pred_y - target_y) ** 2)

            p_loss = torch.stack(policy_losses).mean() if policy_losses else torch.tensor(0.0)
            v_loss = torch.stack(value_losses).mean() if value_losses else torch.tensor(0.0)
            ent = torch.stack(entropies).mean() if entropies else torch.tensor(0.0)
            if cfg.use_aux_head and aux_losses:
                a_loss = torch.stack(aux_losses).mean()
            else:
                a_loss = torch.tensor(0.0)

            loss = (
                p_loss
                + cfg.value_loss_coef * v_loss
                - cfg.entropy_coef * ent
                + (cfg.aux_loss_coef * a_loss if cfg.use_aux_head else 0.0)
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite PPO loss encountered: {loss.item()}")
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm).item())
            self.optimizer.step()

            last_total_loss = float(loss.detach().item())
            last_policy_loss = float(p_loss.detach().item())
            last_value_loss = float(v_loss.detach().item())
            last_entropy = float(ent.detach().item())
            last_aux_loss = float(a_loss.detach().item())
            last_grad_norm = grad_norm

        after_params = torch.cat([p.detach().clone().reshape(-1) for p in self.network.parameters()])
        param_delta = float(torch.norm(after_params - before_params, p=2).item())
        elapsed_s = time.perf_counter() - t0

        p95_ms = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0
        pos_c = sum(1 for y in all_labels if y > 1e-12)
        neg_c = sum(1 for y in all_labels if y < -1e-12)
        zero_c = len(all_labels) - pos_c - neg_c
        mean_y = float(np.mean(all_labels)) if all_labels else 0.0

        return UpdateStats(
            total_loss=last_total_loss,
            policy_loss=last_policy_loss,
            value_loss=last_value_loss,
            entropy=last_entropy,
            aux_loss=last_aux_loss,
            first_epoch_ratio_min=min(first_ratios) if first_ratios else 1.0,
            first_epoch_ratio_max=max(first_ratios) if first_ratios else 1.0,
            first_epoch_ratio_mean=float(np.mean(first_ratios)) if first_ratios else 1.0,
            param_delta_l2=param_delta,
            grad_norm=last_grad_norm,
            aux_label_count=len(all_labels),
            aux_positive_count=pos_c,
            aux_zero_count=zero_c,
            aux_negative_count=neg_c,
            aux_label_mean=mean_y,
            main_sim_steps=main_steps,
            extra_branch_sim_steps=extra_steps,
            total_sim_steps=main_steps + extra_steps,
            train_elapsed_s=elapsed_s,
            decision_latency_p95_ms=p95_ms,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "network_config": asdict(self.network.config),
            "ppo_config": asdict(self.ppo_config),
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(payload, target)

    @classmethod
    def load_inference_network(
        cls,
        path: str | Path,
        *,
        strip_aux_head: bool = True,
    ) -> SharedRecurrentActorCritic:
        payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=False)
        net_cfg = NetworkConfig(**payload["network_config"])
        net = SharedRecurrentActorCritic(net_cfg)
        net.load_state_dict(payload["model_state_dict"], strict=True)
        net.eval()
        return net.strip_aux_head() if strip_aux_head else net


@torch.no_grad()
def run_pure_inference(
    mission_config: EventMissionConfig,
    network: SharedRecurrentActorCritic,
    *,
    world_seed: int,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Run aux-free, branch-free online inference on one seeded episode."""

    inf_net = network.strip_aux_head() if network.aux_head is not None else network
    inf_net.eval()
    env = EventDrivenMissionEnv(mission_config)
    view = env.reset(seed=world_seed)
    hidden = inf_net.init_hidden(batch_size=1)

    total_reward = 0.0
    latencies_ms: list[float] = []
    chosen_ids: list[str] = []
    while not env._terminated and not env._truncated:
        cands = env.legal_candidates()
        if not cands:
            break
        t0 = time.perf_counter()
        s_np = extract_shore_state_features(view, mission_config, env.mapper)
        c_np, m_np = extract_candidate_features(
            cands,
            max_candidates=mission_config.max_candidates,
            horizon_s=mission_config.horizon_end_s,
        )
        act_idx, _lp, _v, hidden, _probs = inf_net.act_single(
            s_np, c_np, m_np, hidden, deterministic=deterministic
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        cid = cands[act_idx].candidate_id
        chosen_ids.append(cid)
        tr = env.step(cid)
        total_reward += tr.reward
        view = tr.view
        if tr.terminated or tr.truncated:
            break

    return {
        "world_seed": world_seed,
        "decisions": len(chosen_ids),
        "total_reward": float(total_reward),
        "recomputed_ledger_reward": env.recompute_total_reward(),
        "ledger_reconciled": env.ledger_reconciled(),
        "aux_head_present": inf_net.aux_head is not None,
        "decision_latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "chosen_candidate_ids": chosen_ids,
    }
