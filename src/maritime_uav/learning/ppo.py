"""Centralized recurrent PPO trainer with cross-event designated-message counterfactual supervision.

Stage-2 guarantees:
- Cross-event, multi-UAV probe lineage: tracks every actually executed probe
  across arbitrary intermediate events/rounds until its summary first arrives at
  shore, then forks BEFORE arrival into paired ``z=1`` / ``z=0`` branches for
  that single designated message (never binding to the next action or arriving
  order; never summing single-message effects).
- Deterministic budget selection: if ``max_branches_per_episode`` limits
  counterfactual count, selects targets strictly by pre-specified outcome-blind
  order ``(origin_decision_index, observer_id, probe_id)`` and records reason.
- Exact main-trajectory isolation: main rollout policy sampling uses an isolated
  stable-key RNG stream so toggling counterfactual branch collection leaves the
  main trajectory bit-identical.
- Proper truncation vs termination: non-terminal ``max_decisions`` truncation
  bootstraps GAE with ``V(h_T)`` of the post-truncation state, marks episodes
  as truncated (not complete mission returns), and excludes incomplete
  counterfactual pairs from supervision.
- Full timing & compute accounting: separates main steps, branch steps, total
  sim steps, rollout time (with branches), update time, total time, and full
  online decision latency P95 (including candidate screening).
"""

from __future__ import annotations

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
    ProbeDispatchRecord,
    evaluate_designated_message_counterfactual,
)
from maritime_uav.learning.features import (
    PROBE_TARGET_FEATURE_DIM,
    candidate_feature_dim,
    extract_candidate_features,
    extract_probe_target_features,
    extract_shore_state_features,
    shore_state_feature_dim,
)
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic
from maritime_uav.physics.random import stable_key_generator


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
    decision_latency_ms: float  # Includes candidate screening + feature extraction + policy forward


@dataclass(frozen=True, slots=True)
class EpisodeRollout:
    world_seed: int
    steps: tuple[StepRecord, ...]
    total_reward: float
    recomputed_ledger_reward: float
    ledger_reconciled: bool
    terminated: bool
    truncated: bool
    bootstrap_value: float
    counterfactual_labels: tuple[CounterfactualLabelRecord, ...]
    excluded_truncated_cf_count: int
    main_sim_steps: int
    extra_branch_sim_steps: int
    total_sim_steps: int
    rollout_elapsed_s: float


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
    excluded_truncated_cf_count: int
    truncated_episode_count: int
    main_sim_steps: int
    extra_branch_sim_steps: int
    total_sim_steps: int
    rollout_elapsed_s: float
    train_elapsed_s: float
    total_elapsed_s: float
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
        self.torch_seed = int(torch_seed)
        torch.manual_seed(self.torch_seed)
        np.random.seed(self.torch_seed & 0xFFFFFFFF)

        net_cfg = NetworkConfig(
            state_dim=shore_state_feature_dim(mission_config),
            candidate_dim=candidate_feature_dim(mission_config),
            hidden_dim=ppo_config.hidden_dim,
            candidate_embed_dim=ppo_config.candidate_embed_dim,
            probe_target_dim=PROBE_TARGET_FEATURE_DIM,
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
        policy_rng_seed: int | None = None,
    ) -> EpisodeRollout:
        """Roll out one full two-round episode with isolated main policy RNG and cross-event probe tracking."""

        t_rollout_start = time.perf_counter()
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
        # Cross-event lineage registry: probe_id -> ProbeDispatchRecord (only for ACTUALLY committed probes)
        active_probes: dict[str, ProbeDispatchRecord] = {}
        evaluated_msg_ids: set[str] = set()
        cf_labels: list[CounterfactualLabelRecord] = []
        excluded_trunc_cf = 0
        branches_used = 0
        extra_branch_steps = 0
        cumulative_reward = 0.0

        p_seed = self.torch_seed if policy_rng_seed is None else int(policy_rng_seed)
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
                config=self.mission_config,
            )
            h_in_np = hidden.squeeze(0).detach().cpu().numpy().copy()
            # Isolated main-trajectory sampling RNG so branch collection NEVER perturbs main rollout!
            main_rng = stable_key_generator(world_seed, "main_policy", p_seed, view.decision_index)
            u_main = float(main_rng.random())
            action_idx, log_prob, val_pred, next_hidden, _probs = self.network.act_single(
                state_np,
                cand_np,
                mask_np,
                hidden,
                deterministic=deterministic,
                uniform_sample=u_main,
            )
            dec_ms = stats.screening_time_ms + (time.perf_counter() - t0) * 1000.0
            chosen_cand = cands[action_idx]

            # Save pre-step snapshot whenever counterfactual evaluation may need to fork before a summary arrives
            pre_step_env = env.clone() if (do_cf and policy_snap is not None) else None
            pre_step_hidden = hidden.detach().clone() if pre_step_env is not None else None
            prefix_reward_before_step = cumulative_reward

            tr = env.step(chosen_cand.candidate_id)

            # Register ONLY probes that were ACTUALLY executed by shore_command (never unexecuted late fallbacks)
            if chosen_cand.probe_specs:
                applied_map = dict(tr.command_record.applied_on_time)
                exec_kind_map = dict(tr.command_record.executed_action_kinds)
                for pspec in chosen_cand.probe_specs:
                    if applied_map.get(pspec.observer_id, False) and exec_kind_map.get(
                        pspec.observer_id
                    ) in ("direct_with_probe", "dedicated_probe"):
                        active_probes[pspec.probe_id] = ProbeDispatchRecord(
                            probe_spec=pspec,
                            origin_decision_index=view.decision_index,
                            origin_decision_time_s=view.time_s,
                            origin_action_index=action_idx,
                            origin_candidate_id=chosen_cand.candidate_id,
                            origin_candidate_category=chosen_cand.category,
                            probe_target_feat=extract_probe_target_features(pspec, self.mission_config),
                        )

            # Check whether any tracked probe summary FIRST arrived at shore during this step
            if (
                do_cf
                and policy_snap is not None
                and pre_step_env is not None
                and pre_step_hidden is not None
                and tr.new_arrived_summaries
            ):
                # Deterministic outcome-blind selection order: (origin_decision_index, observer_id, probe_id, message_id)
                eligible = []
                for summary in tr.new_arrived_summaries:
                    if (
                        summary.probe_id is not None
                        and summary.probe_id in active_probes
                        and summary.message_id not in evaluated_msg_ids
                    ):
                        disp = active_probes[summary.probe_id]
                        eligible.append((disp.origin_decision_index, disp.probe_spec.observer_id, summary.probe_id, summary.message_id, disp, summary))
                eligible.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

                for _od, _obs, _pid, mid, disp, summary in eligible:
                    if branches_used >= self.ppo_config.max_branches_per_episode:
                        break
                    evaluated_msg_ids.add(mid)
                    cf_rec = evaluate_designated_message_counterfactual(
                        pre_arrival_env=pre_step_env,
                        pre_arrival_hidden=pre_step_hidden,
                        step_candidate_id=chosen_cand.candidate_id,
                        prefix_reward_before_fork=prefix_reward_before_step,
                        dispatch=disp,
                        target_message_id=mid,
                        summary_arrival_time_s=summary.shore_arrival_time_s,
                        policy_snapshot=policy_snap,
                        world_seed=world_seed,
                        deterministic_policy=deterministic,
                        selection_reason=f"outcome_blind_order:slot_{branches_used}_of_{self.ppo_config.max_branches_per_episode}",
                    )
                    extra_branch_steps += cf_rec.total_extra_sim_steps
                    branches_used += 1
                    if cf_rec.completed_to_common_horizon:
                        cf_labels.append(cf_rec)
                    else:
                        excluded_trunc_cf += 1

            cumulative_reward += tr.reward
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

        # Bootstrap V(h_T) strictly when truncated without true termination!
        bootstrap_val = 0.0
        if env._truncated and not env._terminated:
            final_s = extract_shore_state_features(view, self.mission_config, env.mapper)
            with torch.no_grad():
                v_boot, _ = self.network.estimate_value(
                    torch.as_tensor(final_s, dtype=torch.float32).unsqueeze(0),
                    hidden,
                )
                bootstrap_val = float(v_boot.squeeze(0).item())

        rollout_elapsed = time.perf_counter() - t_rollout_start
        return EpisodeRollout(
            world_seed=world_seed,
            steps=tuple(steps),
            total_reward=float(cumulative_reward),
            recomputed_ledger_reward=env.recompute_total_reward(),
            ledger_reconciled=env.ledger_reconciled(),
            terminated=bool(env._terminated),
            truncated=bool(env._truncated),
            bootstrap_value=bootstrap_val,
            counterfactual_labels=tuple(cf_labels),
            excluded_truncated_cf_count=excluded_trunc_cf,
            main_sim_steps=len(steps),
            extra_branch_sim_steps=extra_branch_steps,
            total_sim_steps=len(steps) + extra_branch_steps,
            rollout_elapsed_s=rollout_elapsed,
        )

    def update(self, rollouts: Sequence[EpisodeRollout]) -> UpdateStats:
        """Perform recurrent PPO update strictly on main trajectories plus stop-grad aux MSE."""

        t0 = time.perf_counter()
        cfg = self.ppo_config
        self.network.train()

        ep_advantages: list[np.ndarray] = []
        ep_returns: list[np.ndarray] = []
        all_advs: list[float] = []
        all_latencies: list[float] = []
        all_labels: list[float] = []
        main_steps = 0
        extra_steps = 0
        rollout_time_total = 0.0
        excluded_cf_total = 0
        truncated_ep_count = 0

        for ep in rollouts:
            main_steps += ep.main_sim_steps
            extra_steps += ep.extra_branch_sim_steps
            rollout_time_total += ep.rollout_elapsed_s
            excluded_cf_total += ep.excluded_truncated_cf_count
            if ep.truncated and not ep.terminated:
                truncated_ep_count += 1
            for s in ep.steps:
                all_latencies.append(s.decision_latency_ms)
            for cf in ep.counterfactual_labels:
                if cf.completed_to_common_horizon:
                    all_labels.append(cf.label_y)

            n = len(ep.steps)
            adv = np.zeros(n, dtype=np.float32)
            ret = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in range(n - 1, -1, -1):
                st = ep.steps[t]
                if st.terminated:
                    next_val = 0.0
                    non_term = 0.0
                elif t == n - 1:
                    # Non-terminal truncation: bootstrap with V(h_T) instead of 0.0!
                    next_val = ep.bootstrap_value if st.truncated else 0.0
                    non_term = 1.0 if st.truncated else 0.0
                else:
                    next_val = ep.steps[t + 1].value_pred
                    non_term = 1.0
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
                cf_by_origin: dict[int, list[CounterfactualLabelRecord]] = {}
                for cf in ep.counterfactual_labels:
                    if cf.completed_to_common_horizon:
                        cf_by_origin.setdefault(cf.origin_decision_index, []).append(cf)

                n = len(ep.steps)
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
                        value_losses.append(
                            0.5 * (val.squeeze(0) - torch.tensor(float(ret[idx]), dtype=torch.float32)) ** 2
                        )
                        entropies.append(dist.entropy())

                        if cfg.use_aux_head and st.decision_index in cf_by_origin:
                            for cf in cf_by_origin[st.decision_index]:
                                p_feat_t = torch.as_tensor(cf.probe_target_feat, dtype=torch.float32).unsqueeze(0)
                                pred_y = self.network.predict_aux_value(
                                    h, cand_embed, act_t.unsqueeze(0), probe_target_feat=p_feat_t
                                ).squeeze(0)
                                target_y = torch.tensor(
                                    cf.label_y / max(1.0, cfg.reward_scale),
                                    dtype=torch.float32,
                                ).detach()
                                aux_losses.append((pred_y - target_y) ** 2)

            p_loss = torch.stack(policy_losses).mean() if policy_losses else torch.tensor(0.0)
            v_loss = torch.stack(value_losses).mean() if value_losses else torch.tensor(0.0)
            ent = torch.stack(entropies).mean() if entropies else torch.tensor(0.0)
            a_loss = torch.stack(aux_losses).mean() if (cfg.use_aux_head and aux_losses) else torch.tensor(0.0)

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
        train_elapsed = time.perf_counter() - t0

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
            excluded_truncated_cf_count=excluded_cf_total,
            truncated_episode_count=truncated_ep_count,
            main_sim_steps=main_steps,
            extra_branch_sim_steps=extra_steps,
            total_sim_steps=main_steps + extra_steps,
            rollout_elapsed_s=rollout_time_total,
            train_elapsed_s=train_elapsed,
            total_elapsed_s=rollout_time_total + train_elapsed,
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
        stats = env.screening_stats()
        t0 = time.perf_counter()
        s_np = extract_shore_state_features(view, mission_config, env.mapper)
        c_np, m_np = extract_candidate_features(
            cands,
            max_candidates=mission_config.max_candidates,
            horizon_s=mission_config.horizon_end_s,
            config=mission_config,
        )
        act_idx, _lp, _v, hidden, _probs = inf_net.act_single(
            s_np, c_np, m_np, hidden, deterministic=deterministic
        )
        latencies_ms.append(stats.screening_time_ms + (time.perf_counter() - t0) * 1000.0)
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
        "terminated": bool(env._terminated),
        "truncated": bool(env._truncated),
        "aux_head_present": inf_net.aux_head is not None,
        "decision_latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "chosen_candidate_ids": chosen_ids,
    }
