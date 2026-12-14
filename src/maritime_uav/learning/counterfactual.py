"""Training-time designated-message counterfactual branch evaluator (Eq. 3–6).

Stage-2 guarantees:
- Per-message intervention: each committed probe has a stable ``probe_id`` tied
  to its initiating decision ``origin_decision_index``, observer, target buoy,
  and pre-measurement candidate slot; when its summary first arrives at shore
  (even across intermediate hold events or round boundaries), we fork BEFORE
  that arrival event into paired ``z=1`` (available) and ``z=0`` (masked)
  branches targeting ONLY that single ``message_id``.
- Causal concealment before arrival: before ``SUMMARY_ARRIVAL`` of the target
  message, both branches have identical ``pending_summary_count``, state
  features, belief map, GRU hidden state, candidates, masks, and policy probs.
- Common-horizon completion check: both branches must reach true mission
  termination (not silent ``max_decisions`` truncation) for a label to be valid.
- Full traceability: saves per-branch delivery tables, first divergence point,
  ``G^1``, ``G^0``, and ``Y = G^1 - G^0`` (preserving positive, zero, and
  negative labels).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from maritime_uav.core.types import DeliveryLedgerEntry, ProbeSpec
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.features import (
    extract_candidate_features,
    extract_probe_target_features,
    extract_shore_state_features,
)
from maritime_uav.learning.network import SharedRecurrentActorCritic
from maritime_uav.physics.random import stable_key_generator


@dataclass(frozen=True, slots=True)
class ProbeDispatchRecord:
    """Lineage record linking one committed probe to its initiating decision."""

    probe_spec: ProbeSpec
    origin_decision_index: int
    origin_decision_time_s: float
    origin_action_index: int
    origin_candidate_id: str
    origin_candidate_category: str
    probe_target_feat: np.ndarray


@dataclass(frozen=True, slots=True)
class CounterfactualLabelRecord:
    """One paired designated-message counterfactual supervision sample ``Y = G^1 - G^0``."""

    origin_decision_index: int
    origin_decision_time_s: float
    action_index: int
    candidate_category: str
    probe_id: str
    observer_id: str
    target_buoy_id: str
    target_message_id: str
    summary_arrival_time_s: float
    probe_target_feat: np.ndarray
    return_available: float
    return_masked: float
    label_y: float
    avail_branch_steps: int
    masked_branch_steps: int
    total_extra_sim_steps: int
    completed_to_common_horizon: bool
    first_divergence_time_s: float | None
    first_divergence_decision_index: int | None
    avail_deliveries: tuple[DeliveryLedgerEntry, ...] = ()
    masked_deliveries: tuple[DeliveryLedgerEntry, ...] = ()
    selection_reason: str = "deterministic_order"


@dataclass(frozen=True, slots=True)
class RouteValueDecomposition:
    """Explicit Eq. (3)–(5) decomposition with per-branch delivery tables and target messages."""

    q_direct_avail: float
    q_direct_masked: float
    q_detour_avail: float
    q_detour_masked: float
    i_direct: float
    i_detour: float
    r_masked_diff: float
    delta_detour_net: float
    identity_residual: float
    direct_target_message_ids: tuple[str, ...]
    detour_target_message_ids: tuple[str, ...]
    direct_avail_deliveries: tuple[DeliveryLedgerEntry, ...]
    direct_masked_deliveries: tuple[DeliveryLedgerEntry, ...]
    detour_avail_deliveries: tuple[DeliveryLedgerEntry, ...]
    detour_masked_deliveries: tuple[DeliveryLedgerEntry, ...]


def _rollout_branch_paired(
    env_branch: EventDrivenMissionEnv,
    policy_snapshot: SharedRecurrentActorCritic,
    initial_hidden: torch.Tensor,
    *,
    world_seed: int,
    branch_tag: str,
    deterministic: bool = False,
) -> tuple[float, int, bool, list[tuple[int, float, str]]]:
    """Advance one cloned branch to termination with stable-key paired policy RNG."""

    total_return = 0.0
    sim_steps = 0
    hidden = initial_hidden.detach().clone()
    trace: list[tuple[int, float, str]] = []

    while not env_branch._terminated and not env_branch._truncated:
        view = env_branch.current_view()
        cands = env_branch.legal_candidates()
        if not cands:
            break
        state_np = extract_shore_state_features(view, env_branch.config, env_branch.mapper)
        cand_np, mask_np = extract_candidate_features(
            cands,
            max_candidates=env_branch.config.max_candidates,
            horizon_s=env_branch.config.horizon_end_s,
            config=env_branch.config,
        )
        rng = stable_key_generator(world_seed, "cf_policy", branch_tag, view.decision_index)
        u_sample = float(rng.random())
        action_idx, _lp, _val, hidden, _probs = policy_snapshot.act_single(
            state_np,
            cand_np,
            mask_np,
            hidden,
            deterministic=deterministic,
            uniform_sample=u_sample,
        )
        cid = cands[action_idx].candidate_id
        trace.append((view.decision_index, view.time_s, cid))
        tr = env_branch.step(cid)
        total_return += tr.reward
        sim_steps += 1
        if tr.terminated or tr.truncated:
            break

    reached_true_end = bool(env_branch._terminated and not env_branch._truncated)
    return (float(total_return), sim_steps, reached_true_end, trace)


def evaluate_designated_message_counterfactual(
    *,
    pre_arrival_env: EventDrivenMissionEnv,
    pre_arrival_hidden: torch.Tensor,
    step_candidate_id: str,
    prefix_reward_before_fork: float,
    dispatch: ProbeDispatchRecord,
    target_message_id: str,
    summary_arrival_time_s: float,
    policy_snapshot: SharedRecurrentActorCritic,
    world_seed: int,
    deterministic_policy: bool = False,
    selection_reason: str = "deterministic_order",
) -> CounterfactualLabelRecord:
    """Fork strictly BEFORE ``target_message_id`` enters shore scheduler and evaluate ``Y = G^1 - G^0``."""

    env_avail = pre_arrival_env.clone()
    env_masked = pre_arrival_env.clone()
    env_avail.set_blocked_summary_messages(set())
    env_masked.set_blocked_summary_messages({target_message_id})

    # Advance GRU hidden through the fork decision step (identical input before arrival!)
    fork_view = env_avail.current_view()
    s_fork = extract_shore_state_features(fork_view, env_avail.config, env_avail.mapper)
    with torch.no_grad():
        h_after_fork = policy_snapshot.encode_step(
            torch.as_tensor(s_fork, dtype=torch.float32).unsqueeze(0),
            pre_arrival_hidden.detach().clone(),
        )

    tr_avail = env_avail.step(step_candidate_id)
    tr_masked = env_masked.step(step_candidate_id)

    tag = f"msg:{target_message_id}"
    rem_avail, steps_avail, done_avail, trace_avail = _rollout_branch_paired(
        env_avail,
        policy_snapshot,
        h_after_fork,
        world_seed=world_seed,
        branch_tag=tag,
        deterministic=deterministic_policy,
    )
    rem_masked, steps_masked, done_masked, trace_masked = _rollout_branch_paired(
        env_masked,
        policy_snapshot,
        h_after_fork,
        world_seed=world_seed,
        branch_tag=tag,
        deterministic=deterministic_policy,
    )

    # First post-arrival divergence point (where shore beliefs/actions first differ)
    first_div_t: float | None = None
    first_div_idx: int | None = None
    for a_step, m_step in zip(trace_avail, trace_masked):
        if a_step != m_step:
            first_div_idx = a_step[0]
            first_div_t = a_step[1]
            break
    if first_div_t is None and len(trace_avail) != len(trace_masked):
        shorter = min(len(trace_avail), len(trace_masked))
        longer_trace = trace_avail if len(trace_avail) > len(trace_masked) else trace_masked
        first_div_idx = longer_trace[shorter][0]
        first_div_t = longer_trace[shorter][1]

    g_avail = float(prefix_reward_before_fork + tr_avail.reward + rem_avail)
    g_masked = float(prefix_reward_before_fork + tr_masked.reward + rem_masked)
    label_y = g_avail - g_masked
    both_done = bool(
        (tr_avail.terminated or done_avail)
        and not tr_avail.truncated
        and (tr_masked.terminated or done_masked)
        and not tr_masked.truncated
    )

    return CounterfactualLabelRecord(
        origin_decision_index=dispatch.origin_decision_index,
        origin_decision_time_s=dispatch.origin_decision_time_s,
        action_index=dispatch.origin_action_index,
        candidate_category=dispatch.origin_candidate_category,
        probe_id=dispatch.probe_spec.probe_id,
        observer_id=dispatch.probe_spec.observer_id,
        target_buoy_id=dispatch.probe_spec.probe_buoy_id,
        target_message_id=target_message_id,
        summary_arrival_time_s=summary_arrival_time_s,
        probe_target_feat=dispatch.probe_target_feat,
        return_available=g_avail,
        return_masked=g_masked,
        label_y=label_y,
        avail_branch_steps=steps_avail + 1,
        masked_branch_steps=steps_masked + 1,
        total_extra_sim_steps=steps_avail + steps_masked + 2,
        completed_to_common_horizon=both_done,
        first_divergence_time_s=first_div_t,
        first_divergence_decision_index=first_div_idx,
        avail_deliveries=env_avail.ledger_entries(),
        masked_deliveries=env_masked.ledger_entries(),
        selection_reason=selection_reason,
    )


def decompose_route_value_I_and_Delta(
    env_before_route: EventDrivenMissionEnv,
    *,
    direct_candidate_id: str,
    detour_candidate_id: str,
    policy_snapshot: SharedRecurrentActorCritic,
    hidden_before_route: torch.Tensor,
    world_seed: int,
    deterministic_policy: bool = True,
) -> RouteValueDecomposition:
    """Separately compute ``I(h, d)``, ``I(h, m)``, ``R(h)``, and ``Delta(h)`` with delivery tables."""

    def _eval_route(
        cand_id: str,
        route_tag: str,
    ) -> tuple[float, float, tuple[str, ...], tuple[DeliveryLedgerEntry, ...], tuple[DeliveryLedgerEntry, ...]]:
        # First dry-run z=1 to identify ALL messages actually originated by this initial route's probes
        probe_env = env_before_route.clone()
        view0 = probe_env.current_view()
        cand_obj = next(c for c in probe_env.legal_candidates() if c.candidate_id == cand_id)
        origin_probe_ids = {ps.probe_id for ps in cand_obj.probe_specs}

        s0 = extract_shore_state_features(view0, probe_env.config, probe_env.mapper)
        with torch.no_grad():
            h1 = policy_snapshot.encode_step(
                torch.as_tensor(s0, dtype=torch.float32).unsqueeze(0),
                hidden_before_route.detach().clone(),
            )
        tr_z1 = probe_env.step(cand_id)
        rem_z1, _s1, _d1, _t1 = _rollout_branch_paired(
            probe_env,
            policy_snapshot,
            h1,
            world_seed=world_seed,
            branch_tag=f"decomp_{route_tag}",
            deterministic=deterministic_policy,
        )
        q_avail = tr_z1.reward + rem_z1
        avail_deliv = probe_env.ledger_entries()

        # Identify the exact summary message IDs generated by this route's probe_id(s)
        target_msg_ids = tuple(
            sorted(
                s.message_id
                for s in probe_env.generated_summaries()
                if s.probe_id in origin_probe_ids
            )
        )

        # Now run paired z=0 branch masking strictly those designated route message(s)
        env_z0 = env_before_route.clone()
        env_z0.set_blocked_summary_messages(set(target_msg_ids))
        tr_z0 = env_z0.step(cand_id)
        rem_z0, _s0, _d0, _t0 = _rollout_branch_paired(
            env_z0,
            policy_snapshot,
            h1,
            world_seed=world_seed,
            branch_tag=f"decomp_{route_tag}",
            deterministic=deterministic_policy,
        )
        q_masked = tr_z0.reward + rem_z0
        masked_deliv = env_z0.ledger_entries()
        return (q_avail, q_masked, target_msg_ids, avail_deliv, masked_deliv)

    q_d1, q_d0, d_msgs, d_deliv1, d_deliv0 = _eval_route(direct_candidate_id, "direct")
    q_m1, q_m0, m_msgs, m_deliv1, m_deliv0 = _eval_route(detour_candidate_id, "detour")
    i_direct = q_d1 - q_d0
    i_detour = q_m1 - q_m0
    r_diff = q_m0 - q_d0
    delta = q_m1 - q_d1
    residual = delta - (r_diff + i_detour - i_direct)
    return RouteValueDecomposition(
        q_direct_avail=q_d1,
        q_direct_masked=q_d0,
        q_detour_avail=q_m1,
        q_detour_masked=q_m0,
        i_direct=i_direct,
        i_detour=i_detour,
        r_masked_diff=r_diff,
        delta_detour_net=delta,
        identity_residual=residual,
        direct_target_message_ids=d_msgs,
        detour_target_message_ids=m_msgs,
        direct_avail_deliveries=d_deliv1,
        direct_masked_deliveries=d_deliv0,
        detour_avail_deliveries=m_deliv1,
        detour_masked_deliveries=m_deliv0,
    )
