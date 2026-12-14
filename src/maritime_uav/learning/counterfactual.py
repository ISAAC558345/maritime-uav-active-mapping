"""Training-time paired counterfactual observation-value branch evaluator.

Implements Equations (3)–(5) and Section 3.3 of the manuscript:
- ``I(h, a) = Q(h, a, 1) - Q(h, a, 0)``: same-route observation use value.
- ``Delta(h) = Q(h, m, 1) - Q(h, d, 1)``: net detour advantage over direct.
- ``R(h) = Q(h, m, 0) - Q(h, d, 0)``: masked-route baseline difference.
- Identity: ``Delta(h) = R(h) + I(h, m) - I(h, d)``.

Paired counterfactual branches copy the simulator state BEFORE the target
message first enters the shore scheduler, keep identical measurement prefixes,
physical costs, paired exogenous processes, and a frozen policy snapshot,
recompute affected belief/history/candidates/masks/hidden states independently,
pair policy sampling RNG via stable ``(world_seed, decision_idx)`` keys so
branches never contaminate the main trajectory, and preserve positive, zero,
and negative labels ``Y = G^1 - G^0`` without filtering out zero or failed pilots.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.features import (
    extract_candidate_features,
    extract_shore_state_features,
)
from maritime_uav.learning.network import SharedRecurrentActorCritic
from maritime_uav.physics.random import stable_key_generator


@dataclass(frozen=True, slots=True)
class CounterfactualLabelRecord:
    """One paired counterfactual supervision sample ``Y = G^1 - G^0``."""

    step_index: int
    decision_time_s: float
    action_index: int
    candidate_category: str
    target_message_ids: tuple[str, ...]
    return_available: float
    return_masked: float
    label_y: float
    avail_branch_steps: int
    masked_branch_steps: int
    total_extra_sim_steps: int


@dataclass(frozen=True, slots=True)
class RouteValueDecomposition:
    """Explicit decomposition of Eq. (3)–(5): ``Delta = R + I_detour - I_direct``."""

    q_direct_avail: float
    q_direct_masked: float
    q_detour_avail: float
    q_detour_masked: float
    i_direct: float
    i_detour: float
    r_masked_diff: float
    delta_detour_net: float
    identity_residual: float


def _rollout_continuation_paired(
    env_branch: EventDrivenMissionEnv,
    policy_snapshot: SharedRecurrentActorCritic,
    initial_hidden: torch.Tensor,
    *,
    world_seed: int,
    branch_tag: str,
    deterministic: bool = False,
) -> tuple[float, int]:
    """Run one cloned branch to episode termination using stable-key paired policy RNG."""

    total_return = 0.0
    sim_steps = 0
    hidden = initial_hidden.detach().clone()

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
        tr = env_branch.step(cands[action_idx].candidate_id)
        total_return += tr.reward
        sim_steps += 1
        if tr.terminated or tr.truncated:
            break

    return (float(total_return), sim_steps)


def evaluate_counterfactual_for_probe(
    pre_arrival_env: EventDrivenMissionEnv,
    *,
    step_index: int,
    decision_time_s: float,
    action_index: int,
    candidate_category: str,
    target_message_ids: tuple[str, ...],
    policy_snapshot: SharedRecurrentActorCritic,
    post_step_hidden: torch.Tensor,
    world_seed: int,
    deterministic_policy: bool = False,
) -> CounterfactualLabelRecord:
    """Evaluate paired ``(z=1 available, z=0 masked)`` branches from a pre-arrival clone."""

    env_avail = pre_arrival_env.clone()
    env_masked = pre_arrival_env.clone()
    env_avail.set_blocked_summary_messages(set())
    env_masked.set_blocked_summary_messages(set(target_message_ids))

    tag = f"step{step_index}"
    g_avail, steps_avail = _rollout_continuation_paired(
        env_avail,
        policy_snapshot,
        post_step_hidden,
        world_seed=world_seed,
        branch_tag=tag,
        deterministic=deterministic_policy,
    )
    g_masked, steps_masked = _rollout_continuation_paired(
        env_masked,
        policy_snapshot,
        post_step_hidden,
        world_seed=world_seed,
        branch_tag=tag,
        deterministic=deterministic_policy,
    )
    label_y = g_avail - g_masked
    return CounterfactualLabelRecord(
        step_index=step_index,
        decision_time_s=decision_time_s,
        action_index=action_index,
        candidate_category=candidate_category,
        target_message_ids=target_message_ids,
        return_available=g_avail,
        return_masked=g_masked,
        label_y=label_y,
        avail_branch_steps=steps_avail,
        masked_branch_steps=steps_masked,
        total_extra_sim_steps=steps_avail + steps_masked,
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
    """Separately compute ``I(h, d)``, ``I(h, m)``, ``R(h)``, and ``Delta(h)`` per Eq. (3)–(5).

    Ensures detour net gain ``Delta(h)`` is never conflated with positive
    information value ``I(h, m)``.
    """

    def _eval_route(cand_id: str, route_tag: str) -> tuple[float, float]:
        base = env_before_route.clone()
        view0 = base.current_view()
        s0 = extract_shore_state_features(view0, base.config, base.mapper)
        s0_t = torch.as_tensor(s0, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            h1 = policy_snapshot.encode_step(s0_t, hidden_before_route.detach().clone())

        # Execute the initial route step so the probe summary is scheduled (still in flight or just generated)
        tr0 = base.step(cand_id)
        immediate_r = tr0.reward
        new_msg_ids = tuple(
            sorted(
                set(base.next_summary_arrival_message_ids())
                | {s.message_id for s in tr0.new_arrived_summaries}
            )
        )
        # Re-run from before-route with mask active from the very start for clean z=0 vs z=1
        env_z1 = env_before_route.clone()
        env_z0 = env_before_route.clone()
        env_z1.set_blocked_summary_messages(set())
        env_z0.set_blocked_summary_messages(set(new_msg_ids))

        tr_z1 = env_z1.step(cand_id)
        tr_z0 = env_z0.step(cand_id)
        rem_z1, _ = _rollout_continuation_paired(
            env_z1,
            policy_snapshot,
            h1,
            world_seed=world_seed,
            branch_tag=f"decomp_{route_tag}",
            deterministic=deterministic_policy,
        )
        rem_z0, _ = _rollout_continuation_paired(
            env_z0,
            policy_snapshot,
            h1,
            world_seed=world_seed,
            branch_tag=f"decomp_{route_tag}",
            deterministic=deterministic_policy,
        )
        return (tr_z1.reward + rem_z1, tr_z0.reward + rem_z0)

    q_d1, q_d0 = _eval_route(direct_candidate_id, "direct")
    q_m1, q_m0 = _eval_route(detour_candidate_id, "detour")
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
    )
