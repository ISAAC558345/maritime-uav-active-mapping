"""Fixed baseline rules sharing the exact same event-driven env, permissions, and candidate set."""

from __future__ import annotations

from maritime_uav.core.types import JointCandidate, ShoreDecisionView
from maritime_uav.env.mission_env import EventDrivenMissionEnv


class DirectProbeRule:
    """Direct service with opportunistic probing and map-informed reassignment (no dedicated detour)."""

    def select_candidate(
        self,
        view: ShoreDecisionView,
        candidates: tuple[JointCandidate, ...],
    ) -> str:
        non_detour = [c for c in candidates if c.category != "dedicated_probe"]
        pool = non_detour if non_detour else list(candidates)
        pool.sort(key=lambda c: (-c.estimated_expected_delivery, -c.uncertainty_reduction, c.extra_travel_s, c.candidate_id))
        return pool[0].candidate_id


class AgeVarianceRefreshRule:
    """Prefers probing when uncertainty reduction exceeds threshold, otherwise serves directly."""

    def __init__(self, uncertainty_threshold: float = 0.6) -> None:
        self.uncertainty_threshold = float(uncertainty_threshold)

    def select_candidate(
        self,
        view: ShoreDecisionView,
        candidates: tuple[JointCandidate, ...],
    ) -> str:
        probes = [
            c
            for c in candidates
            if c.category in ("dedicated_probe", "direct_probe")
            and c.uncertainty_reduction >= self.uncertainty_threshold
        ]
        if probes:
            probes.sort(key=lambda c: (-c.uncertainty_reduction, -c.coarse_score, c.candidate_id))
            return probes[0].candidate_id
        ranked = sorted(candidates, key=lambda c: (-c.coarse_score, c.candidate_id))
        return ranked[0].candidate_id


class MarginThresholdRule:
    """Allows dedicated probe only when deadline margin exceeds ``min_margin_s``."""

    def __init__(self, min_margin_s: float = 25.0) -> None:
        self.min_margin_s = float(min_margin_s)

    def select_candidate(
        self,
        view: ShoreDecisionView,
        candidates: tuple[JointCandidate, ...],
    ) -> str:
        eligible = [
            c
            for c in candidates
            if c.category != "dedicated_probe" or c.min_deadline_margin_s >= self.min_margin_s
        ]
        pool = eligible if eligible else list(candidates)
        pool.sort(key=lambda c: (-c.coarse_score, c.candidate_id))
        return pool[0].candidate_id


def evaluate_rule_episode(
    env: EventDrivenMissionEnv,
    rule,
    *,
    world_seed: int,
) -> dict[str, object]:
    view = env.reset(seed=world_seed)
    total_reward = 0.0
    steps = 0
    while not env._terminated and not env._truncated:
        cands = env.legal_candidates()
        if not cands:
            break
        cid = rule.select_candidate(view, cands)
        tr = env.step(cid)
        total_reward += tr.reward
        steps += 1
        view = tr.view
        if tr.terminated or tr.truncated:
            break
    return {
        "world_seed": world_seed,
        "steps": steps,
        "total_reward": float(total_reward),
        "recomputed_ledger_reward": env.recompute_total_reward(),
        "ledger_reconciled": env.ledger_reconciled(),
    }
