"""Minimal protocols for the centralized event-driven environment and policies."""

from __future__ import annotations

from typing import Protocol

from maritime_uav.core.types import (
    EventTransition,
    JointCandidate,
    ShoreDecisionView,
)


class CentralizedEventEnv(Protocol):
    """Event-driven centralized multi-UAV environment."""

    def reset(self, *, seed: int | None = None) -> ShoreDecisionView:
        ...

    def legal_candidates(self) -> tuple[JointCandidate, ...]:
        ...

    def step(self, candidate_id: str) -> EventTransition:
        ...


class CentralizedPolicy(Protocol):
    """Direct centralized policy selecting one joint candidate from shore history."""

    def select_candidate(
        self,
        view: ShoreDecisionView,
        candidates: tuple[JointCandidate, ...],
    ) -> str:
        ...
