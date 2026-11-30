"""Mission risk, survivor-conditional risk, return, and resource checks.

The confirmed mission-risk limit is 0.01. The survivor-conditional threshold
remains unset. Battery, deadline, and return-home constraints are part of the
same guard, but none of the checks is computed here.
"""

from __future__ import annotations

from maritime_uav.core.types import (
    BeliefState,
    FailureInfo,
    JointAction,
    RiskBudget,
    SafetyDecision,
    TaskResourceState,
    UAVState,
)


class RiskBudgetGuard:
    """Scaffold for legality, return feasibility, and budget updates."""

    def validate(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        action: JointAction,
        risk: RiskBudget,
    ) -> SafetyDecision:
        raise NotImplementedError(
            "RiskBudgetGuard.validate is not implemented. "
            "Legality, battery, deadline, return, and risk checks do not yet "
            "produce an acceptance decision."
        )

    def return_feasible(self, uav: UAVState, resources: TaskResourceState) -> bool:
        raise NotImplementedError(
            "RiskBudgetGuard.return_feasible is not implemented. "
            "Return reachability requires shore_base_cell, which is unset. "
            "This method must not answer with a guessed boolean."
        )

    def update_budget(
        self,
        risk: RiskBudget,
        failure: FailureInfo | None,
        *,
        step: int,
    ) -> RiskBudget:
        raise NotImplementedError(
            "RiskBudgetGuard.update_budget is not implemented. "
            "The survivor-conditional threshold is still an open parameter. "
            "This method must not return a fabricated budget."
        )
