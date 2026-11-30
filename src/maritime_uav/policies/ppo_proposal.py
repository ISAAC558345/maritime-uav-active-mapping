"""PPO candidate policy.

PPO proposes joint actions and the scheduling choices inside them. POMCPOW
search decides the action that is executed. Samples drawn by PPO and episodes
whose executed action was rewritten by search are different data. They must
not be concatenated into an on-policy PPO update until an explicit correction
exists. A future trajectory record needs separate proposed and executed
actions; this scaffold does not define that buffer.
"""

from __future__ import annotations

from maritime_uav.core.types import BeliefState, JointAction, RiskBudget, TaskResourceState


class PPOProposalPolicy:
    """Scaffold for PPO action proposals."""

    def propose(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
    ) -> tuple[JointAction, ...]:
        raise NotImplementedError(
            "PPOProposalPolicy.propose is not implemented. "
            "Development stage 9 owns PPO candidate guidance. "
            "This method must not sample a random action."
        )
