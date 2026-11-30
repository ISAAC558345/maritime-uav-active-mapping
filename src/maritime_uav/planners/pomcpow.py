"""POMCPOW-style weighted particle belief search.

The planner commits the joint action. A proposal policy only supplies
candidates. During planning the search selects a candidate, the generative
model samples a consequence, and the search continues from the simulated
observation. Information-refresh value may guide a candidate or a tree
heuristic, but it is not added to the simulated delivery return.

The constructor retains the map sampler, world model, and proposal so later
code uses this wiring. ``plan`` does not call them yet. The live environment
is intentionally not a dependency.
"""

from __future__ import annotations

from maritime_uav.core.interfaces import BeliefMapModel, GenerativeModel, ProposalPolicy
from maritime_uav.core.types import BeliefState, JointAction, RiskBudget, TaskResourceState


class PomcpowPlanner:
    """Scaffold for the final joint-action search."""

    def __init__(
        self,
        belief_map: BeliefMapModel,
        world_model: GenerativeModel,
        proposal: ProposalPolicy,
    ) -> None:
        self._belief_map = belief_map
        self._world_model = world_model
        self._proposal = proposal

    def plan(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
    ) -> JointAction:
        raise NotImplementedError(
            "PomcpowPlanner.plan is not implemented. "
            "Development stage 8 owns weighted particle belief search. "
            "This method must not return a random or fixed joint action."
        )
