"""Explicit generative model for independent search branches.

The first world model is physical and statistical code, not a learned dynamics
network. ``step`` consumes a ``SimulatedState`` and a branch-local random
generator. It returns the branch successor, simulated observations, delivery
reward, termination, and failure. ``log_likelihood`` scores one observation
against a hypothesized state.

Neither method accepts the live environment. Delivery reward excludes
information-refresh value.
"""

from __future__ import annotations

import random

from maritime_uav.core.types import (
    JointAction,
    Observation,
    SimulatedState,
    TransitionSample,
)


class ExplicitGenerativeModel:
    """Scaffold for branch rollout and observation likelihood."""

    def step(
        self,
        state: SimulatedState,
        action: JointAction,
        *,
        rng: random.Random,
    ) -> TransitionSample:
        raise NotImplementedError(
            "ExplicitGenerativeModel.step is not implemented. "
            "Development stage 6 owns the samplable world model. "
            "This method must not modify the live environment."
        )

    def log_likelihood(self, state: SimulatedState, observation: Observation) -> float:
        raise NotImplementedError(
            "ExplicitGenerativeModel.log_likelihood is not implemented. "
            "Development stage 6 owns the explicit observation model. "
            "This method must not return a stand-in likelihood."
        )
