"""Live two-dimensional grid simulator.

Stage 1 will implement discrete motion for two homogeneous multirotor UAVs at
a fixed altitude. A vehicle may stay or move to a side-adjacent cell, as
defined by ``is_legal_move``. The live random generator and ``WorldState``
remain private to this object.

This stage does not invent a power, noise, or wind value while those
configuration fields are null. Battery is carried forward as a reported value
until an energy model exists; copying it is bookkeeping, not a consumption
result. Return-to-base feasibility stays unimplemented until ``shore_base_cell``
is configured. Sensing, communication delivery, and map filtering belong to
later stages.

The class currently refuses every call instead of simulating a placeholder
episode.
"""

from __future__ import annotations

from collections.abc import Mapping

from maritime_uav.core.types import DecisionView, EnvironmentStep, JointAction


class GridMaritimeEnv:
    """Scaffold for the live grid environment."""

    def __init__(self, scenario: Mapping[str, object] | None = None) -> None:
        self._scenario = scenario

    def reset(self, *, seed: int | None = None) -> DecisionView:
        """Initialize the live episode. Not implemented."""

        raise NotImplementedError(
            "GridMaritimeEnv.reset is not implemented. "
            "Development stage 1 is the two-dimensional grid environment. "
            "This method must not return a fabricated decision view."
        )

    def step(self, action: JointAction) -> EnvironmentStep:
        """Advance the live episode by one phased joint action. Not implemented."""

        raise NotImplementedError(
            "GridMaritimeEnv.step is not implemented. "
            "Development stage 1 is the two-dimensional grid environment. "
            "This method must not return a fabricated transition."
        )
