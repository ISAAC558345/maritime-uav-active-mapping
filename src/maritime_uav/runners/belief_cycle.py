"""Apply one decision cycle to the shared posterior.

Sort the real observations by sample time, predict to each sample, fuse it
once, then predict to the next decision time. The environment is not an
argument: the caller passes the batch the mission step already returned.
"""

from __future__ import annotations

from maritime_uav.core.types import BeliefState, ObservationBatch
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap


def assimilate_step(
    model: SpatiotemporalBeliefMap,
    belief: BeliefState,
    observations: ObservationBatch,
    *,
    next_step: int,
    next_time_s: float,
) -> BeliefState:
    """Return the posterior the next decision reads."""

    return model.assimilate(
        belief,
        observations,
        next_step=next_step,
        next_time_s=next_time_s,
    )
