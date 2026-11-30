"""Shared probabilistic map.

Wind and designated links are planned as spatiotemporal GP-Kalman filters.
Buoy positions are planned as per-identity EKFs around known anchors. The
encoder does not replace either covariance.

``predict`` ages the posterior. ``update`` refreshes only the layer and subject
matched by a new observation. ``sample`` draws a branch state for search and
uses the caller-supplied generator, never the live environment generator.
"""

from __future__ import annotations

import random

from maritime_uav.core.types import (
    BeliefState,
    ObservationBatch,
    SimulatedState,
    TaskResourceState,
)


class SpatiotemporalBeliefMap:
    """Scaffold for prediction, Bayes updates, and branch sampling."""

    def predict(self, belief: BeliefState, *, to_step: int) -> BeliefState:
        raise NotImplementedError(
            "SpatiotemporalBeliefMap.predict is not implemented. "
            "Development stage 4 owns map aging. "
            "This method must not return a placeholder posterior."
        )

    def update(self, belief: BeliefState, observations: ObservationBatch) -> BeliefState:
        raise NotImplementedError(
            "SpatiotemporalBeliefMap.update is not implemented. "
            "Development stage 4 owns observation updates. "
            "This method must not mark a cell as fully known."
        )

    def sample(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        *,
        branch_id: str,
        rng: random.Random,
    ) -> SimulatedState:
        raise NotImplementedError(
            "SpatiotemporalBeliefMap.sample is not implemented. "
            "Development stage 4 owns sampling from the shared posterior. "
            "This method must not read the live simulator."
        )
