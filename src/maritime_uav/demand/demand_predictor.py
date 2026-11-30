"""Explicit regional information-demand forecast.

Version 1 computes demand from the candidate task routes and historical visit
counts in ``TaskResourceState``. The result can rank sensing candidates or
guide search. It is not added to the delivery reward, and entering a forecast
cell does not grant a bonus.
"""

from __future__ import annotations

from maritime_uav.core.types import BeliefState, RegionDemand, TaskResourceState


class RouteDemandPredictor:
    """Scaffold for route-and-history demand prediction."""

    def predict(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
    ) -> tuple[RegionDemand, ...]:
        raise NotImplementedError(
            "RouteDemandPredictor.predict is not implemented. "
            "Development stage 5 owns explicit demand computation. "
            "This method must not return an empty forecast as a result."
        )
