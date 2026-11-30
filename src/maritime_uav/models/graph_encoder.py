"""Heterogeneous graph encoder for map and task relations.

The planned model is an HGT. Its embeddings may guide proposals or search
leaf values. They are a separate information class from the map posterior and
must not be written into a layer covariance.
"""

from __future__ import annotations

from maritime_uav.core.types import (
    BeliefState,
    GraphFeatures,
    RegionDemand,
    TaskResourceState,
)


class HGTGraphEncoder:
    """Scaffold for the relation encoder."""

    def encode(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        demand: tuple[RegionDemand, ...],
    ) -> GraphFeatures:
        raise NotImplementedError(
            "HGTGraphEncoder.encode is not implemented. "
            "Development stage 9 owns the HGT encoder. "
            "This method must not return zero embeddings."
        )
