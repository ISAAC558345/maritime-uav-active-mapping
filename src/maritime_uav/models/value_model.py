"""MLP value head over encoder features.

The head scores features for proposal training or for a search leaf estimate.
Its output is not the delivery reward and it does not choose the executed
joint action.
"""

from __future__ import annotations

from maritime_uav.core.types import GraphFeatures


class MLPValueHead:
    """Scaffold for the MLP value head."""

    def value(self, features: GraphFeatures) -> float:
        raise NotImplementedError(
            "MLPValueHead.value is not implemented. "
            "Development stage 9 owns the MLP value head. "
            "This method must not return a stand-in value."
        )
