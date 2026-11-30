"""Discrete maritime grid environment."""

from maritime_uav.envs.errors import (
    EpisodeClosedError,
    IllegalActionError,
    MotionConfigError,
)
from maritime_uav.envs.grid_env import GridMaritimeEnv
from maritime_uav.envs.scenario import (
    POST_TAKEOFF_PLACEMENT,
    MotionScenario,
    load_motion_scenario,
)

__all__ = [
    "POST_TAKEOFF_PLACEMENT",
    "EpisodeClosedError",
    "GridMaritimeEnv",
    "IllegalActionError",
    "MotionConfigError",
    "MotionScenario",
    "load_motion_scenario",
]
