"""Discrete maritime grid and physical environments."""

from maritime_uav.envs.errors import (
    EpisodeClosedError,
    IllegalActionError,
    MotionConfigError,
    PhysicalConfigError,
    PhysicalEnvelopeError,
    PhysicalStateError,
)
from maritime_uav.envs.grid_env import GridMaritimeEnv
from maritime_uav.envs.physical_env import PhysicalMaritimeEnv
from maritime_uav.envs.physical_scenario import PhysicalScenario, load_physical_scenario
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
    "PhysicalConfigError",
    "PhysicalEnvelopeError",
    "PhysicalMaritimeEnv",
    "PhysicalScenario",
    "PhysicalStateError",
    "load_motion_scenario",
    "load_physical_scenario",
]
