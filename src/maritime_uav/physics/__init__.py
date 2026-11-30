"""Explicit physical models for the maritime grid.

The environment owns the phase clock and commits state. These modules
evaluate coordinates, wind, buoys, rotor power, and directed links.
"""

from maritime_uav.physics.buoys import compress_offset
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import (
    free_space_path_loss_db,
    off_boresight_loss_db,
    thermal_noise_dbm,
)
from maritime_uav.physics.propulsion import derive_hover_parameters, relative_airspeed, rotor_power_w
from maritime_uav.physics.timing import substep_durations
from maritime_uav.physics.wind import ou_transition, squared_exponential

__all__ = [
    "cell_center_m",
    "cell_of_xy",
    "compress_offset",
    "derive_hover_parameters",
    "free_space_path_loss_db",
    "off_boresight_loss_db",
    "ou_transition",
    "relative_airspeed",
    "rotor_power_w",
    "squared_exponential",
    "substep_durations",
    "thermal_noise_dbm",
]
