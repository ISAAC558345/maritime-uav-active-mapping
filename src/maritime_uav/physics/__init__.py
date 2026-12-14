"""Continuous physical models for maritime UAV propulsion, buoys, wind, and radio links."""

from maritime_uav.physics.buoys import BuoyTruth, compress_offset
from maritime_uav.physics.constants import BOLTZMANN_J_PER_K, PSD_EIGENVALUE_TOLERANCE, SPEED_OF_LIGHT_MPS
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import (
    LinkClassParameters,
    LinkDiagnostic,
    LinkEnd,
    ResidualField,
    angle_between_rad,
    free_space_path_loss_db,
    make_residual,
    off_boresight_loss_db,
    propagation,
    thermal_noise_dbm,
)
from maritime_uav.physics.propulsion import (
    RotorParameters,
    derive_hover_parameters,
    relative_airspeed,
    rotor_power_w,
)
from maritime_uav.physics.random import (
    clone_generator,
    generator_token,
    named_generator,
    seed_entropy,
    stable_key_generator,
)
from maritime_uav.physics.timing import sense_substep_durations, substep_durations
from maritime_uav.physics.wind import (
    AbsoluteOUPath,
    WindField,
    covariance_factor,
    covariance_matrix,
    ou_transition,
    squared_exponential,
)
from maritime_uav.physics.world import (
    BuoySnapshot,
    BuoySpec,
    ContinuousPhysicalWorld,
    FlightLegResult,
    PhysicalSnapshot,
    ResidualSnapshot,
    build_continuous_world,
)

__all__ = [
    "AbsoluteOUPath",
    "BOLTZMANN_J_PER_K",
    "BuoySnapshot",
    "BuoySpec",
    "BuoyTruth",
    "ContinuousPhysicalWorld",
    "FlightLegResult",
    "LinkClassParameters",
    "LinkDiagnostic",
    "LinkEnd",
    "PSD_EIGENVALUE_TOLERANCE",
    "PhysicalSnapshot",
    "ResidualField",
    "ResidualSnapshot",
    "RotorParameters",
    "SPEED_OF_LIGHT_MPS",
    "WindField",
    "angle_between_rad",
    "build_continuous_world",
    "cell_center_m",
    "cell_of_xy",
    "clone_generator",
    "compress_offset",
    "covariance_factor",
    "covariance_matrix",
    "derive_hover_parameters",
    "free_space_path_loss_db",
    "generator_token",
    "make_residual",
    "named_generator",
    "off_boresight_loss_db",
    "ou_transition",
    "propagation",
    "relative_airspeed",
    "rotor_power_w",
    "seed_entropy",
    "sense_substep_durations",
    "squared_exponential",
    "stable_key_generator",
    "substep_durations",
    "thermal_noise_dbm",
]
