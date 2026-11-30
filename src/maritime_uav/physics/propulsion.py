"""Relative airspeed and steady rotor power.

The ground speed is the configured inter-cell speed. Wind enters only through
``v_air = v_ground - v_wind``. Altitude is fixed, and acceleration transients
are not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RotorParameters:
    """Inputs of the steady rotor-power expression."""

    profile_power_w: float
    induced_power_w: float
    tip_speed_mps: float
    induced_velocity_mps: float
    fuselage_drag_ratio: float
    air_density_kgpm3: float
    solidity: float
    disk_area_m2: float


def derive_hover_parameters(
    *,
    weight_n: float,
    profile_drag_coefficient: float,
    induced_correction: float,
    air_density_kgpm3: float,
    solidity: float,
    disk_area_m2: float,
    tip_speed_mps: float,
) -> tuple[float, float, float]:
    """Derive ``P0``, ``Pi``, and ``v0`` from one set of rotor inputs.

    ``P0 = delta / 8 * rho * s * A * U_tip**3``,
    ``v0 = sqrt(W / (2 rho A))``, and ``Pi = (1 + k) W v0``.
    """

    profile = (
        profile_drag_coefficient
        / 8.0
        * air_density_kgpm3
        * solidity
        * disk_area_m2
        * tip_speed_mps**3
    )
    induced_velocity = math.sqrt(weight_n / (2.0 * air_density_kgpm3 * disk_area_m2))
    induced_power = (1.0 + induced_correction) * weight_n * induced_velocity
    return (profile, induced_power, induced_velocity)


def relative_airspeed(
    ground_east_mps: float,
    ground_north_mps: float,
    wind_east_mps: float,
    wind_north_mps: float,
) -> tuple[float, float, float]:
    """Return east and north air-velocity components and their norm."""

    east = ground_east_mps - wind_east_mps
    north = ground_north_mps - wind_north_mps
    return (east, north, math.hypot(east, north))


def rotor_power_w(airspeed_mps: float, rotor: RotorParameters) -> float:
    """Steady power at one airspeed, in watts.

    The induced term uses ``sqrt(1 + x^2) - x = 1 / (sqrt(1 + x^2) + x)``
    so the hover limit is ``P0 + Pi`` without a cancellation.
    """

    speed = airspeed_mps
    profile = rotor.profile_power_w * (
        1.0 + 3.0 * speed * speed / (rotor.tip_speed_mps * rotor.tip_speed_mps)
    )
    if speed == 0.0:
        induced = rotor.induced_power_w
    else:
        x_term = (speed * speed) / (2.0 * rotor.induced_velocity_mps * rotor.induced_velocity_mps)
        root = math.sqrt(1.0 + x_term * x_term)
        induced = rotor.induced_power_w * math.sqrt(1.0 / (root + x_term))
    parasite = (
        0.5
        * rotor.fuselage_drag_ratio
        * rotor.air_density_kgpm3
        * rotor.solidity
        * rotor.disk_area_m2
        * speed**3
    )
    return profile + induced + parasite
