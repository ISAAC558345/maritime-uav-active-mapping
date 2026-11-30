"""Geometric measurements used by the sense window.

The local frame matches the physical model: x increases east and y increases
north. Radar azimuth is ``atan2(east, north)``, in radians, wrapped to
``(-pi, pi]``. It is the horizontal angle from north toward east.

A buoy is inside the fixed radar template when its slant range is at most
``radar_max_slant_range_m``. There is no extra bearing gate in this baseline.
If the horizontal separation is below ``radar_min_horizontal_m``, the azimuth
is undefined and the buoy produces no radar observation.
"""

from __future__ import annotations

import math


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to ``(-pi, pi]``."""

    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def radar_geometry(
    uav_xyz: tuple[float, float, float],
    buoy_xyz: tuple[float, float, float],
    *,
    max_slant_range_m: float,
    min_horizontal_m: float,
) -> tuple[float, float] | None:
    """Return slant range and azimuth, or ``None`` when the buoy is not measured."""

    east = buoy_xyz[0] - uav_xyz[0]
    north = buoy_xyz[1] - uav_xyz[1]
    up = buoy_xyz[2] - uav_xyz[2]
    horizontal = math.hypot(east, north)
    slant = math.sqrt(east * east + north * north + up * up)
    if slant > max_slant_range_m or horizontal < min_horizontal_m:
        return None
    return (slant, wrap_angle(math.atan2(east, north)))
