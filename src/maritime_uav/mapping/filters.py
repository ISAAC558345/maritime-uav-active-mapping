"""OU prediction and Kalman updates shared by the map layers.

East and north wind, and each link residual, use the same linear OU step as
the simulator. Buoy position uses that step on the latent displacement and a
linearised radar measurement. These functions do not draw random numbers.
"""

from __future__ import annotations

import math

import numpy as np

from maritime_uav.mapping.errors import MapUpdateError
from maritime_uav.mapping.prior import BuoyPrior
from maritime_uav.physics.buoys import compress_offset
from maritime_uav.sensing.measurements import radar_geometry, wrap_angle


def symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def ou_predict(
    mean: np.ndarray,
    covariance: np.ndarray,
    dt_s: float,
    tau_s: float,
    sigma: float,
    correlation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict a zero-mean OU vector. ``correlation`` is unscaled."""

    if dt_s < -1e-9:
        raise MapUpdateError("posterior time cannot move backwards")
    if dt_s <= 1e-12 or sigma == 0.0:
        return mean.copy(), covariance.copy()
    if tau_s <= 0.0:
        raise MapUpdateError("OU time scale must be positive")
    coefficient = math.exp(-dt_s / tau_s)
    process = (1.0 - coefficient * coefficient) * (sigma * sigma) * correlation
    predicted = coefficient * mean
    updated = (coefficient * coefficient) * covariance + process
    return predicted, symmetric(updated)


def update_component(
    mean: np.ndarray,
    covariance: np.ndarray,
    index: int,
    innovation: float,
    variance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar measurement of one entry of a joint Gaussian."""

    if not math.isfinite(variance) or variance < 0.0 or not math.isfinite(innovation):
        raise MapUpdateError("measurement variance is not finite")
    column = covariance[:, index]
    prior_variance = float(column[index])
    if variance == 0.0 and prior_variance <= 1e-15:
        if abs(innovation) <= 1e-8:
            return mean.copy(), covariance.copy()
        raise MapUpdateError("deterministic measurement disagrees")
    scale = prior_variance + variance
    if not math.isfinite(scale) or scale <= 0.0:
        raise MapUpdateError("measurement covariance is singular")
    gain = column / scale
    new_mean = mean + gain * innovation
    new_covariance = covariance - np.outer(gain, column)
    return new_mean, symmetric(new_covariance)


def buoy_prediction(
    latent: np.ndarray,
    buoy: BuoyPrior,
    uav_xyz: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Radar prediction and its Jacobian with respect to the latent offset."""

    east, north = float(latent[0]), float(latent[1])
    radius = buoy.radius_m
    if radius == 0.0:
        offset_jacobian = np.zeros((2, 2))
        offset = (0.0, 0.0)
    else:
        scale = math.sqrt(radius * radius + east * east + north * north)
        cube = scale ** 3
        offset_jacobian = np.array(
            [
                [
                    radius * (radius * radius + north * north) / cube,
                    -radius * east * north / cube,
                ],
                [
                    -radius * north * east / cube,
                    radius * (radius * radius + east * east) / cube,
                ],
            ]
        )
        offset = compress_offset((east, north), radius)
    position = (
        buoy.anchor_x_m + offset[0],
        buoy.anchor_y_m + offset[1],
        buoy.antenna_height_m,
    )
    geometry = radar_geometry(
        uav_xyz,
        position,
        max_slant_range_m=math.inf,
        min_horizontal_m=0.0,
    )
    if geometry is None:
        raise MapUpdateError(f"buoy azimuth is undefined:{buoy.buoy_id}")
    delta_east = position[0] - uav_xyz[0]
    delta_north = position[1] - uav_xyz[1]
    slant = geometry[0]
    horizontal_sq = delta_east * delta_east + delta_north * delta_north
    if slant == 0.0 or horizontal_sq == 0.0:
        raise MapUpdateError(f"buoy azimuth is undefined:{buoy.buoy_id}")
    measurement_jacobian = np.array(
        [
            [delta_east / slant, delta_north / slant],
            [delta_north / horizontal_sq, -delta_east / horizontal_sq],
        ]
    )
    return np.array(geometry, dtype=float), measurement_jacobian @ offset_jacobian


def ekf_update(
    mean: np.ndarray,
    covariance: np.ndarray,
    predicted: np.ndarray,
    jacobian: np.ndarray,
    measurement: np.ndarray,
    variance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One EKF update. The second innovation component is an angle."""

    innovation = np.array(
        [
            float(measurement[0] - predicted[0]),
            wrap_angle(float(measurement[1] - predicted[1])),
        ]
    )
    if not np.all(np.isfinite(innovation)) or not np.all(np.isfinite(variance)):
        raise MapUpdateError("measurement variance is not finite")
    if np.all(np.abs(variance) <= 1e-15) and np.all(np.abs(covariance) <= 1e-15):
        if np.all(np.abs(innovation) <= 1e-8):
            return mean.copy(), covariance.copy()
        raise MapUpdateError("deterministic measurement disagrees")
    scale = jacobian @ covariance @ jacobian.T + variance
    try:
        gain = np.linalg.solve(scale, jacobian @ covariance).T
    except np.linalg.LinAlgError as exc:
        raise MapUpdateError("measurement covariance is singular") from exc
    new_mean = mean + gain @ innovation
    new_covariance = (np.eye(mean.size) - gain @ jacobian) @ covariance
    return new_mean, symmetric(new_covariance)
