"""Squared-exponential spatial field with Ornstein–Uhlenbeck time updates.

East and north components use independent innovations and the same length
and time constants. The covariance factor is built once and reused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.physics.constants import PSD_EIGENVALUE_TOLERANCE
from maritime_uav.physics.random import clone_generator, named_generator


def squared_exponential(distance_m: float, length_m: float) -> float:
    """Correlation at a horizontal separation. ``length_m`` must be positive."""

    if length_m <= 0.0:
        raise PhysicalStateError("wind correlation length must be positive")
    return math.exp(-(distance_m * distance_m) / (2.0 * length_m * length_m))


def covariance_matrix(points_xy: tuple[tuple[float, float], ...], length_m: float) -> np.ndarray:
    """Dense correlation matrix on cell-centre positions."""

    count = len(points_xy)
    matrix = np.eye(count, dtype=float)
    for left in range(count):
        x0, y0 = points_xy[left]
        for right in range(left + 1, count):
            x1, y1 = points_xy[right]
            distance = math.hypot(x0 - x1, y0 - y1)
            value = squared_exponential(distance, length_m)
            matrix[left, right] = value
            matrix[right, left] = value
    return matrix


def covariance_factor(matrix: np.ndarray) -> np.ndarray:
    """Return ``F`` such that ``F @ F.T`` reconstructs a positive semidefinite matrix.

    Cholesky is used when it succeeds. Otherwise a symmetric eigendecomposition
    is clipped. An eigenvalue below ``-PSD_EIGENVALUE_TOLERANCE`` is rejected.
    """

    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(matrix)
        lowest = float(np.min(values))
        if lowest < -PSD_EIGENVALUE_TOLERANCE:
            raise PhysicalStateError(
                "covariance is not positive semidefinite "
                f"(lowest eigenvalue {lowest})"
            )
        clipped = np.clip(values, 0.0, None)
        return vectors * np.sqrt(clipped)


def ou_transition(
    current: np.ndarray,
    dt_s: float,
    tau_s: float,
    sigma: float,
    correlated_epsilon: np.ndarray,
) -> np.ndarray:
    """Apply one OU step.

    ``correlated_epsilon`` already has covariance ``sigma**2 * K``. ``sigma == 0``
    or ``dt_s == 0`` returns a copy of ``current`` and does not use the innovation.
    """

    values = np.asarray(current, dtype=float)
    if sigma == 0.0 or dt_s == 0.0:
        return values.copy()
    if tau_s <= 0.0:
        raise PhysicalStateError("OU time scale must be positive")
    coefficient = math.exp(-dt_s / tau_s)
    gain = math.sqrt(1.0 - coefficient * coefficient)
    shock = np.asarray(correlated_epsilon, dtype=float)
    return coefficient * values + gain * shock


@dataclass
class WindField:
    """Latent east and north components at every cell centre."""

    points_xy: tuple[tuple[float, float], ...]
    mean_east_mps: float
    mean_north_mps: float
    sigma_mps: float
    tau_s: float
    latent_east: np.ndarray
    latent_north: np.ndarray
    factor: np.ndarray | None
    east_generator: np.random.Generator
    north_generator: np.random.Generator

    @classmethod
    def create(
        cls,
        *,
        points_xy: tuple[tuple[float, float], ...],
        mean_east_mps: float,
        mean_north_mps: float,
        sigma_mps: float,
        length_m: float,
        tau_s: float,
        seed: int,
        prescribed: tuple[tuple[float, float], ...] | None = None,
    ) -> WindField:
        count = len(points_xy)
        east_generator = named_generator(seed, "wind.east")
        north_generator = named_generator(seed, "wind.north")
        factor = None
        if sigma_mps > 0.0:
            factor = covariance_factor(covariance_matrix(points_xy, length_m))
        if prescribed is not None:
            if len(prescribed) != count:
                raise PhysicalStateError("prescribed wind must cover every cell")
            latent_east = np.array([item[0] - mean_east_mps for item in prescribed], dtype=float)
            latent_north = np.array([item[1] - mean_north_mps for item in prescribed], dtype=float)
        elif sigma_mps == 0.0:
            latent_east = np.zeros(count, dtype=float)
            latent_north = np.zeros(count, dtype=float)
        else:
            assert factor is not None
            latent_east = sigma_mps * (factor @ east_generator.standard_normal(count))
            latent_north = sigma_mps * (factor @ north_generator.standard_normal(count))
        return cls(
            points_xy=points_xy,
            mean_east_mps=mean_east_mps,
            mean_north_mps=mean_north_mps,
            sigma_mps=sigma_mps,
            tau_s=tau_s,
            latent_east=latent_east,
            latent_north=latent_north,
            factor=factor,
            east_generator=east_generator,
            north_generator=north_generator,
        )

    def clone(self) -> WindField:
        return WindField(
            points_xy=self.points_xy,
            mean_east_mps=self.mean_east_mps,
            mean_north_mps=self.mean_north_mps,
            sigma_mps=self.sigma_mps,
            tau_s=self.tau_s,
            latent_east=self.latent_east.copy(),
            latent_north=self.latent_north.copy(),
            factor=None if self.factor is None else self.factor.copy(),
            east_generator=clone_generator(self.east_generator),
            north_generator=clone_generator(self.north_generator),
        )

    def vector(self, index: int) -> tuple[float, float]:
        return (
            self.mean_east_mps + float(self.latent_east[index]),
            self.mean_north_mps + float(self.latent_north[index]),
        )

    def vector_at_xy(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Continuous-space wind interpolation (inverse-distance weighting on nearest points)."""

        best_idx = 0
        best_d2 = math.inf
        weights: list[tuple[float, int]] = []
        for idx, (px, py) in enumerate(self.points_xy):
            d2 = (x_m - px) ** 2 + (y_m - py) ** 2
            if d2 < 1e-12:
                return self.vector(idx)
            if d2 < best_d2:
                best_d2 = d2
                best_idx = idx
            weights.append((d2, idx))
        if len(weights) == 1:
            return self.vector(best_idx)
        weights.sort(key=lambda item: item[0])
        top = weights[: min(4, len(weights))]
        inv_sum = sum(1.0 / d2 for d2, _ in top)
        east = 0.0
        north = 0.0
        for d2, idx in top:
            w = (1.0 / d2) / inv_sum
            ve, vn = self.vector(idx)
            east += w * ve
            north += w * vn
        return (east, north)

    def interpolated(self, start: int, end: int, alpha: float) -> tuple[float, float]:
        left = self.vector(start)
        if start == end:
            return left
        right = self.vector(end)
        return (
            (1.0 - alpha) * left[0] + alpha * right[0],
            (1.0 - alpha) * left[1] + alpha * right[1],
        )

    def advance(self, dt_s: float) -> None:
        """Advance both components once, drawing one innovation each when needed."""

        if self.sigma_mps == 0.0 or dt_s == 0.0:
            return
        if self.factor is None:
            raise PhysicalStateError("wind factor is missing")
        count = len(self.points_xy)
        east_epsilon = self.sigma_mps * (self.factor @ self.east_generator.standard_normal(count))
        north_epsilon = self.sigma_mps * (self.factor @ self.north_generator.standard_normal(count))
        self.latent_east = ou_transition(
            self.latent_east, dt_s, self.tau_s, self.sigma_mps, east_epsilon
        )
        self.latent_north = ou_transition(
            self.latent_north, dt_s, self.tau_s, self.sigma_mps, north_epsilon
        )
