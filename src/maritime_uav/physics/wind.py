"""Squared-exponential spatial field with event-partition-invariant OU paths.

Exogenous OU processes (wind, moored buoys, slow link residuals) are evaluated
on an absolute-time base lattice keyed by ``(seed, stream_name, k)`` with exact
continuous OU conditional-mean interpolation between lattice knots. Advancing a
world by ``2.0 s`` once or ``1.0 s + 1.0 s`` (or inserting arbitrary unrelated
events) produces bit-identical physical states at the same absolute timestamp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.physics.constants import PSD_EIGENVALUE_TOLERANCE
from maritime_uav.physics.random import stable_key_generator


def squared_exponential(distance_m: float, length_m: float) -> float:
    """Correlation at a horizontal separation. ``length_m`` must be positive."""

    if length_m <= 0.0:
        raise PhysicalStateError("wind correlation length must be positive")
    return math.exp(-(distance_m * distance_m) / (2.0 * length_m * length_m))


def covariance_matrix(points_xy: tuple[tuple[float, float], ...], length_m: float) -> np.ndarray:
    """Dense correlation matrix on support positions."""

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
    """Return ``F`` such that ``F @ F.T`` reconstructs a positive semidefinite matrix."""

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
    """Apply one exact OU step preserving stationary covariance ``sigma**2 * K``."""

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
class AbsoluteOUPath:
    """Event-partition-invariant vector OU sample path indexed by absolute time.

    Lattice knots at ``t_k = k * grid_dt_s`` follow the exact stationary OU
    Markov recursion using stable-key innovations ``(seed, stream_name, k)``.
    Intermediate timestamps ``t in (t_k, t_{k+1})`` use the exact continuous OU
    conditional mean bridge between ``X(t_k)`` and ``X(t_{k+1})``.
    """

    seed: int
    stream_name: str
    dim: int
    sigma: float
    tau_s: float
    factor: np.ndarray | None
    grid_dt_s: float = 0.5
    knots: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        *,
        seed: int,
        stream_name: str,
        dim: int,
        sigma: float,
        tau_s: float,
        factor: np.ndarray | None = None,
        grid_dt_s: float = 0.5,
        initial_value: np.ndarray | None = None,
    ) -> AbsoluteOUPath:
        if grid_dt_s <= 0.0:
            raise PhysicalStateError("grid_dt_s must be positive")
        if initial_value is not None:
            x0 = np.asarray(initial_value, dtype=float).copy()
        elif sigma == 0.0:
            x0 = np.zeros(dim, dtype=float)
        else:
            rng0 = stable_key_generator(seed, stream_name, "knot", 0)
            z0 = rng0.standard_normal(dim)
            x0 = sigma * (factor @ z0) if factor is not None else sigma * z0
        return cls(
            seed=seed,
            stream_name=stream_name,
            dim=dim,
            sigma=sigma,
            tau_s=tau_s,
            factor=factor,
            grid_dt_s=grid_dt_s,
            knots=[x0],
        )

    def clone(self) -> AbsoluteOUPath:
        return AbsoluteOUPath(
            seed=self.seed,
            stream_name=self.stream_name,
            dim=self.dim,
            sigma=self.sigma,
            tau_s=self.tau_s,
            factor=None if self.factor is None else self.factor.copy(),
            grid_dt_s=self.grid_dt_s,
            knots=[arr.copy() for arr in self.knots],
        )

    def _ensure_knot(self, k: int) -> np.ndarray:
        while len(self.knots) <= k:
            next_k = len(self.knots)
            prev = self.knots[-1]
            if self.sigma == 0.0:
                self.knots.append(prev.copy())
            else:
                rng = stable_key_generator(self.seed, self.stream_name, "knot", next_k)
                z = rng.standard_normal(self.dim)
                eps = self.sigma * (self.factor @ z) if self.factor is not None else self.sigma * z
                self.knots.append(
                    ou_transition(prev, self.grid_dt_s, self.tau_s, self.sigma, eps)
                )
        return self.knots[k]

    def at_time(self, time_s: float) -> np.ndarray:
        """Evaluate the exact path value at absolute timestamp ``time_s >= 0``."""

        if not math.isfinite(time_s) or time_s < -1e-12:
            raise PhysicalStateError(f"absolute OU time must be non-negative, got {time_s}")
        t = max(0.0, float(time_s))
        if self.sigma == 0.0:
            return self.knots[0].copy()
        scaled = t / self.grid_dt_s
        k_low = int(math.floor(scaled + 1e-12))
        t_low = k_low * self.grid_dt_s
        if abs(t - t_low) <= 1e-12:
            return self._ensure_knot(k_low).copy()
        k_high = k_low + 1
        t_high = k_high * self.grid_dt_s
        if abs(t - t_high) <= 1e-12:
            return self._ensure_knot(k_high).copy()
        x_low = self._ensure_knot(k_low)
        x_high = self._ensure_knot(k_high)
        denom = math.sinh(self.grid_dt_s / self.tau_s)
        w_low = math.sinh((t_high - t) / self.tau_s) / denom
        w_high = math.sinh((t - t_low) / self.tau_s) / denom
        return w_low * x_low + w_high * x_high


@dataclass
class WindField:
    """Event-partition-invariant latent east and north wind components."""

    points_xy: tuple[tuple[float, float], ...]
    mean_east_mps: float
    mean_north_mps: float
    sigma_mps: float
    tau_s: float
    time_s: float
    latent_east: np.ndarray
    latent_north: np.ndarray
    east_path: AbsoluteOUPath
    north_path: AbsoluteOUPath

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
        grid_dt_s: float = 0.5,
    ) -> WindField:
        count = len(points_xy)
        factor = None
        if sigma_mps > 0.0:
            factor = covariance_factor(covariance_matrix(points_xy, length_m))
        init_e = None
        init_n = None
        if prescribed is not None:
            if len(prescribed) != count:
                raise PhysicalStateError("prescribed wind must cover every cell")
            init_e = np.array([item[0] - mean_east_mps for item in prescribed], dtype=float)
            init_n = np.array([item[1] - mean_north_mps for item in prescribed], dtype=float)
        east_path = AbsoluteOUPath.create(
            seed=seed,
            stream_name="wind.east",
            dim=count,
            sigma=sigma_mps,
            tau_s=tau_s,
            factor=factor,
            grid_dt_s=grid_dt_s,
            initial_value=init_e,
        )
        north_path = AbsoluteOUPath.create(
            seed=seed,
            stream_name="wind.north",
            dim=count,
            sigma=sigma_mps,
            tau_s=tau_s,
            factor=None if factor is None else factor.copy(),
            grid_dt_s=grid_dt_s,
            initial_value=init_n,
        )
        return cls(
            points_xy=points_xy,
            mean_east_mps=mean_east_mps,
            mean_north_mps=mean_north_mps,
            sigma_mps=sigma_mps,
            tau_s=tau_s,
            time_s=0.0,
            latent_east=east_path.at_time(0.0),
            latent_north=north_path.at_time(0.0),
            east_path=east_path,
            north_path=north_path,
        )

    def clone(self) -> WindField:
        return WindField(
            points_xy=self.points_xy,
            mean_east_mps=self.mean_east_mps,
            mean_north_mps=self.mean_north_mps,
            sigma_mps=self.sigma_mps,
            tau_s=self.tau_s,
            time_s=self.time_s,
            latent_east=self.latent_east.copy(),
            latent_north=self.latent_north.copy(),
            east_path=self.east_path.clone(),
            north_path=self.north_path.clone(),
        )

    def set_time(self, time_s: float) -> None:
        self.time_s = float(time_s)
        self.latent_east = self.east_path.at_time(self.time_s)
        self.latent_north = self.north_path.at_time(self.time_s)

    def advance(self, dt_s: float) -> None:
        if dt_s < -1e-12:
            raise PhysicalStateError(f"dt_s cannot be negative: {dt_s}")
        if dt_s <= 1e-12:
            return
        self.set_time(self.time_s + dt_s)

    def vector(self, index: int) -> tuple[float, float]:
        return (
            self.mean_east_mps + float(self.latent_east[index]),
            self.mean_north_mps + float(self.latent_north[index]),
        )

    def vector_at_xy(self, x_m: float, y_m: float, *, time_s: float | None = None) -> tuple[float, float]:
        """Continuous-space wind interpolation at current or specified absolute time."""

        if time_s is not None and abs(time_s - self.time_s) > 1e-12:
            le = self.east_path.at_time(time_s)
            ln = self.north_path.at_time(time_s)
        else:
            le = self.latent_east
            ln = self.latent_north

        weights: list[tuple[float, int]] = []
        for idx, (px, py) in enumerate(self.points_xy):
            d2 = (x_m - px) ** 2 + (y_m - py) ** 2
            if d2 < 1e-12:
                return (self.mean_east_mps + float(le[idx]), self.mean_north_mps + float(ln[idx]))
            weights.append((d2, idx))
        if len(weights) == 1:
            return (self.mean_east_mps + float(le[0]), self.mean_north_mps + float(ln[0]))
        weights.sort(key=lambda item: item[0])
        top = weights[: min(4, len(weights))]
        inv_sum = sum(1.0 / d2 for d2, _ in top)
        east = 0.0
        north = 0.0
        for d2, idx in top:
            w = (1.0 / d2) / inv_sum
            east += w * (self.mean_east_mps + float(le[idx]))
            north += w * (self.mean_north_mps + float(ln[idx]))
        return (east, north)
