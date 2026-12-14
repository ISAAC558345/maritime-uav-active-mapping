"""Directed free-space links and event-partition-invariant slow residual fields."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.core.types import GridCoord
from maritime_uav.physics.constants import BOLTZMANN_J_PER_K, SPEED_OF_LIGHT_MPS
from maritime_uav.physics.wind import AbsoluteOUPath, covariance_factor, covariance_matrix


def free_space_path_loss_db(distance_m: float, frequency_hz: float) -> float:
    """ITU-R P.525 free-space loss. Distance and frequency must be positive."""

    if distance_m <= 0.0 or frequency_hz <= 0.0:
        raise PhysicalStateError("free-space distance and frequency must be positive")
    return 20.0 * math.log10(
        4.0 * math.pi * distance_m * frequency_hz / SPEED_OF_LIGHT_MPS
    )


def thermal_noise_dbm(
    temperature_k: float,
    bandwidth_hz: float,
    noise_figure_db: float,
) -> float:
    """Thermal noise in dBm from ``k T B`` plus a noise figure."""

    if temperature_k <= 0.0 or bandwidth_hz <= 0.0:
        raise PhysicalStateError("noise temperature and bandwidth must be positive")
    watts = BOLTZMANN_J_PER_K * temperature_k * bandwidth_hz
    return 10.0 * math.log10(watts / 1e-3) + noise_figure_db


def off_boresight_loss_db(angle_rad: float, beta_rad: float, max_loss_db: float) -> float:
    """Quadratic pattern ``min(A_max, 3 (theta / beta)^2)``."""

    if beta_rad <= 0.0:
        raise PhysicalStateError("antenna beta must be positive")
    if angle_rad < 0.0:
        raise PhysicalStateError("off-boresight angle must be non-negative")
    return min(max_loss_db, 3.0 * (angle_rad / beta_rad) ** 2)


def angle_between_rad(
    from_xyz: tuple[float, float, float],
    toward_a: tuple[float, float, float],
    toward_b: tuple[float, float, float],
) -> float:
    """Angle at ``from_xyz`` between the directions toward two points."""

    first = (toward_a[0] - from_xyz[0], toward_a[1] - from_xyz[1], toward_a[2] - from_xyz[2])
    second = (toward_b[0] - from_xyz[0], toward_b[1] - from_xyz[1], toward_b[2] - from_xyz[2])
    norm_first = math.sqrt(first[0] ** 2 + first[1] ** 2 + first[2] ** 2)
    norm_second = math.sqrt(second[0] ** 2 + second[1] ** 2 + second[2] ** 2)
    if norm_first == 0.0 or norm_second == 0.0:
        raise PhysicalStateError("pointing vector is zero")
    cosine = (first[0] * second[0] + first[1] * second[1] + first[2] * second[2]) / (
        norm_first * norm_second
    )
    return math.acos(min(1.0, max(-1.0, cosine)))


@dataclass(frozen=True, slots=True)
class LinkEnd:
    """One named end of a directed physical link."""

    kind: str
    entity_id: str


@dataclass(frozen=True, slots=True)
class LinkDiagnostic:
    """Timestamped physical link state. It is not a packet-success decision."""

    direction: str
    transmitter: LinkEnd
    receiver: LinkEnd
    uav_id: str
    uav_cell: GridCoord
    time_s: float
    distance_m: float
    fspl_db: float
    pointing_loss_tx_db: float
    pointing_loss_rx_db: float
    residual_db: float
    rx_power_dbm: float
    noise_dbm: float
    snr_db: float


@dataclass(frozen=True, slots=True)
class LinkClassParameters:
    """Radio parameters for one direction."""

    frequency_hz: float
    bandwidth_hz: float
    tx_power_dbm: float
    tx_gain_dbi: float
    rx_gain_dbi: float
    noise_figure_db: float
    temperature_k: float
    beta_rad: float
    attenuation_max_db: float
    other_loss_db: float
    residual_sigma_db: float
    residual_length_m: float
    residual_tau_s: float


def propagation(
    *,
    direction: str,
    transmitter: LinkEnd,
    receiver: LinkEnd,
    uav_id: str,
    uav_cell: GridCoord,
    time_s: float,
    tx_xyz: tuple[float, float, float],
    rx_xyz: tuple[float, float, float],
    tx_aim_xyz: tuple[float, float, float] | None,
    rx_aim_xyz: tuple[float, float, float] | None,
    residual_db: float,
    link: LinkClassParameters,
    min_distance_m: float,
    max_distance_m: float,
) -> LinkDiagnostic:
    """Evaluate one link at a frozen geometry. Does not advance time."""

    distance = math.dist(tx_xyz, rx_xyz)
    if distance == 0.0:
        raise PhysicalStateError("link distance is zero")
    if distance < min_distance_m or distance > max_distance_m:
        raise PhysicalStateError(
            f"link distance {distance} m is outside [{min_distance_m}, {max_distance_m}]"
        )
    tx_loss = (
        0.0
        if tx_aim_xyz is None
        else off_boresight_loss_db(
            angle_between_rad(tx_xyz, tx_aim_xyz, rx_xyz),
            link.beta_rad,
            link.attenuation_max_db,
        )
    )
    rx_loss = (
        0.0
        if rx_aim_xyz is None
        else off_boresight_loss_db(
            angle_between_rad(rx_xyz, rx_aim_xyz, tx_xyz),
            link.beta_rad,
            link.attenuation_max_db,
        )
    )
    fspl = free_space_path_loss_db(distance, link.frequency_hz)
    noise = thermal_noise_dbm(link.temperature_k, link.bandwidth_hz, link.noise_figure_db)
    received = (
        link.tx_power_dbm
        + link.tx_gain_dbi
        + link.rx_gain_dbi
        - fspl
        - tx_loss
        - rx_loss
        - link.other_loss_db
        + residual_db
    )
    return LinkDiagnostic(
        direction=direction,
        transmitter=transmitter,
        receiver=receiver,
        uav_id=uav_id,
        uav_cell=uav_cell,
        time_s=time_s,
        distance_m=distance,
        fspl_db=fspl,
        pointing_loss_tx_db=tx_loss,
        pointing_loss_rx_db=rx_loss,
        residual_db=residual_db,
        rx_power_dbm=received,
        noise_dbm=noise,
        snr_db=received - noise,
    )


@dataclass
class ResidualField:
    """Event-partition-invariant slow residual field in dB over physical support points."""

    key: tuple[str, str]
    sigma_db: float
    tau_s: float
    time_s: float
    values_db: np.ndarray
    path: AbsoluteOUPath
    points_xy: tuple[tuple[float, float], ...] = ()
    length_m: float = 250.0
    additive_offset_db: float = 0.0

    def clone(self) -> ResidualField:
        return ResidualField(
            key=self.key,
            sigma_db=self.sigma_db,
            tau_s=self.tau_s,
            time_s=self.time_s,
            values_db=self.values_db.copy(),
            path=self.path.clone(),
            points_xy=self.points_xy,
            length_m=self.length_m,
            additive_offset_db=self.additive_offset_db,
        )

    def at(self, index: int) -> float:
        return float(self.values_db[index])

    def at_xy(self, x_m: float, y_m: float) -> float:
        """Evaluate residual in dB at any continuous planar coordinate ``(x_m, y_m)``."""

        if not self.points_xy:
            return float(self.values_db[0])
        weights: list[tuple[float, int]] = []
        for idx, (px, py) in enumerate(self.points_xy):
            d2 = (x_m - px) ** 2 + (y_m - py) ** 2
            if d2 < 1e-12:
                return float(self.values_db[idx])
            weights.append((d2, idx))
        weights.sort(key=lambda item: item[0])
        top = weights[: min(4, len(weights))]
        inv_sum = sum(1.0 / d2 for d2, _ in top)
        return float(sum(((1.0 / d2) / inv_sum) * float(self.values_db[idx]) for d2, idx in top))

    def set_time(self, time_s: float) -> None:
        self.time_s = float(time_s)
        self.values_db = self.path.at_time(self.time_s) + self.additive_offset_db

    def advance(self, dt_s: float) -> None:
        if dt_s < -1e-12:
            raise PhysicalStateError(f"dt_s cannot be negative: {dt_s}")
        if dt_s <= 1e-12:
            return
        self.set_time(self.time_s + dt_s)


def make_residual(
    *,
    direction: str,
    object_id: str,
    points_xy: tuple[tuple[float, float], ...],
    sigma_db: float,
    length_m: float,
    tau_s: float,
    seed: int,
    grid_dt_s: float = 0.5,
) -> ResidualField:
    count = len(points_xy)
    factor = None
    if sigma_db > 0.0:
        factor = covariance_factor(covariance_matrix(points_xy, length_m))
    path = AbsoluteOUPath.create(
        seed=seed,
        stream_name=f"residual.{direction}.{object_id}",
        dim=count,
        sigma=sigma_db,
        tau_s=tau_s,
        factor=factor,
        grid_dt_s=grid_dt_s,
    )
    return ResidualField(
        key=(direction, object_id),
        sigma_db=sigma_db,
        tau_s=tau_s,
        time_s=0.0,
        values_db=path.at_time(0.0),
        path=path,
        points_xy=points_xy,
        length_m=length_m,
    )
