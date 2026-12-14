"""Continuous-coordinate physical world for event-driven multi-UAV missions.

Exogenous fields (wind, buoys, link residuals) evolve on event-partition-invariant
absolute-time OU paths. Advancing a world by ``2.0 s`` or ``1.0 s + 1.0 s`` yields
bit-identical physical state at ``t = 2.0 s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.core.types import SHORE_BASE_ID, GridCoord, Point2D
from maritime_uav.physics.buoys import BuoyTruth
from maritime_uav.physics.links import (
    LinkClassParameters,
    LinkDiagnostic,
    LinkEnd,
    ResidualField,
    make_residual,
    propagation,
)
from maritime_uav.physics.propulsion import RotorParameters, relative_airspeed, rotor_power_w
from maritime_uav.physics.timing import substep_durations
from maritime_uav.physics.wind import WindField


@dataclass(frozen=True, slots=True)
class BuoySpec:
    """Public geometric and stochastic specification of one moored buoy."""

    buoy_id: str
    anchor_x_m: float
    anchor_y_m: float
    radius_m: float
    sigma_m: float
    tau_s: float
    initial_energy_j: float = 5000.0
    initial_latent_m: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class BuoySnapshot:
    buoy_id: str
    anchor_x_m: float
    anchor_y_m: float
    latent_east_m: float
    latent_north_m: float
    true_x_m: float
    true_y_m: float
    true_z_m: float


@dataclass(frozen=True, slots=True)
class ResidualSnapshot:
    direction: str
    object_id: str
    values_db: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PhysicalSnapshot:
    """Independent deep snapshot of hidden exogenous physical state for verification."""

    time_s: float
    wind_east_mps: tuple[float, ...]
    wind_north_mps: tuple[float, ...]
    buoys: tuple[BuoySnapshot, ...]
    residuals: tuple[ResidualSnapshot, ...]
    path_keys: tuple[tuple[str, int, float], ...]


@dataclass(frozen=True, slots=True)
class FlightLegResult:
    """Continuous-coordinate flight segment result."""

    start: Point2D
    end: Point2D
    distance_m: float
    duration_s: float
    propulsion_energy_j: float
    max_airspeed_mps: float


@dataclass
class ContinuousPhysicalWorld:
    """Hidden continuous physical world supporting exact cloning and event-partition invariance."""

    time_s: float
    support_points_xy: tuple[tuple[float, float], ...]
    altitude_m: float
    shore_xy: Point2D
    shore_antenna_height_m: float
    buoy_antenna_height_m: float
    wind: WindField
    buoys: tuple[BuoyTruth, ...]
    residuals: tuple[ResidualField, ...]
    buoy_link: LinkClassParameters
    shore_link: LinkClassParameters
    rotor: RotorParameters
    min_distance_m: float
    max_distance_m: float
    max_physics_dt_s: float = 1.0

    def clone(self) -> ContinuousPhysicalWorld:
        return ContinuousPhysicalWorld(
            time_s=self.time_s,
            support_points_xy=self.support_points_xy,
            altitude_m=self.altitude_m,
            shore_xy=self.shore_xy,
            shore_antenna_height_m=self.shore_antenna_height_m,
            buoy_antenna_height_m=self.buoy_antenna_height_m,
            wind=self.wind.clone(),
            buoys=tuple(buoy.clone() for buoy in self.buoys),
            residuals=tuple(field.clone() for field in self.residuals),
            buoy_link=self.buoy_link,
            shore_link=self.shore_link,
            rotor=self.rotor,
            min_distance_m=self.min_distance_m,
            max_distance_m=self.max_distance_m,
            max_physics_dt_s=self.max_physics_dt_s,
        )

    def set_time(self, target_time_s: float) -> None:
        """Move all exogenous processes deterministically to absolute time ``target_time_s``."""

        if not math.isfinite(target_time_s) or target_time_s < self.time_s - 1e-12:
            raise PhysicalStateError(
                f"target_time_s must be finite and >= current time ({self.time_s}), got {target_time_s}"
            )
        t = max(self.time_s, float(target_time_s))
        if abs(t - self.time_s) <= 1e-12:
            return
        self.time_s = t
        self.wind.set_time(t)
        for buoy in self.buoys:
            buoy.set_time(t)
        for field in self.residuals:
            field.set_time(t)

    def advance(self, dt_s: float) -> None:
        """Advance all exogenous physical processes by ``dt_s`` on the absolute-time path."""

        if not math.isfinite(dt_s) or dt_s < -1e-12:
            raise PhysicalStateError(f"dt_s must be finite and non-negative, got {dt_s}")
        if dt_s <= 1e-12:
            return
        self.set_time(self.time_s + dt_s)

    def uav_xyz(self, point: Point2D) -> tuple[float, float, float]:
        return (point.x_m, point.y_m, self.altitude_m)

    def shore_xyz(self) -> tuple[float, float, float]:
        return (self.shore_xy.x_m, self.shore_xy.y_m, self.shore_antenna_height_m)

    def buoy_truth(self, buoy_id: str) -> BuoyTruth:
        for buoy in self.buoys:
            if buoy.buoy_id == buoy_id:
                return buoy
        raise PhysicalStateError(f"unknown buoy {buoy_id}")

    def integrate_propulsion_energy(
        self,
        start: Point2D,
        end: Point2D,
        duration_s: float,
        *,
        start_time_s: float | None = None,
    ) -> FlightLegResult:
        """Integrate steady rotor propulsion energy along a straight continuous leg.

        Samples the absolute-time wind path at each substep midpoint without
        mutating the world's clock.
        """

        if duration_s < 0.0 or not math.isfinite(duration_s):
            raise PhysicalStateError(f"invalid leg duration: {duration_s}")
        dx = end.x_m - start.x_m
        dy = end.y_m - start.y_m
        distance = math.hypot(dx, dy)
        if duration_s <= 1e-12:
            return FlightLegResult(
                start=start,
                end=end,
                distance_m=distance,
                duration_s=0.0,
                propulsion_energy_j=0.0,
                max_airspeed_mps=0.0,
            )
        t0 = self.time_s if start_time_s is None else float(start_time_s)
        vg_east = dx / duration_s
        vg_north = dy / duration_s
        pieces = substep_durations(duration_s, self.max_physics_dt_s)
        total_j = 0.0
        max_va = 0.0
        elapsed = 0.0
        for piece in pieces:
            mid_t = elapsed + 0.5 * piece
            mid_alpha = mid_t / duration_s
            mx = start.x_m + mid_alpha * dx
            my = start.y_m + mid_alpha * dy
            we, wn = self.wind.vector_at_xy(mx, my, time_s=t0 + mid_t)
            _, _, va = relative_airspeed(vg_east, vg_north, we, wn)
            max_va = max(max_va, va)
            total_j += rotor_power_w(va, self.rotor) * piece
            elapsed += piece
        return FlightLegResult(
            start=start,
            end=end,
            distance_m=distance,
            duration_s=duration_s,
            propulsion_energy_j=total_j,
            max_airspeed_mps=max_va,
        )

    def evaluate_buoy_link(
        self,
        *,
        uav_id: str,
        uav_xy: Point2D,
        buoy_id: str,
        rx_aim_xyz: tuple[float, float, float] | None = None,
        uav_cell: GridCoord | None = None,
    ) -> LinkDiagnostic:
        """Evaluate the physical buoy-to-UAV link at continuous position ``uav_xy``."""

        buoy = self.buoy_truth(buoy_id)
        aim = (
            rx_aim_xyz
            if rx_aim_xyz is not None
            else (buoy.anchor_x_m, buoy.anchor_y_m, buoy.antenna_height_m)
        )
        residual = self._residual_at("buoy_to_uav", buoy_id, uav_xy)
        return propagation(
            direction="buoy_to_uav",
            transmitter=LinkEnd("buoy", buoy.buoy_id),
            receiver=LinkEnd("uav", uav_id),
            uav_id=uav_id,
            uav_cell=GridCoord(0, 0) if uav_cell is None else uav_cell,
            time_s=self.time_s,
            tx_xyz=buoy.position_m(),
            rx_xyz=self.uav_xyz(uav_xy),
            tx_aim_xyz=None,
            rx_aim_xyz=aim,
            residual_db=residual,
            link=self.buoy_link,
            min_distance_m=self.min_distance_m,
            max_distance_m=self.max_distance_m,
        )

    def evaluate_shore_link(
        self,
        *,
        uav_id: str,
        uav_xy: Point2D,
        uav_cell: GridCoord | None = None,
    ) -> LinkDiagnostic:
        """Evaluate the physical UAV-to-shore link at continuous position ``uav_xy``."""

        shore_xyz = self.shore_xyz()
        residual = self._residual_at("uav_to_shore", SHORE_BASE_ID, uav_xy)
        return propagation(
            direction="uav_to_shore",
            transmitter=LinkEnd("uav", uav_id),
            receiver=LinkEnd("shore", SHORE_BASE_ID),
            uav_id=uav_id,
            uav_cell=GridCoord(0, 0) if uav_cell is None else uav_cell,
            time_s=self.time_s,
            tx_xyz=self.uav_xyz(uav_xy),
            rx_xyz=shore_xyz,
            tx_aim_xyz=shore_xyz,
            rx_aim_xyz=None,
            residual_db=residual,
            link=self.shore_link,
            min_distance_m=self.min_distance_m,
            max_distance_m=self.max_distance_m,
        )

    def snapshot(self) -> PhysicalSnapshot:
        keys: list[tuple[str, int, float]] = [
            ("wind.east", self.wind.east_path.seed, self.wind.time_s),
            ("wind.north", self.wind.north_path.seed, self.wind.time_s),
        ]
        buoy_snaps: list[BuoySnapshot] = []
        for buoy in self.buoys:
            tx, ty, tz = buoy.position_m()
            buoy_snaps.append(
                BuoySnapshot(
                    buoy.buoy_id,
                    buoy.anchor_x_m,
                    buoy.anchor_y_m,
                    float(buoy.latent_m[0]),
                    float(buoy.latent_m[1]),
                    tx,
                    ty,
                    tz,
                )
            )
            keys.append((f"buoy.{buoy.buoy_id}", buoy.path.seed, buoy.time_s))
        res_snaps: list[ResidualSnapshot] = []
        for field in self.residuals:
            res_snaps.append(
                ResidualSnapshot(
                    field.key[0],
                    field.key[1],
                    tuple(float(v) for v in field.values_db),
                )
            )
            keys.append((f"residual.{field.key[0]}.{field.key[1]}", field.path.seed, field.time_s))
        return PhysicalSnapshot(
            time_s=self.time_s,
            wind_east_mps=tuple(float(v) for v in self.wind.latent_east + self.wind.mean_east_mps),
            wind_north_mps=tuple(float(v) for v in self.wind.latent_north + self.wind.mean_north_mps),
            buoys=tuple(buoy_snaps),
            residuals=tuple(res_snaps),
            path_keys=tuple(keys),
        )

    def _residual_at(self, direction: str, object_id: str, point: Point2D) -> float:
        for field in self.residuals:
            if field.key == (direction, object_id):
                return field.at_xy(point.x_m, point.y_m)
        raise PhysicalStateError(f"missing residual {direction}:{object_id}")


def build_continuous_world(
    *,
    support_points_xy: tuple[tuple[float, float], ...],
    altitude_m: float,
    shore_xy: Point2D,
    shore_antenna_height_m: float,
    buoy_antenna_height_m: float,
    wind_mean_east_mps: float,
    wind_mean_north_mps: float,
    wind_sigma_mps: float,
    wind_length_m: float,
    wind_tau_s: float,
    buoy_specs: tuple[BuoySpec, ...],
    buoy_link: LinkClassParameters,
    shore_link: LinkClassParameters,
    rotor: RotorParameters,
    min_distance_m: float,
    max_distance_m: float,
    max_physics_dt_s: float,
    seed: int,
) -> ContinuousPhysicalWorld:
    """Instantiate a seeded continuous physical world on fixed physical support points."""

    grid_dt = min(0.5, max(0.1, float(max_physics_dt_s)))
    wind = WindField.create(
        points_xy=support_points_xy,
        mean_east_mps=wind_mean_east_mps,
        mean_north_mps=wind_mean_north_mps,
        sigma_mps=wind_sigma_mps,
        length_m=wind_length_m,
        tau_s=wind_tau_s,
        seed=seed,
        grid_dt_s=grid_dt,
    )
    buoys = tuple(
        BuoyTruth.create(
            buoy_id=spec.buoy_id,
            anchor_x_m=spec.anchor_x_m,
            anchor_y_m=spec.anchor_y_m,
            antenna_height_m=buoy_antenna_height_m,
            radius_m=spec.radius_m,
            sigma_m=spec.sigma_m,
            tau_s=spec.tau_s,
            seed=seed,
            initial_latent_m=spec.initial_latent_m,
            grid_dt_s=grid_dt,
        )
        for spec in buoy_specs
    )
    residuals: list[ResidualField] = []
    for spec in buoy_specs:
        residuals.append(
            make_residual(
                direction="buoy_to_uav",
                object_id=spec.buoy_id,
                points_xy=support_points_xy,
                sigma_db=buoy_link.residual_sigma_db,
                length_m=buoy_link.residual_length_m,
                tau_s=buoy_link.residual_tau_s,
                seed=seed,
                grid_dt_s=grid_dt,
            )
        )
    residuals.append(
        make_residual(
            direction="uav_to_shore",
            object_id=SHORE_BASE_ID,
            points_xy=support_points_xy,
            sigma_db=shore_link.residual_sigma_db,
            length_m=shore_link.residual_length_m,
            tau_s=shore_link.residual_tau_s,
            seed=seed,
            grid_dt_s=grid_dt,
        )
    )
    return ContinuousPhysicalWorld(
        time_s=0.0,
        support_points_xy=support_points_xy,
        altitude_m=altitude_m,
        shore_xy=shore_xy,
        shore_antenna_height_m=shore_antenna_height_m,
        buoy_antenna_height_m=buoy_antenna_height_m,
        wind=wind,
        buoys=buoys,
        residuals=tuple(residuals),
        buoy_link=buoy_link,
        shore_link=shore_link,
        rotor=rotor,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_physics_dt_s=max_physics_dt_s,
    )
