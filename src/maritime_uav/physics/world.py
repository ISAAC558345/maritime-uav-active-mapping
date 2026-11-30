"""Hidden physical state owned by the simulator.

A trial is a clone. Reading a link or a snapshot does not advance the clock.
"""

from __future__ import annotations

from dataclasses import dataclass

from maritime_uav.core.types import SHORE_BASE_ID, GridCoord
from maritime_uav.envs.errors import PhysicalStateError
from maritime_uav.physics.buoys import BuoyTruth
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import (
    LinkClassParameters,
    LinkDiagnostic,
    LinkEnd,
    ResidualField,
    make_residual,
    propagation,
)
from maritime_uav.physics.random import generator_token
from maritime_uav.physics.wind import WindField


@dataclass(frozen=True, slots=True)
class ResolvedMotion:
    """One vehicle's already accepted grid move, in the local metre frame."""

    uav_id: str
    start: GridCoord
    end: GridCoord
    ground_east_mps: float
    ground_north_mps: float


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
    """Independent copy of the hidden state for tests and the debug runner."""

    time_s: float
    wind_east_mps: tuple[float, ...]
    wind_north_mps: tuple[float, ...]
    buoys: tuple[BuoySnapshot, ...]
    residuals: tuple[ResidualSnapshot, ...]
    rng_tokens: tuple[tuple[str, tuple[int, int, int]], ...]


@dataclass
class PhysicalWorld:
    """Wind, buoys, residuals, and the physical clock."""

    time_s: float
    cells: tuple[GridCoord, ...]
    points_xy: tuple[tuple[float, float], ...]
    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    altitude_m: float
    shore_antenna_height_m: float
    shore_cell: GridCoord
    wind: WindField
    buoys: tuple[BuoyTruth, ...]
    residuals: tuple[ResidualField, ...]
    buoy_link: LinkClassParameters
    shore_link: LinkClassParameters
    min_distance_m: float
    max_distance_m: float

    def clone(self) -> PhysicalWorld:
        return PhysicalWorld(
            time_s=self.time_s,
            cells=self.cells,
            points_xy=self.points_xy,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            altitude_m=self.altitude_m,
            shore_antenna_height_m=self.shore_antenna_height_m,
            shore_cell=self.shore_cell,
            wind=self.wind.clone(),
            buoys=tuple(buoy.clone() for buoy in self.buoys),
            residuals=tuple(field.clone() for field in self.residuals),
            buoy_link=self.buoy_link,
            shore_link=self.shore_link,
            min_distance_m=self.min_distance_m,
            max_distance_m=self.max_distance_m,
        )

    def advance(self, dt_s: float) -> None:
        """Advance every hidden process once by the same ``dt_s``."""

        self.wind.advance(dt_s)
        for buoy in self.buoys:
            buoy.advance(dt_s)
        for field in self.residuals:
            field.advance(dt_s)
        self.time_s += dt_s

    def cell_index(self, cell: GridCoord) -> int:
        try:
            return self.cells.index(cell)
        except ValueError as exc:
            raise PhysicalStateError(f"cell {cell.row},{cell.col} is outside the wind grid") from exc

    def wind_for(
        self,
        motion: ResolvedMotion,
        *,
        phase: str,
        segment_index: int,
        segment_count: int,
    ) -> tuple[float, float]:
        """Wind used for one vehicle during one substep.

        Moving flight interpolates the cell-centre winds at the segment
        midpoint. Stay, sense, and communicate use the arrival cell centre.
        """

        end_index = self.cell_index(motion.end)
        if phase != "move" or motion.start == motion.end:
            return self.wind.vector(end_index)
        alpha = (segment_index + 0.5) / segment_count
        return self.wind.interpolated(self.cell_index(motion.start), end_index, alpha)

    def uav_xyz(self, cell: GridCoord) -> tuple[float, float, float]:
        return cell_center_m(
            cell,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            altitude_m=self.altitude_m,
        )

    def shore_xyz(self) -> tuple[float, float, float]:
        horizontal = cell_center_m(
            self.shore_cell,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            altitude_m=self.shore_antenna_height_m,
        )
        return horizontal

    def measure_links(self, motions: tuple[ResolvedMotion, ...]) -> tuple[LinkDiagnostic, ...]:
        """Link state at the current clock and arrival cells. Does not advance."""

        reports: list[LinkDiagnostic] = []
        shore_xyz = self.shore_xyz()
        for motion in motions:
            uav_xyz = self.uav_xyz(motion.end)
            cell_index = self.cell_index(motion.end)
            for buoy in self.buoys:
                anchor_xyz = (buoy.anchor_x_m, buoy.anchor_y_m, buoy.antenna_height_m)
                residual = self._residual("buoy_to_uav", buoy.buoy_id, cell_index)
                reports.append(
                    propagation(
                        direction="buoy_to_uav",
                        transmitter=LinkEnd("buoy", buoy.buoy_id),
                        receiver=LinkEnd("uav", motion.uav_id),
                        uav_id=motion.uav_id,
                        uav_cell=motion.end,
                        time_s=self.time_s,
                        tx_xyz=buoy.position_m(),
                        rx_xyz=uav_xyz,
                        tx_aim_xyz=None,
                        rx_aim_xyz=anchor_xyz,
                        residual_db=residual,
                        link=self.buoy_link,
                        min_distance_m=self.min_distance_m,
                        max_distance_m=self.max_distance_m,
                    )
                )
            residual = self._residual("uav_to_shore", SHORE_BASE_ID, cell_index)
            reports.append(
                propagation(
                    direction="uav_to_shore",
                    transmitter=LinkEnd("uav", motion.uav_id),
                    receiver=LinkEnd("shore", SHORE_BASE_ID),
                    uav_id=motion.uav_id,
                    uav_cell=motion.end,
                    time_s=self.time_s,
                    tx_xyz=uav_xyz,
                    rx_xyz=shore_xyz,
                    tx_aim_xyz=shore_xyz,
                    rx_aim_xyz=None,
                    residual_db=residual,
                    link=self.shore_link,
                    min_distance_m=self.min_distance_m,
                    max_distance_m=self.max_distance_m,
                )
            )
        return tuple(reports)

    def measure_one(
        self,
        motion: ResolvedMotion,
        direction: str,
        remote_id: str,
    ) -> LinkDiagnostic:
        """One requested link at the current clock. Does not advance time."""

        uav_xyz = self.uav_xyz(motion.end)
        cell_index = self.cell_index(motion.end)
        if direction == "buoy_to_uav":
            buoy = next((item for item in self.buoys if item.buoy_id == remote_id), None)
            if buoy is None:
                raise PhysicalStateError(f"missing buoy {remote_id}")
            anchor_xyz = (buoy.anchor_x_m, buoy.anchor_y_m, buoy.antenna_height_m)
            return propagation(
                direction="buoy_to_uav",
                transmitter=LinkEnd("buoy", buoy.buoy_id),
                receiver=LinkEnd("uav", motion.uav_id),
                uav_id=motion.uav_id,
                uav_cell=motion.end,
                time_s=self.time_s,
                tx_xyz=buoy.position_m(),
                rx_xyz=uav_xyz,
                tx_aim_xyz=None,
                rx_aim_xyz=anchor_xyz,
                residual_db=self._residual("buoy_to_uav", buoy.buoy_id, cell_index),
                link=self.buoy_link,
                min_distance_m=self.min_distance_m,
                max_distance_m=self.max_distance_m,
            )
        if direction == "uav_to_shore":
            if remote_id != SHORE_BASE_ID:
                raise PhysicalStateError(f"missing shore endpoint {remote_id}")
            shore_xyz = self.shore_xyz()
            return propagation(
                direction="uav_to_shore",
                transmitter=LinkEnd("uav", motion.uav_id),
                receiver=LinkEnd("shore", SHORE_BASE_ID),
                uav_id=motion.uav_id,
                uav_cell=motion.end,
                time_s=self.time_s,
                tx_xyz=uav_xyz,
                rx_xyz=shore_xyz,
                tx_aim_xyz=shore_xyz,
                rx_aim_xyz=None,
                residual_db=self._residual("uav_to_shore", SHORE_BASE_ID, cell_index),
                link=self.shore_link,
                min_distance_m=self.min_distance_m,
                max_distance_m=self.max_distance_m,
            )
        raise PhysicalStateError(f"unknown link direction {direction}")

    def snapshot(self) -> PhysicalSnapshot:
        tokens: list[tuple[str, tuple[int, int, int]]] = [
            ("wind.east", generator_token(self.wind.east_generator)),
            ("wind.north", generator_token(self.wind.north_generator)),
        ]
        buoys: list[BuoySnapshot] = []
        for buoy in self.buoys:
            true_x, true_y, true_z = buoy.position_m()
            buoys.append(
                BuoySnapshot(
                    buoy.buoy_id,
                    buoy.anchor_x_m,
                    buoy.anchor_y_m,
                    float(buoy.latent_m[0]),
                    float(buoy.latent_m[1]),
                    true_x,
                    true_y,
                    true_z,
                )
            )
            tokens.append((f"buoy.{buoy.buoy_id}", generator_token(buoy.generator)))
        residuals: list[ResidualSnapshot] = []
        for field in self.residuals:
            residuals.append(
                ResidualSnapshot(
                    field.key[0],
                    field.key[1],
                    tuple(float(value) for value in field.values_db),
                )
            )
            tokens.append(
                (f"residual.{field.key[0]}.{field.key[1]}", generator_token(field.generator))
            )
        return PhysicalSnapshot(
            time_s=self.time_s,
            wind_east_mps=tuple(float(value) for value in self.wind.latent_east + self.wind.mean_east_mps),
            wind_north_mps=tuple(
                float(value) for value in self.wind.latent_north + self.wind.mean_north_mps
            ),
            buoys=tuple(buoys),
            residuals=tuple(residuals),
            rng_tokens=tuple(tokens),
        )

    def _residual(self, direction: str, object_id: str, index: int) -> float:
        for field in self.residuals:
            if field.key == (direction, object_id):
                return field.at(index)
        raise PhysicalStateError(f"missing residual {direction}:{object_id}")


def build_world(scenario: object, seed: int) -> PhysicalWorld:
    """Create a world from a physical scenario object.

    The scenario type is imported lazily by the caller-facing environment.
    This function accepts the concrete scenario attributes it needs.
    """

    from maritime_uav.envs.physical_scenario import PhysicalScenario

    if not isinstance(scenario, PhysicalScenario):
        raise PhysicalStateError("world requires a PhysicalScenario")
    cells: list[GridCoord] = []
    points: list[tuple[float, float]] = []
    for row in range(scenario.motion.grid_rows):
        for col in range(scenario.motion.grid_cols):
            cell = GridCoord(row, col)
            center = cell_center_m(
                cell,
                origin_x_m=scenario.origin_x_m,
                origin_y_m=scenario.origin_y_m,
                cell_size_m=scenario.cell_size_m,
                altitude_m=scenario.altitude_m,
            )
            cells.append(cell)
            points.append((center[0], center[1]))
    cell_tuple = tuple(cells)
    point_tuple = tuple(points)
    prescribed = None
    if scenario.prescribed_wind is not None:
        by_cell = {cell: (east, north) for cell, east, north in scenario.prescribed_wind}
        prescribed = tuple(by_cell[cell] for cell in cell_tuple)
    wind = WindField.create(
        points_xy=point_tuple,
        mean_east_mps=scenario.wind_mean_east_mps,
        mean_north_mps=scenario.wind_mean_north_mps,
        sigma_mps=scenario.wind_sigma_mps,
        length_m=scenario.wind_length_m,
        tau_s=scenario.wind_tau_s,
        seed=seed,
        prescribed=prescribed,
    )
    buoys = tuple(
        BuoyTruth.create(
            buoy_id=spec.buoy_id,
            anchor_x_m=spec.anchor_x_m,
            anchor_y_m=spec.anchor_y_m,
            antenna_height_m=scenario.buoy_antenna_height_m,
            radius_m=spec.radius_m,
            sigma_m=spec.sigma_m,
            tau_s=spec.tau_s,
            seed=seed,
            initial_latent_m=spec.initial_latent_m,
        )
        for spec in scenario.buoys
    )
    residuals: list[ResidualField] = []
    for spec in scenario.buoys:
        residuals.append(
            make_residual(
                direction="buoy_to_uav",
                object_id=spec.buoy_id,
                points_xy=point_tuple,
                sigma_db=scenario.buoy_to_uav.residual_sigma_db,
                length_m=scenario.buoy_to_uav.residual_length_m,
                tau_s=scenario.buoy_to_uav.residual_tau_s,
                seed=seed,
            )
        )
    residuals.append(
        make_residual(
            direction="uav_to_shore",
            object_id=SHORE_BASE_ID,
            points_xy=point_tuple,
            sigma_db=scenario.uav_to_shore.residual_sigma_db,
            length_m=scenario.uav_to_shore.residual_length_m,
            tau_s=scenario.uav_to_shore.residual_tau_s,
            seed=seed,
        )
    )
    return PhysicalWorld(
        time_s=0.0,
        cells=cell_tuple,
        points_xy=point_tuple,
        origin_x_m=scenario.origin_x_m,
        origin_y_m=scenario.origin_y_m,
        cell_size_m=scenario.cell_size_m,
        altitude_m=scenario.altitude_m,
        shore_antenna_height_m=scenario.shore_antenna_height_m,
        shore_cell=scenario.motion.shore_base_cell,
        wind=wind,
        buoys=buoys,
        residuals=tuple(residuals),
        buoy_link=scenario.buoy_to_uav,
        shore_link=scenario.uav_to_shore,
        min_distance_m=scenario.link_min_distance_m,
        max_distance_m=scenario.link_max_distance_m,
    )
