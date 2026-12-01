"""Public parameters that initialise the shared map.

The prior uses scenario configuration only. It does not read a seed, a latent
draw, a residual value, or any other hidden simulator state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from maritime_uav.core.types import SHORE_BASE_ID, GridCoord
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import LinkClassParameters


@dataclass(frozen=True, slots=True)
class BuoyPrior:
    """Known buoy identity, metric anchor, and public motion parameters."""

    buoy_id: str
    anchor: GridCoord
    anchor_x_m: float
    anchor_y_m: float
    antenna_height_m: float
    radius_m: float
    sigma_m: float
    tau_s: float


@dataclass(frozen=True, slots=True)
class LinkPrior:
    """One public residual field: a direction, a remote object, and its radio class."""

    direction: str
    remote_id: str
    parameters: LinkClassParameters


@dataclass(frozen=True, slots=True)
class MapPrior:
    """Everything the filter may know before the first observation."""

    cells: tuple[GridCoord, ...]
    points_xy: tuple[tuple[float, float], ...]
    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    grid_rows: int
    grid_cols: int
    altitude_m: float
    wind_mean_east_mps: float
    wind_mean_north_mps: float
    wind_sigma_mps: float
    wind_length_m: float
    wind_tau_s: float
    wind_noise_mps: float
    buoys: tuple[BuoyPrior, ...]
    radar_range_noise_m: float
    radar_azimuth_noise_rad: float
    pilot_noise_db: float
    link_min_distance_m: float
    link_max_distance_m: float
    links: tuple[LinkPrior, ...]
    shore_xyz: tuple[float, float, float]
    decision_period_s: float

    def cell_index(self, cell: GridCoord) -> int:
        try:
            return self.cells.index(cell)
        except ValueError as exc:
            raise MapUpdateError(f"unknown_cell:{cell.row}:{cell.col}") from exc

    def uav_xyz(self, cell: GridCoord) -> tuple[float, float, float]:
        return cell_center_m(
            cell,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            altitude_m=self.altitude_m,
        )

    @classmethod
    def from_mission(cls, scenario: MissionScenario) -> MapPrior:
        physical = scenario.physical
        cells: list[GridCoord] = []
        points: list[tuple[float, float]] = []
        for row in range(physical.motion.grid_rows):
            for col in range(physical.motion.grid_cols):
                cell = GridCoord(row, col)
                center = cell_center_m(
                    cell,
                    origin_x_m=physical.origin_x_m,
                    origin_y_m=physical.origin_y_m,
                    cell_size_m=physical.cell_size_m,
                    altitude_m=physical.altitude_m,
                )
                cells.append(cell)
                points.append((center[0], center[1]))
        buoys: list[BuoyPrior] = []
        links: list[LinkPrior] = []
        for spec in physical.buoys:
            located = cell_of_xy(
                spec.anchor_x_m,
                spec.anchor_y_m,
                origin_x_m=physical.origin_x_m,
                origin_y_m=physical.origin_y_m,
                cell_size_m=physical.cell_size_m,
                grid_rows=physical.motion.grid_rows,
                grid_cols=physical.motion.grid_cols,
            )
            if located is None:
                column = math.floor((spec.anchor_x_m - physical.origin_x_m) / physical.cell_size_m)
                row = math.floor((physical.origin_y_m - spec.anchor_y_m) / physical.cell_size_m)
                located = GridCoord(int(row), int(column))
            buoys.append(
                BuoyPrior(
                    buoy_id=spec.buoy_id,
                    anchor=located,
                    anchor_x_m=spec.anchor_x_m,
                    anchor_y_m=spec.anchor_y_m,
                    antenna_height_m=physical.buoy_antenna_height_m,
                    radius_m=spec.radius_m,
                    sigma_m=spec.sigma_m,
                    tau_s=spec.tau_s,
                )
            )
            links.append(LinkPrior("buoy_to_uav", spec.buoy_id, physical.buoy_to_uav))
        links.append(LinkPrior("uav_to_shore", SHORE_BASE_ID, physical.uav_to_shore))
        shore = cell_center_m(
            physical.motion.shore_base_cell,
            origin_x_m=physical.origin_x_m,
            origin_y_m=physical.origin_y_m,
            cell_size_m=physical.cell_size_m,
            altitude_m=physical.shore_antenna_height_m,
        )
        period = (
            physical.cell_size_m / physical.ground_speed_mps
            + physical.sense_duration_s
            + physical.communicate_duration_s
        )
        return cls(
            cells=tuple(cells),
            points_xy=tuple(points),
            origin_x_m=physical.origin_x_m,
            origin_y_m=physical.origin_y_m,
            cell_size_m=physical.cell_size_m,
            grid_rows=physical.motion.grid_rows,
            grid_cols=physical.motion.grid_cols,
            altitude_m=physical.altitude_m,
            wind_mean_east_mps=physical.wind_mean_east_mps,
            wind_mean_north_mps=physical.wind_mean_north_mps,
            wind_sigma_mps=physical.wind_sigma_mps,
            wind_length_m=physical.wind_length_m,
            wind_tau_s=physical.wind_tau_s,
            wind_noise_mps=scenario.wind_noise_mps,
            buoys=tuple(buoys),
            radar_range_noise_m=scenario.radar_range_noise_m,
            radar_azimuth_noise_rad=scenario.radar_azimuth_noise_rad,
            pilot_noise_db=scenario.pilot_noise_db,
            link_min_distance_m=physical.link_min_distance_m,
            link_max_distance_m=physical.link_max_distance_m,
            links=tuple(links),
            shore_xyz=shore,
            decision_period_s=period,
        )
