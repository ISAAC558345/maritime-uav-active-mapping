"""Public parameters that initialize the shore probabilistic map.

The map storage grid (``cell_size_m``, ``grid_rows``, ``grid_cols``) is
decoupled from continuous UAV flight paths: changing the storage grid cell size
changes only how posterior estimates are binned and correlated, never the
physical length or duration of any flight leg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from maritime_uav.core.types import SHORE_BASE_ID, GridCoord, Point2D
from maritime_uav.mapping.errors import MapUpdateError
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import LinkClassParameters
from maritime_uav.physics.world import BuoySpec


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
    """One public residual field: direction, remote object, and radio parameters."""

    direction: str
    remote_id: str
    parameters: LinkClassParameters


@dataclass(frozen=True, slots=True)
class MapPrior:
    """Public map prior constructed purely from configuration (never hidden state)."""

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

    def cell_for_point(self, point: Point2D) -> GridCoord:
        """Map any continuous coordinate to its containing or nearest storage cell."""

        exact = cell_of_xy(
            point.x_m,
            point.y_m,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
        )
        if exact is not None:
            return exact
        col = min(
            max(0, math.floor((point.x_m - self.origin_x_m) / self.cell_size_m)),
            self.grid_cols - 1,
        )
        row = min(
            max(0, math.floor((self.origin_y_m - point.y_m) / self.cell_size_m)),
            self.grid_rows - 1,
        )
        return GridCoord(int(row), int(col))

    def cell_index_for_point(self, point: Point2D) -> int:
        return self.cell_index(self.cell_for_point(point))

    @classmethod
    def from_geometry(
        cls,
        *,
        origin_x_m: float,
        origin_y_m: float,
        domain_width_m: float,
        domain_height_m: float,
        map_cell_size_m: float,
        altitude_m: float,
        shore_xy: Point2D,
        shore_antenna_height_m: float,
        buoy_antenna_height_m: float,
        wind_mean_east_mps: float,
        wind_mean_north_mps: float,
        wind_sigma_mps: float,
        wind_length_m: float,
        wind_tau_s: float,
        wind_noise_mps: float,
        buoy_specs: tuple[BuoySpec, ...],
        radar_range_noise_m: float,
        radar_azimuth_noise_rad: float,
        pilot_noise_db: float,
        buoy_link: LinkClassParameters,
        shore_link: LinkClassParameters,
        link_min_distance_m: float,
        link_max_distance_m: float,
    ) -> MapPrior:
        if map_cell_size_m <= 0.0:
            raise MapUpdateError("map_cell_size_m must be positive")
        grid_cols = max(1, math.ceil(domain_width_m / map_cell_size_m))
        grid_rows = max(1, math.ceil(domain_height_m / map_cell_size_m))
        cells: list[GridCoord] = []
        points: list[tuple[float, float]] = []
        for row in range(grid_rows):
            for col in range(grid_cols):
                cell = GridCoord(row, col)
                center = cell_center_m(
                    cell,
                    origin_x_m=origin_x_m,
                    origin_y_m=origin_y_m,
                    cell_size_m=map_cell_size_m,
                    altitude_m=altitude_m,
                )
                cells.append(cell)
                points.append((center[0], center[1]))

        buoys: list[BuoyPrior] = []
        links: list[LinkPrior] = []
        for spec in buoy_specs:
            located = cell_of_xy(
                spec.anchor_x_m,
                spec.anchor_y_m,
                origin_x_m=origin_x_m,
                origin_y_m=origin_y_m,
                cell_size_m=map_cell_size_m,
                grid_rows=grid_rows,
                grid_cols=grid_cols,
            )
            if located is None:
                c_idx = min(max(0, math.floor((spec.anchor_x_m - origin_x_m) / map_cell_size_m)), grid_cols - 1)
                r_idx = min(max(0, math.floor((origin_y_m - spec.anchor_y_m) / map_cell_size_m)), grid_rows - 1)
                located = GridCoord(int(r_idx), int(c_idx))
            buoys.append(
                BuoyPrior(
                    buoy_id=spec.buoy_id,
                    anchor=located,
                    anchor_x_m=spec.anchor_x_m,
                    anchor_y_m=spec.anchor_y_m,
                    antenna_height_m=buoy_antenna_height_m,
                    radius_m=spec.radius_m,
                    sigma_m=spec.sigma_m,
                    tau_s=spec.tau_s,
                )
            )
            links.append(LinkPrior("buoy_to_uav", spec.buoy_id, buoy_link))
        links.append(LinkPrior("uav_to_shore", SHORE_BASE_ID, shore_link))

        return cls(
            cells=tuple(cells),
            points_xy=tuple(points),
            origin_x_m=origin_x_m,
            origin_y_m=origin_y_m,
            cell_size_m=map_cell_size_m,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            altitude_m=altitude_m,
            wind_mean_east_mps=wind_mean_east_mps,
            wind_mean_north_mps=wind_mean_north_mps,
            wind_sigma_mps=wind_sigma_mps,
            wind_length_m=wind_length_m,
            wind_tau_s=wind_tau_s,
            wind_noise_mps=wind_noise_mps,
            buoys=tuple(buoys),
            radar_range_noise_m=radar_range_noise_m,
            radar_azimuth_noise_rad=radar_azimuth_noise_rad,
            pilot_noise_db=pilot_noise_db,
            link_min_distance_m=link_min_distance_m,
            link_max_distance_m=link_max_distance_m,
            links=tuple(links),
            shore_xyz=(shore_xy.x_m, shore_xy.y_m, shore_antenna_height_m),
        )
