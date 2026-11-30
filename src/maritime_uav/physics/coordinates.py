"""Local metre frame aligned with ``GridCoord``.

Column increases east and row increases south. The origin ``(x0, y0)`` is the
outer northwest corner of cell ``(0, 0)``. A cell owns a half-open rectangle:
``x`` in ``[x0 + col * L, x0 + (col + 1) * L)`` and ``y`` in
``(y0 - (row + 1) * L, y0 - row * L]``. Positions outside that covered set
have no cell.
"""

from __future__ import annotations

import math

from maritime_uav.core.types import GridCoord


def cell_center_m(
    cell: GridCoord,
    *,
    origin_x_m: float,
    origin_y_m: float,
    cell_size_m: float,
    altitude_m: float,
) -> tuple[float, float, float]:
    """Return the cell-centre coordinates ``(x east, y north, z up)``."""

    x_m = origin_x_m + (cell.col + 0.5) * cell_size_m
    y_m = origin_y_m - (cell.row + 0.5) * cell_size_m
    return (x_m, y_m, altitude_m)


def cell_of_xy(
    x_m: float,
    y_m: float,
    *,
    origin_x_m: float,
    origin_y_m: float,
    cell_size_m: float,
    grid_rows: int,
    grid_cols: int,
) -> GridCoord | None:
    """Map a horizontal position to a cell, or ``None`` when it is outside."""

    col = math.floor((x_m - origin_x_m) / cell_size_m)
    row = math.floor((origin_y_m - y_m) / cell_size_m)
    if row < 0 or col < 0 or row >= grid_rows or col >= grid_cols:
        return None
    return GridCoord(row, col)
