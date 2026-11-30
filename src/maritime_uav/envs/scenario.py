"""Motion-scenario loading for the two-UAV grid.

This loader reads one motion scenario file. It does not merge model or
planner YAML, and it does not fill unset physical parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from maritime_uav.core.types import GridCoord, TaskRoute, is_legal_route
from maritime_uav.envs.errors import MotionConfigError

POST_TAKEOFF_PLACEMENT = "post_takeoff_motion_snapshot"


@dataclass(frozen=True, slots=True)
class MotionScenario:
    """Discrete motion settings for a post-takeoff test snapshot.

    ``battery_placeholder`` is copied onto each vehicle and is never treated
    as watt-hours or state of charge. ``placement`` must stay
    ``post_takeoff_motion_snapshot``: the two initial cells are not two
    bases, and takeoff scheduling is not implemented.
    """

    name: str
    grid_rows: int
    grid_cols: int
    uavs: tuple[tuple[str, GridCoord], ...]
    shore_base_cell: GridCoord
    blocked_cells: tuple[GridCoord, ...]
    max_motion_steps: int
    seed: int
    battery_placeholder: float
    battery_placeholder_meaning: str
    routes: tuple[TaskRoute, ...] = ()
    placement: str = POST_TAKEOFF_PLACEMENT

    def __post_init__(self) -> None:
        if self.placement != POST_TAKEOFF_PLACEMENT:
            raise MotionConfigError(
                "placement must be post_takeoff_motion_snapshot"
            )
        _require_int("grid_rows", self.grid_rows, minimum=1)
        _require_int("grid_cols", self.grid_cols, minimum=1)
        _require_int("max_motion_steps", self.max_motion_steps, minimum=1)
        _require_int("seed", self.seed)
        if isinstance(self.battery_placeholder, bool) or not isinstance(
            self.battery_placeholder, (int, float)
        ):
            raise MotionConfigError("battery_placeholder must be a real number")
        if not math.isfinite(float(self.battery_placeholder)):
            raise MotionConfigError("battery_placeholder must be finite")
        if not isinstance(self.battery_placeholder_meaning, str) or not (
            self.battery_placeholder_meaning.strip()
        ):
            raise MotionConfigError("battery_placeholder_meaning must be text")
        if len(self.uavs) != 2:
            raise MotionConfigError("a motion scenario needs exactly two UAVs")
        ids: list[str] = []
        cells: list[GridCoord] = []
        for uav_id, cell in self.uavs:
            if not isinstance(uav_id, str) or not uav_id:
                raise MotionConfigError("UAV ids must be non-empty strings")
            _require_cell(f"uav {uav_id}", cell)
            if not _inside(self, cell):
                raise MotionConfigError(f"initial cell is outside the grid: {uav_id}")
            ids.append(uav_id)
            cells.append(cell)
        if len(set(ids)) != 2:
            raise MotionConfigError("UAV ids must be unique")
        if cells[0] == cells[1]:
            raise MotionConfigError("the two UAVs must start on different cells")
        _require_cell("shore_base_cell", self.shore_base_cell)
        if not _inside(self, self.shore_base_cell):
            raise MotionConfigError("shore_base_cell is outside the grid")
        blocked: list[GridCoord] = []
        for cell in self.blocked_cells:
            _require_cell("blocked_cells", cell)
            if not _inside(self, cell):
                raise MotionConfigError("a blocked cell is outside the grid")
            blocked.append(cell)
        if len(set(blocked)) != len(blocked):
            raise MotionConfigError("blocked cells must be unique")
        blocked_set = set(blocked)
        if self.shore_base_cell in blocked_set:
            raise MotionConfigError("shore_base_cell cannot be blocked")
        for uav_id, cell in self.uavs:
            if cell in blocked_set:
                raise MotionConfigError(f"initial cell is blocked: {uav_id}")
        for route in self.routes:
            _require_route(self, route, blocked_set)

    @property
    def uav_ids(self) -> tuple[str, str]:
        return (self.uavs[0][0], self.uavs[1][0])


def load_motion_scenario(path: str | Path) -> MotionScenario:
    """Load and validate one motion scenario YAML file."""

    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise MotionConfigError(f"cannot read motion scenario: {source}") from exc
    except yaml.YAMLError as exc:
        raise MotionConfigError(f"invalid YAML in {source.name}") from exc
    if not isinstance(raw, dict):
        raise MotionConfigError("motion scenario root must be a mapping")
    if raw.get("mode") == "physical":
        raise MotionConfigError("use load_physical_scenario for mode physical")
    if raw.get("mode") == "mission":
        raise MotionConfigError("use load_mission_scenario for mode mission")
    return build_motion_scenario(raw)


def build_motion_scenario(raw: dict[str, Any]) -> MotionScenario:
    """Build a motion scenario from one already loaded document."""

    scenario = raw.get("scenario")
    if not isinstance(scenario, dict):
        raise MotionConfigError("scenario must be a mapping")
    try:
        return MotionScenario(
            name=_text(scenario, "name"),
            grid_rows=scenario["grid_rows"],
            grid_cols=scenario["grid_cols"],
            uavs=_uavs(scenario.get("uavs")),
            shore_base_cell=_coord(scenario.get("shore_base_cell"), "shore_base_cell"),
            blocked_cells=_blocked(scenario.get("blocked_cells", [])),
            max_motion_steps=scenario["max_motion_steps"],
            seed=scenario["seed"],
            battery_placeholder=scenario["battery_placeholder"],
            battery_placeholder_meaning=_text(raw, "battery_placeholder_meaning"),
            routes=_routes(scenario),
            placement=_text(raw, "placement"),
        )
    except KeyError as exc:
        raise MotionConfigError(f"missing motion field: {exc.args[0]}") from exc
    except TypeError as exc:
        raise MotionConfigError("motion scenario has the wrong shape") from exc


def _require_int(name: str, value: object, minimum: int | None = None) -> None:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise MotionConfigError(f"{name} must be an integer")


def _require_cell(name: str, value: object) -> None:
    """Check a cell before bounds, distance, or set lookup.

    Both components must be real Python integers. Booleans, floats, and
    numeric strings are rejected even when a ``GridCoord`` already exists.
    """

    if not isinstance(value, GridCoord):
        raise MotionConfigError(f"{name} must be a grid cell")
    _require_int(f"{name}.row", value.row)
    _require_int(f"{name}.col", value.col)


def _inside(scenario: MotionScenario, cell: GridCoord) -> bool:
    return 0 <= cell.row < scenario.grid_rows and 0 <= cell.col < scenario.grid_cols


def _text(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MotionConfigError(f"{key} must be text")
    return value


def _coord(value: object, name: str) -> GridCoord:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        row, col = value
    elif isinstance(value, dict) and set(value) == {"row", "col"}:
        row, col = value["row"], value["col"]
    else:
        raise MotionConfigError(f"{name} must have row and col")
    cell = GridCoord(row, col)
    _require_cell(name, cell)
    return cell


def _uavs(value: object) -> tuple[tuple[str, GridCoord], ...]:
    if not isinstance(value, list):
        raise MotionConfigError("uavs must be a list")
    parsed: list[tuple[str, GridCoord]] = []
    for item in value:
        if not isinstance(item, dict):
            raise MotionConfigError("each UAV entry must be a mapping")
        uav_id = item.get("id")
        if not isinstance(uav_id, str):
            raise MotionConfigError("each UAV needs a string id")
        parsed.append(
            (
                uav_id,
                _coord({"row": item.get("row"), "col": item.get("col")}, f"uav {uav_id}"),
            )
        )
    return tuple(parsed)


def _blocked(value: object) -> tuple[GridCoord, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise MotionConfigError("blocked_cells must be a list")
    return tuple(
        _coord(item, f"blocked_cells[{index}]") for index, item in enumerate(value)
    )


def _routes(scenario: dict[str, Any]) -> tuple[TaskRoute, ...]:
    routes: list[TaskRoute] = []
    for route_id in ("direct_route", "refresh_route"):
        if route_id not in scenario:
            continue
        raw = scenario[route_id]
        if not isinstance(raw, list) or not raw:
            raise MotionConfigError(f"{route_id} must be a non-empty list")
        cells = tuple(
            _coord(item, f"{route_id}[{index}]") for index, item in enumerate(raw)
        )
        routes.append(TaskRoute(route_id, cells))
    return tuple(routes)


def _require_route(
    scenario: MotionScenario,
    route: object,
    blocked_set: set[GridCoord],
) -> None:
    if not isinstance(route, TaskRoute):
        raise MotionConfigError("each route must be a TaskRoute")
    if type(route.route_id) is not str or not route.route_id:
        raise MotionConfigError("route id must be a non-empty string")
    label = f"route {route.route_id}"
    if not isinstance(route.cells, tuple):
        raise MotionConfigError(f"{label} cells must be a tuple")
    if not route.cells:
        raise MotionConfigError(f"{label} is empty")
    for index, cell in enumerate(route.cells):
        _require_cell(f"{label}[{index}]", cell)
    for cell in route.cells:
        if not _inside(scenario, cell):
            raise MotionConfigError(
                f"{label} leaves the grid at {cell.row},{cell.col}"
            )
    if not is_legal_route(route.cells):
        raise MotionConfigError(f"{label} is not four-connected")
    for cell in route.cells:
        if cell in blocked_set:
            raise MotionConfigError(
                f"{label} enters blocked cell {cell.row},{cell.col}"
            )
