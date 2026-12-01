"""Explicit regional information-demand forecast.

Candidate routes say which future task will use which layer in which cell.
Arrival counts are a separate cell-level term. The fused number can rank a
sensing candidate later. It is not added to the delivery reward, and it does
not decide whether a detour is worth flying.
"""

from __future__ import annotations

import math
from collections import defaultdict

from dataclasses import replace

from maritime_uav.core.types import (
    SHORE_BASE_ID,
    BeliefState,
    DataPacket,
    DemandUse,
    GridCoord,
    MapLayerKind,
    PacketLocation,
    RegionDemand,
    TaskResourceState,
    TaskRoute,
    UAVMode,
    VisitCount,
    format_buoy_subject,
    format_cell_subject,
    is_legal_route,
)

_TERMINAL = frozenset(
    {
        PacketLocation.AT_SHORE_BASE,
        PacketLocation.EXPIRED,
        PacketLocation.LOST,
    }
)
_LAYER_RANK = {
    MapLayerKind.WIND: 0,
    MapLayerKind.BUOY_POSITION: 1,
    MapLayerKind.LINK: 2,
}


class DemandForecastError(ValueError):
    """A candidate route or demand weight cannot be forecast."""


class RouteDemandPredictor:
    """Forecast cell demand from explicit routes and optional arrival counts.

    Identical copies of one ``route_id`` are one route. Conflicting copies
    are rejected. A route must be four-connected. When a grid is supplied,
    it must also stay inside that grid and off blocked cells. Service events
    use route indices, so a repeated cell can collect and upload at different
    steps. A new collection is uploaded at least one step later. The deadline
    is the upload step, and a step equal to the deadline remains valid.

    Events before ``resources.step`` are not emitted. A packet still at its
    buoy needs a future collection by an active UAV. A cached packet stays
    with its holder and is not collected again. A route assigned to a UAV is
    kept only when that UAV is standing on the first remaining cell, so a
    vehicle that has left the route does not keep a stale suffix. The
    surviving routes of one task then share weight ``1/n``.

    Wind is recorded on every remaining route cell. The collection index also
    records that buoy's position and the buoy-to-UAV link. The upload index
    records the UAV-to-shore link. ``route_demand`` sums those weights.
    ``history_demand`` is the raw arrival count when ``visit_counts`` was
    supplied, including an empty tuple. ``None`` leaves the history term out
    and still returns the route forecast. History is not copied onto each
    layer.
    """

    def __init__(
        self,
        *,
        route_weight: float = 1.0,
        history_weight: float = 1.0,
        grid_rows: int | None = None,
        grid_cols: int | None = None,
        blocked_cells: tuple[GridCoord, ...] = (),
    ) -> None:
        self.route_weight = _nonnegative("route_weight", route_weight)
        self.history_weight = _nonnegative("history_weight", history_weight)
        self._grid = _grid(grid_rows, grid_cols, blocked_cells)

    def predict(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
    ) -> tuple[RegionDemand, ...]:
        if not isinstance(belief, BeliefState):
            raise TypeError("belief must be a BeliefState")
        if not isinstance(resources, TaskResourceState):
            raise TypeError("resources must be a TaskResourceState")
        del belief
        if type(resources.step) is not int or resources.step < 0:
            raise DemandForecastError("resources step must be a non-negative int")
        routes = _unique_routes(resources.routes, self._grid)
        packets = {item.packet_id: item for item in resources.packets}
        active = [
            prepared
            for route in routes
            if (prepared := _prepare(route, resources, packets)) is not None
        ]
        counts = _arrival_counts(resources.visit_counts)
        return _forecast(active, counts, self.route_weight, self.history_weight)


def _nonnegative(name: str, value: object) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise DemandForecastError(f"{name} must be finite and non-negative")
    return number


def _grid(
    rows: int | None,
    cols: int | None,
    blocked: tuple[GridCoord, ...],
) -> tuple[int, int, frozenset[GridCoord]] | None:
    if rows is None and cols is None and not blocked:
        return None
    if type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0:
        raise DemandForecastError("grid_rows and grid_cols must be positive integers")
    if not isinstance(blocked, tuple):
        raise TypeError("blocked_cells must be a tuple")
    cells: set[GridCoord] = set()
    for cell in blocked:
        if not isinstance(cell, GridCoord):
            raise TypeError("blocked cell must be a GridCoord")
        if not (0 <= cell.row < rows and 0 <= cell.col < cols):
            raise DemandForecastError(f"blocked_cell_outside:{cell.row},{cell.col}")
        cells.add(cell)
    return (rows, cols, frozenset(cells))


def _unique_routes(
    routes: tuple[TaskRoute, ...],
    grid: tuple[int, int, frozenset[GridCoord]] | None,
) -> tuple[TaskRoute, ...]:
    if not isinstance(routes, tuple):
        raise TypeError("routes must be a tuple")
    seen: dict[str, TaskRoute] = {}
    ordered: list[TaskRoute] = []
    for route in routes:
        if not isinstance(route, TaskRoute):
            raise TypeError("route must be a TaskRoute")
        normalized = _normalize(route, grid)
        previous = seen.get(normalized.route_id)
        if previous is None:
            seen[normalized.route_id] = normalized
            ordered.append(normalized)
        elif previous != normalized:
            raise DemandForecastError(f"route_conflict:{normalized.route_id}")
    return tuple(ordered)


def _normalize(
    route: TaskRoute,
    grid: tuple[int, int, frozenset[GridCoord]] | None,
) -> TaskRoute:
    if type(route.route_id) is not str or not route.route_id:
        raise DemandForecastError("route_id must be a non-empty string")
    if type(route.start_step) is not int or route.start_step < 0:
        raise DemandForecastError(f"invalid_start_step:{route.route_id}")
    if type(route.task_id) is not str:
        raise DemandForecastError(f"invalid_task_id:{route.route_id}")
    if not isinstance(route.cells, tuple) or not route.cells:
        raise DemandForecastError(f"empty_route:{route.route_id}")
    for cell in route.cells:
        if not isinstance(cell, GridCoord):
            raise TypeError(f"route {route.route_id} cell must be a GridCoord")
    if not is_legal_route(route.cells):
        raise DemandForecastError(f"route_not_four_connected:{route.route_id}")
    if grid is not None:
        rows, cols, blocked = grid
        for cell in route.cells:
            if not (0 <= cell.row < rows and 0 <= cell.col < cols):
                raise DemandForecastError(
                    f"route_outside:{route.route_id}:{cell.row},{cell.col}"
                )
            if cell in blocked:
                raise DemandForecastError(
                    f"blocked_cell:{route.route_id}:{cell.row},{cell.col}"
                )
    if route.packet_id is not None and (
        type(route.packet_id) is not str or not route.packet_id
    ):
        raise DemandForecastError(f"invalid_packet_id:{route.route_id}")
    if route.uav_id is not None and (type(route.uav_id) is not str or not route.uav_id):
        raise DemandForecastError(f"invalid_uav_id:{route.route_id}")
    collect_index = _service_index(route, "collect", route.collect_cell, route.collect_index)
    upload_index = _service_index(route, "upload", route.upload_cell, route.upload_index)
    if collect_index is not None and upload_index is not None and upload_index <= collect_index:
        raise DemandForecastError(f"upload_before_collection:{route.route_id}")
    if collect_index is not None and (type(route.buoy_id) is not str or not route.buoy_id):
        raise DemandForecastError(f"missing_buoy:{route.route_id}")
    return replace(
        route,
        collect_index=collect_index,
        upload_index=upload_index,
        collect_cell=None if collect_index is None else route.cells[collect_index],
        upload_cell=None if upload_index is None else route.cells[upload_index],
    )


def _service_index(
    route: TaskRoute,
    label: str,
    cell: GridCoord | None,
    index: int | None,
) -> int | None:
    if cell is None and index is None:
        return None
    if index is not None and (type(index) is not int or index < 0 or index >= len(route.cells)):
        raise DemandForecastError(f"invalid_{label}_index:{route.route_id}")
    if cell is not None and not isinstance(cell, GridCoord):
        raise TypeError(f"{label}_cell must be a GridCoord")
    if index is None:
        assert cell is not None
        matches = [position for position, item in enumerate(route.cells) if item == cell]
        if not matches:
            raise DemandForecastError(f"{label}_cell_off_route:{route.route_id}")
        if len(matches) != 1:
            raise DemandForecastError(f"ambiguous_{label}_index:{route.route_id}")
        return matches[0]
    if cell is not None and route.cells[index] != cell:
        raise DemandForecastError(f"{label}_index_mismatch:{route.route_id}")
    return index


def _prepare(
    route: TaskRoute,
    resources: TaskResourceState,
    packets: dict[str, DataPacket],
) -> TaskRoute | None:
    packet = None if route.packet_id is None else packets.get(route.packet_id)
    if route.packet_id is not None:
        if packet is None or packet.location in _TERMINAL:
            return None
        if not _assigned(route, resources, packet):
            return None
        if not _meets_deadline(route, packet):
            return None
        if not _packet_schedule(route, packet, resources.step):
            return None
    suffix = _suffix(route, resources.step)
    if suffix is None or not _standing_on_suffix(suffix, resources):
        return None
    return suffix


def _standing_on_suffix(route: TaskRoute, resources: TaskResourceState) -> bool:
    """A named UAV can fly the suffix only from its first remaining cell."""

    if route.uav_id is None:
        return True
    vehicle = next((item for item in resources.uavs if item.uav_id == route.uav_id), None)
    return vehicle is not None and vehicle.cell == route.cells[0]


def _assigned(route: TaskRoute, resources: TaskResourceState, packet: DataPacket) -> bool:
    if route.buoy_id is not None and route.buoy_id != packet.source_buoy_id:
        return False
    if route.uav_id is None:
        return False
    vehicle = next((item for item in resources.uavs if item.uav_id == route.uav_id), None)
    if vehicle is None or vehicle.mode is not UAVMode.ON_MISSION:
        return False
    if packet.location is PacketLocation.IN_UAV_CACHE and packet.holder_id != route.uav_id:
        return False
    return True


def _meets_deadline(route: TaskRoute, packet: DataPacket) -> bool:
    upload_step = _event_step(route, route.upload_index)
    collect_step = _event_step(route, route.collect_index)
    if upload_step is not None:
        return upload_step <= packet.deadline_step
    if collect_step is not None:
        return collect_step <= packet.deadline_step
    return True


def _packet_schedule(route: TaskRoute, packet: DataPacket, step: int) -> bool:
    collect_step = _event_step(route, route.collect_index)
    upload_step = _event_step(route, route.upload_index)
    if packet.location is PacketLocation.AT_BUOY:
        return collect_step is not None and collect_step >= step
    if packet.location is PacketLocation.IN_UAV_CACHE:
        if collect_step is not None and collect_step >= step:
            return False
        return upload_step is not None and upload_step >= step
    return False


def _event_step(route: TaskRoute, index: int | None) -> int | None:
    if index is None:
        return None
    return route.start_step + index


def _suffix(route: TaskRoute, step: int) -> TaskRoute | None:
    offset = 0 if route.start_step >= step else step - route.start_step
    if offset >= len(route.cells):
        return None
    collect_index = _future_index(route.collect_index, offset)
    upload_index = _future_index(route.upload_index, offset)
    if route.packet_id is not None and collect_index is None and upload_index is None:
        return None
    cells = route.cells[offset:]
    return replace(
        route,
        cells=cells,
        start_step=route.start_step + offset,
        collect_index=collect_index,
        upload_index=upload_index,
        collect_cell=None if collect_index is None else cells[collect_index],
        upload_cell=None if upload_index is None else cells[upload_index],
    )


def _future_index(index: int | None, offset: int) -> int | None:
    if index is None or index < offset:
        return None
    return index - offset


def _arrival_counts(
    visits: tuple[VisitCount, ...] | None,
) -> dict[GridCoord, int] | None:
    if visits is None:
        return None
    if not isinstance(visits, tuple):
        raise TypeError("visit_counts must be a tuple or None")
    counts: dict[GridCoord, int] = {}
    for item in visits:
        if not isinstance(item, VisitCount):
            raise TypeError("visit count must be a VisitCount")
        if not isinstance(item.cell, GridCoord):
            raise TypeError("visit cell must be a GridCoord")
        if type(item.count) is not int or item.count < 0:
            raise DemandForecastError(
                f"invalid_visit_count:{item.cell.row},{item.cell.col}"
            )
        if item.cell in counts:
            raise DemandForecastError(f"visit_conflict:{item.cell.row},{item.cell.col}")
        counts[item.cell] = item.count
    return counts


def _task_id(route: TaskRoute) -> str:
    if route.task_id:
        return route.task_id
    if route.packet_id:
        return route.packet_id
    return route.route_id


def _shares(routes: list[TaskRoute]) -> list[tuple[TaskRoute, float]]:
    groups: dict[str, list[TaskRoute]] = defaultdict(list)
    for route in routes:
        groups[_task_id(route)].append(route)
    weighted: list[tuple[TaskRoute, float]] = []
    for members in groups.values():
        share = 1.0 / len(members)
        weighted.extend((route, share) for route in members)
    return weighted


def _tagged(route: TaskRoute, weight: float) -> tuple[tuple[GridCoord, DemandUse], ...]:
    task_id = _task_id(route)
    tagged: list[tuple[GridCoord, DemandUse]] = []
    for index, cell in enumerate(route.cells):
        step = route.start_step + index
        tagged.append(
            (
                cell,
                DemandUse(
                    task_id,
                    route.route_id,
                    step,
                    MapLayerKind.WIND,
                    format_cell_subject(cell),
                    weight,
                ),
            )
        )
    if route.collect_index is not None:
        buoy_id = route.buoy_id
        if type(buoy_id) is not str:
            raise DemandForecastError(f"missing_buoy:{route.route_id}")
        cell = route.cells[route.collect_index]
        step = route.start_step + route.collect_index
        tagged.append(
            (
                cell,
                DemandUse(
                    task_id,
                    route.route_id,
                    step,
                    MapLayerKind.BUOY_POSITION,
                    format_buoy_subject(buoy_id),
                    weight,
                ),
            )
        )
        tagged.append(
            (
                cell,
                DemandUse(
                    task_id,
                    route.route_id,
                    step,
                    MapLayerKind.LINK,
                    f"link:buoy_to_uav:{buoy_id}",
                    weight,
                ),
            )
        )
    if route.upload_index is not None:
        cell = route.cells[route.upload_index]
        step = route.start_step + route.upload_index
        tagged.append(
            (
                cell,
                DemandUse(
                    task_id,
                    route.route_id,
                    step,
                    MapLayerKind.LINK,
                    f"link:uav_to_shore:{SHORE_BASE_ID}",
                    weight,
                ),
            )
        )
    return tuple(tagged)


def _forecast(
    routes: list[TaskRoute],
    counts: dict[GridCoord, int] | None,
    route_weight: float,
    history_weight: float,
) -> tuple[RegionDemand, ...]:
    uses: dict[GridCoord, list[DemandUse]] = defaultdict(list)
    support: dict[GridCoord, set[str]] = defaultdict(set)
    for route, share in _shares(routes):
        for cell, use in _tagged(route, share):
            uses[cell].append(use)
            support[cell].add(route.route_id)
    cells = set(uses)
    if counts is not None:
        cells.update(cell for cell, count in counts.items() if count > 0)
    records: list[RegionDemand] = []
    for cell in sorted(cells, key=lambda item: (item.row, item.col)):
        ordered = tuple(
            sorted(
                uses.get(cell, ()),
                key=lambda item: (
                    item.step,
                    _LAYER_RANK[item.layer],
                    item.subject,
                    item.route_id,
                ),
            )
        )
        route_demand = math.fsum(item.weight for item in ordered)
        known = counts is not None
        raw = 0 if counts is None else counts.get(cell, 0)
        history_demand = float(raw) if known else 0.0
        demand = route_weight * route_demand
        if known:
            demand += history_weight * history_demand
        records.append(
            RegionDemand(
                cell=cell,
                demand=demand,
                supporting_route_ids=tuple(sorted(support.get(cell, ()))),
                visit_count=raw,
                route_demand=route_demand,
                history_demand=history_demand,
                history_known=known,
                uses=ordered,
            )
        )
    return tuple(records)
