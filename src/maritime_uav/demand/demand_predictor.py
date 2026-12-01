"""Explicit regional information-demand forecast.

Candidate routes say which future task will use which layer in which cell.
Arrival counts are a separate cell-level term. The fused number can rank a
sensing candidate later. It is not added to the delivery reward, and it does
not decide whether a detour is worth flying.
"""

from __future__ import annotations

import math
from collections import defaultdict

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
    VisitCount,
    format_buoy_subject,
    format_cell_subject,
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
    are rejected. Routes that name a packet are dropped when that packet is
    missing, already at the shore, expired, or lost, or when the route's last
    cell is after ``deadline_step``. A last cell on the deadline remains.
    The surviving routes of one task then share weight ``1/n``.

    Wind is recorded on every route cell. The first collect cell also records
    that buoy's position and the buoy-to-UAV link. The first upload cell
    records the UAV-to-shore link. ``route_demand`` sums those weights.
    ``history_demand`` is the raw arrival count when ``visit_counts`` was
    supplied, including an empty tuple. ``None`` leaves the history term out
    and still returns the route forecast. History is not copied onto each
    layer.
    """

    def __init__(self, *, route_weight: float = 1.0, history_weight: float = 1.0) -> None:
        self.route_weight = _nonnegative("route_weight", route_weight)
        self.history_weight = _nonnegative("history_weight", history_weight)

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
        routes = _unique_routes(resources.routes)
        packets = {item.packet_id: item for item in resources.packets}
        active = [route for route in routes if _route_is_active(route, packets)]
        counts = _arrival_counts(resources.visit_counts)
        return _forecast(active, counts, self.route_weight, self.history_weight)


def _nonnegative(name: str, value: object) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise DemandForecastError(f"{name} must be finite and non-negative")
    return number


def _unique_routes(routes: tuple[TaskRoute, ...]) -> tuple[TaskRoute, ...]:
    if not isinstance(routes, tuple):
        raise TypeError("routes must be a tuple")
    seen: dict[str, TaskRoute] = {}
    ordered: list[TaskRoute] = []
    for route in routes:
        if not isinstance(route, TaskRoute):
            raise TypeError("route must be a TaskRoute")
        _require_route(route)
        previous = seen.get(route.route_id)
        if previous is None:
            seen[route.route_id] = route
            ordered.append(route)
        elif previous != route:
            raise DemandForecastError(f"route_conflict:{route.route_id}")
    return tuple(ordered)


def _require_route(route: TaskRoute) -> None:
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
    _require_marker(route, "collect_cell", route.collect_cell)
    _require_marker(route, "upload_cell", route.upload_cell)
    if route.packet_id is not None and (
        type(route.packet_id) is not str or not route.packet_id
    ):
        raise DemandForecastError(f"invalid_packet_id:{route.route_id}")
    if route.uav_id is not None and (type(route.uav_id) is not str or not route.uav_id):
        raise DemandForecastError(f"invalid_uav_id:{route.route_id}")
    if route.collect_cell is not None and (
        type(route.buoy_id) is not str or not route.buoy_id
    ):
        raise DemandForecastError(f"missing_buoy:{route.route_id}")


def _require_marker(route: TaskRoute, label: str, cell: GridCoord | None) -> None:
    if cell is None:
        return
    if not isinstance(cell, GridCoord):
        raise TypeError(f"{label} must be a GridCoord")
    if cell not in route.cells:
        raise DemandForecastError(f"{label}_off_route:{route.route_id}")


def _route_is_active(route: TaskRoute, packets: dict[str, DataPacket]) -> bool:
    if route.packet_id is None:
        return True
    packet = packets.get(route.packet_id)
    if packet is None or packet.location in _TERMINAL:
        return False
    last_step = route.start_step + len(route.cells) - 1
    return last_step <= packet.deadline_step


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
    if route.collect_cell is not None:
        buoy_id = route.buoy_id
        if type(buoy_id) is not str:
            raise DemandForecastError(f"missing_buoy:{route.route_id}")
        index = route.cells.index(route.collect_cell)
        step = route.start_step + index
        tagged.append(
            (
                route.collect_cell,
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
                route.collect_cell,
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
    if route.upload_cell is not None:
        index = route.cells.index(route.upload_cell)
        step = route.start_step + index
        tagged.append(
            (
                route.upload_cell,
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
