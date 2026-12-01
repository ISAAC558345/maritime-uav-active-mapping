"""Hand-calculated forecasts for route demand and arrival counts.

Expected demand values are written as literals. They are not produced by
calling ``RouteDemandPredictor``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from maritime_uav.core.types import (
    SHORE_BASE_ID,
    BeliefState,
    DataPacket,
    DemandUse,
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    PacketLocation,
    SenseRequest,
    TaskResourceState,
    TaskRoute,
    UAVAction,
    UAVMode,
    UAVState,
    VisitCount,
)
from maritime_uav.demand import DemandForecastError, RouteDemandPredictor
from maritime_uav.envs import (
    POST_TAKEOFF_PLACEMENT,
    GridMaritimeEnv,
    IllegalActionError,
    MotionScenario,
    PhasedMissionEnv,
    PhysicalEnvelopeError,
    PhysicalMaritimeEnv,
    load_mission_scenario,
)


def _load(name: str, filename: str) -> object:
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpers = _load("demand_physical_helpers", "test_physical_model.py")
mission = _load("demand_mission_helpers", "test_mission_delivery.py")

DIRECT = (GridCoord(0, 0), GridCoord(0, 1), GridCoord(0, 2), GridCoord(0, 2))
DETOUR = (
    GridCoord(0, 0),
    GridCoord(1, 0),
    GridCoord(1, 1),
    GridCoord(1, 2),
    GridCoord(0, 2),
    GridCoord(0, 2),
)
SHARE = 0.5


def candidate(route_id: str, cells: tuple[GridCoord, ...], **overrides: object) -> TaskRoute:
    values: dict[str, object] = {
        "task_id": "deliver-a",
        "packet_id": "pkt",
        "uav_id": "uav_0",
        "start_step": 1,
        "collect_cell": GridCoord(0, 2),
        "upload_cell": GridCoord(0, 2),
        "buoy_id": "buoy_a",
        "collect_index": 2 if cells is DIRECT else 4,
        "upload_index": 3 if cells is DIRECT else 5,
    }
    values.update(overrides)
    return TaskRoute(route_id, cells, **values)  # type: ignore[arg-type]


def packet(
    location: PacketLocation = PacketLocation.AT_BUOY,
    deadline: int = 6,
) -> DataPacket:
    if location is PacketLocation.AT_BUOY:
        holder = "buoy_a"
    elif location is PacketLocation.AT_SHORE_BASE:
        holder = SHORE_BASE_ID
    else:
        holder = "uav_0"
    return DataPacket("pkt", "buoy_a", 100, 2.0, 0, deadline, location, holder)


def resources(
    routes: tuple[TaskRoute, ...],
    visits: tuple[VisitCount, ...] | None,
    packets: tuple[DataPacket, ...] = (packet(),),
    *,
    step: int = 0,
    uavs: tuple[UAVState, ...] | None = None,
) -> TaskResourceState:
    if uavs is None:
        uavs = (UAVState("uav_0", GridCoord(0, 0), 1.0, (), UAVMode.ON_MISSION),)
    return TaskResourceState(step, uavs, packets, routes, visits)


def belief(step: int = 0) -> BeliefState:
    return BeliefState(step, (), (), (), ())


def predict(
    routes: tuple[TaskRoute, ...],
    visits: tuple[VisitCount, ...] | None,
    packets: tuple[DataPacket, ...] = (packet(),),
    *,
    step: int = 0,
    belief_step: int = 0,
    uavs: tuple[UAVState, ...] | None = None,
) -> tuple:
    predictor = RouteDemandPredictor(route_weight=1.0, history_weight=0.25)
    return predictor.predict(
        belief(belief_step),
        resources(routes, visits, packets, step=step, uavs=uavs),
    )


def use(route_id: str, step: int, layer: MapLayerKind, subject: str, weight: float) -> DemandUse:
    return DemandUse("deliver-a", route_id, step, layer, subject, weight)


def wind(route_id: str, step: int, row: int, col: int, weight: float = SHARE) -> DemandUse:
    return use(route_id, step, MapLayerKind.WIND, f"cell:{row}:{col}", weight)


def collect(route_id: str, step: int, weight: float = SHARE) -> tuple[DemandUse, DemandUse]:
    return (
        use(route_id, step, MapLayerKind.BUOY_POSITION, "buoy:buoy_a", weight),
        use(route_id, step, MapLayerKind.LINK, "link:buoy_to_uav:buoy_a", weight),
    )


def upload(route_id: str, step: int, weight: float = SHARE) -> DemandUse:
    return use(route_id, step, MapLayerKind.LINK, "link:uav_to_shore:shore_base", weight)


def both_routes() -> tuple[TaskRoute, TaskRoute]:
    return (candidate("direct", DIRECT), candidate("detour", DETOUR))


def test_both_routes_explain_the_cell_step_and_layer() -> None:
    # Direct collects at step 3 and uploads at step 4. Detour collects at
    # step 5 and uploads at step 6. Deadline 6 keeps both, so each route
    # weight is 1/2. The detour upload equals the deadline and remains valid.
    # Cell (0, 0) wind weights 0.5 + 0.5 = 1. History count 4 at weight 0.25
    # gives demand 1 + 1 = 2. A zero count is not a cell of its own.
    visits = (
        VisitCount(GridCoord(0, 0), 4),
        VisitCount(GridCoord(2, 0), 0),
        VisitCount(GridCoord(2, 2), 2),
    )
    forecast = predict(both_routes(), visits)
    later = predict(both_routes(), visits, belief_step=9)
    assert [item.cell for item in forecast] == [
        GridCoord(0, 0),
        GridCoord(0, 1),
        GridCoord(0, 2),
        GridCoord(1, 0),
        GridCoord(1, 1),
        GridCoord(1, 2),
        GridCoord(2, 2),
    ]
    assert forecast == later
    origin, flyby, work, side, middle, east, history_only = forecast

    assert origin.route_demand == 1.0
    assert origin.history_demand == 4.0
    assert origin.history_known is True
    assert origin.visit_count == 4
    assert origin.demand == 2.0
    assert origin.supporting_route_ids == ("detour", "direct")
    assert origin.uses == (
        wind("detour", 1, 0, 0),
        wind("direct", 1, 0, 0),
    )

    assert flyby.route_demand == 0.5
    assert flyby.history_demand == 0.0
    assert flyby.demand == 0.5
    assert flyby.visit_count == 0
    assert flyby.supporting_route_ids == ("direct",)
    assert flyby.uses == (wind("direct", 2, 0, 1),)

    assert work.route_demand == 5.0
    assert work.history_demand == 0.0
    assert work.demand == 5.0
    assert work.supporting_route_ids == ("detour", "direct")
    assert work.uses == (
        wind("direct", 3, 0, 2),
        *collect("direct", 3),
        wind("direct", 4, 0, 2),
        upload("direct", 4),
        wind("detour", 5, 0, 2),
        *collect("detour", 5),
        wind("detour", 6, 0, 2),
        upload("detour", 6),
    )

    assert side.uses == (wind("detour", 2, 1, 0),)
    assert side.demand == 0.5
    assert middle.uses == (wind("detour", 3, 1, 1),)
    assert middle.route_demand == 0.5
    assert east.uses == (wind("detour", 4, 1, 2),)
    assert east.demand == 0.5

    assert history_only.route_demand == 0.0
    assert history_only.history_demand == 2.0
    assert history_only.demand == 0.5
    assert history_only.visit_count == 2
    assert history_only.supporting_route_ids == ()
    assert history_only.uses == ()
    assert history_only.history_known is True


def test_duplicate_route_id_does_not_change_the_forecast() -> None:
    visits = (VisitCount(GridCoord(0, 0), 4),)
    forecast = predict(both_routes() + (candidate("direct", DIRECT),), visits)
    assert len(forecast) == 6
    origin = forecast[0]
    assert origin.cell == GridCoord(0, 0)
    assert origin.route_demand == 1.0
    assert origin.history_demand == 4.0
    assert origin.demand == 2.0
    assert origin.uses == (
        wind("detour", 1, 0, 0),
        wind("direct", 1, 0, 0),
    )
    assert forecast[2].cell == GridCoord(0, 2)
    assert forecast[2].route_demand == 5.0
    assert forecast[2].demand == 5.0


def test_history_changes_only_the_history_term() -> None:
    forecast = predict(both_routes(), (VisitCount(GridCoord(0, 0), 7),))
    origin = forecast[0]
    assert origin.cell == GridCoord(0, 0)
    assert origin.route_demand == 1.0
    assert origin.history_demand == 7.0
    assert origin.demand == 2.75
    assert origin.visit_count == 7
    assert origin.uses == (
        wind("detour", 1, 0, 0),
        wind("direct", 1, 0, 0),
    )
    assert forecast[1].cell == GridCoord(0, 1)
    assert forecast[1].route_demand == 0.5
    assert forecast[1].history_demand == 0.0
    assert forecast[1].demand == 0.5


def test_deadline_keeps_the_direct_route_and_drops_the_detour() -> None:
    # Direct uploads at step 4. Detour uploads at step 6. Deadline 5 drops
    # only the detour, and the remaining route takes the whole task weight.
    forecast = predict(both_routes(), (), (packet(deadline=5),))
    assert [item.cell for item in forecast] == [
        GridCoord(0, 0),
        GridCoord(0, 1),
        GridCoord(0, 2),
    ]
    assert forecast[0].route_demand == 1.0
    assert forecast[0].demand == 1.0
    assert forecast[0].history_known is True
    assert forecast[0].uses == (wind("direct", 1, 0, 0, 1.0),)
    assert forecast[2].route_demand == 5.0
    assert forecast[2].demand == 5.0
    assert forecast[2].uses == (
        wind("direct", 3, 0, 2, 1.0),
        *collect("direct", 3, 1.0),
        wind("direct", 4, 0, 2, 1.0),
        upload("direct", 4, 1.0),
    )
    assert all("detour" not in item.supporting_route_ids for item in forecast)


@pytest.mark.parametrize(
    "location",
    [PacketLocation.AT_SHORE_BASE, PacketLocation.EXPIRED, PacketLocation.LOST],
)
def test_finished_packet_drops_both_routes(location: PacketLocation) -> None:
    assert predict(both_routes(), (), (packet(location),)) == ()
    forecast = predict(
        both_routes(),
        (VisitCount(GridCoord(0, 0), 4),),
        (packet(location),),
    )
    assert len(forecast) == 1
    only = forecast[0]
    assert only.cell == GridCoord(0, 0)
    assert only.route_demand == 0.0
    assert only.history_demand == 4.0
    assert only.demand == 1.0
    assert only.uses == ()
    assert only.supporting_route_ids == ()


def test_missing_packet_drops_the_routes() -> None:
    assert predict(both_routes(), (), ()) == ()


def test_cached_packet_stays_with_its_holder() -> None:
    cached = packet(PacketLocation.IN_UAV_CACHE)
    assert predict(both_routes(), (), (cached,)) == ()
    holder = UAVState("uav_0", GridCoord(0, 0), 1.0, ("pkt",), UAVMode.ON_MISSION)
    other = UAVState("uav_1", GridCoord(1, 2), 1.0, (), UAVMode.ON_MISSION)
    own = candidate("direct", DIRECT, collect_cell=None, collect_index=None)
    stolen = candidate(
        "detour",
        DETOUR,
        uav_id="uav_1",
        collect_cell=None,
        collect_index=None,
    )
    forecast = predict((own, stolen), (), (cached,), uavs=(holder, other))
    assert [item.cell for item in forecast] == [
        GridCoord(0, 0),
        GridCoord(0, 1),
        GridCoord(0, 2),
    ]
    assert forecast[0].uses == (wind("direct", 1, 0, 0, 1.0),)
    assert forecast[2].uses == (
        wind("direct", 3, 0, 2, 1.0),
        wind("direct", 4, 0, 2, 1.0),
        upload("direct", 4, 1.0),
    )
    assert all(item.route_id == "direct" for record in forecast for item in record.uses)


def test_decision_step_omits_events_that_already_passed() -> None:
    holder = UAVState("uav_0", GridCoord(0, 2), 1.0, ("pkt",), UAVMode.ON_MISSION)
    cached = packet(PacketLocation.IN_UAV_CACHE)
    early = candidate("direct", DIRECT, collect_cell=None, collect_index=None)
    later = candidate("detour", DETOUR, collect_cell=None, collect_index=None)
    forecast = predict((early, later), (), (cached,), step=6, uavs=(holder,))
    assert [item.cell for item in forecast] == [GridCoord(0, 2)]
    assert forecast[0].route_demand == 2.0
    assert forecast[0].demand == 2.0
    assert forecast[0].uses == (
        wind("detour", 6, 0, 2, 1.0),
        upload("detour", 6, 1.0),
    )


def test_missing_history_keeps_the_route_forecast() -> None:
    forecast = predict(both_routes(), None)
    assert [item.cell for item in forecast] == [
        GridCoord(0, 0),
        GridCoord(0, 1),
        GridCoord(0, 2),
        GridCoord(1, 0),
        GridCoord(1, 1),
        GridCoord(1, 2),
    ]
    origin = forecast[0]
    assert origin.route_demand == 1.0
    assert origin.history_demand == 0.0
    assert origin.history_known is False
    assert origin.visit_count == 0
    assert origin.demand == 1.0
    assert origin.uses == (
        wind("detour", 1, 0, 0),
        wind("direct", 1, 0, 0),
    )


def test_weights_are_normalized_within_each_task() -> None:
    solo = TaskRoute("solo", (GridCoord(3, 0),), task_id="other")
    forecast = predict(both_routes() + (solo,), None, (packet(),))
    by_cell = {item.cell: item for item in forecast}
    assert by_cell[GridCoord(0, 0)].route_demand == 1.0
    assert by_cell[GridCoord(0, 0)].demand == 1.0
    other = by_cell[GridCoord(3, 0)]
    assert other.route_demand == 1.0
    assert other.demand == 1.0
    assert other.history_known is False
    assert other.uses == (
        DemandUse("other", "solo", 0, MapLayerKind.WIND, "cell:3:0", 1.0),
    )


def test_legacy_route_constructor_forecasts_wind_only() -> None:
    legacy = TaskRoute("refresh", (GridCoord(0, 0), GridCoord(0, 1)))
    forecast = RouteDemandPredictor().predict(
        belief(),
        TaskResourceState(0, (), (), (legacy,), None),
    )
    assert [item.cell for item in forecast] == [GridCoord(0, 0), GridCoord(0, 1)]
    assert forecast[0].demand == 1.0
    assert forecast[0].history_known is False
    assert forecast[0].uses == (
        DemandUse("refresh", "refresh", 0, MapLayerKind.WIND, "cell:0:0", 1.0),
    )
    assert forecast[1].uses == (
        DemandUse("refresh", "refresh", 1, MapLayerKind.WIND, "cell:0:1", 1.0),
    )
    assert all(item.layer is MapLayerKind.WIND for record in forecast for item in record.uses)


def test_mission_debug_candidate_names_every_service_layer() -> None:
    scenario = load_mission_scenario(
        Path(__file__).resolve().parents[1] / "configs" / "scenarios" / "mission_debug.yaml"
    )
    env = PhasedMissionEnv(scenario)
    view = env.reset(seed=0)
    forecast = RouteDemandPredictor(
        grid_rows=scenario.physical.motion.grid_rows,
        grid_cols=scenario.physical.motion.grid_cols,
    ).predict(belief(), view.resources)
    assert [item.cell for item in forecast] == [GridCoord(0, 0)]
    record = forecast[0]
    assert record.route_demand == 5.0
    assert record.history_known is True
    assert record.history_demand == 0.0
    assert record.demand == 5.0
    assert record.uses == (
        DemandUse("pkt_a", "pkt_a_stay", 0, MapLayerKind.WIND, "cell:0:0", 1.0),
        DemandUse("pkt_a", "pkt_a_stay", 0, MapLayerKind.BUOY_POSITION, "buoy:buoy_a", 1.0),
        DemandUse("pkt_a", "pkt_a_stay", 0, MapLayerKind.LINK, "link:buoy_to_uav:buoy_a", 1.0),
        DemandUse("pkt_a", "pkt_a_stay", 1, MapLayerKind.WIND, "cell:0:0", 1.0),
        DemandUse("pkt_a", "pkt_a_stay", 1, MapLayerKind.LINK, "link:uav_to_shore:shore_base", 1.0),
    )


def test_rejected_routes_and_counts() -> None:
    predictor = RouteDemandPredictor(route_weight=1, history_weight=0)
    with pytest.raises(DemandForecastError, match="route_conflict:direct"):
        predictor.predict(
            belief(),
            resources((candidate("direct", DIRECT), candidate("direct", DETOUR)), ()),
        )
    with pytest.raises(DemandForecastError, match="collect_cell_off_route:direct"):
        predictor.predict(
            belief(),
            resources(
                (candidate("direct", DIRECT, collect_cell=GridCoord(1, 1), collect_index=None),),
                (),
            ),
        )
    with pytest.raises(DemandForecastError, match="invalid_start_step:direct"):
        predictor.predict(
            belief(),
            resources((candidate("direct", DIRECT, start_step=True),), ()),
        )
    with pytest.raises(DemandForecastError, match="history_weight"):
        RouteDemandPredictor(history_weight=-0.25)
    with pytest.raises(DemandForecastError, match="visit_conflict:0,0"):
        predictor.predict(
            belief(),
            resources(
                (),
                (VisitCount(GridCoord(0, 0), 1), VisitCount(GridCoord(0, 0), 2)),
            ),
        )
    with pytest.raises(DemandForecastError, match="upload_before_collection:direct"):
        predictor.predict(
            belief(),
            resources((candidate("direct", DIRECT, upload_index=2),), ()),
        )
    with pytest.raises(DemandForecastError, match="ambiguous_collect_index:direct"):
        predictor.predict(
            belief(),
            resources((candidate("direct", DIRECT, collect_index=None),), ()),
        )
    with pytest.raises(DemandForecastError, match="route_not_four_connected:jump"):
        predictor.predict(
            belief(),
            resources((TaskRoute("jump", (GridCoord(0, 0), GridCoord(1, 1))),), ()),
        )
    bounded = RouteDemandPredictor(grid_rows=3, grid_cols=3, blocked_cells=(GridCoord(0, 1),))
    with pytest.raises(DemandForecastError, match="blocked_cell:direct:0,1"):
        bounded.predict(belief(), resources((candidate("direct", DIRECT),), ()))
    with pytest.raises(TypeError):
        predictor.predict(object(), resources((), ()))  # type: ignore[arg-type]


def test_arrivals_count_only_committed_cell_changes() -> None:
    env = GridMaritimeEnv(
        MotionScenario(
            name="demand-grid",
            grid_rows=3,
            grid_cols=3,
            uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(0, 0))),
            shore_base_cell=GridCoord(2, 2),
            blocked_cells=(),
            max_motion_steps=10,
            seed=0,
            battery_placeholder=1.0,
            battery_placeholder_meaning="opaque placeholder, not energy",
            routes=(),
            placement=POST_TAKEOFF_PLACEMENT,
        )
    )
    env.reset(seed=0)
    assert env.decision_view().resources.visit_counts == ()
    moved = env.step(_grid(Move.EAST, Move.SOUTH))
    assert moved.reward == 0.0
    assert moved.view.resources.visit_counts == (
        VisitCount(GridCoord(1, 0), 1),
        VisitCount(GridCoord(1, 2), 1),
    )
    stayed = env.step(_grid(Move.STAY, Move.STAY))
    assert stayed.reward == 0.0
    assert stayed.view.resources.visit_counts == moved.view.resources.visit_counts
    with pytest.raises(IllegalActionError):
        env.step(_grid(Move.EAST, Move.STAY))
    assert env.decision_view().resources.visit_counts == moved.view.resources.visit_counts
    env.reset(seed=1)
    assert env.decision_view().resources.visit_counts == ()

    rejected = PhysicalMaritimeEnv(
        helpers.physical(max_airspeed_mps=9.9, sense_duration_s=0.0, communicate_duration_s=0.0)
    )
    rejected.reset(seed=0)
    with pytest.raises(PhysicalEnvelopeError):
        rejected.step(helpers.joint(Move.EAST, Move.STAY))
    assert rejected.decision_view().resources.visit_counts == ()

    accepted = PhysicalMaritimeEnv(
        helpers.physical(max_airspeed_mps=10.0, sense_duration_s=0.0, communicate_duration_s=0.0)
    )
    accepted.reset(seed=0)
    physical_step = accepted.step(helpers.joint(Move.EAST, Move.STAY))
    assert physical_step.reward == 0.0
    assert physical_step.view.resources.visit_counts == (VisitCount(GridCoord(1, 2), 1),)

    rows, cols = 2, 3
    motion = helpers.motion(
        grid_rows=rows,
        grid_cols=cols,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(1, 2))),
        shore_base_cell=GridCoord(0, 2),
        max_motion_steps=6,
    )
    hover = _gust(motion, rows, cols, {(0, 0): (15.0, 0.0)})
    failed_move = PhasedMissionEnv(mission.mission_of(hover, (mission.packet("pkt", deadline_step=5),)))
    failed_move.reset(seed=0)
    crashed = failed_move.step(mission.actions(mission.stay("uav_0"), mission.stay("uav_1")))
    assert crashed.reward == 0.0
    assert crashed.view.resources.visit_counts == ()
    assert {item.uav_id: item.cell for item in crashed.view.resources.uavs}["uav_0"] == GridCoord(0, 0)

    arrived = _gust(motion, rows, cols, {(0, 1): (15.0, 0.0)})
    failed_later = PhasedMissionEnv(
        mission.mission_of(arrived, (mission.packet("pkt", deadline_step=5),))
    )
    failed_later.reset(seed=0)
    reached = failed_later.step(
        mission.actions(mission.stay("uav_0", move=Move.EAST), mission.stay("uav_1"))
    )
    assert reached.reward == 0.0
    cells = {item.uav_id: item.cell for item in reached.view.resources.uavs}
    modes = {item.uav_id: item.mode for item in reached.view.resources.uavs}
    assert cells["uav_0"] == GridCoord(0, 1)
    assert modes["uav_0"] is UAVMode.FAILED
    assert reached.view.resources.visit_counts == (VisitCount(GridCoord(0, 1), 1),)
    continued = failed_later.step(mission.actions(mission.stay("uav_1")))
    assert continued.view.resources.visit_counts == (VisitCount(GridCoord(0, 1), 1),)


def test_a_uav_off_the_remaining_route_drops_that_candidate() -> None:
    on_route = predict(both_routes(), ())
    assert any(item.cell == GridCoord(0, 0) for item in on_route)
    shifted = UAVState("uav_0", GridCoord(1, 1), 1.0, (), UAVMode.ON_MISSION)
    assert predict(both_routes(), (), uavs=(shifted,)) == ()


def _grid(first: Move, second: Move) -> JointAction:
    return JointAction(
        (
            UAVAction("uav_0", first, None, SenseRequest.NONE, None, ()),
            UAVAction("uav_1", second, None, SenseRequest.NONE, None, ()),
        )
    )


def _gust(motion: MotionScenario, rows: int, cols: int, special: dict[tuple[int, int], tuple[float, float]]) -> object:
    return mission.calm(
        motion=motion,
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        ground_speed_mps=10.0,
        prescribed_wind=mission.wind_grid(rows, cols, special),
        buoys=(
            helpers.buoy(
                "buoy_a",
                anchor_x_m=50.0,
                anchor_y_m=-150.0,
                sigma_m=0.0,
                radius_m=0.0,
            ),
        ),
    )
