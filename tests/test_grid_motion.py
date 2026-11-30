"""Behavior tests for deterministic two-UAV grid motion."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from maritime_uav.core.types import (
    GridCoord,
    JointAction,
    Move,
    SenseRequest,
    TaskRoute,
    UAVAction,
    UAVMode,
)
from maritime_uav.envs import (
    EpisodeClosedError,
    GridMaritimeEnv,
    IllegalActionError,
    MotionConfigError,
    MotionScenario,
    load_motion_scenario,
)
from maritime_uav.envs.scenario import POST_TAKEOFF_PLACEMENT

ROOT = Path(__file__).resolve().parents[1]


def scenario(**overrides: object) -> MotionScenario:
    values: dict[str, object] = {
        "name": "unit",
        "grid_rows": 3,
        "grid_cols": 3,
        "uavs": (("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(0, 0))),
        "shore_base_cell": GridCoord(2, 2),
        "blocked_cells": (),
        "max_motion_steps": 10,
        "seed": 0,
        "battery_placeholder": 1.0,
        "battery_placeholder_meaning": "opaque placeholder, not energy",
        "routes": (),
        "placement": POST_TAKEOFF_PLACEMENT,
    }
    values.update(overrides)
    return MotionScenario(**values)  # type: ignore[arg-type]


def joint(
    first: Move,
    second: Move,
    *,
    first_id: str = "uav_0",
    second_id: str = "uav_1",
    sense: SenseRequest = SenseRequest.NONE,
    pilot: str | None = None,
    task: str | None = None,
    upload: tuple[str, ...] = (),
) -> JointAction:
    return JointAction(
        (
            UAVAction(first_id, first, task, sense, pilot, upload),
            UAVAction(second_id, second, None, SenseRequest.NONE, None, ()),
        )
    )


def cells(env: GridMaritimeEnv) -> dict[str, GridCoord]:
    return {uav.uav_id: uav.cell for uav in env.motion_trace[-1]}


def test_five_basic_moves() -> None:
    expected = {
        Move.NORTH: GridCoord(0, 1),
        Move.SOUTH: GridCoord(2, 1),
        Move.WEST: GridCoord(1, 0),
        Move.EAST: GridCoord(1, 2),
        Move.STAY: GridCoord(1, 1),
    }
    for move, destination in expected.items():
        env = GridMaritimeEnv(scenario())
        env.reset(seed=0)
        result = env.step(joint(move, Move.STAY))
        assert cells(env)["uav_0"] == destination
        assert cells(env)["uav_1"] == GridCoord(0, 0)
        assert result.view.belief.step == 1


def test_bounds_on_every_side() -> None:
    cases = (
        (GridCoord(0, 1), Move.NORTH, "out_of_bounds:uav_0:-1,1"),
        (GridCoord(2, 1), Move.SOUTH, "out_of_bounds:uav_0:3,1"),
        (GridCoord(1, 0), Move.WEST, "out_of_bounds:uav_0:1,-1"),
        (GridCoord(1, 2), Move.EAST, "out_of_bounds:uav_0:1,3"),
    )
    for origin, move, reason in cases:
        env = GridMaritimeEnv(
            scenario(uavs=(("uav_0", origin), ("uav_1", GridCoord(0, 0) if origin != GridCoord(0, 0) else GridCoord(2, 2))))
        )
        env.reset()
        with pytest.raises(IllegalActionError) as caught:
            env.step(joint(move, Move.STAY))
        assert reason in caught.value.reasons
        assert cells(env)["uav_0"] == origin


def test_blocked_cell_is_rejected() -> None:
    env = GridMaritimeEnv(
        scenario(
            blocked_cells=(GridCoord(1, 2),),
            uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(0, 0))),
        )
    )
    env.reset()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.EAST, Move.STAY))
    assert "blocked_cell:uav_0:1,2" in caught.value.reasons
    assert cells(env)["uav_0"] == GridCoord(1, 1)


def test_duplicate_missing_unknown_and_count() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset()
    duplicate = JointAction(
        (
            UAVAction("uav_0", Move.STAY, None, SenseRequest.NONE, None, ()),
            UAVAction("uav_0", Move.EAST, None, SenseRequest.NONE, None, ()),
        )
    )
    missing = JointAction(
        (UAVAction("uav_0", Move.STAY, None, SenseRequest.NONE, None, ()),)
    )
    unknown = joint(Move.STAY, Move.STAY, second_id="uav_x")
    for action, marker in (
        (duplicate, "duplicate_uav_id:uav_0"),
        (missing, "missing_uav_id:uav_1"),
        (unknown, "unknown_uav_id:uav_x"),
    ):
        with pytest.raises(IllegalActionError) as caught:
            env.step(action)
        assert marker in caught.value.reasons
    assert cells(env) == {"uav_0": GridCoord(1, 1), "uav_1": GridCoord(0, 0)}
    assert len(env.motion_trace) == 1


def test_same_target_conflict() -> None:
    env = GridMaritimeEnv(
        scenario(uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(1, 3))), grid_cols=4)
    )
    env.reset()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.EAST, Move.WEST))
    assert "same_target:1,2" in caught.value.reasons
    assert "swap" not in caught.value.reasons
    assert cells(env)["uav_0"] == GridCoord(1, 1)


def test_swap_is_rejected() -> None:
    env = GridMaritimeEnv(
        scenario(uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(1, 2))))
    )
    env.reset()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.EAST, Move.WEST))
    assert "swap" in caught.value.reasons
    assert cells(env) == {"uav_0": GridCoord(1, 1), "uav_1": GridCoord(1, 2)}


def test_entering_a_staying_uav_is_rejected() -> None:
    env = GridMaritimeEnv(
        scenario(uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(1, 2))))
    )
    env.reset()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.STAY, Move.WEST))
    assert any(reason.startswith("enter_occupied_stay:") for reason in caught.value.reasons)
    assert "same_target:1,1" in caught.value.reasons
    assert cells(env)["uav_1"] == GridCoord(1, 2)


def test_simultaneous_move_and_follow_are_legal() -> None:
    env = GridMaritimeEnv(
        scenario(
            grid_cols=4,
            uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(1, 2))),
        )
    )
    env.reset()
    result = env.step(joint(Move.EAST, Move.EAST))
    assert cells(env) == {"uav_0": GridCoord(1, 2), "uav_1": GridCoord(1, 3)}
    assert result.view.belief.step == 1
    assert result.reward == 0.0


def test_rejected_action_does_not_change_state() -> None:
    env = GridMaritimeEnv(scenario(max_motion_steps=4))
    view = env.reset(seed=3)
    before_trace = env.motion_trace
    before_cells = cells(env)
    before_battery = view.resources.uavs[0].battery
    with pytest.raises(IllegalActionError):
        env.step(joint(Move.EAST, Move.NORTH))
    assert env.motion_trace == before_trace
    assert cells(env) == before_cells
    assert env.motion_trace[-1][0].battery == before_battery
    legal = env.step(joint(Move.EAST, Move.STAY))
    assert legal.view.belief.step == 1
    assert cells(env)["uav_0"] == GridCoord(1, 2)


def test_reset_restores_the_snapshot() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset(seed=1)
    env.step(joint(Move.EAST, Move.STAY))
    restored = env.reset(seed=1)
    assert restored.belief.step == 0
    assert cells(env) == {"uav_0": GridCoord(1, 1), "uav_1": GridCoord(0, 0)}
    assert len(env.motion_trace) == 1
    assert all(uav.battery == 1.0 and uav.cache == () for uav in restored.resources.uavs)


def test_same_seed_and_actions_repeat() -> None:
    def run() -> tuple[tuple[GridCoord, GridCoord], ...]:
        env = GridMaritimeEnv(scenario(seed=11))
        env.reset(seed=11)
        env.step(joint(Move.EAST, Move.STAY))
        env.step(joint(Move.SOUTH, Move.EAST))
        return tuple((step[0].cell, step[1].cell) for step in env.motion_trace)

    assert run() == run()


def test_separate_environments_do_not_interfere() -> None:
    first = GridMaritimeEnv(scenario())
    second = GridMaritimeEnv(scenario())
    first.reset(seed=1)
    second.reset(seed=2)
    first.step(joint(Move.EAST, Move.STAY))
    assert cells(second) == {"uav_0": GridCoord(1, 1), "uav_1": GridCoord(0, 0)}
    assert cells(first)["uav_0"] == GridCoord(1, 2)


def test_returned_view_is_stable_after_later_step() -> None:
    env = GridMaritimeEnv(scenario())
    view = env.reset()
    original = view.resources.uavs[0].cell
    env.step(joint(Move.EAST, Move.STAY))
    assert view.resources.uavs[0].cell == original
    assert view.belief.step == 0


def test_motion_limit_truncates_and_then_requires_reset() -> None:
    env = GridMaritimeEnv(scenario(max_motion_steps=1))
    env.reset()
    result = env.step(joint(Move.EAST, Move.STAY))
    assert result.truncated is True
    assert result.terminated is False
    assert result.failure is None
    frozen = cells(env)
    with pytest.raises(EpisodeClosedError):
        env.step(joint(Move.WEST, Move.STAY))
    assert cells(env) == frozen
    env.reset()
    assert cells(env)["uav_0"] == GridCoord(1, 1)
    assert env.step(joint(Move.STAY, Move.STAY)).truncated is True


def test_step_before_reset_is_closed() -> None:
    env = GridMaritimeEnv(scenario())
    with pytest.raises(EpisodeClosedError):
        env.step(joint(Move.STAY, Move.STAY))


@pytest.mark.parametrize(
    ("kwargs", "marker"),
    [
        ({"sense": SenseRequest.RADAR}, "unsupported_sense:uav_0:radar"),
        ({"pilot": "buoy-1"}, "unsupported_pilot:uav_0"),
        ({"task": "packet-1"}, "unsupported_task:uav_0"),
        ({"upload": ("packet-1",)}, "unsupported_upload:uav_0"),
    ],
)
def test_unsupported_requests_are_rejected(kwargs: dict[str, object], marker: str) -> None:
    env = GridMaritimeEnv(scenario())
    env.reset()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.STAY, Move.STAY, **kwargs))  # type: ignore[arg-type]
    assert marker in caught.value.reasons
    assert cells(env)["uav_0"] == GridCoord(1, 1)


def test_decision_view_has_no_hidden_environment() -> None:
    env = GridMaritimeEnv(scenario())
    result = env.reset()
    env.step(joint(Move.EAST, Move.STAY))
    view = env.step(joint(Move.STAY, Move.EAST)).view
    assert view.belief.wind == ()
    assert view.belief.buoys == ()
    assert view.belief.links == ()
    assert view.resources.packets == ()
    assert view.belief.step == view.resources.step == view.risk.step == 2
    assert view.risk.mission_status.name == "NOT_ASSESSED"
    assert view.risk.survivor_status.name == "NOT_CONFIGURED"
    assert result.resources.uavs[0].mode is UAVMode.ON_MISSION
    assert all(uav.mode is UAVMode.ON_MISSION for uav in view.resources.uavs)


def test_reaching_shore_cell_does_not_finish_the_mission() -> None:
    env = GridMaritimeEnv(
        scenario(
            shore_base_cell=GridCoord(1, 2),
            uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(0, 0))),
        )
    )
    env.reset()
    result = env.step(joint(Move.EAST, Move.STAY))
    assert cells(env)["uav_0"] == GridCoord(1, 2)
    assert result.terminated is False
    assert result.truncated is False
    assert result.failure is None
    assert result.reward == 0.0
    assert result.observations.observations == ()


def test_check_action_does_not_advance() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset()
    assert env.check_action(joint(Move.EAST, Move.STAY)) == ()
    assert len(env.motion_trace) == 1
    assert env.step(joint(Move.EAST, Move.STAY)).view.belief.step == 1


def test_global_random_state_is_untouched() -> None:
    random.seed(12345)
    before = random.getstate()
    env = GridMaritimeEnv(scenario())
    env.reset(seed=4)
    env.step(joint(Move.EAST, Move.STAY))
    assert random.getstate() == before


def test_motion_debug_file_is_a_post_takeoff_snapshot() -> None:
    loaded = load_motion_scenario(ROOT / "configs" / "scenarios" / "motion_debug.yaml")
    assert loaded.name == "motion_debug"
    assert loaded.grid_rows == 2 and loaded.grid_cols == 3
    assert loaded.uav_ids == ("uav_0", "uav_1")
    assert loaded.uavs[0][1] != loaded.uavs[1][1]
    assert loaded.shore_base_cell == GridCoord(0, 0)
    assert [route.route_id for route in loaded.routes] == ["direct_route", "refresh_route"]
    assert "not watt-hours" in loaded.battery_placeholder_meaning


def test_diagonal_route_and_shared_start_are_rejected() -> None:
    with pytest.raises(MotionConfigError):
        scenario(routes=(TaskRoute("bad", (GridCoord(0, 0), GridCoord(1, 1))),))
    with pytest.raises(MotionConfigError):
        scenario(uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(0, 0))))


def test_motion_debug_refresh_route_is_legal() -> None:
    loaded = load_motion_scenario(ROOT / "configs" / "scenarios" / "motion_debug.yaml")
    refresh = loaded.routes[1]
    assert refresh.route_id == "refresh_route"
    assert refresh.cells == (
        GridCoord(0, 0),
        GridCoord(1, 0),
        GridCoord(1, 1),
        GridCoord(1, 2),
        GridCoord(0, 2),
    )


@pytest.mark.parametrize(
    ("cell", "field"),
    [
        (GridCoord(True, 0), "uav uav_0.row"),  # type: ignore[arg-type]
        (GridCoord(1.5, 0), "uav uav_0.row"),  # type: ignore[arg-type]
        (GridCoord("1", 0), "uav uav_0.row"),  # type: ignore[arg-type]
        (GridCoord(0, False), "uav uav_0.col"),  # type: ignore[arg-type]
    ],
)
def test_python_cell_components_are_rejected_before_lookup(cell: GridCoord, field: str) -> None:
    with pytest.raises(MotionConfigError) as caught:
        scenario(uavs=(("uav_0", cell), ("uav_1", GridCoord(2, 2))))
    assert field in str(caught.value)


def test_python_routes_reject_blocked_start_middle_and_end() -> None:
    cases = (
        (GridCoord(0, 0), "route direct_route enters blocked cell 0,0"),
        (GridCoord(0, 1), "route direct_route enters blocked cell 0,1"),
        (GridCoord(0, 2), "route direct_route enters blocked cell 0,2"),
    )
    route = TaskRoute(
        "direct_route",
        (GridCoord(0, 0), GridCoord(0, 1), GridCoord(0, 2)),
    )
    for blocked, message in cases:
        with pytest.raises(MotionConfigError) as caught:
            scenario(
                blocked_cells=(blocked,),
                uavs=(("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(2, 2))),
                shore_base_cell=GridCoord(1, 0),
                routes=(route,),
            )
        assert message in str(caught.value)


def test_python_route_rejects_non_integer_cell_before_distance() -> None:
    with pytest.raises(MotionConfigError) as caught:
        scenario(
            routes=(
                TaskRoute(
                    "direct_route",
                    (GridCoord(0, 0), GridCoord(True, 0)),  # type: ignore[arg-type]
                ),
            )
        )
    assert "route direct_route[1].row" in str(caught.value)


def _yaml_scenario(path: Path, body: str) -> None:
    path.write_text(
        "placement: post_takeoff_motion_snapshot\n"
        "battery_placeholder_meaning: opaque placeholder, not energy\n"
        "scenario:\n"
        "  name: yaml_case\n"
        "  grid_rows: 2\n"
        "  grid_cols: 3\n"
        "  max_motion_steps: 4\n"
        "  seed: 0\n"
        "  battery_placeholder: 1.0\n"
        f"{body}",
        encoding="utf-8",
    )


def test_yaml_rejects_non_integer_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "float_coord.yaml"
    _yaml_scenario(
        path,
        "  shore_base_cell: {row: 0, col: 0}\n"
        "  blocked_cells: []\n"
        "  uavs:\n"
        "    - {id: uav_0, row: 1.5, col: 0}\n"
        "    - {id: uav_1, row: 1, col: 2}\n",
    )
    with pytest.raises(MotionConfigError) as caught:
        load_motion_scenario(path)
    assert "uav uav_0.row" in str(caught.value)

    path = tmp_path / "bool_coord.yaml"
    _yaml_scenario(
        path,
        "  shore_base_cell: {row: true, col: 0}\n"
        "  blocked_cells: []\n"
        "  uavs:\n"
        "    - {id: uav_0, row: 0, col: 0}\n"
        "    - {id: uav_1, row: 1, col: 2}\n",
    )
    with pytest.raises(MotionConfigError) as caught:
        load_motion_scenario(path)
    assert "shore_base_cell.row" in str(caught.value)

    path = tmp_path / "string_coord.yaml"
    _yaml_scenario(
        path,
        "  shore_base_cell: {row: 0, col: 0}\n"
        "  blocked_cells:\n"
        "    - {row: '1', col: 1}\n"
        "  uavs:\n"
        "    - {id: uav_0, row: 0, col: 0}\n"
        "    - {id: uav_1, row: 1, col: 2}\n",
    )
    with pytest.raises(MotionConfigError) as caught:
        load_motion_scenario(path)
    assert "blocked_cells[0].row" in str(caught.value)


def test_yaml_rejects_route_through_blocked_cell(tmp_path: Path) -> None:
    path = tmp_path / "blocked_route.yaml"
    _yaml_scenario(
        path,
        "  shore_base_cell: {row: 0, col: 0}\n"
        "  blocked_cells:\n"
        "    - {row: 1, col: 1}\n"
        "  uavs:\n"
        "    - {id: uav_0, row: 0, col: 0}\n"
        "    - {id: uav_1, row: 1, col: 2}\n"
        "  direct_route: [[0, 0], [0, 1], [0, 2]]\n"
        "  refresh_route: [[0, 0], [1, 0], [1, 1], [1, 2], [0, 2]]\n",
    )
    with pytest.raises(MotionConfigError) as caught:
        load_motion_scenario(path)
    message = str(caught.value)
    assert "refresh_route" in message
    assert "blocked cell 1,1" in message


def test_yaml_route_cell_string_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "route_string.yaml"
    _yaml_scenario(
        path,
        "  shore_base_cell: {row: 0, col: 0}\n"
        "  blocked_cells: []\n"
        "  uavs:\n"
        "    - {id: uav_0, row: 0, col: 0}\n"
        "    - {id: uav_1, row: 1, col: 2}\n"
        "  direct_route: [[0, 0], ['0', 1], [0, 2]]\n",
    )
    with pytest.raises(MotionConfigError) as caught:
        load_motion_scenario(path)
    assert "direct_route[1].row" in str(caught.value)


def test_malformed_actions_return_stable_reasons_without_type_errors() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset()
    samples = [
        (
            JointAction(
                (
                    UAVAction("uav_0", Move.STAY, None, "wind", None, ()),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_sense:uav_0",
        ),
        (
            JointAction(
                (
                    UAVAction("uav_0", Move.STAY, None, None, None, ()),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_sense:uav_0",
        ),
        (
            JointAction(
                (
                    UAVAction("uav_0", "east", None, SenseRequest.NONE, None, ()),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_move:uav_0",
        ),
        (
            JointAction(
                (
                    UAVAction("uav_0", ["east"], None, SenseRequest.NONE, None, ()),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_move:uav_0",
        ),
        (
            JointAction(("not-an-action", UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()))),  # type: ignore[arg-type]
            "invalid_action_record",
        ),
        (
            JointAction(
                (
                    UAVAction("", Move.STAY, None, SenseRequest.NONE, None, ()),
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_uav_id",
        ),
        (
            JointAction(
                (
                    UAVAction(["uav_0"], Move.STAY, None, SenseRequest.NONE, None, ()),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_uav_id",
        ),
        (JointAction(["uav_0", "uav_1"]), "invalid_action_container"),  # type: ignore[arg-type]
        (
            JointAction(
                (
                    UAVAction("uav_0", Move.STAY, None, SenseRequest.NONE, None, "packet"),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_upload:uav_0",
        ),
        (
            JointAction(
                (
                    UAVAction("uav_0", Move.STAY, None, SenseRequest.NONE, None, ("packet", 3)),  # type: ignore[arg-type]
                    UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
                )
            ),
            "invalid_upload:uav_0",
        ),
    ]
    for action, marker in samples:
        before = env.motion_trace
        reasons = env.check_action(action)
        assert marker in reasons
        with pytest.raises(IllegalActionError) as caught:
            env.step(action)
        assert marker in caught.value.reasons
        assert env.motion_trace == before
        assert env._step == 0  # noqa: SLF001
        assert env._closed is False and env._ready is True  # noqa: SLF001


def test_none_sense_is_accepted_and_named_sense_is_unsupported() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset()
    assert env.check_action(joint(Move.STAY, Move.STAY, sense=SenseRequest.NONE)) == ()
    with pytest.raises(IllegalActionError) as caught:
        env.step(joint(Move.STAY, Move.STAY, sense=SenseRequest.WIND))
    assert "unsupported_sense:uav_0:wind" in caught.value.reasons
    assert cells(env)["uav_0"] == GridCoord(1, 1)


def test_joint_action_order_does_not_change_targets() -> None:
    ordered = joint(Move.EAST, Move.SOUTH)
    swapped = JointAction((ordered.actions[1], ordered.actions[0]))
    env = GridMaritimeEnv(scenario())
    env.reset(seed=1)
    control = GridMaritimeEnv(scenario())
    control.reset(seed=1)
    left = env.step(ordered)
    right = control.step(swapped)
    assert cells(env) == cells(control)
    assert left.view.belief.step == right.view.belief.step == 1


def test_rejected_action_then_legal_matches_control() -> None:
    env = GridMaritimeEnv(scenario())
    env.reset(seed=3)
    control = GridMaritimeEnv(scenario())
    control.reset(seed=3)
    before = env.motion_trace
    batteries = tuple(uav.battery for uav in before[-1])
    bad = JointAction(
        (
            UAVAction("uav_0", Move.EAST, None, None, None, ()),  # type: ignore[arg-type]
            UAVAction("uav_1", "stay", None, SenseRequest.NONE, None, ()),  # type: ignore[arg-type]
        )
    )
    with pytest.raises(IllegalActionError):
        env.step(bad)
    assert env.motion_trace == before
    assert tuple(uav.battery for uav in env.motion_trace[-1]) == batteries
    legal = joint(Move.EAST, Move.SOUTH)
    got = env.step(legal)
    expected = control.step(legal)
    assert cells(env) == cells(control)
    assert got.view.belief.step == expected.view.belief.step
    assert got.truncated == expected.truncated
    assert env.motion_trace == control.motion_trace


def test_closed_episode_and_outer_type_keep_their_errors() -> None:
    env = GridMaritimeEnv(scenario(max_motion_steps=1))
    with pytest.raises(EpisodeClosedError):
        env.check_action(joint(Move.STAY, Move.STAY))
    env.reset()
    env.step(joint(Move.STAY, Move.STAY))
    with pytest.raises(EpisodeClosedError):
        env.step(joint(Move.STAY, Move.STAY))
    fresh = GridMaritimeEnv(scenario())
    fresh.reset()
    with pytest.raises(TypeError):
        fresh.check_action("stay")  # type: ignore[arg-type]
