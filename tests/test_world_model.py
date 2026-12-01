"""Acceptance tests for an isolated mission branch.

Expected rewards, bit counts, and the buoy ledger are the mission rules:
100 bits at importance 2 is reward 200, and a 1 W reply for 1 s removes 1 J
from the configured 10000 J. They are not copied out of the function under test.
"""

from __future__ import annotations

import importlib.util
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.core.types import GridCoord, MapLayerKind, Move, PacketLocation, SenseRequest, VisitCount
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario
from maritime_uav.envs.errors import IllegalActionError
from maritime_uav.world_models.generative_model import BranchContinuation, ExplicitGenerativeModel

ROOT = Path(__file__).resolve().parents[1]
_MISSION = ROOT / "tests" / "test_mission_delivery.py"
_SPEC = importlib.util.spec_from_file_location("mission_helpers", _MISSION)
assert _SPEC is not None and _SPEC.loader is not None
mission = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mission)


def _debug():
    return load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")


def _collect():
    return mission.actions(
        mission.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
        mission.stay("uav_1"),
    )


def _upload():
    return mission.actions(
        mission.stay("uav_0", uploads=("pkt_a",)),
        mission.stay("uav_1"),
    )


def _energy(samples) -> tuple:
    return tuple((item.uav_id, item.move_j, item.sense_j, item.communicate_j) for item in samples)


def test_branch_matches_live_delivery_without_touching_it() -> None:
    scenario = _debug()
    live = PhasedMissionEnv(scenario)
    untouched = PhasedMissionEnv(scenario)
    live.reset(seed=0)
    untouched.reset(seed=0)
    before = untouched.mission_snapshot()
    model = ExplicitGenerativeModel(scenario)
    parent = model.initial_state(seed=0, branch_id="alpha")
    assert parent.buoy_energy_hypothesis == "configured_initial"
    assert parent.buoy_latents == (("buoy_a", 0.0, 0.0), ("buoy_b", 0.0, 0.0))
    assert parent.visit_counts == ()
    continuation = parent.continuation
    assert isinstance(continuation, BranchContinuation)
    parent_time = parent.time_s
    world_time = continuation.world.time_s
    rng = random.Random(1)
    rng_state = rng.getstate()

    first = model.step(parent, _collect(), rng=rng)
    assert parent.time_s == parent_time
    assert continuation.world.time_s == world_time
    assert rng.getstate() == rng_state
    assert untouched.mission_snapshot() == before
    second = model.step(first.next_state, _upload(), rng=rng)

    assert first.reward == 0.0
    assert first.delivered_bits == 0
    assert second.reward == 200.0
    assert second.delivered_bits == 100
    assert second.next_state.packets[0].location is PacketLocation.AT_SHORE_BASE
    # 100 bit / 100 bit/s at 1 W spends 1 J. The upload does not spend buoy energy
    # and does not restore the configured 10000 J.
    assert first.next_state.buoy_energy_j == (("buoy_a", 9999.0), ("buoy_b", 10000.0))
    assert second.next_state.buoy_energy_j == (("buoy_a", 9999.0), ("buoy_b", 10000.0))
    assert second.next_state.buoy_energy_hypothesis == "branch_ledger"

    live_first = live.step(_collect())
    live_second = live.step(_upload())
    assert live_first.reward == 0.0 and live_first.delivered_bits == 0
    assert live_second.reward == 200.0 and live_second.delivered_bits == 100
    assert live.mission_costs().buoy_remaining_j == second.next_state.buoy_energy_j
    assert _energy(live.propulsion_report().cumulative) == second.next_state.cumulative_energy
    assert live.mission_costs().comm_device_j == second.next_state.comm_j
    assert live.mission_costs().rf_j == second.next_state.rf_j
    assert untouched.mission_snapshot() == before

    other = model.initial_state(seed=0, branch_id="beta")
    swapped = model.step(other, _collect(), rng=random.Random(2))
    repeated = model.step(parent, _collect(), rng=random.Random(3))
    assert swapped.reward == repeated.reward == first.reward
    assert swapped.next_state.packets == repeated.next_state.packets == first.next_state.packets
    assert swapped.next_state.buoy_energy_j == repeated.next_state.buoy_energy_j
    assert swapped.next_state.cumulative_energy == repeated.next_state.cumulative_energy
    assert parent.time_s == parent_time

    wind = next(item for item in first.observations.observations if item.layer is MapLayerKind.WIND)
    assert model.log_likelihood(first.next_state, wind) == 0.0
    assert model.log_likelihood(first.next_state, replace(wind, value=(1.0, 0.0))) == -math.inf
    assert model.log_likelihood(first.next_state, replace(wind, received_time_s=99.0)) == 0.0
    assert model.log_likelihood(first.next_state, wind) == 0.0
    with pytest.raises(IllegalActionError):
        model.step(parent, mission.actions(mission.stay("uav_0")), rng=random.Random(0))
    assert parent.time_s == parent_time
    assert untouched.mission_snapshot() == before


def test_unknown_history_stays_unknown_when_a_cell_is_entered() -> None:
    scenario = _debug()
    model = ExplicitGenerativeModel(scenario)
    known = model.initial_state(seed=0, branch_id="known", visit_counts=())
    unknown = model.initial_state(seed=0, branch_id="unknown", visit_counts=None)
    action = mission.actions(
        mission.stay("uav_0", move=Move.EAST),
        mission.stay("uav_1"),
    )
    moved = model.step(known, action, rng=random.Random(1))
    hidden = model.step(unknown, action, rng=random.Random(1))
    assert moved.next_state.visit_counts == (VisitCount(GridCoord(0, 1), 1),)
    assert hidden.next_state.visit_counts is None
    assert moved.reward == 0.0


def test_branch_failure_matches_the_live_flight_failure() -> None:
    physical = mission.calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
    )
    scenario = mission.mission_of(
        physical,
        (mission.packet("left", deadline_step=5), mission.packet("right", deadline_step=5)),
        buoy_energy_j=2.0,
        pilot_request_s=0.2,
        pilot_response_s=0.8,
    )
    action = mission.actions(
        mission.stay("uav_0", task="left", pilot="buoy_a"),
        mission.stay("uav_1", task="right"),
    )
    live = PhasedMissionEnv(scenario)
    live.reset(seed=0)
    model = ExplicitGenerativeModel(scenario)
    branch = model.initial_state(seed=0, branch_id="gust")
    with mission._gust_from(11.0):
        live_step = live.step(action)
        sample = model.step(branch, action, rng=random.Random(1))
    assert live_step.failure is not None and sample.failure is not None
    assert sample.failure.detail == live_step.failure.detail
    assert sample.failures == live_step.failures
    assert sample.reward == live_step.reward == 0.0
    assert sample.next_state.buoy_energy_j == live.mission_costs().buoy_remaining_j
    located = {item.packet_id: item.location for item in sample.next_state.packets}
    live_located = {item.packet_id: item.location for item in live_step.view.resources.packets}
    assert located == live_located
    assert located["left"] is PacketLocation.AT_BUOY
    assert located["right"] is PacketLocation.IN_UAV_CACHE
