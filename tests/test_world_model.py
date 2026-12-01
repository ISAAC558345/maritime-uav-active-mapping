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
from maritime_uav.envs.errors import EpisodeClosedError, IllegalActionError, PhysicalStateError
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.runners import assimilate_step
from maritime_uav.world_models.generative_model import (
    BranchContinuation,
    ExplicitGenerativeModel,
    all_vehicles_failed,
    public_transition_key,
)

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


def _wind_value(sample):
    return next(
        item
        for item in sample.observations.observations
        if item.layer is MapLayerKind.WIND
    )


def _latent(state) -> tuple[float, ...]:
    continuation = state.continuation
    assert isinstance(continuation, BranchContinuation)
    return tuple(float(item) for item in continuation.world.wind.latent_east)


def test_posterior_branch_rolls_two_steps_and_spends_only_its_hypothesis() -> None:
    scenario = _debug()
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    collected = live.step(_collect())
    mapper = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))
    posterior = assimilate_step(
        mapper,
        mapper.initial_belief(),
        collected.observations,
        next_step=1,
        next_time_s=16.0,
    )
    assert posterior.time_s == pytest.approx(16.0)
    assert collected.view.resources.step == 1
    model = ExplicitGenerativeModel(scenario)
    branch = model.branch_from_belief(
        posterior,
        collected.view.resources,
        rng=random.Random(0),
        buoy_energy_j={"buoy_a": 5000.0, "buoy_b": 10000.0},
        hypothesis="explicit_after_collect",
        branch_id="from-posterior",
    )
    assert isinstance(branch.continuation, BranchContinuation)
    assert branch.step == 1
    assert branch.time_s == pytest.approx(16.0)
    assert branch.buoy_energy_hypothesis == "explicit_after_collect"
    assert branch.buoy_energy_j == (("buoy_a", 5000.0), ("buoy_b", 10000.0))
    cached = next(item for item in branch.packets if item.packet_id == "pkt_a")
    assert cached.location is PacketLocation.IN_UAV_CACHE
    assert cached.holder_id == "uav_0"
    # 100 bit / 100 bit/s at 1 W is 1 J, so a live collect leaves 9999 J.
    # The branch hypothesis is 5000 J and is not that private balance.
    assert live.mission_costs().buoy_remaining_j == (("buoy_a", 9999.0), ("buoy_b", 10000.0))
    clock = live.mission_snapshot()
    uploaded = model.step(branch, _upload(), rng=random.Random(1))
    stayed = model.step(
        uploaded.next_state,
        mission.actions(mission.stay("uav_0"), mission.stay("uav_1")),
        rng=random.Random(2),
    )
    assert uploaded.reward == 200.0
    assert uploaded.delivered_bits == 100
    assert stayed.next_state.step == 3
    assert stayed.next_state.time_s == pytest.approx(48.0)
    assert stayed.next_state.buoy_energy_j == (("buoy_a", 5000.0), ("buoy_b", 10000.0))
    assert branch.time_s == pytest.approx(16.0)
    assert live.mission_snapshot() == clock

    fresh = PhasedMissionEnv(scenario)
    opening = fresh.reset(seed=0)
    named = model.branch_from_belief(
        mapper.initial_belief(),
        opening.resources,
        rng=random.Random(3),
        buoy_energy_j={"buoy_b": 10000.0, "buoy_a": 10000.0},
        hypothesis="named_initial",
        branch_id="spend",
    )
    spent = model.step(named, _collect(), rng=random.Random(4))
    assert spent.reward == 0.0
    assert spent.next_state.buoy_energy_hypothesis == "branch_ledger"
    assert spent.next_state.buoy_energy_j == (("buoy_a", 9999.0), ("buoy_b", 10000.0))
    assert fresh.mission_snapshot().time_s == pytest.approx(0.0)


def test_dynamic_observation_keeps_its_sample_score_after_the_world_moves() -> None:
    physical = mission.calm(wind_sigma_mps=1.0, wind_tau_s=0.05, max_airspeed_mps=1.0e6)
    scenario = mission.mission_of(
        physical,
        (mission.packet("pkt_a", deadline_step=4),),
    )
    action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.WIND),
        mission.stay("uav_1"),
    )
    live = PhasedMissionEnv(scenario)
    live.reset(seed=0)
    before = live.mission_snapshot()
    model = ExplicitGenerativeModel(scenario)
    parent = model.initial_state(seed=0, branch_id="dynamic")
    parent_latent = _latent(parent)
    parent_time = parent.time_s
    first_rng = random.Random(1)
    before_rng = first_rng.getstate()
    first = model.step(parent, action, rng=first_rng)
    assert first_rng.getstate() != before_rng
    wind = _wind_value(first)
    continuation = first.next_state.continuation
    assert isinstance(continuation, BranchContinuation)
    end = continuation.world.wind.vector(continuation.world.cell_index(wind.observer_cell))
    assert abs(wind.value[0] - end[0]) > 1e-3 or abs(wind.value[1] - end[1]) > 1e-3
    assert wind.time_s == pytest.approx(10.0)
    assert first.next_state.time_s == pytest.approx(16.0)
    assert model.log_likelihood(first.next_state, wind) == 0.0
    rejected = replace(wind, value=(wind.value[0] + 1.0, wind.value[1]))
    assert model.log_likelihood(first.next_state, rejected) == -math.inf
    second = model.step(first.next_state, action, rng=random.Random(2))
    assert model.log_likelihood(second.next_state, wind) == 0.0
    assert model.log_likelihood(first.next_state, wind) == 0.0
    assert _latent(parent) == parent_latent
    assert parent.time_s == parent_time
    assert live.mission_snapshot() == before

    same = model.step(parent, action, rng=random.Random(1))
    other = model.step(parent, action, rng=random.Random(2))
    swapped_other = model.step(parent, action, rng=random.Random(2))
    swapped_same = model.step(parent, action, rng=random.Random(1))
    assert _latent(same.next_state) == _latent(first.next_state) == _latent(swapped_same.next_state)
    assert _wind_value(same).value == wind.value == _wind_value(swapped_same).value
    assert _latent(other.next_state) == _latent(swapped_other.next_state)
    assert _latent(other.next_state) != _latent(same.next_state)
    assert _latent(parent) == parent_latent


def test_closed_and_nonfinite_branches_do_not_commit() -> None:
    short = _debug()
    short = replace(
        short,
        physical=replace(
            short.physical,
            motion=replace(short.physical.motion, max_motion_steps=1),
        ),
    )
    live = PhasedMissionEnv(short)
    live.reset(seed=0)
    live_first = live.step(_collect())
    assert live_first.truncated is True
    assert live_first.reward == 0.0
    frozen = live.mission_snapshot()
    with pytest.raises(EpisodeClosedError):
        live.step(_upload())
    assert live.mission_snapshot() == frozen
    model = ExplicitGenerativeModel(short)
    parent = model.initial_state(seed=0, branch_id="short")
    first = model.step(parent, _collect(), rng=random.Random(0))
    assert first.truncated is True
    assert first.reward == 0.0
    assert first.next_state.truncated is True
    held = first.next_state.time_s
    with pytest.raises(EpisodeClosedError, match="branch is closed"):
        model.step(first.next_state, _upload(), rng=random.Random(0))
    assert first.next_state.time_s == held

    physical = mission.calm()
    scenario = mission.mission_of(
        physical,
        (
            mission.packet(
                "pkt_a",
                importance=1.0e308,
                deadline_step=0,
                location=PacketLocation.IN_UAV_CACHE,
            ),
        ),
    )
    action = mission.actions(
        mission.stay("uav_0", uploads=("pkt_a",)),
        mission.stay("uav_1"),
    )
    finite = PhasedMissionEnv(scenario)
    finite.reset(seed=0)
    before = finite.mission_snapshot()
    with pytest.raises(PhysicalStateError, match="delivery reward is not finite"):
        finite.step(action)
    assert finite.mission_snapshot() == before
    huge = ExplicitGenerativeModel(scenario)
    origin = huge.initial_state(seed=0, branch_id="infinite")
    with pytest.raises(PhysicalStateError, match="delivery reward is not finite"):
        huge.step(origin, action, rng=random.Random(0))
    assert origin.time_s == pytest.approx(0.0)
    assert origin.continuation is not None
    assert origin.continuation.world.time_s == pytest.approx(0.0)


def test_a_particle_that_emits_no_pilot_cannot_explain_one() -> None:
    scenario = _debug()
    model = ExplicitGenerativeModel(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.PILOT, pilot="buoy_a"),
        mission.stay("uav_1"),
    )
    rich = model.step(model.initial_state(seed=0, branch_id="rich"), action, rng=random.Random(0))
    pilot = next(item for item in rich.observations.observations if item.layer is MapLayerKind.LINK)
    assert model.log_likelihood(rich.next_state, pilot) == 0.0
    poor = model.branch_from_belief(
        belief,
        view.resources,
        rng=random.Random(0),
        buoy_energy_j={"buoy_a": 0.0, "buoy_b": 10000.0},
        hypothesis="configured_initial",
        branch_id="poor",
    )
    missed = model.step(poor, action, rng=random.Random(0))
    assert missed.observations.observations == ()
    assert missed.next_state.buoy_energy_j == (("buoy_a", 0.0), ("buoy_b", 10000.0))
    assert model.log_likelihood(missed.next_state, pilot) == -math.inf

    noisy = replace(
        load_mission_scenario(ROOT / "configs" / "scenarios" / "active_refresh.yaml"),
        pilot_noise_db=1.0,
    )
    noisy_model = ExplicitGenerativeModel(noisy)
    pilot_action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.PILOT, pilot="buoy_b"),
        mission.stay("uav_1"),
    )
    first = noisy_model.step(
        noisy_model.initial_state(seed=0, branch_id="near"),
        pilot_action,
        rng=random.Random(1),
    )
    second = noisy_model.step(
        noisy_model.initial_state(seed=2, branch_id="far"),
        pilot_action,
        rng=random.Random(1),
    )
    observed = next(item for item in first.observations.observations if item.layer is MapLayerKind.LINK)
    assert any(item.layer is MapLayerKind.LINK for item in second.observations.observations)
    own = noisy_model.log_likelihood(first.next_state, observed)
    other = noisy_model.log_likelihood(second.next_state, observed)
    assert math.isfinite(own) and math.isfinite(other)
    assert own > other
    own_batch = noisy_model.log_likelihood_batch(first.next_state, (observed,))
    other_batch = noisy_model.log_likelihood_batch(second.next_state, (observed,))
    assert math.isfinite(own_batch) and math.isfinite(other_batch)
    assert own_batch > other_batch


def test_a_received_pilot_and_an_empty_batch_reject_each_other() -> None:
    scenario = _debug()
    model = ExplicitGenerativeModel(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.PILOT, pilot="buoy_a"),
        mission.stay("uav_1"),
    )
    rich = model.step(model.initial_state(seed=0, branch_id="rich"), action, rng=random.Random(0))
    pilot = next(item for item in rich.observations.observations if item.layer is MapLayerKind.LINK)
    poor = model.branch_from_belief(
        belief,
        view.resources,
        rng=random.Random(0),
        buoy_energy_j={"buoy_a": 0.0, "buoy_b": 10000.0},
        hypothesis="configured_initial",
        branch_id="poor",
    )
    missed = model.step(poor, action, rng=random.Random(0))
    assert model.log_likelihood_batch(rich.next_state, (pilot,)) == 0.0
    assert model.log_likelihood_batch(rich.next_state, ()) == -math.inf
    assert model.log_likelihood_batch(missed.next_state, (pilot,)) == -math.inf
    assert model.log_likelihood_batch(missed.next_state, ()) == 0.0
    assert public_transition_key(rich.next_state) != public_transition_key(missed.next_state)
    stayed = model.step(
        model.initial_state(seed=0, branch_id="stay"),
        mission.actions(mission.stay("uav_0"), mission.stay("uav_1")),
        rng=random.Random(0),
    )
    collected = model.step(
        model.initial_state(seed=0, branch_id="got"),
        _collect(),
        rng=random.Random(0),
    )
    assert public_transition_key(stayed.next_state) != public_transition_key(collected.next_state)


def test_every_vehicle_failing_closes_the_branch() -> None:
    rows, cols = 2, 3
    motion = mission.helpers.motion(
        grid_rows=rows,
        grid_cols=cols,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(1, 2))),
        shore_base_cell=GridCoord(0, 0),
        max_motion_steps=4,
    )
    physical = mission.calm(
        motion=motion,
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        ground_speed_mps=10.0,
        prescribed_wind=mission.wind_grid(
            rows, cols, {(0, 0): (15.0, 0.0), (1, 2): (15.0, 0.0)}
        ),
        buoys=(
            mission.helpers.buoy(
                "buoy_a", anchor_x_m=50.0, anchor_y_m=-50.0, sigma_m=0.0, radius_m=0.0
            ),
        ),
    )
    scenario = mission.mission_of(physical, (mission.packet("left", deadline_step=3),))
    model = ExplicitGenerativeModel(scenario)
    action = mission.actions(mission.stay("uav_0"), mission.stay("uav_1"))
    sample = model.step(
        model.initial_state(seed=0, branch_id="both"),
        action,
        rng=random.Random(0),
    )
    assert sample.terminated is True
    assert all_vehicles_failed(sample.next_state)
    with pytest.raises(EpisodeClosedError):
        model.step(sample.next_state, action, rng=random.Random(1))
