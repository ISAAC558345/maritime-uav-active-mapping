"""Acceptance tests for phased sensing, ownership, and on-time delivery.

Durations use size_bits / bit_rate_bps. A 100 bit packet at 100 bit/s occupies
1 second. Expected geometry uses the prescribed wind and anchors in the test,
not a value copied back out of the function under test.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from maritime_uav.core.types import (
    SHORE_BASE_ID,
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    UAVAction,
    UAVMode,
)
from maritime_uav.envs import (
    EpisodeClosedError,
    IllegalActionError,
    MotionConfigError,
    PhasedMissionEnv,
    PhysicalConfigError,
    PhysicalStateError,
    load_mission_scenario,
    load_motion_scenario,
    load_physical_scenario,
)
from maritime_uav.envs.mission_scenario import CommSlot, MissionScenario, PacketSpec
from maritime_uav.physics.world import PhysicalWorld
from maritime_uav.sensing.transfer import (
    RESULT_CHANNEL,
    RESULT_ENERGY,
    RESULT_INTERRUPTED,
    RESULT_NOT_STARTED,
    RESULT_RANGE,
    RESULT_SLOT,
    RESULT_SUCCESS,
    TransferAsk,
    plan_slot,
    transmission_seconds,
)

ROOT = Path(__file__).resolve().parents[1]
_HELPER_PATH = ROOT / "tests" / "test_physical_model.py"
_SPEC = importlib.util.spec_from_file_location("physical_helpers", _HELPER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
helpers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(helpers)


def packet(
    packet_id: str,
    *,
    buoy_id: str = "buoy_a",
    size_bits: int = 100,
    importance: float = 2.0,
    deadline_step: int = 1,
    location: PacketLocation = PacketLocation.AT_BUOY,
    holder_id: str | None = None,
) -> PacketSpec:
    if holder_id is None:
        if location is PacketLocation.AT_BUOY:
            holder_id = buoy_id
        elif location is PacketLocation.AT_SHORE_BASE:
            holder_id = SHORE_BASE_ID
        else:
            holder_id = "uav_0"
    return PacketSpec(packet_id, buoy_id, size_bits, importance, deadline_step, location, holder_id)


def mission_of(physical: object, packets: tuple[PacketSpec, ...], **overrides: object) -> MissionScenario:
    values: dict[str, object] = {
        "physical": physical,
        "packets": packets,
        "bit_rate_bps": 100.0,
        "snr_threshold_db": -1000.0,
        "pilot_request_s": 0.0,
        "pilot_response_s": 0.2,
        "control_summary_s": 0.0,
        "slots": (CommSlot("uav_0", 2.0), CommSlot("uav_1", 2.0)),
        "sensor_power_w": 5.0,
        "comm_device_power_w": 4.0,
        "uav_rf_power_w": 2.0,
        "buoy_tx_power_w": 1.0,
        "buoy_energy_j": 1000.0,
        "wind_noise_mps": 0.0,
        "radar_range_noise_m": 0.0,
        "radar_azimuth_noise_rad": 0.0,
        "pilot_noise_db": 0.0,
        "radar_max_slant_range_m": 500.0,
        "radar_min_horizontal_m": 1.0e-6,
        "sample_offset_s": 0.0,
    }
    values.update(overrides)
    return MissionScenario(**values)  # type: ignore[arg-type]


def calm(**overrides: object) -> object:
    values: dict[str, object] = {
        "communicate_duration_s": 4.0,
        "sense_duration_s": 2.0,
        "wind_sigma_mps": 0.0,
        "max_airspeed_mps": 40.0,
        "buoys": (helpers.buoy("buoy_a", sigma_m=0.0, radius_m=0.0),),
    }
    values.update(overrides)
    return helpers.physical(**values)


def wind_grid(rows: int, cols: int, special: dict[tuple[int, int], tuple[float, float]]) -> tuple:
    return tuple(
        (GridCoord(row, col), *special.get((row, col), (0.0, 0.0)))
        for row in range(rows)
        for col in range(cols)
    )


def actions(*items: UAVAction) -> JointAction:
    return JointAction(tuple(items))


def stay(uav_id: str, **kwargs: object) -> UAVAction:
    values: dict[str, object] = {
        "move": Move.STAY,
        "task": None,
        "sense": SenseRequest.NONE,
        "pilot": None,
        "uploads": (),
    }
    values.update(kwargs)
    return UAVAction(
        uav_id,
        values["move"],  # type: ignore[arg-type]
        values["task"],  # type: ignore[arg-type]
        values["sense"],  # type: ignore[arg-type]
        values["pilot"],  # type: ignore[arg-type]
        values["uploads"],  # type: ignore[arg-type]
    )


def both(**kwargs: object) -> JointAction:
    return actions(stay("uav_0", **kwargs), stay("uav_1"))


def test_transmission_time_is_one_second() -> None:
    assert transmission_seconds(100, 100) == 1.0


def test_degenerate_radar_and_zero_link_do_not_invent_results() -> None:
    colocated = calm(
        sense_duration_s=0.0,
        altitude_m=2.0,
        buoy_antenna_height_m=2.0,
        buoys=(helpers.buoy("buoy_a", anchor_x_m=150.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),),
    )
    radar = PhasedMissionEnv(mission_of(colocated, (packet("pkt_a", deadline_step=3),)))
    radar.reset(seed=0)
    result = radar.step(actions(stay("uav_0", sense=SenseRequest.RADAR), stay("uav_1")))
    assert result.observations.observations == ()
    env = PhasedMissionEnv(mission_of(colocated, (packet("pkt_a", deadline_step=3),)))
    env.reset(seed=0)
    before = env.mission_snapshot()
    with pytest.raises(PhysicalStateError):
        env.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert env.mission_snapshot() == before
    with pytest.raises(IllegalActionError) as missing:
        env.step(actions(stay("uav_0", sense=SenseRequest.PILOT), stay("uav_1")))
    assert any(reason.startswith("missing_pilot:") for reason in missing.value.reasons)
    assert env.mission_snapshot() == before


def test_deadline_reward_and_expiry() -> None:
    spec = packet("pkt_a", size_bits=100, importance=2, deadline_step=1)
    env = PhasedMissionEnv(mission_of(calm(), (spec,)))
    env.reset(seed=0)
    collected = env.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert collected.reward == 0.0
    assert collected.delivered_bits == 0
    assert collected.view.resources.step == 1
    assert collected.observations.observations == ()
    held = collected.view.resources.packets[0]
    assert held.location is PacketLocation.IN_UAV_CACHE
    assert held.holder_id == "uav_0"
    assert collected.view.resources.uavs[0].cache == ("pkt_a",)
    delivered = env.step(actions(stay("uav_0", uploads=("pkt_a",)), stay("uav_1")))
    assert delivered.reward == 200.0
    assert delivered.delivered_bits == 100
    assert delivered.view.resources.step == 2
    assert delivered.view.resources.packets[0].location is PacketLocation.AT_SHORE_BASE
    assert delivered.view.resources.uavs[0].cache == ()
    before = env.mission_snapshot()
    with pytest.raises(IllegalActionError) as caught:
        env.step(actions(stay("uav_0", uploads=("pkt_a",)), stay("uav_1")))
    assert any(reason.startswith("not_owned:") for reason in caught.value.reasons)
    assert env.mission_snapshot() == before

    late = PhasedMissionEnv(mission_of(calm(), (spec,)))
    late.reset(seed=0)
    late.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    missed = late.step(both())
    assert missed.reward == 0.0
    assert missed.delivered_bits == 0
    assert missed.view.resources.step == 2
    assert missed.view.resources.packets[0].location is PacketLocation.EXPIRED
    assert missed.view.resources.uavs[0].cache == ()


def test_ownership_rejections_are_atomic() -> None:
    packets = (
        packet("shared"),
        packet("cached", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_0", deadline_step=4),
    )
    env = PhasedMissionEnv(mission_of(calm(), packets))
    env.reset(seed=1)
    before = env.mission_snapshot()
    with pytest.raises(IllegalActionError) as claimed:
        env.step(actions(stay("uav_0", task="shared"), stay("uav_1", task="shared")))
    assert any(reason.startswith("duplicate_claim:") for reason in claimed.value.reasons)
    with pytest.raises(IllegalActionError) as crossed:
        env.step(actions(stay("uav_0"), stay("uav_1", uploads=("cached",))))
    assert any(reason.startswith("cross_upload:") for reason in crossed.value.reasons)
    with pytest.raises(IllegalActionError) as same_step:
        env.step(actions(stay("uav_0", task="shared", uploads=("shared",)), stay("uav_1")))
    assert any(reason.startswith("same_step_upload:") for reason in same_step.value.reasons)
    assert env.mission_snapshot() == before

    env.step(actions(stay("uav_0", task="shared"), stay("uav_1")))
    assert env.decision_view().resources.uavs[0].cache == ("shared", "cached")
    failed = env.step(actions(stay("uav_0", uploads=("cached",)), stay("uav_1")))
    # The default threshold accepts the upload. Replace with a fresh high-threshold env below.
    assert failed.view.resources.packets[1].location is PacketLocation.AT_SHORE_BASE

    noisy = PhasedMissionEnv(mission_of(calm(), (packet("cached", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_0", deadline_step=4),), snr_threshold_db=1000.0))
    noisy.reset(seed=1)
    result = noisy.step(actions(stay("uav_0", uploads=("cached",)), stay("uav_1")))
    assert result.failure is None
    assert result.view.resources.uavs[0].mode is UAVMode.ON_MISSION
    assert result.view.resources.packets[0].location is PacketLocation.IN_UAV_CACHE
    assert result.view.resources.uavs[0].cache == ("cached",)
    assert any(event.result == RESULT_CHANNEL for event in noisy.comm_events())


def test_sensor_layers_sources_and_separate_noise() -> None:
    cells = wind_grid(3, 3, {(1, 1): (3.0, -1.0)})
    world = calm(
        prescribed_wind=cells,
        buoys=(
            helpers.buoy("near", anchor_x_m=250.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),
            helpers.buoy("far", anchor_x_m=100000.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),
        ),
    )
    wind_env = PhasedMissionEnv(mission_of(world, (packet("pkt", buoy_id="near"),), wind_noise_mps=0.0))
    wind_env.reset(seed=2)
    wind_result = wind_env.step(actions(stay("uav_0", sense=SenseRequest.WIND), stay("uav_1")))
    assert [item.layer for item in wind_result.observations.observations] == [MapLayerKind.WIND]
    observation = wind_result.observations.observations[0]
    assert observation.source is ObservationSource.AIRBORNE_SENSOR
    assert observation.value == pytest.approx((3.0, -1.0))
    assert observation.observer_cell == GridCoord(1, 1)
    assert observation.step == 0
    assert observation.time_s == pytest.approx(10.0)
    assert wind_result.view.belief.wind == ()
    assert wind_result.view.belief.seen_observation_ids == ()

    radar_env = PhasedMissionEnv(mission_of(world, (packet("pkt", buoy_id="near"),)))
    radar_env.reset(seed=2)
    radar_result = radar_env.step(actions(stay("uav_0", sense=SenseRequest.RADAR), stay("uav_1")))
    assert [item.layer for item in radar_result.observations.observations] == [MapLayerKind.BUOY_POSITION]
    assert radar_result.observations.observations[0].subject_id == "buoy:near"
    assert radar_result.observations.observations[0].source is ObservationSource.RADAR

    pilot_env = PhasedMissionEnv(
        mission_of(world, (packet("pkt", buoy_id="near"),), pilot_request_s=0.1, pilot_response_s=0.1)
    )
    pilot_env.reset(seed=2)
    pilot_result = pilot_env.step(
        actions(stay("uav_0", sense=SenseRequest.PILOT, pilot="near"), stay("uav_1"))
    )
    assert [item.layer for item in pilot_result.observations.observations] == [MapLayerKind.LINK]
    link = pilot_result.observations.observations[0]
    assert link.source is ObservationSource.COMM_PILOT
    assert link.link_direction == "buoy_to_uav"
    assert link.transmitter_kind == "buoy"
    assert link.transmitter_id == "near"
    assert link.receiver_kind == "uav"
    assert link.receiver_id == "uav_0"
    assert len(set(pilot_result.observations.observation_ids())) == 1

    none_env = PhasedMissionEnv(mission_of(world, (packet("pkt", buoy_id="near"),), wind_noise_mps=0.4))
    noisy_env = PhasedMissionEnv(mission_of(world, (packet("pkt", buoy_id="near"),), wind_noise_mps=0.4))
    none_env.reset(seed=5)
    noisy_env.reset(seed=5)
    none_env.step(both())
    noisy_step = noisy_env.step(actions(stay("uav_0", sense=SenseRequest.WIND), stay("uav_1")))
    assert none_env.mission_snapshot().hidden.rng_tokens == noisy_env.mission_snapshot().hidden.rng_tokens
    assert none_env.mission_snapshot().observation_tokens != noisy_env.mission_snapshot().observation_tokens
    assert noisy_step.observations.observations[0].value != pytest.approx((3.0, -1.0))
    again = PhasedMissionEnv(mission_of(world, (packet("pkt", buoy_id="near"),), wind_noise_mps=0.4))
    again.reset(seed=5)
    repeated = again.step(actions(stay("uav_0", sense=SenseRequest.WIND), stay("uav_1")))
    assert repeated.observations == noisy_step.observations


def test_slot_gates_and_shared_clock() -> None:
    spec = packet("pkt_a", size_bits=100, importance=2, deadline_step=3)
    physical = calm(sense_duration_s=0.0, communicate_duration_s=2.0)
    tight = (CommSlot("uav_0", 1.0), CommSlot("uav_1", 1.0))
    exact = PhasedMissionEnv(mission_of(physical, (spec,), slots=tight))
    exact.reset(seed=0)
    done = exact.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert done.view.resources.packets[0].location is PacketLocation.IN_UAV_CACHE
    assert any(event.kind == "collect" and event.duration_s == 1.0 for event in exact.comm_events())

    short = PhasedMissionEnv(
        mission_of(
            calm(sense_duration_s=0.0, communicate_duration_s=2.0),
            (spec,),
            slots=(CommSlot("uav_0", 0.5), CommSlot("uav_1", 0.5)),
        )
    )
    short.reset(seed=0)
    before_energy = short.mission_costs().buoy_remaining_j
    blocked = short.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert blocked.view.resources.packets[0].location is PacketLocation.AT_BUOY
    assert any(event.result == RESULT_SLOT for event in short.comm_events())
    assert short.mission_costs().buoy_remaining_j == before_energy

    denied = PhasedMissionEnv(mission_of(physical, (spec,), snr_threshold_db=1000.0, slots=tight))
    denied.reset(seed=0)
    denied.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert denied.decision_view().resources.packets[0].location is PacketLocation.AT_BUOY
    assert any(event.result == RESULT_CHANNEL for event in denied.comm_events())
    assert denied.mission_costs().buoy_remaining_j[0][1] == pytest.approx(999.0)

    dry = PhasedMissionEnv(mission_of(physical, (spec,), buoy_energy_j=0.0, slots=tight))
    dry.reset(seed=0)
    dry.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert dry.decision_view().resources.packets[0].location is PacketLocation.AT_BUOY
    assert any(event.result == RESULT_ENERGY for event in dry.comm_events())
    assert dry.mission_costs().buoy_remaining_j[0][1] == 0.0

    distant = calm(
        sense_duration_s=0.0,
        communicate_duration_s=2.0,
        link_min_distance_m=5000.0,
        link_max_distance_m=10000.0,
    )
    ranged = PhasedMissionEnv(mission_of(distant, (spec,), slots=(CommSlot("uav_0", 1.0), CommSlot("uav_1", 1.0))))
    ranged.reset(seed=0)
    ranged.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert ranged.decision_view().resources.packets[0].location is PacketLocation.AT_BUOY
    assert any(event.result == RESULT_RANGE for event in ranged.comm_events())
    assert ranged.mission_costs().buoy_remaining_j[0][1] == 1000.0

    moving = calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        wind_sigma_mps=0.4,
        buoys=(helpers.buoy("buoy_a", sigma_m=1.0, radius_m=5.0),),
        buoy_to_uav=helpers.link_class(residual_sigma_db=0.3),
        uav_to_shore=helpers.link_class(residual_sigma_db=0.3),
    )
    small = PhasedMissionEnv(mission_of(moving, (packet("pkt_a", size_bits=100, deadline_step=3),)))
    large = PhasedMissionEnv(mission_of(moving, (packet("pkt_a", size_bits=400, deadline_step=3),)))
    pilot = PhasedMissionEnv(
        mission_of(moving, (packet("pkt_a", size_bits=100, deadline_step=3),), pilot_request_s=0.2, pilot_response_s=0.2)
    )
    for env in (small, large, pilot):
        env.reset(seed=9)
    small.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    large.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    pilot.step(actions(stay("uav_0", task="pkt_a", sense=SenseRequest.PILOT, pilot="buoy_a"), stay("uav_1")))
    assert small.mission_snapshot().hidden == large.mission_snapshot().hidden
    assert small.mission_snapshot().hidden == pilot.mission_snapshot().hidden
    swapped = PhasedMissionEnv(mission_of(moving, (packet("pkt_a", size_bits=100, deadline_step=3),)))
    swapped.reset(seed=9)
    swapped.step(actions(stay("uav_1"), stay("uav_0", task="pkt_a")))
    assert swapped.mission_snapshot().hidden == small.mission_snapshot().hidden


def test_flight_failure_voids_only_the_failed_vehicle() -> None:
    rows, cols = 2, 3
    motion = helpers.motion(
        grid_rows=rows,
        grid_cols=cols,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(1, 2))),
        shore_base_cell=GridCoord(0, 2),
        max_motion_steps=6,
    )
    gust = calm(
        motion=motion,
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        ground_speed_mps=10.0,
        prescribed_wind=wind_grid(rows, cols, {(0, 1): (15.0, 0.0)}),
        buoys=(helpers.buoy("buoy_a", anchor_x_m=50.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),),
    )
    packets = (
        packet("pkt_old", location=PacketLocation.AT_SHORE_BASE, deadline_step=5, size_bits=10, importance=1),
        packet("pkt_cache", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_0", deadline_step=5),
        packet("pkt_try", deadline_step=5),
        packet("pkt_ok", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_1", deadline_step=5, size_bits=40, importance=1),
    )
    env = PhasedMissionEnv(mission_of(gust, packets))
    env.reset(seed=0)
    result = env.step(
        actions(
            stay("uav_0", move=Move.EAST, task="pkt_try", uploads=("pkt_cache",)),
            stay("uav_1", uploads=("pkt_ok",)),
        )
    )
    locations = {item.packet_id: item.location for item in result.view.resources.packets}
    assert locations["pkt_old"] is PacketLocation.AT_SHORE_BASE
    assert locations["pkt_cache"] is PacketLocation.LOST
    assert locations["pkt_try"] is PacketLocation.AT_BUOY
    assert locations["pkt_ok"] is PacketLocation.AT_SHORE_BASE
    assert result.reward == 40.0
    assert result.delivered_bits == 40
    assert result.terminated is False
    assert result.failure is not None and result.failure.subject_id == "uav_0"
    modes = {uav.uav_id: uav.mode for uav in result.view.resources.uavs}
    cells = {uav.uav_id: uav.cell for uav in result.view.resources.uavs}
    assert modes["uav_0"] is UAVMode.FAILED
    assert cells["uav_0"] == GridCoord(0, 1)
    assert modes["uav_1"] is UAVMode.ON_MISSION
    assert result.view.resources.uavs[0].cache == ()
    continued = env.step(actions(stay("uav_1")))
    assert continued.terminated is False
    assert continued.view.resources.step == 2
    assert {uav.uav_id: uav.mode for uav in continued.view.resources.uavs}["uav_1"] is UAVMode.ON_MISSION

    both_wind = calm(
        motion=motion,
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        prescribed_wind=wind_grid(rows, cols, {(0, 0): (15.0, 0.0), (1, 2): (15.0, 0.0)}),
        buoys=(helpers.buoy("buoy_a", anchor_x_m=50.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),),
    )
    ended = PhasedMissionEnv(
        mission_of(
            both_wind,
            (
                packet("left", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_0", deadline_step=5),
                packet("right", location=PacketLocation.IN_UAV_CACHE, holder_id="uav_1", deadline_step=5),
            ),
        )
    )
    ended.reset(seed=0)
    crashed = ended.step(actions(stay("uav_0"), stay("uav_1")))
    assert crashed.terminated is True
    assert len(crashed.failures) == 2
    assert {item.location for item in crashed.view.resources.packets} == {PacketLocation.LOST}
    with pytest.raises(EpisodeClosedError):
        ended.step(actions(stay("uav_1")))


def test_reset_and_numeric_failures_do_not_commit() -> None:
    spec = packet("pkt_a", deadline_step=3)
    env = PhasedMissionEnv(mission_of(calm(wind_sigma_mps=0.2, buoys=(helpers.buoy("buoy_a", sigma_m=0.5),)), (spec,)))
    control = PhasedMissionEnv(mission_of(calm(wind_sigma_mps=0.2, buoys=(helpers.buoy("buoy_a", sigma_m=0.5),)), (spec,)))
    env.reset(seed=4)
    control.reset(seed=4)
    env.step(both())
    control.step(both())
    before = env.mission_snapshot()
    with pytest.raises(TypeError):
        env.reset(seed=True)  # type: ignore[arg-type]
    assert env.mission_snapshot() == before
    env.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    control.step(actions(stay("uav_0", task="pkt_a"), stay("uav_1")))
    assert env.mission_snapshot() == control.mission_snapshot()
    env.reset(seed=-3)
    fresh = PhasedMissionEnv(mission_of(calm(wind_sigma_mps=0.2, buoys=(helpers.buoy("buoy_a", sigma_m=0.5),)), (spec,)))
    fresh.reset(seed=-3)
    assert env.mission_snapshot() == fresh.mission_snapshot()
    assert env.mission_snapshot().step == 0
    assert env.mission_snapshot().packets[0].location is PacketLocation.AT_BUOY

    extreme = calm(
        max_airspeed_mps=1.0e300,
        prescribed_wind=wind_grid(3, 3, {(1, 2): (1.0e200, 0.0)}),
        buoys=(helpers.buoy("buoy_a", sigma_m=0.0, radius_m=0.0),),
    )
    bad = PhasedMissionEnv(mission_of(extreme, (spec,)))
    twin = PhasedMissionEnv(mission_of(extreme, (spec,)))
    bad.reset(seed=0)
    twin.reset(seed=0)
    untouched = bad.mission_snapshot()
    with pytest.raises(PhysicalStateError):
        bad.step(actions(stay("uav_0", move=Move.EAST), stay("uav_1")))
    assert bad.mission_snapshot() == untouched
    bad.step(both())
    twin.step(both())
    assert bad.mission_snapshot() == twin.mission_snapshot()


def test_comm_failure_is_judged_before_the_shared_buoy_is_spent() -> None:
    rows, cols = 2, 3
    motion = helpers.motion(
        grid_rows=rows,
        grid_cols=cols,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(1, 2))),
        shore_base_cell=GridCoord(0, 2),
        max_motion_steps=6,
    )
    gust = calm(
        motion=motion,
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        ground_speed_mps=10.0,
        prescribed_wind=wind_grid(rows, cols, {(0, 1): (15.0, 0.0)}),
        buoys=(helpers.buoy("buoy_a", anchor_x_m=50.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),),
    )
    env = PhasedMissionEnv(
        mission_of(
            gust,
            (packet("pkt_fail", deadline_step=5), packet("pkt_live", deadline_step=5)),
            buoy_energy_j=1.0,
        )
    )
    env.reset(seed=0)
    result = env.step(
        actions(
            stay("uav_0", move=Move.EAST, task="pkt_fail"),
            stay("uav_1", task="pkt_live"),
        )
    )
    located = {item.packet_id: (item.location, item.holder_id) for item in result.view.resources.packets}
    assert located["pkt_fail"] == (PacketLocation.AT_BUOY, "buoy_a")
    assert located["pkt_live"] == (PacketLocation.IN_UAV_CACHE, "uav_1")
    assert result.failure is not None and result.failure.subject_id == "uav_0"
    costs = env.mission_costs()
    assert dict(costs.buoy_remaining_j)["buoy_a"] == pytest.approx(0.0)
    assert dict(costs.comm_device_j)["uav_0"] == pytest.approx(0.0)
    assert dict(costs.comm_device_j)["uav_1"] == pytest.approx(8.0)
    hover = next(item for item in costs.propulsion.last_step if item.uav_id == "uav_0")
    assert hover.communicate_j > 0.0


def _gust_from(instant: float):
    """Headwind of 15 m/s for ``uav_0`` once the communicate clock reaches ``instant``.

    The schedule is part of the test. Expected joules below are computed from
    the slot times and the powers in ``mission_of``, not read back from the env.
    """

    original = PhysicalWorld.wind_for

    def wind(world, motion, *, phase, segment_index, segment_count):
        if phase == "communicate" and motion.uav_id == "uav_0" and world.time_s >= instant:
            return (15.0, 0.0)
        return original(
            world,
            motion,
            phase=phase,
            segment_index=segment_index,
            segment_count=segment_count,
        )

    return patch.object(PhysicalWorld, "wind_for", wind)


def test_unstarted_collection_after_11s_does_not_spend_the_shared_buoy() -> None:
    physical = calm(sense_duration_s=0.0, communicate_duration_s=4.0, max_airspeed_mps=12.0)
    env = PhasedMissionEnv(
        mission_of(
            physical,
            (packet("left", deadline_step=5), packet("right", deadline_step=5)),
            buoy_energy_j=2.0,
            pilot_request_s=0.2,
            pilot_response_s=0.8,
        )
    )
    env.reset(seed=0)
    with _gust_from(11.0):
        result = env.step(
            actions(stay("uav_0", task="left", pilot="buoy_a"), stay("uav_1", task="right"))
        )
    assert result.failure is not None
    assert "OUT_OF_FLIGHT_ENVELOPE:uav_0:communicate:11.0:" in result.failure.detail
    events = {
        (event.uav_id, event.kind): event
        for event in env.comm_events()
        if event.kind != "control_summary"
    }
    pilot = events[("uav_0", "pilot")]
    blocked = events[("uav_0", "collect")]
    live = events[("uav_1", "collect")]
    assert pilot.start_s == pytest.approx(10.0)
    assert pilot.end_s == pytest.approx(11.0)
    assert pilot.energy_j == pytest.approx(0.8)
    assert pilot.result == "voided_by_flight_failure"
    assert blocked.start_s == pytest.approx(11.0)
    assert blocked.energy_j == pytest.approx(0.0)
    assert blocked.duration_s == pytest.approx(0.0)
    assert blocked.result == RESULT_NOT_STARTED
    assert live.start_s == pytest.approx(12.0)
    assert live.end_s == pytest.approx(13.0)
    assert live.energy_j == pytest.approx(1.0)
    assert live.result == "success"
    located = {item.packet_id: item.location for item in result.view.resources.packets}
    assert located["left"] is PacketLocation.AT_BUOY
    assert located["right"] is PacketLocation.IN_UAV_CACHE
    costs = env.mission_costs()
    assert dict(costs.buoy_remaining_j)["buoy_a"] == pytest.approx(0.2)
    assert dict(costs.comm_device_j)["uav_0"] == pytest.approx(4.0)
    assert dict(costs.comm_device_j)["uav_1"] == pytest.approx(8.0)


def test_interrupted_reply_charges_only_the_transmitted_part() -> None:
    physical = calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        max_physics_dt_s=0.5,
    )
    during_reply = PhasedMissionEnv(
        mission_of(
            physical,
            (packet("left", deadline_step=5),),
            buoy_energy_j=2.0,
            pilot_request_s=0.4,
            pilot_response_s=0.8,
        )
    )
    during_reply.reset(seed=0)
    with _gust_from(10.5):
        during_reply.step(actions(stay("uav_0", pilot="buoy_a"), stay("uav_1")))
    reply = next(event for event in during_reply.comm_events() if event.kind == "pilot")
    assert reply.result == RESULT_INTERRUPTED
    assert reply.duration_s == pytest.approx(0.5)
    assert reply.energy_j == pytest.approx(0.1)
    assert dict(during_reply.mission_costs().buoy_remaining_j)["buoy_a"] == pytest.approx(1.9)
    assert dict(during_reply.mission_costs().comm_device_j)["uav_0"] == pytest.approx(2.0)

    during_request = PhasedMissionEnv(
        mission_of(
            calm(
                sense_duration_s=0.0,
                communicate_duration_s=4.0,
                max_airspeed_mps=12.0,
                max_physics_dt_s=0.2,
            ),
            (packet("left", deadline_step=5),),
            buoy_energy_j=2.0,
            pilot_request_s=0.4,
            pilot_response_s=0.8,
        )
    )
    during_request.reset(seed=0)
    with _gust_from(10.2):
        during_request.step(actions(stay("uav_0", pilot="buoy_a"), stay("uav_1")))
    request = next(event for event in during_request.comm_events() if event.kind == "pilot")
    assert request.result == RESULT_INTERRUPTED
    assert request.energy_j == pytest.approx(0.0)
    assert dict(during_request.mission_costs().buoy_remaining_j)["buoy_a"] == pytest.approx(2.0)


def test_upload_that_finishes_before_the_breach_is_still_voided() -> None:
    physical = calm(sense_duration_s=0.0, communicate_duration_s=4.0, max_airspeed_mps=12.0)
    cached = packet(
        "cached",
        location=PacketLocation.IN_UAV_CACHE,
        holder_id="uav_0",
        deadline_step=5,
        size_bits=40,
        importance=1,
    )
    env = PhasedMissionEnv(mission_of(physical, (cached,)))
    env.reset(seed=0)
    with _gust_from(11.0):
        result = env.step(actions(stay("uav_0", uploads=("cached",)), stay("uav_1")))
    upload = next(event for event in env.comm_events() if event.kind == "upload")
    assert upload.start_s == pytest.approx(10.0)
    assert upload.end_s == pytest.approx(10.4)
    assert upload.energy_j == pytest.approx(0.8)
    assert upload.result == "voided_by_flight_failure"
    assert result.reward == 0.0
    assert result.delivered_bits == 0
    assert result.view.resources.packets[0].location is PacketLocation.LOST
    assert dict(env.mission_costs().rf_j)["uav_0"] == pytest.approx(0.8)

    cut = packet(
        "cut",
        location=PacketLocation.IN_UAV_CACHE,
        holder_id="uav_0",
        deadline_step=5,
        size_bits=100,
        importance=1,
    )
    partial = PhasedMissionEnv(
        mission_of(
            calm(
                sense_duration_s=0.0,
                communicate_duration_s=4.0,
                max_airspeed_mps=12.0,
                max_physics_dt_s=0.5,
            ),
            (cut,),
        )
    )
    partial.reset(seed=0)
    with _gust_from(10.5):
        stopped = partial.step(actions(stay("uav_0", uploads=("cut",)), stay("uav_1")))
    stopped_upload = next(event for event in partial.comm_events() if event.kind == "upload")
    assert stopped_upload.result == RESULT_INTERRUPTED
    assert stopped_upload.energy_j == pytest.approx(1.0)
    assert stopped.reward == 0.0
    assert stopped.view.resources.packets[0].location is PacketLocation.LOST
    assert dict(partial.mission_costs().rf_j)["uav_0"] == pytest.approx(1.0)


def test_sense_sample_lands_on_the_configured_instant() -> None:
    cells = wind_grid(3, 3, {(1, 1): (3.0, -1.0)})
    world = calm(prescribed_wind=cells, wind_sigma_mps=0.0)
    expected = {0.2: 10.2, 1.5: 11.5, 2.0: 12.0}
    for offset, instant in expected.items():
        env = PhasedMissionEnv(
            mission_of(world, (packet("pkt"),), sample_offset_s=offset, wind_noise_mps=0.0)
        )
        env.reset(seed=1)
        result = env.step(both(sense=SenseRequest.WIND))
        observation = result.observations.observations[0]
        assert observation.time_s == pytest.approx(instant)
        assert observation.value == pytest.approx((3.0, -1.0))

    moving = calm(wind_sigma_mps=0.4, wind_tau_s=10.0, sense_duration_s=2.0)
    sensed = PhasedMissionEnv(mission_of(moving, (packet("pkt"),), sample_offset_s=0.2, wind_noise_mps=0.0))
    ignored = PhasedMissionEnv(mission_of(moving, (packet("pkt"),), sample_offset_s=0.2, wind_noise_mps=0.0))
    sensed.reset(seed=4)
    ignored.reset(seed=4)
    sensed.step(both(sense=SenseRequest.WIND))
    ignored.step(both(sense=SenseRequest.NONE))
    assert sensed.mission_snapshot().hidden == ignored.mission_snapshot().hidden


def test_pilot_records_sample_time_separately_from_completion() -> None:
    world = calm(
        sense_duration_s=2.0,
        communicate_duration_s=4.0,
        buoy_to_uav=helpers.link_class(residual_sigma_db=1.0, residual_tau_s=30.0),
        buoys=(helpers.buoy("near", anchor_x_m=150.0, anchor_y_m=-150.0, sigma_m=0.0, radius_m=0.0),),
    )
    env = PhasedMissionEnv(
        mission_of(
            world,
            (packet("pkt", buoy_id="near"),),
            pilot_request_s=0.2,
            pilot_response_s=0.2,
            pilot_noise_db=0.0,
        )
    )
    env.reset(seed=3)
    result = env.step(actions(stay("uav_0", sense=SenseRequest.PILOT, pilot="near"), stay("uav_1")))
    link = result.observations.observations[0]
    assert link.time_s == pytest.approx(12.0)
    assert link.received_time_s == pytest.approx(12.4)
    assert link.time_s != link.received_time_s
    assert math.isfinite(link.value[0])


def test_nonfinite_measurement_noise_does_not_commit() -> None:
    env = PhasedMissionEnv(mission_of(calm(), (packet("pkt"),), wind_noise_mps=1.0e308))
    env.reset(seed=0)
    before = env.mission_snapshot()
    with pytest.raises(PhysicalStateError, match="finite"):
        env.step(both(sense=SenseRequest.WIND))
    assert env.mission_snapshot() == before


def test_mission_debug_file_collects_then_delivers() -> None:
    path = ROOT / "configs" / "scenarios" / "mission_debug.yaml"
    with pytest.raises(MotionConfigError):
        load_motion_scenario(path)
    with pytest.raises(PhysicalConfigError):
        load_physical_scenario(path)
    loaded = load_mission_scenario(path)
    assert loaded.mode == "mission"
    assert loaded.physical.survivor_conditional_risk_limit is None
    env = PhasedMissionEnv(loaded)
    other = PhasedMissionEnv(loaded)
    env.reset(seed=0)
    other.reset(seed=0)
    first = actions(
        stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
        stay("uav_1"),
    )
    second = actions(stay("uav_0", uploads=("pkt_a",)), stay("uav_1"))
    left_0 = env.step(first)
    right_0 = other.step(first)
    left_1 = env.step(second)
    right_1 = other.step(second)
    assert left_0.reward == 0.0 and left_0.view.resources.step == 1
    assert left_1.reward == 200.0 and left_1.delivered_bits == 100
    assert left_1.view.resources.step == 2
    assert left_1.view.resources.packets[0].location is PacketLocation.AT_SHORE_BASE
    assert env.mission_snapshot() == other.mission_snapshot()
    assert left_0.observations == right_0.observations
    assert left_1.reward == right_1.reward


def _reply(kind: str, occupy: float, buoy_seconds: float) -> TransferAsk:
    return TransferAsk(
        kind=kind,
        packet_id=None if kind == "pilot" else "pkt",
        buoy_id=None if kind == "upload" else "buoy_a",
        size_bits=1 if kind == "pilot" else 40,
        snr_db=0.0,
        in_range=True,
        direction="uav_to_shore" if kind == "upload" else "buoy_to_uav",
        transmitter_kind="uav" if kind == "upload" else "buoy",
        transmitter_id="uav_0" if kind == "upload" else "buoy_a",
        receiver_kind="shore" if kind == "upload" else "uav",
        receiver_id=SHORE_BASE_ID if kind == "upload" else "uav_0",
        buoy_tx_seconds=buoy_seconds,
        occupy_seconds=occupy,
    )


def test_exact_buoy_energy_completes_the_reply() -> None:
    # 1 W times a 0.4 s reply is 0.4 J. That balance completes and lands on zero.
    ledger = {"buoy_a": 0.4}
    outcomes, radio = plan_slot(
        (_reply("collect", 0.4, 0.4),),
        slot_start_s=0.0,
        slot_duration_s=1.0,
        control_summary_s=0.0,
        snr_threshold_db=0.0,
        buoy_tx_power_w=1.0,
        uav_rf_power_w=2.0,
        buoy_energy_j=ledger,
    )
    assert outcomes[0].result == RESULT_SUCCESS
    assert outcomes[0].energy_j == pytest.approx(0.4)
    assert ledger["buoy_a"] == 0.0
    assert radio == 0.0
    short = {"buoy_a": 0.399}
    rejected, _ = plan_slot(
        (_reply("collect", 0.4, 0.4),),
        slot_start_s=0.0,
        slot_duration_s=1.0,
        control_summary_s=0.0,
        snr_threshold_db=0.0,
        buoy_tx_power_w=1.0,
        uav_rf_power_w=2.0,
        buoy_energy_j=short,
    )
    assert rejected[0].result == RESULT_ENERGY
    assert short["buoy_a"] == 0.399


def test_not_started_ask_does_not_evaluate_its_link() -> None:
    seen: list[str] = []

    def link_of(ask: TransferAsk) -> tuple[float | None, bool]:
        seen.append(ask.kind)
        if ask.kind == "upload":
            raise PhysicalStateError("link distance is not usable:uav_to_shore:shore_base")
        return (0.0, True)

    outcomes, _radio = plan_slot(
        (_reply("pilot", 1.0, 0.8), _reply("upload", 1.0, 0.0)),
        slot_start_s=10.0,
        slot_duration_s=3.0,
        control_summary_s=0.0,
        snr_threshold_db=-1000.0,
        buoy_tx_power_w=1.0,
        uav_rf_power_w=2.0,
        buoy_energy_j={"buoy_a": 10.0},
        cutoff_s=11.0,
        link_of=link_of,
    )
    assert seen == ["pilot"]
    assert outcomes[0].result == RESULT_SUCCESS
    assert outcomes[1].result == RESULT_NOT_STARTED
    assert outcomes[1].energy_j == 0.0
    assert outcomes[1].start_s == pytest.approx(11.0)


def test_unstarted_zero_shore_link_does_not_roll_the_step_back() -> None:
    physical = calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        altitude_m=15.0,
        shore_antenna_height_m=15.0,
        motion=helpers.motion(
            uavs=(("uav_0", GridCoord(2, 2)), ("uav_1", GridCoord(0, 0))),
            shore_base_cell=GridCoord(2, 2),
        ),
    )
    cached = packet(
        "cached",
        location=PacketLocation.IN_UAV_CACHE,
        holder_id="uav_0",
        deadline_step=5,
        size_bits=100,
    )
    env = PhasedMissionEnv(
        mission_of(
            physical,
            (cached,),
            buoy_energy_j=2.0,
            pilot_request_s=0.2,
            pilot_response_s=0.8,
        )
    )
    env.reset(seed=0)
    with _gust_from(11.0):
        result = env.step(
            actions(stay("uav_0", pilot="buoy_a", uploads=("cached",)), stay("uav_1"))
        )
    assert result.failure is not None
    assert "OUT_OF_FLIGHT_ENVELOPE:uav_0:communicate:11.0:" in result.failure.detail
    assert result.view.resources.step == 1
    assert result.reward == 0.0
    upload = next(event for event in env.comm_events() if event.kind == "upload")
    pilot = next(event for event in env.comm_events() if event.kind == "pilot")
    assert upload.start_s == pytest.approx(11.0)
    assert upload.energy_j == pytest.approx(0.0)
    assert upload.result == RESULT_NOT_STARTED
    assert pilot.energy_j == pytest.approx(0.8)
    assert dict(env.mission_costs().buoy_remaining_j)["buoy_a"] == pytest.approx(1.2)
    assert result.view.resources.packets[0].location is PacketLocation.LOST


def test_overspeed_outside_the_power_model_is_still_a_flight_failure() -> None:
    physical = calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=12.0,
        max_physics_dt_s=1.0,
    )
    env = PhasedMissionEnv(mission_of(physical, (packet("left", deadline_step=5),)))
    env.reset(seed=0)

    def huge(world, motion, *, phase, segment_index, segment_count):
        del phase, segment_index, segment_count
        if motion.uav_id == "uav_0":
            return (1.0e308, 0.0)
        return (0.0, 0.0)

    with patch.object(PhysicalWorld, "wind_for", huge):
        result = env.step(actions(stay("uav_0"), stay("uav_1")))
    assert result.failure is not None
    assert result.failure.detail.startswith("OUT_OF_FLIGHT_ENVELOPE:uav_0:move:0.0:")
    assert result.view.resources.step == 1
    failed = next(item for item in env.mission_costs().propulsion.last_step if item.uav_id == "uav_0")
    assert failed.move_j == 0.0
    assert failed.communicate_j == 0.0


def test_power_overflow_under_the_cap_leaves_the_step_uncommitted() -> None:
    physical = calm(
        sense_duration_s=0.0,
        communicate_duration_s=4.0,
        max_airspeed_mps=1.0e308,
        max_physics_dt_s=1.0,
    )
    env = PhasedMissionEnv(mission_of(physical, (packet("left", deadline_step=5),)))
    env.reset(seed=0)
    before = env.mission_snapshot()

    def huge(world, motion, *, phase, segment_index, segment_count):
        del segment_index, segment_count
        if phase == "communicate" and motion.uav_id == "uav_0":
            return (1.0e308, 0.0)
        return (0.0, 0.0)

    with patch.object(PhysicalWorld, "wind_for", huge):
        with pytest.raises(PhysicalStateError, match="rotor power overflowed: uav_0"):
            env.step(actions(stay("uav_0"), stay("uav_1")))
    assert env.mission_snapshot() == before
