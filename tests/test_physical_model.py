"""Acceptance tests for the physical clock, fields, power, and links.

Expected numbers are closed forms or the rounded values stated for this
stage. They are not produced by calling the function under test.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import (
    GridCoord,
    JointAction,
    Move,
    SenseRequest,
    UAVAction,
)
from maritime_uav.envs import (
    EpisodeClosedError,
    GridMaritimeEnv,
    IllegalActionError,
    MotionConfigError,
    PhysicalConfigError,
    PhysicalEnvelopeError,
    PhysicalMaritimeEnv,
    PhysicalStateError,
    load_motion_scenario,
    load_physical_scenario,
)
from maritime_uav.envs.physical_scenario import (
    DIRECT_ROTOR_SOURCE,
    BuoySpec,
    PhysicalScenario,
)
from maritime_uav.envs.scenario import POST_TAKEOFF_PLACEMENT, MotionScenario
from maritime_uav.physics.buoys import compress_offset
from maritime_uav.physics.random import named_generator, seed_entropy
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import (
    LinkClassParameters,
    LinkEnd,
    free_space_path_loss_db,
    off_boresight_loss_db,
    propagation,
    thermal_noise_dbm,
)
from maritime_uav.physics.propulsion import (
    RotorParameters,
    derive_hover_parameters,
    relative_airspeed,
    rotor_power_w,
)
from maritime_uav.physics.timing import substep_durations
from maritime_uav.physics.wind import (
    covariance_factor,
    covariance_matrix,
    ou_transition,
    squared_exponential,
)

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = RotorParameters(80.0, 100.0, 100.0, 5.0, 0.6, 1.2, 0.05, 0.5)


def reference_power(speed: float) -> float:
    """Closed form of the steady rotor model for SYNTHETIC."""

    profile = 80.0 * (1.0 + 3.0 * speed * speed / 10000.0)
    if speed == 0.0:
        induced = 100.0
    else:
        x_term = (speed * speed) / 50.0
        root = math.sqrt(1.0 + x_term * x_term)
        induced = 100.0 * math.sqrt(1.0 / (root + x_term))
    parasite = 0.5 * 0.6 * 1.2 * 0.05 * 0.5 * speed**3
    return profile + induced + parasite


def motion(**overrides: object) -> MotionScenario:
    values: dict[str, object] = {
        "name": "physical-unit",
        "grid_rows": 3,
        "grid_cols": 3,
        "uavs": (("uav_0", GridCoord(1, 1)), ("uav_1", GridCoord(0, 0))),
        "shore_base_cell": GridCoord(2, 2),
        "blocked_cells": (),
        "max_motion_steps": 4,
        "seed": 0,
        "battery_placeholder": 1.0,
        "battery_placeholder_meaning": "opaque placeholder, not energy",
        "routes": (),
        "placement": POST_TAKEOFF_PLACEMENT,
    }
    values.update(overrides)
    return MotionScenario(**values)  # type: ignore[arg-type]


def link_class(**overrides: object) -> LinkClassParameters:
    values: dict[str, object] = {
        "frequency_hz": 2.4e9,
        "bandwidth_hz": 1.0e6,
        "tx_power_dbm": 0.0,
        "tx_gain_dbi": 0.0,
        "rx_gain_dbi": 0.0,
        "noise_figure_db": 5.0,
        "temperature_k": 290.0,
        "beta_rad": 0.5,
        "attenuation_max_db": 20.0,
        "other_loss_db": 0.0,
        "residual_sigma_db": 0.0,
        "residual_length_m": 100.0,
        "residual_tau_s": 10.0,
    }
    values.update(overrides)
    return LinkClassParameters(**values)  # type: ignore[arg-type]


def buoy(buoy_id: str = "buoy_a", **overrides: object) -> BuoySpec:
    values: dict[str, object] = {
        "buoy_id": buoy_id,
        "anchor_x_m": 150.0,
        "anchor_y_m": -150.0,
        "radius_m": 5.0,
        "sigma_m": 0.0,
        "tau_s": 10.0,
        "initial_latent_m": None,
    }
    values.update(overrides)
    return BuoySpec(**values)  # type: ignore[arg-type]


def physical(**overrides: object) -> PhysicalScenario:
    values: dict[str, object] = {
        "motion": motion(),
        "origin_x_m": 0.0,
        "origin_y_m": 0.0,
        "cell_size_m": 100.0,
        "altitude_m": 50.0,
        "shore_antenna_height_m": 15.0,
        "buoy_antenna_height_m": 2.0,
        "ground_speed_mps": 10.0,
        "sense_duration_s": 2.0,
        "communicate_duration_s": 3.0,
        "max_physics_dt_s": 1.0,
        "max_airspeed_mps": 20.0,
        "wind_mean_east_mps": 0.0,
        "wind_mean_north_mps": 0.0,
        "wind_sigma_mps": 0.0,
        "wind_length_m": 100.0,
        "wind_tau_s": 10.0,
        "buoys": (buoy("buoy_a"), buoy("buoy_b", anchor_x_m=250.0)),
        "rotor": SYNTHETIC,
        "rotor_source": DIRECT_ROTOR_SOURCE,
        "link_min_distance_m": 0.1,
        "link_max_distance_m": 100_000.0,
        "buoy_to_uav": link_class(),
        "uav_to_shore": link_class(),
        "survivor_conditional_risk_limit": None,
        "prescribed_wind": None,
    }
    values.update(overrides)
    return PhysicalScenario(**values)  # type: ignore[arg-type]


def joint(first: Move, second: Move) -> JointAction:
    return JointAction(
        (
            UAVAction("uav_0", first, None, SenseRequest.NONE, None, ()),
            UAVAction("uav_1", second, None, SenseRequest.NONE, None, ()),
        )
    )


def energy_of(env: PhysicalMaritimeEnv, uav_id: str) -> tuple[float, float, float, float]:
    sample = next(item for item in env.propulsion_report().last_step if item.uav_id == uav_id)
    cumulative = next(item for item in env.propulsion_report().cumulative if item.uav_id == uav_id)
    return (sample.move_j, sample.sense_j, sample.communicate_j, cumulative.total_j)


def test_cell_centers_directions_and_phase_clock() -> None:
    center = cell_center_m(
        GridCoord(0, 0),
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        altitude_m=50.0,
    )
    assert center == pytest.approx((50.0, -50.0, 50.0))
    east = cell_center_m(
        GridCoord(0, 1),
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        altitude_m=50.0,
    )
    north = cell_center_m(
        GridCoord(0, 0),
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        altitude_m=50.0,
    )
    south = cell_center_m(
        GridCoord(1, 0),
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        altitude_m=50.0,
    )
    assert east[0] - north[0] == pytest.approx(100.0)
    assert north[1] - south[1] == pytest.approx(100.0)
    assert cell_of_xy(0.0, 0.0, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=2, grid_cols=2) == GridCoord(0, 0)
    assert cell_of_xy(100.0, 0.0, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=2, grid_cols=2) == GridCoord(0, 1)
    assert cell_of_xy(50.0, -100.0, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=2, grid_cols=2) == GridCoord(1, 0)
    assert cell_of_xy(-0.1, 0.0, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=2, grid_cols=2) is None
    assert cell_of_xy(50.0, 0.1, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=2, grid_cols=2) is None

    scenario = physical()
    assert scenario.move_duration_s == pytest.approx(10.0)
    assert scenario.step_duration_s == pytest.approx(15.0)
    env = PhysicalMaritimeEnv(scenario)
    env.reset(seed=0)
    stayed = env.step(joint(Move.STAY, Move.STAY))
    assert stayed.view.time_s == pytest.approx(15.0)
    assert all(link.time_s == pytest.approx(12.0) for link in env.link_report())
    moving = PhysicalMaritimeEnv(scenario)
    moving.reset(seed=0)
    moved = moving.step(joint(Move.EAST, Move.STAY))
    assert moved.view.time_s == pytest.approx(15.0)

    zero_phase = physical(sense_duration_s=0.0, communicate_duration_s=0.0, max_physics_dt_s=3.0)
    assert substep_durations(0.0, 3.0) == ()
    pieces = substep_durations(10.0, 3.0)
    assert pieces == pytest.approx((2.5, 2.5, 2.5, 2.5))
    assert sum(pieces) == pytest.approx(10.0)
    quiet = PhysicalMaritimeEnv(zero_phase)
    quiet.reset(seed=0)
    result = quiet.step(joint(Move.STAY, Move.STAY))
    assert result.view.time_s == pytest.approx(10.0)
    move_j, sense_j, comm_j, _total = energy_of(quiet, "uav_0")
    assert sense_j == 0.0 and comm_j == 0.0
    assert move_j == pytest.approx(reference_power(0.0) * 10.0)
    assert all(link.time_s == pytest.approx(10.0) for link in quiet.link_report())


def test_wind_kernel_factor_and_ou_transition() -> None:
    length = 100.0
    assert squared_exponential(length, length) == pytest.approx(0.60653066, abs=1e-8)
    points = ((0.0, 0.0), (length, 0.0))
    matrix = covariance_matrix(points, length)
    assert matrix[0, 1] == pytest.approx(math.exp(-0.5), abs=1e-12)
    factor = covariance_factor(matrix)
    assert factor @ factor.T == pytest.approx(matrix, abs=1e-8)

    assert math.exp(-1.0) == pytest.approx(0.36787944, abs=1e-8)
    current = np.array([2.0, -1.0])
    epsilon = np.array([0.5, 0.25])
    updated = ou_transition(current, 4.0, 4.0, 1.0, epsilon)
    coefficient = math.exp(-1.0)
    expected = coefficient * current + math.sqrt(1.0 - coefficient * coefficient) * epsilon
    assert updated == pytest.approx(expected)
    assert ou_transition(current, 4.0, 4.0, 0.0, epsilon) == pytest.approx(current)
    assert ou_transition(current, 0.0, 4.0, 2.0, epsilon) == pytest.approx(current)

    calm = physical(wind_mean_east_mps=1.5, wind_mean_north_mps=-0.25, wind_sigma_mps=0.0)
    env = PhysicalMaritimeEnv(calm)
    env.reset(seed=1)
    before = env.debug_snapshot().hidden.wind_east_mps
    env.step(joint(Move.STAY, Move.STAY))
    after = env.debug_snapshot().hidden
    assert before == pytest.approx((1.5,) * 9)
    assert after.wind_east_mps == pytest.approx(before)
    assert after.wind_north_mps == pytest.approx((-0.25,) * 9)

    gusty = physical(wind_sigma_mps=0.8, wind_length_m=150.0, wind_tau_s=5.0)
    varied = PhysicalMaritimeEnv(gusty)
    varied.reset(seed=2)
    initial = varied.debug_snapshot().hidden.wind_east_mps
    varied.step(joint(Move.STAY, Move.STAY))
    later = varied.debug_snapshot().hidden.wind_east_mps
    assert initial != later


def test_buoy_compression_identity_and_bound() -> None:
    offset = compress_offset((3.0, 4.0), 5.0)
    assert offset == pytest.approx((3.0 / math.sqrt(2.0), 4.0 / math.sqrt(2.0)))
    assert math.hypot(*offset) == pytest.approx(3.535534, abs=1e-6)
    assert compress_offset((3.0, 4.0), 0.0) == (0.0, 0.0)

    fixed = physical(
        buoys=(buoy("buoy_a", sigma_m=0.0, radius_m=5.0, anchor_x_m=40.0, anchor_y_m=-40.0),),
    )
    env = PhysicalMaritimeEnv(fixed)
    env.reset(seed=0)
    env.step(joint(Move.STAY, Move.STAY))
    state = env.debug_snapshot().hidden.buoys[0]
    assert state.buoy_id == "buoy_a"
    assert (state.true_x_m, state.true_y_m) == pytest.approx((40.0, -40.0))

    crossing = physical(
        motion=motion(max_motion_steps=5),
        buoys=(
            buoy(
                "buoy_a",
                sigma_m=0.0,
                radius_m=10.0,
                anchor_x_m=99.0,
                anchor_y_m=-50.0,
                initial_latent_m=(100.0, 0.0),
            ),
        ),
    )
    held = PhysicalMaritimeEnv(crossing)
    held.reset(seed=0)
    for _ in range(5):
        held.step(joint(Move.STAY, Move.STAY))
    crossed = held.debug_snapshot().hidden.buoys[0]
    assert crossed.buoy_id == "buoy_a"
    expected_offset = 10.0 * 100.0 / math.sqrt(10.0**2 + 100.0**2)
    assert crossed.true_x_m == pytest.approx(99.0 + expected_offset)
    assert crossed.true_y_m == pytest.approx(-50.0)
    anchor_cell = cell_of_xy(99.0, -50.0, origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, grid_rows=3, grid_cols=3)
    true_cell = cell_of_xy(
        crossed.true_x_m,
        crossed.true_y_m,
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        grid_rows=3,
        grid_cols=3,
    )
    assert anchor_cell == GridCoord(0, 0)
    assert true_cell == GridCoord(0, 1)

    wandering = physical(
        buoys=(buoy("buoy_a", sigma_m=3.0, radius_m=5.0, tau_s=2.0),),
        max_physics_dt_s=5.0,
    )
    wander = PhysicalMaritimeEnv(replace(wandering, motion=replace(wandering.motion, max_motion_steps=6)))
    wander.reset(seed=11)
    for _ in range(6):
        wander.step(joint(Move.STAY, Move.STAY))
        latest = wander.debug_snapshot().hidden.buoys[0]
        assert math.hypot(latest.true_x_m - latest.anchor_x_m, latest.true_y_m - latest.anchor_y_m) < 5.0


def test_airspeed_and_hand_checked_power() -> None:
    assert relative_airspeed(10.0, 0.0, 3.0, 0.0)[2] == pytest.approx(7.0)
    assert relative_airspeed(10.0, 0.0, -3.0, 0.0)[2] == pytest.approx(13.0)
    assert relative_airspeed(10.0, 0.0, 0.0, 4.0)[2] == pytest.approx(math.sqrt(116.0))
    assert relative_airspeed(0.0, 0.0, 0.0, 4.0)[2] == pytest.approx(4.0)
    assert rotor_power_w(0.0, SYNTHETIC) == pytest.approx(180.0)
    assert rotor_power_w(10.0, SYNTHETIC) == pytest.approx(139.986827, abs=1e-6)
    assert reference_power(10.0) == pytest.approx(139.986827, abs=1e-6)


def test_phase_energy_move_stay_and_cumulative() -> None:
    env = PhysicalMaritimeEnv(physical())
    env.reset(seed=0)
    env.step(joint(Move.EAST, Move.STAY))
    move_j, sense_j, comm_j, total = energy_of(env, "uav_0")
    assert move_j == pytest.approx(1399.868272, abs=1e-3)
    assert sense_j == pytest.approx(360.0)
    assert comm_j == pytest.approx(540.0)
    assert total == pytest.approx(2299.868272, abs=1e-3)
    stay_j, stay_sense, stay_comm, stay_total = energy_of(env, "uav_1")
    assert (stay_j, stay_sense, stay_comm) == pytest.approx((1800.0, 360.0, 540.0))
    assert stay_total == pytest.approx(2700.0)

    env.step(joint(Move.STAY, Move.STAY))
    _move, _sense, _comm, cumulative = energy_of(env, "uav_1")
    assert cumulative == pytest.approx(5400.0)
    assert env.propulsion_report().last_step[1].total_j == pytest.approx(2700.0)

    headwind = physical(wind_mean_east_mps=3.0)
    blown = PhysicalMaritimeEnv(headwind)
    blown.reset(seed=0)
    blown.step(joint(Move.EAST, Move.STAY))
    expected_move = reference_power(7.0) * 10.0
    expected_hover = reference_power(3.0)
    move_j, sense_j, comm_j, _total = energy_of(blown, "uav_0")
    assert move_j == pytest.approx(expected_move)
    assert sense_j == pytest.approx(expected_hover * 2.0)
    assert comm_j == pytest.approx(expected_hover * 3.0)
    stay_j, stay_sense, stay_comm, _stay_total = energy_of(blown, "uav_1")
    assert stay_j == pytest.approx(expected_hover * 10.0)
    assert stay_sense == pytest.approx(expected_hover * 2.0)
    assert stay_comm == pytest.approx(expected_hover * 3.0)


def test_midpoint_wind_interpolation_changes_move_energy() -> None:
    cells = [GridCoord(row, col) for row in range(3) for col in range(3)]
    prescribed = tuple((cell, 4.0, 0.0) if cell == GridCoord(1, 2) else (cell, 0.0, 0.0) for cell in cells)
    scenario = physical(
        prescribed_wind=prescribed,
        sense_duration_s=0.0,
        communicate_duration_s=0.0,
        max_physics_dt_s=100.0,
    )
    env = PhysicalMaritimeEnv(scenario)
    env.reset(seed=0)
    env.step(joint(Move.EAST, Move.STAY))
    move_j, sense_j, comm_j, _total = energy_of(env, "uav_0")
    assert sense_j == 0.0 and comm_j == 0.0
    assert move_j == pytest.approx(reference_power(8.0) * 10.0)
    assert move_j != pytest.approx(reference_power(10.0) * 10.0)
    assert move_j != pytest.approx(reference_power(6.0) * 10.0)


def test_envelope_threshold_hover_failure_and_atomicity() -> None:
    equal = physical(max_airspeed_mps=10.0, sense_duration_s=0.0, communicate_duration_s=0.0)
    allowed = PhysicalMaritimeEnv(equal)
    allowed.reset(seed=0)
    allowed.step(joint(Move.EAST, Move.STAY))
    assert allowed.debug_snapshot().step == 1

    blocked = physical(max_airspeed_mps=9.9, sense_duration_s=0.0, communicate_duration_s=0.0)
    rejected = PhysicalMaritimeEnv(blocked)
    rejected.reset(seed=0)
    before = rejected.debug_snapshot()
    with pytest.raises(PhysicalEnvelopeError) as caught:
        rejected.step(joint(Move.EAST, Move.STAY))
    assert caught.value.code == "OUT_OF_FLIGHT_ENVELOPE"
    assert caught.value.events[0].phase == "move"
    assert caught.value.events[0].uav_id == "uav_0"
    assert caught.value.events[0].time_s == pytest.approx(0.0)
    assert caught.value.events[0].airspeed_mps == pytest.approx(10.0)
    assert rejected.debug_snapshot() == before

    cells = [GridCoord(row, col) for row in range(3) for col in range(3)]
    prescribed = tuple((cell, 15.0, 0.0) if cell == GridCoord(1, 2) else (cell, 0.0, 0.0) for cell in cells)
    hover = physical(
        prescribed_wind=prescribed,
        max_airspeed_mps=12.0,
        max_physics_dt_s=100.0,
        buoys=(buoy("buoy_a", sigma_m=1.0, radius_m=5.0),),
    )
    env = PhysicalMaritimeEnv(hover)
    control = PhysicalMaritimeEnv(hover)
    env.reset(seed=5)
    control.reset(seed=5)
    assert env.check_action(joint(Move.EAST, Move.STAY)) == ()
    before = env.debug_snapshot()
    with pytest.raises(PhysicalEnvelopeError) as caught:
        env.step(joint(Move.EAST, Move.STAY))
    event = next(item for item in caught.value.events if item.uav_id == "uav_0")
    assert event.phase == "sense"
    assert event.time_s == pytest.approx(10.0)
    assert event.airspeed_mps == pytest.approx(15.0)
    assert env.debug_snapshot() == before
    assert env.decision_view().risk.mission_status.name == "NOT_ASSESSED"
    env.step(joint(Move.STAY, Move.STAY))
    control.step(joint(Move.STAY, Move.STAY))
    assert env.debug_snapshot() == control.debug_snapshot()


def test_rejected_physical_action_matches_control() -> None:
    scenario = physical(wind_sigma_mps=0.4, buoys=(buoy("buoy_a", sigma_m=1.0),))
    env = PhysicalMaritimeEnv(scenario)
    control = PhysicalMaritimeEnv(scenario)
    env.reset(seed=9)
    control.reset(seed=9)
    env.step(joint(Move.STAY, Move.EAST))
    control.step(joint(Move.STAY, Move.EAST))
    before = env.debug_snapshot()
    bad = JointAction(
        (
            UAVAction("uav_0", "east", None, SenseRequest.NONE, None, ()),  # type: ignore[arg-type]
            UAVAction("uav_1", Move.STAY, None, None, None, ()),  # type: ignore[arg-type]
        )
    )
    with pytest.raises(IllegalActionError):
        env.step(bad)
    assert env.debug_snapshot() == before
    _ = env.link_report()
    _ = env.propulsion_report()
    _ = env.decision_view()
    assert env.debug_snapshot() == before
    legal = joint(Move.WEST, Move.SOUTH)
    swapped = JointAction((legal.actions[1], legal.actions[0]))
    env.step(legal)
    control.step(swapped)
    assert env.debug_snapshot() == control.debug_snapshot()


def test_free_space_noise_and_invalid_geometry() -> None:
    assert free_space_path_loss_db(100.0, 2.4e9) == pytest.approx(80.0520, abs=5e-5)
    assert free_space_path_loss_db(200.0, 2.4e9) == pytest.approx(86.0726, abs=5e-5)
    doubled = free_space_path_loss_db(200.0, 2.4e9) - free_space_path_loss_db(100.0, 2.4e9)
    assert doubled == pytest.approx(6.0206, abs=5e-5)
    assert thermal_noise_dbm(290.0, 1.0e6, 5.0) == pytest.approx(-108.9752, abs=5e-5)
    with pytest.raises(PhysicalStateError):
        free_space_path_loss_db(0.0, 2.4e9)

    radio = link_class(attenuation_max_db=20.0, beta_rad=0.4)
    shared = dict(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", "buoy_a"),
        receiver=LinkEnd("uav", "uav_0"),
        uav_id="uav_0",
        uav_cell=GridCoord(0, 0),
        time_s=12.0,
        tx_xyz=(100.0, 0.0, 0.0),
        rx_xyz=(0.0, 0.0, 0.0),
        tx_aim_xyz=None,
        residual_db=0.0,
        link=radio,
        min_distance_m=1.0,
        max_distance_m=10_000.0,
    )
    aligned = propagation(**shared, rx_aim_xyz=(100.0, 0.0, 0.0))
    beta = 0.4
    aimed = propagation(
        **shared,
        rx_aim_xyz=(100.0 * math.cos(beta), 100.0 * math.sin(beta), 0.0),
    )
    assert aligned.pointing_loss_rx_db == pytest.approx(0.0)
    assert aimed.pointing_loss_rx_db == pytest.approx(3.0)
    assert aligned.distance_m == pytest.approx(100.0)
    assert aimed.rx_power_dbm == pytest.approx(aligned.rx_power_dbm - 3.0)
    assert off_boresight_loss_db(beta, beta, 20.0) == pytest.approx(3.0)
    zero_distance = dict(shared)
    zero_distance["tx_xyz"] = (0.0, 0.0, 0.0)
    zero_distance["rx_aim_xyz"] = (0.0, 0.0, 0.0)
    with pytest.raises(PhysicalStateError):
        propagation(**zero_distance)


def test_three_dimensional_distance_and_anchor_pointing() -> None:
    scenario = physical(
        buoys=(
            buoy(
                "buoy_a",
                anchor_x_m=250.0,
                anchor_y_m=-150.0,
                sigma_m=0.0,
                radius_m=20.0,
                initial_latent_m=(0.0, 30.0),
            ),
            buoy("buoy_b", anchor_x_m=50.0, anchor_y_m=-50.0, sigma_m=0.0),
        ),
    )
    scenario = replace(
        scenario,
        buoy_to_uav=link_class(residual_sigma_db=0.0),
        uav_to_shore=link_class(residual_sigma_db=0.0),
    )
    env = PhysicalMaritimeEnv(scenario)
    env.reset(seed=0)
    env.step(joint(Move.STAY, Move.STAY))
    reports = {(link.direction, link.transmitter.entity_id, link.receiver.entity_id, link.uav_id): link for link in env.link_report()}
    assert set(reports) == {
        ("buoy_to_uav", "buoy_a", "uav_0", "uav_0"),
        ("buoy_to_uav", "buoy_b", "uav_0", "uav_0"),
        ("uav_to_shore", "uav_0", "shore_base", "uav_0"),
        ("buoy_to_uav", "buoy_a", "uav_1", "uav_1"),
        ("buoy_to_uav", "buoy_b", "uav_1", "uav_1"),
        ("uav_to_shore", "uav_1", "shore_base", "uav_1"),
    }
    pointed = reports[("buoy_to_uav", "buoy_a", "uav_0", "uav_0")]
    assert pointed.pointing_loss_rx_db > 0.0
    assert pointed.time_s == pytest.approx(12.0)
    uav = cell_center_m(GridCoord(1, 1), origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, altitude_m=50.0)
    true_buoy = (250.0, -150.0 + 20.0 * 30.0 / math.sqrt(20.0**2 + 30.0**2), 2.0)
    assert pointed.distance_m == pytest.approx(math.dist(true_buoy, uav))
    horizontal = math.dist((250.0, -150.0), (uav[0], uav[1]))
    assert pointed.distance_m != pytest.approx(horizontal)


def test_streams_are_named_and_rejection_is_atomic() -> None:
    left = PhysicalMaritimeEnv(physical(wind_sigma_mps=0.7, buoys=(buoy("buoy_a", sigma_m=1.0), buoy("buoy_b", sigma_m=1.0))))
    right = PhysicalMaritimeEnv(physical(wind_sigma_mps=0.7, buoys=(buoy("buoy_a", sigma_m=1.0), buoy("buoy_b", sigma_m=1.0))))
    left.reset(seed=4)
    right.reset(seed=4)
    initial = left.debug_snapshot()
    left.step(joint(Move.EAST, Move.SOUTH))
    right.step(joint(Move.EAST, Move.SOUTH))
    assert left.debug_snapshot() == right.debug_snapshot()
    left.reset(seed=4)
    assert left.debug_snapshot() == initial

    other = PhysicalMaritimeEnv(physical(wind_sigma_mps=0.7, buoys=(buoy("buoy_a", sigma_m=1.0), buoy("buoy_b", sigma_m=1.0))))
    other.reset(seed=5)
    other.step(joint(Move.EAST, Move.SOUTH))
    assert left.debug_snapshot().hidden.wind_east_mps != other.debug_snapshot().hidden.wind_east_mps

    changed = physical(wind_sigma_mps=0.7, buoys=(buoy("buoy_a", sigma_m=4.0), buoy("buoy_b", sigma_m=1.0)))
    added = physical(
        wind_sigma_mps=0.7,
        buoys=(
            buoy("buoy_b", sigma_m=1.0),
            buoy("buoy_a", sigma_m=1.0),
            buoy("buoy_c", sigma_m=2.0, anchor_x_m=10.0, anchor_y_m=-10.0),
        ),
    )
    base = PhysicalMaritimeEnv(physical(wind_sigma_mps=0.7, buoys=(buoy("buoy_a", sigma_m=1.0), buoy("buoy_b", sigma_m=1.0))))
    retuned = PhysicalMaritimeEnv(changed)
    expanded = PhysicalMaritimeEnv(added)
    base.reset(seed=6)
    retuned.reset(seed=6)
    expanded.reset(seed=6)
    base.step(joint(Move.STAY, Move.STAY))
    retuned.step(joint(Move.STAY, Move.STAY))
    expanded.step(joint(Move.STAY, Move.STAY))
    assert base.debug_snapshot().hidden.wind_east_mps == retuned.debug_snapshot().hidden.wind_east_mps
    assert base.debug_snapshot().hidden.wind_east_mps == expanded.debug_snapshot().hidden.wind_east_mps
    base_buoy = {item.buoy_id: item for item in base.debug_snapshot().hidden.buoys}
    expanded_buoy = {item.buoy_id: item for item in expanded.debug_snapshot().hidden.buoys}
    assert base_buoy["buoy_a"] == expanded_buoy["buoy_a"]
    assert base_buoy["buoy_b"] == expanded_buoy["buoy_b"]


def test_decision_view_hides_truth_and_marks_risk() -> None:
    calm = physical(wind_mean_east_mps=0.0, wind_sigma_mps=0.0)
    gusty = physical(wind_mean_east_mps=4.0, wind_sigma_mps=1.0)
    first = PhysicalMaritimeEnv(calm)
    second = PhysicalMaritimeEnv(gusty)
    view_a = first.reset(seed=1)
    view_b = second.reset(seed=2)
    assert view_a == view_b
    assert first.debug_snapshot().hidden.wind_east_mps != second.debug_snapshot().hidden.wind_east_mps
    blob = asdict(view_a)
    assert blob["belief"]["wind"] == ()
    assert blob["belief"]["buoys"] == ()
    assert blob["belief"]["links"] == ()
    rendered = str(blob)
    assert "residual" not in rendered
    assert "latent" not in rendered
    assert "generator" not in rendered
    result = first.step(joint(Move.EAST, Move.STAY))
    assert result.reward == 0.0
    assert result.observations.observations == ()
    assert result.terminated is False
    assert result.failure is None
    assert result.view.risk.mission_status.name == "NOT_ASSESSED"
    assert result.view.risk.survivor_status.name == "NOT_CONFIGURED"
    assert result.view.resources.uavs[0].battery == pytest.approx(1.0)

    assessed = PhysicalMaritimeEnv(physical(survivor_conditional_risk_limit=0.02))
    risk = assessed.reset(seed=0).risk
    assert risk.mission_status.name == "NOT_ASSESSED"
    assert risk.survivor_status.name == "NOT_ASSESSED"
    assert risk.survivor_conditional_risk_limit == pytest.approx(0.02)
    assert risk.survivor_conditional_risk is None

    limited = PhysicalMaritimeEnv(physical(motion=motion(max_motion_steps=1)))
    limited.reset(seed=0)
    done = limited.step(joint(Move.STAY, Move.STAY))
    assert done.truncated is True and done.terminated is False
    with pytest.raises(EpisodeClosedError):
        limited.step(joint(Move.STAY, Move.STAY))

    grid = GridMaritimeEnv(motion())
    assert grid.mode == "grid_motion"
    assert grid.reset(seed=0).time_s is None
    assert first.mode == "physical"


def test_model_errors_are_distinct_and_atomic() -> None:
    scenario = physical(
        altitude_m=2.0,
        buoy_antenna_height_m=2.0,
        buoys=(buoy("buoy_a", anchor_x_m=150.0, anchor_y_m=-150.0, sigma_m=0.0),),
    )
    env = PhysicalMaritimeEnv(scenario)
    env.reset(seed=0)
    before = env.debug_snapshot()
    with pytest.raises(PhysicalStateError):
        env.step(joint(Move.STAY, Move.STAY))
    assert env.debug_snapshot() == before
    with pytest.raises(TypeError):
        env.check_action("stay")  # type: ignore[arg-type]
    with pytest.raises(IllegalActionError):
        env.step(joint(Move.NORTH, Move.NORTH))


def test_physical_debug_file_and_derived_rotor() -> None:
    path = ROOT / "configs" / "scenarios" / "physical_debug.yaml"
    with pytest.raises(MotionConfigError):
        load_motion_scenario(path)
    loaded = load_physical_scenario(path)
    assert loaded.mode == "physical"
    assert loaded.motion.name == "physical_debug"
    assert loaded.motion.routes[1].cells[-1] == GridCoord(0, 2)
    assert loaded.move_duration_s == pytest.approx(10.0)
    assert loaded.rotor.profile_power_w == pytest.approx(580.65, abs=0.01)
    assert loaded.rotor.induced_power_w == pytest.approx(790.6715228132721, abs=1e-9)
    assert loaded.rotor.induced_velocity_mps == pytest.approx(7.187922934666108, abs=1e-12)
    assert loaded.buoys[0].anchor_x_m == pytest.approx(50.0)
    assert loaded.buoys[0].anchor_y_m == pytest.approx(-150.0)
    derived = derive_hover_parameters(
        weight_n=100.0,
        profile_drag_coefficient=0.012,
        induced_correction=0.1,
        air_density_kgpm3=1.225,
        solidity=0.05,
        disk_area_m2=0.79,
        tip_speed_mps=200.0,
    )
    assert derived[0] == pytest.approx(580.65, abs=0.01)
    assert derived[1] == pytest.approx(790.67, abs=0.01)
    assert derived[2] == pytest.approx(7.188, abs=0.001)

    missing = ROOT / "configs" / "scenarios" / "physical_debug.yaml"
    text = missing.read_text(encoding="utf-8").replace("    tau_s: 30\n  buoys:", "  buoys:", 1)
    bad = Path(ROOT / "outputs")
    bad.mkdir(exist_ok=True)
    target = bad / "missing_tau.yaml"
    target.write_text(text, encoding="utf-8")
    with pytest.raises(PhysicalConfigError) as caught:
        load_physical_scenario(target)
    assert "physics.wind.tau_s" in str(caught.value)

    flagged = text.replace("cell_size_m: 100", "cell_size_m: true", 1)
    # The missing-tau text no longer has the original wind tau; restore a file from the original for the bool case.
    original = missing.read_text(encoding="utf-8").replace("cell_size_m: 100", "cell_size_m: true", 1)
    target.write_text(original, encoding="utf-8")
    with pytest.raises(PhysicalConfigError) as caught:
        load_physical_scenario(target)
    assert "physics.space.cell_size_m" in str(caught.value)
    del flagged


def test_signed_seed_reset_is_atomic_and_reproducible() -> None:
    import hashlib

    assert seed_entropy(0) == 0
    assert seed_entropy(-1) == 2**64 - 1
    digest = hashlib.sha256(b"maritime_uav.physics:wind.east").digest()
    spawn = int.from_bytes(digest[:8], "little")
    kept = np.random.default_rng(np.random.SeedSequence([0, spawn]))
    assert named_generator(0, "wind.east").random() == kept.random()
    negative = np.random.default_rng(np.random.SeedSequence([2**64 - 1, spawn]))
    assert named_generator(-1, "wind.east").random() == negative.random()

    scenario = physical(buoys=(buoy("buoy_a", sigma_m=1.0),))
    left = PhysicalMaritimeEnv(scenario)
    right = PhysicalMaritimeEnv(scenario)
    left.reset(seed=-1)
    right.reset(seed=-1)
    left.step(joint(Move.EAST, Move.STAY))
    right.step(joint(Move.EAST, Move.STAY))
    assert left.debug_snapshot() == right.debug_snapshot()
    other = PhysicalMaritimeEnv(scenario)
    other.reset(seed=-2)
    other.step(joint(Move.EAST, Move.STAY))
    assert left.debug_snapshot().hidden.rng_tokens != other.debug_snapshot().hidden.rng_tokens

    busy = PhysicalMaritimeEnv(scenario)
    busy.reset(seed=4)
    busy.step(joint(Move.EAST, Move.STAY))
    before = busy.debug_snapshot()
    control = PhysicalMaritimeEnv(scenario)
    control.reset(seed=4)
    control.step(joint(Move.EAST, Move.STAY))
    with pytest.raises(TypeError):
        busy.reset(seed=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        busy.reset(seed=1.5)  # type: ignore[arg-type]
    assert busy.debug_snapshot() == before
    busy.step(joint(Move.STAY, Move.STAY))
    control.step(joint(Move.STAY, Move.STAY))
    assert busy.debug_snapshot() == control.debug_snapshot()

    busy.reset(seed=-7)
    fresh = PhysicalMaritimeEnv(scenario)
    fresh.reset(seed=-7)
    cleared = busy.debug_snapshot()
    assert cleared == fresh.debug_snapshot()
    assert cleared.step == 0
    assert cleared.time_s == 0.0
    assert cleared.links == ()
    assert all(item.total_j == 0.0 for item in cleared.cumulative_energy)


def test_nonfinite_energy_is_rejected_before_commit() -> None:
    cells = tuple(
        (GridCoord(row, col), 1.0e200 if (row, col) == (1, 2) else 0.0, 0.0)
        for row in range(3)
        for col in range(3)
    )
    extreme = physical(
        max_airspeed_mps=1.0e300,
        prescribed_wind=cells,
        buoys=(buoy("buoy_a", sigma_m=0.0),),
    )
    env = PhysicalMaritimeEnv(extreme)
    control = PhysicalMaritimeEnv(extreme)
    env.reset(seed=0)
    control.reset(seed=0)
    before = env.debug_snapshot()
    with pytest.raises(PhysicalStateError):
        env.step(joint(Move.EAST, Move.STAY))
    assert env.debug_snapshot() == before
    env.step(joint(Move.STAY, Move.STAY))
    control.step(joint(Move.STAY, Move.STAY))
    assert env.debug_snapshot() == control.debug_snapshot()

    huge = RotorParameters(5.0e307, 5.0e307, 100.0, 5.0, 0.6, 1.2, 0.05, 0.5)
    accumulating = physical(
        motion=motion(max_motion_steps=6),
        rotor=huge,
        ground_speed_mps=100.0,
        sense_duration_s=0.0,
        communicate_duration_s=0.0,
        max_physics_dt_s=1.0,
        max_airspeed_mps=1.0e6,
        wind_sigma_mps=0.0,
        buoys=(buoy("buoy_a", sigma_m=0.0),),
    )
    overflowing = PhysicalMaritimeEnv(accumulating)
    stopped = PhysicalMaritimeEnv(accumulating)
    overflowing.reset(seed=1)
    stopped.reset(seed=1)
    overflowing.step(joint(Move.STAY, Move.STAY))
    stopped.step(joint(Move.STAY, Move.STAY))
    finite = overflowing.debug_snapshot()
    assert math.isfinite(finite.cumulative_energy[0].total_j)
    with pytest.raises(PhysicalStateError):
        overflowing.step(joint(Move.STAY, Move.STAY))
    assert overflowing.debug_snapshot() == stopped.debug_snapshot()
    with pytest.raises(PhysicalStateError):
        overflowing.step(joint(Move.EAST, Move.STAY))
    with pytest.raises(PhysicalStateError):
        stopped.step(joint(Move.EAST, Move.STAY))
    assert overflowing.debug_snapshot() == stopped.debug_snapshot()


def test_mission_risk_limit_must_be_finite_before_comparison(tmp_path: Path) -> None:
    source = (ROOT / "configs" / "scenarios" / "physical_debug.yaml").read_text(encoding="utf-8")
    for token in (".nan", ".inf", "-.inf", "true"):
        text = source.replace("mission_risk_limit: 0.01", f"mission_risk_limit: {token}", 1)
        path = tmp_path / f"risk_{token.strip('.').replace('-', 'neg')}.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(PhysicalConfigError) as caught:
            load_physical_scenario(path)
        assert "finite" in str(caught.value)
    loaded = load_physical_scenario(ROOT / "configs" / "scenarios" / "physical_debug.yaml")
    assert loaded.survivor_conditional_risk_limit is None
