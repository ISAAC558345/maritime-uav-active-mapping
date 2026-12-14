"""Deterministic tests for continuous physics, propulsion, transfer timing, and belief map."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.core.types import (
    MapLayerKind,
    Observation,
    ObservationBatch,
    ObservationSource,
    ObservationStatus,
    Point2D,
    format_buoy_subject,
    format_link_subject,
    LinkEndpoint,
)
from maritime_uav.env.config import load_event_mission_config
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, align_buoy_from_public_radars
from maritime_uav.mapping.errors import MapUpdateError
from maritime_uav.physics.buoys import compress_offset
from maritime_uav.physics.links import free_space_path_loss_db, off_boresight_loss_db, thermal_noise_dbm
from maritime_uav.physics.propulsion import relative_airspeed, rotor_power_w
from maritime_uav.sensing.measurements import radar_geometry
from maritime_uav.sensing.transfer import (
    RESULT_CHANNEL,
    RESULT_SUCCESS,
    TransferAsk,
    plan_slot,
    transmission_seconds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml"


def test_core_physical_formulas_and_transfer_timing() -> None:
    """Migrated physics & transfer verification: FSPL, noise, pointing, buoy compression, transfer slot."""
    fspl_100 = free_space_path_loss_db(100.0, 2.4e9)
    fspl_200 = free_space_path_loss_db(200.0, 2.4e9)
    assert abs((fspl_200 - fspl_100) - 6.020599913) < 1e-6

    noise = thermal_noise_dbm(290.0, 1e6, 7.0)
    assert -115.0 < noise < -100.0
    assert off_boresight_loss_db(0.0, 0.35, 20.0) == 0.0
    assert off_boresight_loss_db(10.0, 0.35, 20.0) == 20.0

    ox, oy = compress_offset((1000.0, 0.0), 18.0)
    assert math.hypot(ox, oy) < 18.0

    geom = radar_geometry((0.0, 0.0, 100.0), (300.0, 400.0, 3.0), max_slant_range_m=800.0, min_horizontal_m=5.0)
    assert geom is not None
    assert abs(geom[0] - math.sqrt(300.0**2 + 400.0**2 + 97.0**2)) < 1e-9

    assert transmission_seconds(100, 100.0) == 1.0
    buoy_e = {"b1": 100.0}
    asks = (
        TransferAsk("collect", "p1", "b1", 100, 3.0, True, "buoy_to_uav", "buoy", "b1", "uav", "u0", 1.0, 1.0),
        TransferAsk("collect", "p2", "b1", 100, -2.0, True, "buoy_to_uav", "buoy", "b1", "uav", "u0", 1.0, 1.0),
    )
    outcomes, rf_j = plan_slot(
        asks,
        slot_start_s=10.0,
        slot_duration_s=5.0,
        control_summary_s=0.5,
        snr_threshold_db=0.0,
        buoy_tx_power_w=1.0,
        uav_rf_power_w=2.0,
        buoy_energy_j=buoy_e,
    )
    assert outcomes[0].result == RESULT_SUCCESS
    assert outcomes[1].result == RESULT_CHANNEL
    assert rf_j == 0.0
    assert buoy_e["b1"] == pytest.approx(98.0)


def test_non_axis_aligned_flight_and_map_grid_size_invariance() -> None:
    """Changing map storage cell size must NOT alter continuous flight path length, time, or energy."""
    cfg_fine = load_event_mission_config(DEFAULT_SCENARIO)
    cfg_coarse = replace(cfg_fine, map_cell_size_m=400.0)

    env_fine = EventDrivenMissionEnv(cfg_fine)
    env_coarse = EventDrivenMissionEnv(cfg_coarse)
    env_fine.reset(seed=7)
    env_coarse.reset(seed=7)

    # Non-axis-aligned diagonal waypoint leg (dx=300, dy=400 => dist=500 m)
    start = Point2D(220.0, 260.0)
    end = Point2D(520.0, 660.0)
    dur_s = 500.0 / cfg_fine.ground_speed_mps

    assert env_fine._world is not None and env_coarse._world is not None
    leg_fine = env_fine._world.integrate_propulsion_energy(start, end, dur_s)
    leg_coarse = env_coarse._world.integrate_propulsion_energy(start, end, dur_s)

    assert leg_fine.distance_m == pytest.approx(500.0, abs=1e-12)
    assert leg_coarse.distance_m == pytest.approx(500.0, abs=1e-12)
    assert leg_fine.duration_s == pytest.approx(leg_coarse.duration_s, abs=1e-12)
    assert leg_fine.propulsion_energy_j == pytest.approx(leg_coarse.propulsion_energy_j, abs=1e-12)
    assert leg_fine.propulsion_energy_j > 0.0
    # Storage grids themselves differ in cell count
    assert len(env_fine.prior.cells) != len(env_coarse.prior.cells)

    # Verify relative airspeed & rotor power are monotonic with headwind
    _, _, va_calm = relative_airspeed(12.0, 0.0, 0.0, 0.0)
    _, _, va_head = relative_airspeed(12.0, 0.0, -5.0, 0.0)
    assert va_head > va_calm
    assert rotor_power_w(va_head, cfg_fine.rotor) > rotor_power_w(va_calm, cfg_fine.rotor)


def test_belief_map_ekf_gp_kalman_and_no_fabricated_zero_db() -> None:
    """GP-Kalman & EKF reduce variance on valid readings, ignore CONFIRMED_NO_PILOT, reject conflicts."""
    cfg = load_event_mission_config(DEFAULT_SCENARIO)
    env = EventDrivenMissionEnv(cfg)
    view = env.reset(seed=11)
    mapper: SpatiotemporalBeliefMap = env.mapper
    pt = cfg.buoy_service_points["buoy_alpha"][0]

    b0 = view.belief
    m0, v0, t0 = mapper.link_residual_stats(b0, buoy_id="buoy_alpha", point_xy=pt)
    assert t0 is None
    assert v0 > 0.0

    # CONFIRMED_NO_PILOT must NOT update numerical residual or fabricate 0 dB
    no_pilot_obs = Observation(
        observation_id="np_1",
        step=1,
        time_s=5.0,
        source=ObservationSource.COMM_PILOT,
        observer_id="uav_0",
        subject_id=format_link_subject(LinkEndpoint("buoy_alpha", "uav_0")),
        layer=MapLayerKind.LINK,
        value=(),
        observer_xy=pt,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id="buoy_alpha",
        receiver_kind="uav",
        receiver_id="uav_0",
        status=ObservationStatus.CONFIRMED_NO_PILOT,
    )
    b_np = mapper.update(b0, ObservationBatch((no_pilot_obs,)))
    m_np, v_np, t_np = mapper.link_residual_stats(b_np, buoy_id="buoy_alpha", point_xy=pt)
    assert m_np == pytest.approx(m0)
    assert v_np == pytest.approx(v0)
    assert t_np is None

    # Valid pilot updates residual mean and shrinks variance
    valid_pilot = Observation(
        observation_id="pil_1",
        step=1,
        time_s=5.0,
        source=ObservationSource.COMM_PILOT,
        observer_id="uav_0",
        subject_id=format_link_subject(LinkEndpoint("buoy_alpha", "uav_0")),
        layer=MapLayerKind.LINK,
        value=(5.0,),
        observer_xy=pt,
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id="buoy_alpha",
        receiver_kind="uav",
        receiver_id="uav_0",
        status=ObservationStatus.VALID_READING,
    )
    b1 = mapper.update(b0, ObservationBatch((valid_pilot,)))
    _, v1, t1 = mapper.link_residual_stats(b1, buoy_id="buoy_alpha", point_xy=pt)
    assert v1 < v0
    assert t1 == pytest.approx(5.0)

    # Duplicate identical observation is idempotent; conflicting value with same ID raises
    b1_dup = mapper.update(b1, ObservationBatch((valid_pilot,)))
    assert b1_dup.seen_observation_ids == b1.seen_observation_ids
    conflict = replace(valid_pilot, value=(-4.0,))
    with pytest.raises(MapUpdateError):
        mapper.update(b1, ObservationBatch((conflict,)))

    # Public radar alignment uses only provided radars
    radar_obs = Observation(
        observation_id="rad_1",
        step=1,
        time_s=4.0,
        source=ObservationSource.RADAR,
        observer_id="uav_0",
        subject_id=format_buoy_subject("buoy_alpha"),
        layer=MapLayerKind.BUOY_POSITION,
        value=(125.0, 0.5),
        observer_xy=pt,
        status=ObservationStatus.VALID_READING,
    )
    aim, used_ids = align_buoy_from_public_radars(env.prior, "buoy_alpha", (radar_obs,), target_time_s=6.0)
    assert len(aim) == 3 and used_ids == ("rad_1",)
