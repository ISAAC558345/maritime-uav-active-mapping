"""Acceptance tests for the shared posterior.

Expected Kalman and EKF values are the textbook update written in this file.
They are not produced by calling the filter.
"""

from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

import numpy as np
import pytest

from maritime_uav.core.types import (
    GridCoord,
    MapLayerKind,
    Observation,
    ObservationBatch,
    ObservationSource,
    SenseRequest,
    TaskResourceState,
)
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario
from maritime_uav.mapping import MapUpdateError, SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.belief_map import observation_fingerprint
from maritime_uav.mapping.filters import ekf_update
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import LinkEnd, propagation
from maritime_uav.runners import assimilate_step
from maritime_uav.sensing.measurements import wrap_angle

ROOT = Path(__file__).resolve().parents[1]
_HELPER_PATH = ROOT / "tests" / "test_physical_model.py"
_SPEC = importlib.util.spec_from_file_location("physical_helpers", _HELPER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
helpers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(helpers)
_MISSION_PATH = ROOT / "tests" / "test_mission_delivery.py"
_MISSION_SPEC = importlib.util.spec_from_file_location("mission_helpers", _MISSION_PATH)
assert _MISSION_SPEC is not None and _MISSION_SPEC.loader is not None
mission_helpers = importlib.util.module_from_spec(_MISSION_SPEC)
_MISSION_SPEC.loader.exec_module(mission_helpers)


def _motion(rows: int, cols: int) -> object:
    return helpers.motion(
        grid_rows=rows,
        grid_cols=cols,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(0, min(1, cols - 1)))),
        shore_base_cell=GridCoord(0, cols - 1),
    )


def _map(
    *,
    rows: int = 1,
    cols: int = 2,
    anchor: tuple[float, float] = (150.0, -50.0),
    radius_m: float = 10.0,
    buoy_sigma: float = 2.0,
    radar_range_noise_m: float = 1.0,
    radar_azimuth_noise_rad: float = 1.0,
) -> SpatiotemporalBeliefMap:
    world = mission_helpers.calm(
        motion=_motion(rows, cols),
        wind_sigma_mps=2.0,
        wind_length_m=100.0,
        wind_tau_s=10.0,
        cell_size_m=100.0,
        buoys=(
            helpers.buoy(
                "buoy_a",
                anchor_x_m=anchor[0],
                anchor_y_m=anchor[1],
                radius_m=radius_m,
                sigma_m=buoy_sigma,
                tau_s=10.0,
            ),
        ),
        buoy_to_uav=helpers.link_class(
            residual_sigma_db=1.0, residual_length_m=100.0, residual_tau_s=10.0
        ),
        uav_to_shore=helpers.link_class(
            residual_sigma_db=1.0, residual_length_m=100.0, residual_tau_s=10.0
        ),
    )
    scenario = mission_helpers.mission_of(
        world,
        (mission_helpers.packet("pkt"),),
        wind_noise_mps=1.0,
        radar_range_noise_m=radar_range_noise_m,
        radar_azimuth_noise_rad=radar_azimuth_noise_rad,
        pilot_noise_db=1.0,
    )
    return SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))


def _observation(**overrides: object) -> Observation:
    values: dict[str, object] = {
        "observation_id": "obs-wind-0",
        "step": 0,
        "time_s": 0.0,
        "source": ObservationSource.AIRBORNE_SENSOR,
        "observer_id": "uav_0",
        "subject_id": "cell:0:0",
        "layer": MapLayerKind.WIND,
        "value": (3.0, -1.0),
        "observer_cell": GridCoord(0, 0),
    }
    values.update(overrides)
    return Observation(**values)  # type: ignore[arg-type]


def _batch(*items: Observation) -> ObservationBatch:
    return ObservationBatch(tuple(items))


def _correlation(distance_m: float, length_m: float) -> float:
    return math.exp(-(distance_m * distance_m) / (2.0 * length_m * length_m))


def test_wind_update_matches_the_joint_kalman_formula() -> None:
    model = _map()
    belief = model.initial_belief()
    distance = 100.0
    coupling = _correlation(distance, 100.0)
    prior = 4.0 * np.array([[1.0, coupling], [coupling, 1.0]])
    measurement = np.array([3.0, -1.0])

    def one_component(prior_cov: np.ndarray, measured: float) -> tuple[np.ndarray, np.ndarray]:
        column = prior_cov[:, 0]
        scale = float(column[0] + 1.0)
        gain = column / scale
        mean = gain * measured
        covariance = prior_cov - np.outer(gain, column)
        return mean, covariance

    east_mean, east_cov = one_component(prior, measurement[0])
    north_mean, north_cov = one_component(prior, measurement[1])
    updated = model.update(belief, _batch(_observation()))
    assert updated.time_s == pytest.approx(0.0)
    assert updated.wind[0].estimate.mean == pytest.approx((east_mean[0], north_mean[0]))
    assert updated.wind[1].estimate.mean[0] == pytest.approx(east_mean[1])
    assert updated.wind[1].estimate.observed_at_step is None
    assert updated.wind[1].estimate.observed_at_time_s is None
    assert updated.wind[1].estimate.source is ObservationSource.PRIOR
    assert updated.wind[0].estimate.observed_at_step == 0
    assert updated.wind[0].estimate.observed_at_time_s == pytest.approx(0.0)
    assert updated.wind[0].estimate.source is ObservationSource.AIRBORNE_SENSOR
    assert updated.wind[1].estimate.covariance[0] < belief.wind[1].estimate.covariance[0]
    assert np.array(updated.wind_covariance_east).reshape(2, 2) == pytest.approx(east_cov)
    assert np.array(updated.wind_covariance_north).reshape(2, 2) == pytest.approx(north_cov)

    aged = model.predict_time(updated, 10.0)
    coefficient = math.exp(-1.0)
    process = (1.0 - coefficient * coefficient) * prior
    assert aged.time_s == pytest.approx(10.0)
    assert aged.wind[0].estimate.observed_at_time_s == pytest.approx(0.0)
    assert aged.wind[1].estimate.observed_at_step is None
    assert np.array([item.estimate.mean[0] for item in aged.wind]) == pytest.approx(
        coefficient * east_mean
    )
    assert np.array(aged.wind_covariance_east).reshape(2, 2) == pytest.approx(
        coefficient * coefficient * east_cov + process
    )


def test_duplicate_id_does_not_shrink_covariance_again() -> None:
    model = _map()
    belief = model.initial_belief()
    first = _observation()
    second = _observation(observer_id="uav_1", observation_id="obs-wind-1", value=(1.0, 1.0))
    shared = model.update(belief, _batch(second, first))
    ordering = model.update(belief, _batch(first, second))
    assert shared.wind_covariance_east == ordering.wind_covariance_east
    assert shared.seen_observation_ids == ("obs-wind-0", "obs-wind-1")

    repeated = model.update(shared, _batch(first))
    assert repeated.wind_covariance_east == shared.wind_covariance_east
    assert repeated.seen_observation_ids == shared.seen_observation_ids
    with pytest.raises(MapUpdateError, match="observation_conflict"):
        model.update(shared, _batch(_observation(value=(9.0, 9.0))))
    aged = model.predict_time(shared, 10.0)
    replayed = model.update(aged, _batch(first))
    assert replayed.wind_covariance_east == aged.wind_covariance_east
    assert replayed.time_s == pytest.approx(10.0)
    with pytest.raises(MapUpdateError, match="late_observation"):
        model.update(aged, _batch(_observation(observation_id="obs-wind-late", time_s=0.0)))
    mixed = model.update(
        aged,
        _batch(first, _observation(observation_id="obs-wind-new", value=(0.5, -0.5), time_s=10.0)),
    )
    assert mixed.seen_observation_ids == ("obs-wind-0", "obs-wind-1", "obs-wind-new")
    assert mixed.wind_covariance_east != aged.wind_covariance_east


def test_buoy_ekf_matches_the_linearised_update_and_keeps_identity() -> None:
    model = _map()
    belief = model.initial_belief()
    uav = cell_center_m(GridCoord(0, 0), origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, altitude_m=50.0)
    anchor = (150.0, -50.0, 2.0)
    delta_east = anchor[0] - uav[0]
    delta_north = anchor[1] - uav[1]
    slant = math.sqrt(delta_east**2 + delta_north**2 + (anchor[2] - uav[2]) ** 2)
    azimuth = math.atan2(delta_east, delta_north)
    horizontal_sq = delta_east**2 + delta_north**2
    jacobian = np.array(
        [
            [delta_east / slant, delta_north / slant],
            [delta_north / horizontal_sq, -delta_east / horizontal_sq],
        ]
    )
    prior = 4.0 * np.eye(2)
    noise = np.eye(2)
    scale = jacobian @ prior @ jacobian.T + noise
    gain = prior @ jacobian.T @ np.linalg.inv(scale)
    expected = (np.eye(2) - gain @ jacobian) @ prior
    observation = _observation(
        observation_id="obs-radar",
        source=ObservationSource.RADAR,
        subject_id="buoy:buoy_a",
        layer=MapLayerKind.BUOY_POSITION,
        value=(slant, azimuth),
    )
    updated = model.update(belief, _batch(observation))
    assert updated.buoys[0].buoy_id == "buoy_a"
    assert updated.buoys[0].anchor == belief.buoys[0].anchor
    assert updated.buoys[0].position.mean == pytest.approx((0.0, 0.0), abs=1e-8)
    assert np.array(updated.buoys[0].position.covariance).reshape(2, 2) == pytest.approx(expected)
    assert updated.buoys[0].position.observed_at_time_s == pytest.approx(0.0)
    assert updated.wind[0].estimate.observed_at_step is None


def test_azimuth_innovation_wraps_across_the_branch_cut() -> None:
    model = _map(rows=2, cols=2, anchor=(50.0, -150.0))
    belief = model.initial_belief()
    uav = cell_center_m(GridCoord(0, 0), origin_x_m=0.0, origin_y_m=0.0, cell_size_m=100.0, altitude_m=50.0)
    anchor = (50.0, -150.0, 2.0)
    delta_east = anchor[0] - uav[0]
    delta_north = anchor[1] - uav[1]
    slant = math.sqrt(delta_east**2 + delta_north**2 + (anchor[2] - uav[2]) ** 2)
    predicted_azimuth = math.atan2(delta_east, delta_north)
    assert predicted_azimuth == pytest.approx(math.pi)
    measured_azimuth = -math.pi + 0.05
    horizontal_sq = delta_east**2 + delta_north**2
    jacobian = np.array(
        [
            [delta_east / slant, delta_north / slant],
            [delta_north / horizontal_sq, -delta_east / horizontal_sq],
        ]
    )
    innovation = np.array([0.0, wrap_angle(measured_azimuth - predicted_azimuth)])
    prior = 4.0 * np.eye(2)
    scale = jacobian @ prior @ jacobian.T + np.eye(2)
    gain = prior @ jacobian.T @ np.linalg.inv(scale)
    expected = gain @ innovation
    observation = _observation(
        observation_id="obs-wrap",
        source=ObservationSource.RADAR,
        subject_id="buoy:buoy_a",
        layer=MapLayerKind.BUOY_POSITION,
        value=(slant, measured_azimuth),
        observer_cell=GridCoord(0, 0),
    )
    updated = model.update(belief, _batch(observation))
    assert updated.buoys[0].buoy_id == "buoy_a"
    assert updated.buoys[0].position.mean == pytest.approx(tuple(expected))
    assert abs(updated.buoys[0].position.mean[0]) < 0.05


def test_pilot_uses_the_geometric_baseline_and_leaves_the_shore_prior() -> None:
    model = _map()
    belief = model.initial_belief()
    cell = GridCoord(0, 0)
    uav = model.prior.uav_xyz(cell)
    anchor = (model.prior.buoys[0].anchor_x_m, model.prior.buoys[0].anchor_y_m, model.prior.buoys[0].antenna_height_m)
    baseline = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", "buoy_a"),
        receiver=LinkEnd("uav", "map"),
        uav_id="map",
        uav_cell=cell,
        time_s=0.0,
        tx_xyz=anchor,
        rx_xyz=uav,
        tx_aim_xyz=None,
        rx_aim_xyz=anchor,
        residual_db=0.0,
        link=model.prior.links[0].parameters,
        min_distance_m=model.prior.link_min_distance_m,
        max_distance_m=model.prior.link_max_distance_m,
    ).snr_db
    shore_before = belief.link_fields[1].covariance
    observation = _observation(
        observation_id="obs-pilot",
        source=ObservationSource.COMM_PILOT,
        subject_id="link:buoy_a:uav_0",
        layer=MapLayerKind.LINK,
        value=(baseline + 2.0,),
        link_direction="buoy_to_uav",
        transmitter_kind="buoy",
        transmitter_id="buoy_a",
        receiver_kind="uav",
        receiver_id="uav_0",
    )
    updated = model.update(belief, _batch(observation))
    assert updated.link_fields[0].mean_db[0] == pytest.approx(1.0)
    assert updated.link_fields[0].covariance[0] == pytest.approx(0.5)
    assert updated.link_fields[0].observed_at_time_s[0] == pytest.approx(0.0)
    assert updated.link_fields[0].observed_at_step[1] is None
    assert updated.link_fields[1].mean_db == pytest.approx((0.0, 0.0))
    assert updated.link_fields[1].covariance == shore_before
    assert updated.link_fields[1].observed_at_step == (None, None)
    aged = model.predict_time(updated, 10.0)
    assert aged.link_fields[1].mean_db == pytest.approx((0.0, 0.0))
    assert aged.link_fields[1].covariance == pytest.approx(shore_before)


def test_runner_ages_to_the_next_decision_and_sample_uses_the_caller_rng() -> None:
    model = _map()
    belief = model.initial_belief()
    posterior = assimilate_step(
        model,
        belief,
        _batch(_observation(time_s=10.2)),
        next_step=1,
        next_time_s=16.0,
    )
    assert posterior.step == 1
    assert posterior.time_s == pytest.approx(16.0)
    assert posterior.wind[0].estimate.observed_at_time_s == pytest.approx(10.2)
    assert posterior.wind[0].estimate.observed_at_step == 0
    resources = TaskResourceState(step=1, uavs=(), packets=(), routes=(), visit_counts=())
    first = model.sample(posterior, resources, branch_id="a", rng=random.Random(7))
    second = model.sample(posterior, resources, branch_id="a", rng=random.Random(7))
    other = model.sample(posterior, resources, branch_id="b", rng=random.Random(8))
    assert first.wind == second.wind
    assert first.wind != other.wind
    assert model.predict_time(posterior, 16.0).wind_covariance_east == posterior.wind_covariance_east
    assert first.step == posterior.step
    assert {item.buoy_id for item in first.buoys} == {"buoy_a"}


def test_reported_position_compresses_the_latent_around_the_anchor() -> None:
    radius = 10.0
    latent = (30.0, 40.0)
    norm = math.hypot(*latent)
    scale = radius / math.sqrt(radius * radius + norm * norm)
    expected = (100.0 + scale * latent[0], -20.0 + scale * latent[1])
    assert reported_buoy_xy(100.0, -20.0, latent, radius) == pytest.approx(expected)
    assert expected[0] != pytest.approx(130.0)


def test_default_mission_wind_reaches_the_next_decision_clock() -> None:
    loaded = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    env = PhasedMissionEnv(loaded)
    env.reset(seed=0)
    sensed = env.step(
        mission_helpers.actions(
            mission_helpers.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
            mission_helpers.stay("uav_1"),
        )
    )
    model = SpatiotemporalBeliefMap(MapPrior.from_mission(loaded))
    updated = model.update(model.initial_belief(), sensed.observations)
    cell = next(item for item in updated.wind if item.cell == GridCoord(0, 0))
    assert updated.time_s == pytest.approx(10.0)
    assert cell.estimate.mean == pytest.approx((0.0, 0.0))
    assert cell.estimate.covariance[0] == pytest.approx(0.0)
    assert cell.estimate.covariance[3] == pytest.approx(0.0)
    assert cell.estimate.observed_at_time_s == pytest.approx(10.0)
    clocked = model.predict(updated, to_step=1)
    assert clocked.step == 1
    assert clocked.time_s == pytest.approx(16.0)
    assert clocked.wind[0].estimate.observed_at_time_s == pytest.approx(10.0)
    with pytest.raises(MapUpdateError, match="non-negative"):
        model.predict(updated, to_step=-1)
    with pytest.raises(MapUpdateError, match="backwards"):
        model.predict(clocked, to_step=0)
    with pytest.raises(MapUpdateError, match="deterministic measurement disagrees"):
        model.update(
            model.initial_belief(),
            _batch(_observation(observation_id="wind-conflict", time_s=10.0, value=(1.0, 0.0))),
        )
    delivered = env.step(mission_helpers.actions(mission_helpers.stay("uav_0", uploads=("pkt_a",)), mission_helpers.stay("uav_1")))
    assert delivered.reward == 200.0
    assert delivered.delivered_bits == 100
    assert delivered.view.resources.step == 2


def test_degenerate_radar_does_not_block_the_other_buoy() -> None:
    motion = helpers.motion(
        grid_rows=2,
        grid_cols=2,
        uavs=(("uav_0", GridCoord(0, 0)), ("uav_1", GridCoord(0, 1))),
        shore_base_cell=GridCoord(1, 1),
    )
    world = mission_helpers.calm(
        motion=motion,
        sense_duration_s=2.0,
        communicate_duration_s=4.0,
        wind_sigma_mps=0.4,
        buoys=(
            helpers.buoy(
                "under",
                anchor_x_m=50.0,
                anchor_y_m=-50.0,
                radius_m=40.0,
                sigma_m=0.0,
                initial_latent_m=(30.0, 0.0),
            ),
            helpers.buoy(
                "other",
                anchor_x_m=150.0,
                anchor_y_m=-50.0,
                radius_m=10.0,
                sigma_m=2.0,
                initial_latent_m=(0.0, 0.0),
            ),
        ),
    )
    scenario = mission_helpers.mission_of(
        world,
        (mission_helpers.packet("pkt", buoy_id="other", deadline_step=5),),
        wind_noise_mps=0.3,
        radar_range_noise_m=0.5,
        radar_azimuth_noise_rad=0.01,
        radar_min_horizontal_m=1.0e-6,
    )
    env = PhasedMissionEnv(scenario)
    env.reset(seed=0)
    sensed = env.step(
        mission_helpers.actions(
            mission_helpers.stay("uav_0", sense=SenseRequest.RADAR),
            mission_helpers.stay("uav_1"),
        )
    )
    by_subject = {item.subject_id: item for item in sensed.observations.observations}
    assert set(by_subject) == {"buoy:under", "buoy:other"}
    model = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))
    updated = model.update(model.initial_belief(), sensed.observations)
    under = next(item for item in updated.buoys if item.buoy_id == "under")
    other = next(item for item in updated.buoys if item.buoy_id == "other")
    assert under.position.observed_at_time_s is None
    assert under.position.mean == pytest.approx((0.0, 0.0))
    assert other.position.observed_at_time_s == pytest.approx(10.0)
    assert any(by_subject["buoy:under"].observation_id in note for note in updated.fusion_notes)
    uav = (50.0, -50.0, 50.0)
    anchor = (150.0, -50.0, 2.0)
    delta_east = anchor[0] - uav[0]
    delta_north = anchor[1] - uav[1]
    slant = math.sqrt(delta_east**2 + delta_north**2 + (anchor[2] - uav[2]) ** 2)
    azimuth = math.atan2(delta_east, delta_north)
    horizontal_sq = delta_east**2 + delta_north**2
    jacobian = np.array(
        [
            [delta_east / slant, delta_north / slant],
            [delta_north / horizontal_sq, -delta_east / horizontal_sq],
        ]
    )
    prior = 4.0 * np.eye(2)
    measurement = np.array(by_subject["buoy:other"].value, dtype=float)
    innovation = np.array(
        [measurement[0] - slant, wrap_angle(float(measurement[1] - azimuth))]
    )
    variance = np.diag((0.25, 0.0001))
    scale = jacobian @ prior @ jacobian.T + variance
    gain = np.linalg.solve(scale, jacobian @ prior).T
    assert other.position.mean == pytest.approx(gain @ innovation)
    assert np.array(other.position.covariance).reshape(2, 2) == pytest.approx(
        (np.eye(2) - gain @ jacobian) @ prior
    )
    posterior = assimilate_step(
        model,
        model.initial_belief(),
        sensed.observations,
        next_step=1,
        next_time_s=16.0,
    )
    assert posterior.step == 1
    assert posterior.time_s == pytest.approx(16.0)
    assert next(item for item in posterior.buoys if item.buoy_id == "under").position.observed_at_time_s is None
    assert next(item for item in posterior.buoys if item.buoy_id == "other").position.observed_at_time_s == pytest.approx(10.0)


def test_fingerprint_keeps_receive_time_and_exact_values() -> None:
    earlier = _observation(received_time_s=1.0)
    later = _observation(received_time_s=1.5)
    assert observation_fingerprint(earlier) != observation_fingerprint(later)
    neighbour = math.nextafter(1.0, 2.0)
    assert format(1.0, ".12g") == format(neighbour, ".12g")
    assert observation_fingerprint(_observation(value=(1.0, -1.0))) != observation_fingerprint(
        _observation(value=(neighbour, -1.0))
    )
    model = _map()
    fused = model.update(model.initial_belief(), _batch(earlier))
    with pytest.raises(MapUpdateError, match="observation_conflict"):
        model.update(fused, _batch(later))


def test_sample_rejects_a_different_decision_step_before_drawing() -> None:
    model = _map()
    belief = model.initial_belief()
    rng = random.Random(3)
    state = rng.getstate()
    resources = TaskResourceState(step=4, uavs=(), packets=(), routes=(), visit_counts=None)
    with pytest.raises(MapUpdateError, match="resources step does not match the belief"):
        model.sample(belief, resources, branch_id="a", rng=rng)
    assert rng.getstate() == state


def test_assimilate_uses_the_decision_clock() -> None:
    model = _map()
    belief = model.initial_belief()
    with pytest.raises(MapUpdateError, match="non-negative"):
        model.assimilate(belief, _batch(), next_step=-1, next_time_s=-16.0)
    with pytest.raises(MapUpdateError, match="decision clock"):
        model.assimilate(belief, _batch(), next_step=1, next_time_s=10.0)
    with pytest.raises(MapUpdateError, match="finite"):
        model.assimilate(belief, _batch(), next_step=1, next_time_s=float("nan"))
    aged = model.assimilate(belief, _batch(), next_step=1, next_time_s=16.0)
    assert aged.step == 1
    assert aged.time_s == pytest.approx(16.0)


def test_zero_radius_radar_uses_the_innovation_covariance() -> None:
    # UAV cell (0, 0) is centred at (50, -50, 50). The anchor is (150, -50, 2).
    # Radius 0 puts the buoy on that anchor, so the ideal radar reading is
    # slant sqrt(100^2 + 48^2) and azimuth atan2(100, 0).
    model = _map(
        radius_m=0.0,
        buoy_sigma=2.0,
        radar_range_noise_m=0.0,
        radar_azimuth_noise_rad=0.0,
    )
    belief = model.initial_belief()
    prior = belief.buoys[0].position
    assert prior.mean == (0.0, 0.0)
    assert prior.covariance == (4.0, 0.0, 0.0, 4.0)
    slant = math.sqrt(100.0**2 + 48.0**2)
    azimuth = math.atan2(100.0, 0.0)
    agreed = _observation(
        observation_id="radar-fixed",
        time_s=4.0,
        source=ObservationSource.RADAR,
        subject_id="buoy:buoy_a",
        layer=MapLayerKind.BUOY_POSITION,
        value=(slant, azimuth),
    )
    updated = model.update(belief, _batch(agreed))
    position = updated.buoys[0].position
    assert position.mean == (0.0, 0.0)
    assert position.covariance == prior.covariance
    assert position.observed_at_step == 0
    assert position.observed_at_time_s == pytest.approx(4.0)
    disagreed = _observation(
        observation_id="radar-moved",
        time_s=4.0,
        source=ObservationSource.RADAR,
        subject_id="buoy:buoy_a",
        layer=MapLayerKind.BUOY_POSITION,
        value=(slant + 1.0, azimuth),
    )
    with pytest.raises(MapUpdateError, match="deterministic measurement disagrees"):
        model.update(belief, _batch(disagreed))
    assert belief.buoys[0].position.observed_at_time_s is None
    assert belief.seen_observation_ids == ()


def test_singular_nonzero_measurement_covariance_is_rejected() -> None:
    mean = np.zeros(2)
    covariance = np.eye(2)
    jacobian = np.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(MapUpdateError, match="measurement covariance is singular"):
        ekf_update(
            mean,
            covariance,
            np.zeros(2),
            jacobian,
            np.array([1.0, 0.0]),
            np.zeros((2, 2)),
        )
