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
    TaskResourceState,
)
from maritime_uav.mapping import MapUpdateError, SpatiotemporalBeliefMap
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
        radar_range_noise_m=1.0,
        radar_azimuth_noise_rad=1.0,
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
    with pytest.raises(MapUpdateError, match="late_observation"):
        model.update(model.predict_time(shared, 10.0), _batch(first))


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
