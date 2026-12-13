"""Shared shore probabilistic map: GP-Kalman wind/links and EKF buoy positions.

All filtering operates strictly on the public prior and arrived observations.
Hidden wind, true buoy positions, true link residuals, and simulator seeds are
never accessed. Online tree-search world sampling has been removed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.core.types import (
    SHORE_BASE_ID,
    BeliefState,
    BuoyBelief,
    GridCoord,
    LayerEstimate,
    LinkBelief,
    LinkEndpoint,
    LinkFieldBelief,
    MapLayerKind,
    Observation,
    ObservationBatch,
    ObservationSource,
    ObservationStatus,
    Point2D,
    WindCellBelief,
    format_buoy_subject,
    format_cell_subject,
)
from maritime_uav.mapping.errors import DegenerateObservation, MapUpdateError
from maritime_uav.mapping.filters import buoy_prediction, ekf_update, ou_predict, update_component
from maritime_uav.mapping.prior import BuoyPrior, MapPrior
from maritime_uav.physics.buoys import compress_offset
from maritime_uav.physics.links import LinkEnd, propagation
from maritime_uav.physics.wind import covariance_matrix

_LAYER_ORDER = {
    MapLayerKind.WIND: 0,
    MapLayerKind.BUOY_POSITION: 1,
    MapLayerKind.LINK: 2,
}


def reported_buoy_xy(
    anchor_x_m: float,
    anchor_y_m: float,
    latent: tuple[float, float],
    radius_m: float,
) -> tuple[float, float]:
    """Map position of one buoy: known anchor plus compressed latent offset."""

    offset = compress_offset(latent, radius_m)
    return (anchor_x_m + offset[0], anchor_y_m + offset[1])


def _exact_float(value: float | None) -> str:
    if value is None:
        return "none"
    return repr(float(value))


def observation_fingerprint(observation: Observation) -> str:
    """Lossless fingerprint for duplicate vs conflict detection."""

    cell = observation.observer_cell
    cell_text = "" if cell is None else f"{cell.row}:{cell.col}"
    xy = observation.observer_xy
    xy_text = "" if xy is None else f"{_exact_float(xy.x_m)},{_exact_float(xy.y_m)}"
    value_text = ",".join(_exact_float(item) for item in observation.value)
    return "|".join(
        (
            observation.observation_id,
            str(observation.step),
            _exact_float(observation.time_s),
            _exact_float(observation.received_time_s),
            observation.source.value,
            observation.status.value,
            observation.observer_id,
            observation.subject_id,
            observation.layer.value,
            value_text,
            cell_text,
            xy_text,
            observation.link_direction or "",
            observation.transmitter_kind or "",
            observation.transmitter_id or "",
            observation.receiver_kind or "",
            observation.receiver_id or "",
        )
    )


class SpatiotemporalBeliefMap:
    """GP-Kalman wind and link residuals plus per-buoy EKF displacement posterior."""

    def __init__(self, prior: MapPrior) -> None:
        self.prior = prior
        self._wind_correlation = covariance_matrix(prior.points_xy, prior.wind_length_m)
        self._link_correlation = {
            (link.direction, link.remote_id): covariance_matrix(
                prior.points_xy, link.parameters.residual_length_m
            )
            for link in prior.links
        }

    def initial_belief(self) -> BeliefState:
        """Stationary public prior at time 0. Uses configuration only."""

        count = len(self.prior.cells)
        wind_covariance = (self.prior.wind_sigma_mps ** 2) * self._wind_correlation
        none_steps = tuple(None for _ in range(count))
        none_times = tuple(None for _ in range(count))
        prior_sources = tuple(ObservationSource.PRIOR for _ in range(count))
        east = np.full(count, self.prior.wind_mean_east_mps)
        north = np.full(count, self.prior.wind_mean_north_mps)
        fields = []
        for link in self.prior.links:
            correlation = self._link_correlation[(link.direction, link.remote_id)]
            covariance = (link.parameters.residual_sigma_db ** 2) * correlation
            fields.append(
                _field_record(
                    link.direction,
                    link.remote_id,
                    self.prior.cells,
                    np.zeros(count),
                    covariance,
                    none_steps,
                    none_times,
                    prior_sources,
                )
            )
        buoys = tuple(
            _buoy_record(
                spec,
                np.zeros(2),
                (spec.sigma_m ** 2) * np.eye(2),
                None,
                None,
                ObservationSource.PRIOR,
            )
            for spec in self.prior.buoys
        )
        return self._pack(
            step=0,
            time_s=0.0,
            east_mean=east,
            east_covariance=wind_covariance,
            north_mean=north,
            north_covariance=wind_covariance.copy(),
            observed_step=none_steps,
            observed_time=none_times,
            wind_source=prior_sources,
            buoys=buoys,
            fields=tuple(fields),
            seen=(),
            fingerprints=(),
            notes=(),
        )

    def predict_time(self, belief: BeliefState, time_s: float) -> BeliefState:
        """Age every layer to ``time_s`` without erasing direct observation times."""

        self._require_clock(belief)
        if not math.isfinite(time_s):
            raise MapUpdateError("posterior time is not finite")
        dt_s = time_s - float(belief.time_s)
        if dt_s < -1e-9:
            raise MapUpdateError("posterior time cannot move backwards")
        if dt_s <= 1e-12:
            return belief
        east_mean, north_mean, east_covariance, north_covariance, steps, times, sources = (
            self._wind_arrays(belief)
        )
        east_anomaly, east_covariance = ou_predict(
            east_mean - self.prior.wind_mean_east_mps,
            east_covariance,
            dt_s,
            self.prior.wind_tau_s,
            self.prior.wind_sigma_mps,
            self._wind_correlation,
        )
        north_anomaly, north_covariance = ou_predict(
            north_mean - self.prior.wind_mean_north_mps,
            north_covariance,
            dt_s,
            self.prior.wind_tau_s,
            self.prior.wind_sigma_mps,
            self._wind_correlation,
        )
        buoys = []
        for record, spec in zip(belief.buoys, self.prior.buoys, strict=True):
            mean, covariance = _estimate_arrays(record.position, 2)
            mean, covariance = ou_predict(
                mean, covariance, dt_s, spec.tau_s, spec.sigma_m, np.eye(2)
            )
            buoys.append(
                _buoy_record(
                    spec,
                    mean,
                    covariance,
                    record.position.observed_at_step,
                    record.position.observed_at_time_s,
                    record.position.source,
                )
            )
        fields = []
        for record, link in zip(belief.link_fields, self.prior.links, strict=True):
            mean = np.array(record.mean_db, dtype=float)
            covariance = _square(record.covariance, len(record.cells))
            mean, covariance = ou_predict(
                mean,
                covariance,
                dt_s,
                link.parameters.residual_tau_s,
                link.parameters.residual_sigma_db,
                self._link_correlation[(link.direction, link.remote_id)],
            )
            fields.append(
                _field_record(
                    record.direction,
                    record.remote_id,
                    record.cells,
                    mean,
                    covariance,
                    record.observed_at_step,
                    record.observed_at_time_s,
                    record.source,
                )
            )
        return self._pack(
            step=belief.step,
            time_s=time_s,
            east_mean=east_anomaly + self.prior.wind_mean_east_mps,
            east_covariance=east_covariance,
            north_mean=north_anomaly + self.prior.wind_mean_north_mps,
            north_covariance=north_covariance,
            observed_step=steps,
            observed_time=times,
            wind_source=sources,
            buoys=tuple(buoys),
            fields=tuple(fields),
            seen=belief.seen_observation_ids,
            fingerprints=belief.observation_fingerprints,
            notes=belief.fusion_notes,
        )

    def update(
        self,
        belief: BeliefState,
        observations: ObservationBatch,
        *,
        allow_out_of_order_replay: bool = False,
        all_history_observations: Sequence[Observation] | None = None,
    ) -> BeliefState:
        """Fuse valid measurements at their sample times.

        If a late summary arrives whose sample time is earlier than ``belief.time_s``
        and ``allow_out_of_order_replay=True`` with ``all_history_observations``,
        the posterior is deterministically re-assimilated from the initial prior in
        chronological sample-time order up to ``max(belief.time_s, max_sample_time)``.
        Non-valid observations (``CONFIRMED_NO_PILOT`` or ``UNAVAILABLE_OR_UNCONFIRMED``)
        are never fabricated as 0 dB and are skipped for numeric filter updates.
        """

        self._require_clock(belief)
        valid_obs = tuple(
            obs
            for obs in observations.observations
            if obs.status is ObservationStatus.VALID_READING and len(obs.value) > 0
        )
        if not valid_obs:
            return belief

        target_clock = float(belief.time_s or 0.0)
        min_sample = min(float(obs.time_s) for obs in valid_obs if obs.time_s is not None)
        if min_sample + 1e-9 < target_clock:
            if not allow_out_of_order_replay or all_history_observations is None:
                raise MapUpdateError("late_observation_before_posterior_clock")
            replay_valid = tuple(
                obs
                for obs in all_history_observations
                if obs.status is ObservationStatus.VALID_READING and len(obs.value) > 0
            )
            fresh = self._consume(self.initial_belief(), ObservationBatch(replay_valid))
            end_time = max(target_clock, float(fresh.time_s or 0.0))
            return replace(self.predict_time(fresh, end_time), step=belief.step)

        return self._consume(belief, ObservationBatch(valid_obs))

    def predict_buoy_aim_xyz(
        self,
        belief: BeliefState,
        *,
        buoy_id: str,
        target_time_s: float,
    ) -> tuple[float, float, float]:
        """Predict buoy 3D antenna coordinates from the public posterior for boresight alignment."""

        aged = self.predict_time(belief, target_time_s)
        spec = next((item for item in self.prior.buoys if item.buoy_id == buoy_id), None)
        rec = next((item for item in aged.buoys if item.buoy_id == buoy_id), None)
        if spec is None or rec is None:
            raise MapUpdateError(f"unknown_buoy:{buoy_id}")
        bx, by = reported_buoy_xy(
            spec.anchor_x_m,
            spec.anchor_y_m,
            (float(rec.position.mean[0]), float(rec.position.mean[1])),
            spec.radius_m,
        )
        return (bx, by, spec.antenna_height_m)

    def predict_link_snr_db(
        self,
        belief: BeliefState,
        *,
        buoy_id: str,
        point_xy: Point2D,
        predict_time_s: float,
    ) -> tuple[float, float]:
        """Predict buoy-to-UAV SNR mean and residual variance (dB, dB^2) per Eq. (1).

        ``S_hat(i, x, tau | t) = S_0(i, x, tau) + mu(i, x, tau | t)``.
        """

        aged = self.predict_time(belief, predict_time_s)
        field_index = next(
            (
                idx
                for idx, item in enumerate(aged.link_fields)
                if item.direction == "buoy_to_uav" and item.remote_id == buoy_id
            ),
            None,
        )
        if field_index is None:
            raise MapUpdateError(f"unknown_link_field:buoy_to_uav:{buoy_id}")
        record = aged.link_fields[field_index]
        cell = self.prior.cell_for_point(point_xy)
        cell_index = self.prior.cell_index(cell)
        baseline = self._baseline_at_point(aged, field_index, point_xy, cell)
        mean_res = float(record.mean_db[cell_index])
        width = len(record.cells)
        var_res = float(record.covariance[cell_index * width + cell_index])
        return (baseline + mean_res, max(0.0, var_res))

    def predict_shore_snr_db(
        self,
        belief: BeliefState,
        *,
        point_xy: Point2D,
        predict_time_s: float,
    ) -> tuple[float, float]:
        """Predict UAV-to-shore SNR mean and residual variance at ``point_xy``."""

        aged = self.predict_time(belief, predict_time_s)
        field_index = next(
            (
                idx
                for idx, item in enumerate(aged.link_fields)
                if item.direction == "uav_to_shore" and item.remote_id == SHORE_BASE_ID
            ),
            None,
        )
        if field_index is None:
            raise MapUpdateError("unknown_link_field:uav_to_shore")
        record = aged.link_fields[field_index]
        cell = self.prior.cell_for_point(point_xy)
        cell_index = self.prior.cell_index(cell)
        baseline = self._baseline_at_point(aged, field_index, point_xy, cell)
        mean_res = float(record.mean_db[cell_index])
        width = len(record.cells)
        var_res = float(record.covariance[cell_index * width + cell_index])
        return (baseline + mean_res, max(0.0, var_res))

    def link_residual_stats(
        self,
        belief: BeliefState,
        *,
        buoy_id: str,
        point_xy: Point2D,
    ) -> tuple[float, float, float | None]:
        """Return ``(mean_db, variance_db2, observed_at_time_s)`` for one buoy and service point."""

        record = next(
            (
                item
                for item in belief.link_fields
                if item.direction == "buoy_to_uav" and item.remote_id == buoy_id
            ),
            None,
        )
        if record is None:
            raise MapUpdateError(f"unknown_link_field:buoy_to_uav:{buoy_id}")
        idx = self.prior.cell_index_for_point(point_xy)
        width = len(record.cells)
        return (
            float(record.mean_db[idx]),
            max(0.0, float(record.covariance[idx * width + idx])),
            record.observed_at_time_s[idx],
        )

    def _consume(self, belief: BeliefState, observations: ObservationBatch) -> BeliefState:
        self._require_clock(belief)
        ordered = tuple(
            sorted(
                observations.observations,
                key=lambda item: (
                    math.inf if item.time_s is None else item.time_s,
                    _LAYER_ORDER.get(item.layer, 9),
                    item.observation_id,
                ),
            )
        )
        state = belief
        for observation in ordered:
            if observation.time_s is None or not math.isfinite(observation.time_s):
                raise MapUpdateError(f"missing_sample_time:{observation.observation_id}")
            assert state.time_s is not None
            token = observation_fingerprint(observation)
            try:
                seen_index = state.seen_observation_ids.index(observation.observation_id)
            except ValueError:
                seen_index = -1
            if seen_index >= 0:
                recorded = (
                    state.observation_fingerprints[seen_index]
                    if seen_index < len(state.observation_fingerprints)
                    else ""
                )
                if recorded == token:
                    continue
                raise MapUpdateError(f"observation_conflict:{observation.observation_id}")
            if observation.time_s + 1e-9 < state.time_s:
                raise MapUpdateError(f"late_observation:{observation.observation_id}")
            if observation.time_s > state.time_s + 1e-12:
                state = self.predict_time(state, observation.time_s)
            state = self._fuse(state, observation)
        return state

    def _fuse(self, belief: BeliefState, observation: Observation) -> BeliefState:
        token = observation_fingerprint(observation)
        seen = belief.seen_observation_ids
        fingerprints = belief.observation_fingerprints
        if observation.layer is MapLayerKind.WIND:
            updated = self._fuse_wind(belief, observation)
        elif observation.layer is MapLayerKind.BUOY_POSITION:
            try:
                updated = self._fuse_buoy(belief, observation)
            except DegenerateObservation as exc:
                return replace(
                    belief,
                    seen_observation_ids=seen + (observation.observation_id,),
                    observation_fingerprints=fingerprints + (token,),
                    fusion_notes=belief.fusion_notes + (str(exc),),
                )
        elif observation.layer is MapLayerKind.LINK:
            updated = self._fuse_link(belief, observation)
        else:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        return replace(
            updated,
            seen_observation_ids=seen + (observation.observation_id,),
            observation_fingerprints=fingerprints + (token,),
        )

    def _fuse_wind(self, belief: BeliefState, observation: Observation) -> BeliefState:
        if len(observation.value) != 2:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        if observation.observer_xy is not None:
            cell = self.prior.cell_for_point(observation.observer_xy)
        else:
            cell = _parse_cell(observation.subject_id)
            if observation.subject_id != format_cell_subject(cell):
                raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        index = self.prior.cell_index(cell)
        variance = self.prior.wind_noise_mps ** 2
        east_mean, north_mean, east_covariance, north_covariance, steps, times, sources = (
            self._wind_arrays(belief)
        )
        east_mean, east_covariance = update_component(
            east_mean,
            east_covariance,
            index,
            float(observation.value[0]) - float(east_mean[index]),
            variance,
        )
        north_mean, north_covariance = update_component(
            north_mean,
            north_covariance,
            index,
            float(observation.value[1]) - float(north_mean[index]),
            variance,
        )
        step_list = list(steps)
        time_list = list(times)
        source_list = list(sources)
        step_list[index] = observation.step
        time_list[index] = observation.time_s
        source_list[index] = observation.source
        return self._pack(
            step=belief.step,
            time_s=belief.time_s,
            east_mean=east_mean,
            east_covariance=east_covariance,
            north_mean=north_mean,
            north_covariance=north_covariance,
            observed_step=tuple(step_list),
            observed_time=tuple(time_list),
            wind_source=tuple(source_list),
            buoys=belief.buoys,
            fields=belief.link_fields,
            seen=belief.seen_observation_ids,
            fingerprints=belief.observation_fingerprints,
            notes=belief.fusion_notes,
        )

    def _fuse_buoy(self, belief: BeliefState, observation: Observation) -> BeliefState:
        if len(observation.value) != 2:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        buoy_id = observation.subject_id.removeprefix("buoy:")
        if observation.subject_id != format_buoy_subject(buoy_id):
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        try:
            position = next(idx for idx, item in enumerate(belief.buoys) if item.buoy_id == buoy_id)
        except StopIteration as exc:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}") from exc
        spec = self.prior.buoys[position]
        record = belief.buoys[position]
        mean, covariance = _estimate_arrays(record.position, 2)
        if observation.observer_xy is not None:
            uav_xyz = (observation.observer_xy.x_m, observation.observer_xy.y_m, self.prior.altitude_m)
        elif observation.observer_cell is not None:
            uav_xyz = self.prior.uav_xyz(observation.observer_cell)
        else:
            raise MapUpdateError(f"missing_observer_position:{observation.observation_id}")
        try:
            predicted, jacobian = buoy_prediction(mean, spec, uav_xyz)
        except MapUpdateError as exc:
            if str(exc).startswith("buoy azimuth is undefined"):
                raise DegenerateObservation(
                    f"degenerate_azimuth:{observation.observation_id}:{spec.buoy_id}"
                ) from exc
            raise
        variance = np.diag(
            [
                self.prior.radar_range_noise_m ** 2,
                self.prior.radar_azimuth_noise_rad ** 2,
            ]
        )
        mean, covariance = ekf_update(
            mean,
            covariance,
            predicted,
            jacobian,
            np.array(observation.value, dtype=float),
            variance,
        )
        updated = _buoy_record(
            spec, mean, covariance, observation.step, observation.time_s, observation.source
        )
        buoys = belief.buoys[:position] + (updated,) + belief.buoys[position + 1 :]
        return self._repack_buoys(belief, buoys)

    def _fuse_link(self, belief: BeliefState, observation: Observation) -> BeliefState:
        if len(observation.value) != 1:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        direction = observation.link_direction
        if direction == "buoy_to_uav":
            remote = observation.transmitter_id
        elif direction == "uav_to_shore":
            remote = observation.receiver_id
        else:
            remote = None
        if remote is None:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}")
        try:
            field_index = next(
                idx
                for idx, item in enumerate(belief.link_fields)
                if item.direction == direction and item.remote_id == remote
            )
        except StopIteration as exc:
            raise MapUpdateError(f"unknown_subject:{observation.observation_id}") from exc
        record = belief.link_fields[field_index]
        if observation.observer_xy is not None:
            obs_point = observation.observer_xy
            obs_cell = self.prior.cell_for_point(obs_point)
        elif observation.observer_cell is not None:
            obs_cell = observation.observer_cell
            cx, cy, _ = self.prior.uav_xyz(obs_cell)
            obs_point = Point2D(cx, cy)
        else:
            raise MapUpdateError(f"missing_observer_position:{observation.observation_id}")
        cell_index = self.prior.cell_index(obs_cell)
        mean = np.array(record.mean_db, dtype=float)
        covariance = _square(record.covariance, len(record.cells))
        baseline = self._baseline_at_point(belief, field_index, obs_point, obs_cell)
        mean, covariance = update_component(
            mean,
            covariance,
            cell_index,
            float(observation.value[0]) - (baseline + float(mean[cell_index])),
            self.prior.pilot_noise_db ** 2,
        )
        steps = list(record.observed_at_step)
        times = list(record.observed_at_time_s)
        sources = list(record.source)
        steps[cell_index] = observation.step
        times[cell_index] = observation.time_s
        sources[cell_index] = observation.source
        updated = _field_record(
            record.direction,
            record.remote_id,
            record.cells,
            mean,
            covariance,
            tuple(steps),
            tuple(times),
            tuple(sources),
        )
        fields = belief.link_fields[:field_index] + (updated,) + belief.link_fields[field_index + 1 :]
        return self._repack_fields(belief, fields)

    def _baseline_at_point(
        self,
        belief: BeliefState,
        field_index: int,
        point: Point2D,
        cell: GridCoord,
    ) -> float:
        link = self.prior.links[field_index]
        uav_xyz = (point.x_m, point.y_m, self.prior.altitude_m)
        try:
            if link.direction == "buoy_to_uav":
                spec = next(item for item in self.prior.buoys if item.buoy_id == link.remote_id)
                buoy = next(item for item in belief.buoys if item.buoy_id == link.remote_id)
                offset = compress_offset(
                    (buoy.position.mean[0], buoy.position.mean[1]), spec.radius_m
                )
                transmitter = (
                    spec.anchor_x_m + offset[0],
                    spec.anchor_y_m + offset[1],
                    spec.antenna_height_m,
                )
                anchor = (spec.anchor_x_m, spec.anchor_y_m, spec.antenna_height_m)
                diagnostic = propagation(
                    direction=link.direction,
                    transmitter=LinkEnd("buoy", spec.buoy_id),
                    receiver=LinkEnd("uav", "map"),
                    uav_id="map",
                    uav_cell=cell,
                    time_s=float(belief.time_s or 0.0),
                    tx_xyz=transmitter,
                    rx_xyz=uav_xyz,
                    tx_aim_xyz=None,
                    rx_aim_xyz=anchor,
                    residual_db=0.0,
                    link=link.parameters,
                    min_distance_m=self.prior.link_min_distance_m,
                    max_distance_m=self.prior.link_max_distance_m,
                )
            else:
                diagnostic = propagation(
                    direction=link.direction,
                    transmitter=LinkEnd("uav", "map"),
                    receiver=LinkEnd("shore", SHORE_BASE_ID),
                    uav_id="map",
                    uav_cell=cell,
                    time_s=float(belief.time_s or 0.0),
                    tx_xyz=uav_xyz,
                    rx_xyz=self.prior.shore_xyz,
                    tx_aim_xyz=self.prior.shore_xyz,
                    rx_aim_xyz=None,
                    residual_db=0.0,
                    link=link.parameters,
                    min_distance_m=self.prior.link_min_distance_m,
                    max_distance_m=self.prior.link_max_distance_m,
                )
        except PhysicalStateError as exc:
            raise MapUpdateError(f"link geometry is not usable:{link.direction}:{link.remote_id}") from exc
        return diagnostic.snr_db

    def _wind_arrays(self, belief: BeliefState):
        count = len(self.prior.cells)
        if len(belief.wind) != count:
            raise MapUpdateError("wind posterior does not match the prior grid")
        east_mean = np.array([item.estimate.mean[0] for item in belief.wind], dtype=float)
        north_mean = np.array([item.estimate.mean[1] for item in belief.wind], dtype=float)
        east_covariance = _square(belief.wind_covariance_east, count)
        north_covariance = _square(belief.wind_covariance_north, count)
        steps = tuple(item.estimate.observed_at_step for item in belief.wind)
        times = tuple(item.estimate.observed_at_time_s for item in belief.wind)
        sources = tuple(item.estimate.source for item in belief.wind)
        return east_mean, north_mean, east_covariance, north_covariance, steps, times, sources

    def _pack(
        self,
        *,
        step: int,
        time_s: float | None,
        east_mean: np.ndarray,
        east_covariance: np.ndarray,
        north_mean: np.ndarray,
        north_covariance: np.ndarray,
        observed_step: tuple[int | None, ...],
        observed_time: tuple[float | None, ...],
        wind_source: tuple[ObservationSource, ...],
        buoys: tuple[BuoyBelief, ...],
        fields: tuple[LinkFieldBelief, ...],
        seen: tuple[str, ...],
        fingerprints: tuple[str, ...],
        notes: tuple[str, ...],
    ) -> BeliefState:
        wind = tuple(
            WindCellBelief(
                cell=cell,
                estimate=LayerEstimate(
                    mean=(float(east_mean[idx]), float(north_mean[idx])),
                    covariance=(
                        float(east_covariance[idx, idx]),
                        0.0,
                        0.0,
                        float(north_covariance[idx, idx]),
                    ),
                    observed_at_step=observed_step[idx],
                    observed_at_time_s=observed_time[idx],
                    source=wind_source[idx],
                ),
            )
            for idx, cell in enumerate(self.prior.cells)
        )
        return BeliefState(
            step=step,
            wind=wind,
            buoys=buoys,
            links=_link_marginals(fields),
            seen_observation_ids=seen,
            time_s=time_s,
            wind_covariance_east=_flat(east_covariance),
            wind_covariance_north=_flat(north_covariance),
            link_fields=fields,
            observation_fingerprints=fingerprints,
            fusion_notes=notes,
        )

    def _repack_buoys(self, belief: BeliefState, buoys: tuple[BuoyBelief, ...]) -> BeliefState:
        east_mean, north_mean, east_covariance, north_covariance, steps, times, sources = (
            self._wind_arrays(belief)
        )
        return self._pack(
            step=belief.step,
            time_s=belief.time_s,
            east_mean=east_mean,
            east_covariance=east_covariance,
            north_mean=north_mean,
            north_covariance=north_covariance,
            observed_step=steps,
            observed_time=times,
            wind_source=sources,
            buoys=buoys,
            fields=belief.link_fields,
            seen=belief.seen_observation_ids,
            fingerprints=belief.observation_fingerprints,
            notes=belief.fusion_notes,
        )

    def _repack_fields(
        self, belief: BeliefState, fields: tuple[LinkFieldBelief, ...]
    ) -> BeliefState:
        east_mean, north_mean, east_covariance, north_covariance, steps, times, sources = (
            self._wind_arrays(belief)
        )
        return self._pack(
            step=belief.step,
            time_s=belief.time_s,
            east_mean=east_mean,
            east_covariance=east_covariance,
            north_mean=north_mean,
            north_covariance=north_covariance,
            observed_step=steps,
            observed_time=times,
            wind_source=sources,
            buoys=belief.buoys,
            fields=fields,
            seen=belief.seen_observation_ids,
            fingerprints=belief.observation_fingerprints,
            notes=belief.fusion_notes,
        )

    def _require_clock(self, belief: BeliefState) -> None:
        if belief.time_s is None or len(belief.link_fields) != len(self.prior.links):
            raise MapUpdateError("belief was not initialized from this prior")


def align_buoy_from_public_radars(
    prior: MapPrior,
    buoy_id: str,
    radars: Sequence[Observation],
    *,
    target_time_s: float,
) -> tuple[tuple[float, float, float], tuple[str, ...]]:
    """Fuse only on-board available public radar observations to compute beam aim XYZ."""

    mapper = SpatiotemporalBeliefMap(prior)
    belief = mapper.initial_belief()
    target_subject = format_buoy_subject(buoy_id)
    matching = tuple(
        sorted(
            (
                obs
                for obs in radars
                if obs.layer is MapLayerKind.BUOY_POSITION
                and obs.source is ObservationSource.RADAR
                and obs.status is ObservationStatus.VALID_READING
                and obs.subject_id == target_subject
                and obs.time_s is not None
                and obs.time_s <= target_time_s + 1e-12
            ),
            key=lambda item: (float(item.time_s or 0.0), item.observation_id),
        )
    )
    if matching:
        belief = mapper.update(belief, ObservationBatch(matching))
    aim_xyz = mapper.predict_buoy_aim_xyz(belief, buoy_id=buoy_id, target_time_s=target_time_s)
    return aim_xyz, tuple(obs.observation_id for obs in matching)


def _parse_cell(subject: str) -> GridCoord:
    parts = subject.split(":")
    if len(parts) != 3 or parts[0] != "cell":
        raise MapUpdateError(f"unknown_subject:{subject}")
    try:
        return GridCoord(int(parts[1]), int(parts[2]))
    except ValueError as exc:
        raise MapUpdateError(f"unknown_subject:{subject}") from exc


def _estimate_arrays(estimate: LayerEstimate, width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.array(estimate.mean, dtype=float), _square(estimate.covariance, width)


def _square(values: tuple[float, ...], width: int) -> np.ndarray:
    matrix = np.array(values, dtype=float)
    if matrix.size != width * width:
        raise MapUpdateError("posterior covariance has the wrong shape")
    return matrix.reshape((width, width))


def _flat(matrix: np.ndarray) -> tuple[float, ...]:
    return tuple(float(item) for item in np.asarray(matrix, dtype=float).reshape(-1))


def _buoy_record(
    spec: BuoyPrior,
    mean: np.ndarray,
    covariance: np.ndarray,
    observed_step: int | None,
    observed_time: float | None,
    source: ObservationSource,
) -> BuoyBelief:
    return BuoyBelief(
        buoy_id=spec.buoy_id,
        anchor=spec.anchor,
        position=LayerEstimate(
            mean=(float(mean[0]), float(mean[1])),
            covariance=_flat(covariance),
            observed_at_step=observed_step,
            observed_at_time_s=observed_time,
            source=source,
        ),
    )


def _field_record(
    direction: str,
    remote_id: str,
    cells: tuple[GridCoord, ...],
    mean: np.ndarray,
    covariance: np.ndarray,
    observed_step: tuple[int | None, ...],
    observed_time: tuple[float | None, ...],
    source: tuple[ObservationSource, ...],
) -> LinkFieldBelief:
    return LinkFieldBelief(
        direction=direction,
        remote_id=remote_id,
        cells=cells,
        mean_db=tuple(float(item) for item in mean),
        covariance=_flat(covariance),
        observed_at_step=observed_step,
        observed_at_time_s=observed_time,
        source=source,
    )


def _link_marginals(fields: tuple[LinkFieldBelief, ...]) -> tuple[LinkBelief, ...]:
    records: list[LinkBelief] = []
    for field in fields:
        width = len(field.cells)
        matrix = np.array(field.covariance, dtype=float).reshape((width, width))
        for idx, cell in enumerate(field.cells):
            records.append(
                LinkBelief(
                    endpoint=LinkEndpoint(field.remote_id, f"cell:{cell.row}:{cell.col}"),
                    estimate=LayerEstimate(
                        mean=(float(field.mean_db[idx]),),
                        covariance=(float(matrix[idx, idx]),),
                        observed_at_step=field.observed_at_step[idx],
                        observed_at_time_s=field.observed_at_time_s[idx],
                        source=field.source[idx],
                    ),
                    direction=field.direction,
                    cell=cell,
                )
            )
    return tuple(records)
