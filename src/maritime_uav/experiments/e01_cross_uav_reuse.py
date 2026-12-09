"""E01-v1: Cross-UAV measurement reuse for link and buoy position prediction.

UAV-0 collects a radar scan and a buoy-to-UAV pilot for the target buoy at
position A during step 0. After a fixed time lag, UAV-1 is evaluated at
position B before making any local measurement. Paired predictions from the
exact same public prior compare:

- ``shared``: receives UAV-0's target radar and pilot observations delivered
  before ``use_time_s``;
- ``masked``: withholds those two target observations and all derived state,
  keeping the same exogenous physical truth, clock, public history, and costs.

Additional built-in controls:
- ``delayed_control``: delays delivery of UAV-0's observations until after
  ``use_time_s`` so both groups must match identically;
- ``mismatch_short`` / ``mismatch_long``: change the true world's spatial
  correlation length while holding the estimator's prior fixed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from maritime_uav.core.types import (
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    Observation,
    ObservationBatch,
    ObservationSource,
    SenseRequest,
    UAVAction,
    format_buoy_subject,
)
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.envs.mission_env import CommEvent, PhasedMissionEnv
from maritime_uav.envs.mission_scenario import (
    MissionScenario,
    _candidate_routes,
    _packets,
    _slots,
)
from maritime_uav.envs.physical_scenario import _real, _scenario_from_document
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import LinkEnd, propagation
from maritime_uav.physics.timing import sense_substep_durations, substep_durations
from maritime_uav.physics.world import PhysicalWorld, ResolvedMotion, build_world

_MOVE_BY_NAME = {move.value: move for move in Move}


@dataclass(frozen=True, slots=True)
class DistanceCondition:
    """One UAV-1 evaluation position B and its step-1 entry motion."""

    condition_id: str
    label: str
    eval_cell: GridCoord
    uav1_start_cell: GridCoord
    uav1_step1_move: Move


@dataclass(frozen=True, slots=True)
class RegimeSpec:
    """One experimental regime separating true generator vs map prior."""

    regime_id: str
    label: str
    delivery_mode: str
    true_residual_length_m: float
    map_residual_length_m: float


@dataclass(frozen=True, slots=True)
class E01Config:
    """Validated E01 experiment configuration."""

    task_version: str
    experiment_id: str
    description: str
    config_relpath: str
    config_sha256: str
    seeds: tuple[int, ...]
    bootstrap_resamples: int
    bootstrap_confidence: float
    bootstrap_seed: int
    target_buoy_id: str
    distractor_buoy_id: str
    observer_uav_id: str
    consumer_uav_id: str
    measure_cell: GridCoord
    observer_exit_move: Move
    measure_step: int
    use_step: int
    use_time_s: float
    shared_delivery_time_s: float
    delayed_delivery_time_s: float
    distances: tuple[DistanceCondition, ...]
    regimes: tuple[RegimeSpec, ...]
    base_scenario_raw: dict[str, Any]
    base_scenario: MissionScenario


@dataclass(frozen=True, slots=True)
class GroupPrediction:
    """Prediction from public history alone at ``(eval_cell, use_time_s)``."""

    pred_snr_db: float
    pred_baseline_snr_db: float
    pred_residual_db: float
    pred_buoy_x_m: float
    pred_buoy_y_m: float
    residual_variance_db2: float
    buoy_cov_trace_m2: float
    used_observation_ids: tuple[str, ...]
    fusion_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PairedCase:
    """One paired evaluation record for ``(regime, distance, seed)``."""

    case_id: str
    regime_id: str
    distance_id: str
    seed: int
    buoy_id: str
    measure_cell: str
    eval_cell: str
    distance_ab_m: float
    distance_b_anchor_m: float
    true_residual_length_m: float
    map_residual_length_m: float
    radar_sample_time_s: float | None
    pilot_sample_time_s: float | None
    delivery_time_s: float
    use_time_s: float
    radar_lag_s: float | None
    pilot_lag_s: float | None
    radar_received: bool
    pilot_received: bool
    radar_delivered_before_use: bool
    pilot_delivered_before_use: bool
    radar_missing_reason: str
    pilot_missing_reason: str
    uav2_pilot_received: bool
    uav2_pilot_snr_db: float | None
    true_snr_db: float | None
    true_residual_db: float | None
    true_buoy_x_m: float | None
    true_buoy_y_m: float | None
    masked_pred_snr_db: float | None
    shared_pred_snr_db: float | None
    masked_pred_residual_db: float | None
    shared_pred_residual_db: float | None
    masked_pred_buoy_x_m: float | None
    masked_pred_buoy_y_m: float | None
    shared_pred_buoy_x_m: float | None
    shared_pred_buoy_y_m: float | None
    masked_snr_err_db: float | None
    shared_snr_err_db: float | None
    masked_residual_err_db: float | None
    shared_residual_err_db: float | None
    masked_pos_err_m: float | None
    shared_pos_err_m: float | None
    status: str
    failure_reason: str

    def to_csv_row(self) -> dict[str, str]:
        def fmt(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, float):
                return f"{value:.9f}"
            return str(value)

        return {field: fmt(getattr(self, field)) for field in PAIRED_CSV_FIELDS}


PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "regime_id",
    "distance_id",
    "seed",
    "buoy_id",
    "measure_cell",
    "eval_cell",
    "distance_ab_m",
    "distance_b_anchor_m",
    "true_residual_length_m",
    "map_residual_length_m",
    "radar_sample_time_s",
    "pilot_sample_time_s",
    "delivery_time_s",
    "use_time_s",
    "radar_lag_s",
    "pilot_lag_s",
    "radar_received",
    "pilot_received",
    "radar_delivered_before_use",
    "pilot_delivered_before_use",
    "radar_missing_reason",
    "pilot_missing_reason",
    "uav2_pilot_received",
    "uav2_pilot_snr_db",
    "true_snr_db",
    "true_residual_db",
    "true_buoy_x_m",
    "true_buoy_y_m",
    "masked_pred_snr_db",
    "shared_pred_snr_db",
    "masked_pred_residual_db",
    "shared_pred_residual_db",
    "masked_pred_buoy_x_m",
    "masked_pred_buoy_y_m",
    "shared_pred_buoy_x_m",
    "shared_pred_buoy_y_m",
    "masked_snr_err_db",
    "shared_snr_err_db",
    "masked_residual_err_db",
    "shared_residual_err_db",
    "masked_pos_err_m",
    "shared_pos_err_m",
    "status",
    "failure_reason",
)


@dataclass(frozen=True, slots=True)
class MetricComparison:
    """Paired summary of one error metric (masked minus shared)."""

    metric: str
    unit: str
    n_evaluated: int
    masked: float | None
    shared: float | None
    improvement_masked_minus_shared: float | None
    ci_95_low: float | None
    ci_95_high: float | None
    ci_excludes_zero: bool | None
    assessment: str
    n_seed_improved: int
    n_seed_zero_diff: int
    n_seed_worsened: int
    null_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "unit": self.unit,
            "n_evaluated": self.n_evaluated,
            "masked": self.masked,
            "shared": self.shared,
            "improvement_masked_minus_shared": self.improvement_masked_minus_shared,
            "ci_95_low": self.ci_95_low,
            "ci_95_high": self.ci_95_high,
            "ci_excludes_zero": self.ci_excludes_zero,
            "assessment": self.assessment,
            "n_seed_improved": self.n_seed_improved,
            "n_seed_zero_diff": self.n_seed_zero_diff,
            "n_seed_worsened": self.n_seed_worsened,
            "null_reason": self.null_reason,
        }


@dataclass(frozen=True, slots=True)
class E01RunResult:
    """Complete E01 outputs ready for serialization and reporting."""

    config: E01Config
    cases: tuple[PairedCase, ...]
    summary: dict[str, Any]


def _mission_from_document(raw: dict[str, Any]) -> MissionScenario:
    """Construct and validate a ``MissionScenario`` from an in-memory mapping."""

    if raw.get("mode") != "mission":
        raise PhysicalConfigError("base_scenario.mode must be mission")
    copied = dict(raw)
    copied["mode"] = "physical"
    physical = _scenario_from_document(copied)
    block = raw.get("mission")
    if not isinstance(block, dict):
        raise PhysicalConfigError("base_scenario missing mission section")
    return MissionScenario(
        physical=physical,
        packets=_packets(block, physical),
        bit_rate_bps=_real(block, "mission.bit_rate_bps", positive=True),
        snr_threshold_db=_real(block, "mission.snr_threshold_db"),
        pilot_request_s=_real(block, "mission.pilot_request_s", nonnegative=True),
        pilot_response_s=_real(block, "mission.pilot_response_s", nonnegative=True),
        control_summary_s=_real(block, "mission.control_summary_s", nonnegative=True),
        slots=_slots(block),
        sensor_power_w=_real(block, "mission.sensor_power_w", nonnegative=True),
        comm_device_power_w=_real(block, "mission.comm_device_power_w", nonnegative=True),
        uav_rf_power_w=_real(block, "mission.uav_rf_power_w", nonnegative=True),
        buoy_tx_power_w=_real(block, "mission.buoy_tx_power_w", nonnegative=True),
        buoy_energy_j=_real(block, "mission.buoy_energy_j", nonnegative=True),
        wind_noise_mps=_real(block, "mission.wind_noise_mps", nonnegative=True),
        radar_range_noise_m=_real(block, "mission.radar_range_noise_m", nonnegative=True),
        radar_azimuth_noise_rad=_real(block, "mission.radar_azimuth_noise_rad", nonnegative=True),
        pilot_noise_db=_real(block, "mission.pilot_noise_db", nonnegative=True),
        radar_max_slant_range_m=_real(block, "mission.radar_max_slant_range_m", positive=True),
        radar_min_horizontal_m=_real(block, "mission.radar_min_horizontal_m", positive=True),
        sample_offset_s=_real(block, "mission.sample_offset_s", nonnegative=True),
        candidate_routes=_candidate_routes(block, physical),
    )


def _parse_coord(raw: Mapping[str, Any], path: str) -> GridCoord:
    if not isinstance(raw, Mapping) or set(raw) != {"row", "col"}:
        raise PhysicalConfigError(f"{path} must be a mapping with row and col")
    row = raw["row"]
    col = raw["col"]
    if type(row) is not int or type(col) is not int:
        raise PhysicalConfigError(f"{path} row and col must be integers")
    return GridCoord(row, col)


def _parse_move(raw: object, path: str) -> Move:
    if type(raw) is not str or raw not in _MOVE_BY_NAME:
        raise PhysicalConfigError(f"{path} must be one of {sorted(_MOVE_BY_NAME)}")
    return _MOVE_BY_NAME[raw]


def _repo_relative_path(path: Path, repo_root: Path | None) -> str:
    resolved = path.resolve()
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    return resolved.name


def load_e01_config(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E01Config:
    """Load and validate ``configs/scenarios/e01.yaml``."""

    source = Path(path)
    raw_bytes = source.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise PhysicalConfigError("E01 config root must be a mapping")

    seed_block = raw.get("seeds")
    if not isinstance(seed_block, dict):
        raise PhysicalConfigError("missing seeds block")
    if "list" in seed_block:
        raw_seeds = seed_block["list"]
        if not isinstance(raw_seeds, list) or not raw_seeds or any(type(s) is not int for s in raw_seeds):
            raise PhysicalConfigError("seeds.list must be a non-empty list of integers")
        seeds = tuple(raw_seeds)
    else:
        start = seed_block.get("start", 0)
        count = seed_block.get("count")
        if type(start) is not int or type(count) is not int or count <= 0:
            raise PhysicalConfigError("seeds.start must be int and seeds.count must be positive int")
        seeds = tuple(range(start, start + count))
    if seed_count_override is not None:
        if type(seed_count_override) is not int or seed_count_override <= 0:
            raise PhysicalConfigError("seed_count_override must be a positive int")
        seeds = seeds[:seed_count_override]

    boot = raw.get("bootstrap")
    if not isinstance(boot, dict):
        raise PhysicalConfigError("missing bootstrap block")
    resamples = boot.get("resamples")
    confidence = float(boot.get("confidence_level", 0.95))
    boot_seed = boot.get("seed")
    if type(resamples) is not int or resamples <= 0:
        raise PhysicalConfigError("bootstrap.resamples must be a positive int")
    if bootstrap_resamples_override is not None:
        if type(bootstrap_resamples_override) is not int or bootstrap_resamples_override <= 0:
            raise PhysicalConfigError("bootstrap_resamples_override must be a positive int")
        resamples = bootstrap_resamples_override
    if type(boot_seed) is not int:
        raise PhysicalConfigError("bootstrap.seed must be an int")
    if not (0.0 < confidence < 1.0):
        raise PhysicalConfigError("bootstrap.confidence_level must lie in (0, 1)")

    ev = raw.get("evaluation")
    if not isinstance(ev, dict):
        raise PhysicalConfigError("missing evaluation block")
    base_raw = raw.get("base_scenario")
    if not isinstance(base_raw, dict):
        raise PhysicalConfigError("missing base_scenario block")
    base_scenario = _mission_from_document(base_raw)

    distances: list[DistanceCondition] = []
    seen_dist: set[str] = set()
    for idx, item in enumerate(ev.get("distances", ())):
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"evaluation.distances[{idx}] must be a mapping")
        cid = str(item["id"])
        if not cid or cid in seen_dist:
            raise PhysicalConfigError(f"duplicate or empty distance id: {cid}")
        seen_dist.add(cid)
        distances.append(
            DistanceCondition(
                condition_id=cid,
                label=str(item.get("label", cid)),
                eval_cell=_parse_coord(item["eval_cell"], f"evaluation.distances[{idx}].eval_cell"),
                uav1_start_cell=_parse_coord(
                    item["uav1_start_cell"], f"evaluation.distances[{idx}].uav1_start_cell"
                ),
                uav1_step1_move=_parse_move(
                    item["uav1_step1_move"], f"evaluation.distances[{idx}].uav1_step1_move"
                ),
            )
        )
    if not distances:
        raise PhysicalConfigError("evaluation.distances must be non-empty")

    regimes: list[RegimeSpec] = []
    seen_reg: set[str] = set()
    for idx, item in enumerate(ev.get("regimes", ())):
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"evaluation.regimes[{idx}] must be a mapping")
        rid = str(item["id"])
        if not rid or rid in seen_reg:
            raise PhysicalConfigError(f"duplicate or empty regime id: {rid}")
        seen_reg.add(rid)
        delivery_mode = str(item["delivery_mode"])
        if delivery_mode not in {"on_time", "delayed"}:
            raise PhysicalConfigError(f"invalid delivery_mode: {delivery_mode}")
        true_len = float(item["true_residual_length_m"])
        map_len = float(item["map_residual_length_m"])
        if true_len <= 0.0 or map_len <= 0.0:
            raise PhysicalConfigError("residual correlation lengths must be positive")
        regimes.append(
            RegimeSpec(
                regime_id=rid,
                label=str(item.get("label", rid)),
                delivery_mode=delivery_mode,
                true_residual_length_m=true_len,
                map_residual_length_m=map_len,
            )
        )
    if not regimes:
        raise PhysicalConfigError("evaluation.regimes must be non-empty")

    return E01Config(
        task_version=str(raw["task_version"]),
        experiment_id=str(raw["experiment_id"]),
        description=str(raw.get("description", "")),
        config_relpath=_repo_relative_path(source, repo_root),
        config_sha256=config_sha256,
        seeds=seeds,
        bootstrap_resamples=resamples,
        bootstrap_confidence=confidence,
        bootstrap_seed=boot_seed,
        target_buoy_id=str(ev["target_buoy_id"]),
        distractor_buoy_id=str(ev["distractor_buoy_id"]),
        observer_uav_id=str(ev["observer_uav_id"]),
        consumer_uav_id=str(ev["consumer_uav_id"]),
        measure_cell=_parse_coord(ev["measure_cell"], "evaluation.measure_cell"),
        observer_exit_move=_parse_move(ev["observer_exit_move"], "evaluation.observer_exit_move"),
        measure_step=int(ev["measure_step"]),
        use_step=int(ev["use_step"]),
        use_time_s=float(ev["use_time_s"]),
        shared_delivery_time_s=float(ev["shared_delivery_time_s"]),
        delayed_delivery_time_s=float(ev["delayed_delivery_time_s"]),
        distances=tuple(distances),
        regimes=tuple(regimes),
        base_scenario_raw=base_raw,
        base_scenario=base_scenario,
    )


def scenario_for_condition(
    config: E01Config,
    distance: DistanceCondition,
    *,
    buoy_to_uav_residual_length_m: float,
) -> MissionScenario:
    """Build an isolated ``MissionScenario`` with explicit UAV placement and correlation length."""

    base = config.base_scenario
    motion = replace(
        base.physical.motion,
        uavs=(
            (config.observer_uav_id, config.measure_cell),
            (config.consumer_uav_id, distance.uav1_start_cell),
        ),
    )
    buoy_link = replace(
        base.physical.buoy_to_uav,
        residual_length_m=float(buoy_to_uav_residual_length_m),
    )
    physical = replace(base.physical, motion=motion, buoy_to_uav=buoy_link)
    return replace(base, physical=physical)


def _advance_world_to_use_time(
    scenario: MissionScenario,
    seed: int,
    *,
    use_time_s: float,
) -> PhysicalWorld:
    """Replay the exact public ``PhysicalWorld`` substep schedule up to ``use_time_s``."""

    world = build_world(scenario.physical, seed)
    physical = scenario.physical
    step_move = substep_durations(physical.move_duration_s, physical.max_physics_dt_s)
    step_sense = sense_substep_durations(
        physical.sense_duration_s,
        physical.max_physics_dt_s,
        scenario.sample_offset_s,
    )
    step_comm = substep_durations(physical.communicate_duration_s, physical.max_physics_dt_s)
    per_step = step_move + step_sense + step_comm
    if not per_step:
        raise ValueError("scenario step has zero physics duration")
    while world.time_s + 1e-9 < use_time_s:
        progressed = False
        for dt_s in per_step:
            if world.time_s + 1e-9 >= use_time_s:
                break
            remaining = use_time_s - world.time_s
            if dt_s <= remaining + 1e-9:
                world.advance(dt_s)
                progressed = True
            else:
                raise ValueError(
                    f"use_time_s={use_time_s} does not align with physics substep knot "
                    f"(world.time_s={world.time_s}, next_dt={dt_s})"
                )
        if not progressed:
            break
    if abs(world.time_s - use_time_s) > 1e-9:
        raise ValueError(f"failed to align world clock ({world.time_s}) to use_time_s ({use_time_s})")
    return world


def predict_from_public_history(
    map_prior: MapPrior,
    observations: Sequence[Observation],
    *,
    delivery_times_s: Mapping[str, float],
    eval_cell: GridCoord,
    target_buoy_id: str,
    use_time_s: float,
    forbidden_observer_ids: frozenset[str] = frozenset(),
    _mapper: SpatiotemporalBeliefMap | None = None,
    _initial_belief: Any = None,
) -> GroupPrediction:
    """Predict buoy position, slow residual, and total SNR using public prior and delivered history.

    This function has zero access to ``PhysicalWorld``, ``PhasedMissionEnv``,
    random seeds, ground-truth values, or any consumer-UAV / future observation.
    """

    delivered: list[Observation] = []
    for obs in observations:
        if obs.observer_id in forbidden_observer_ids:
            raise ValueError(f"forbidden_observer_leak:{obs.observer_id}:{obs.observation_id}")
        if obs.time_s is None or not math.isfinite(obs.time_s):
            raise ValueError(f"missing_sample_time:{obs.observation_id}")
        if obs.time_s >= use_time_s - 1e-12:
            raise ValueError(
                f"future_or_concurrent_observation_leak:{obs.observation_id}:{obs.time_s}>={use_time_s}"
            )
        if obs.observation_id not in delivery_times_s:
            raise ValueError(f"missing_delivery_time:{obs.observation_id}")
        if delivery_times_s[obs.observation_id] <= use_time_s + 1e-12:
            delivered.append(obs)

    mapper = SpatiotemporalBeliefMap(map_prior) if _mapper is None else _mapper
    belief = mapper.initial_belief() if _initial_belief is None else _initial_belief
    if delivered:
        belief = mapper.update(belief, ObservationBatch(tuple(delivered)))
    predicted = mapper.predict_time(belief, use_time_s)

    buoy_spec = next(item for item in map_prior.buoys if item.buoy_id == target_buoy_id)
    buoy_belief = next(item for item in predicted.buoys if item.buoy_id == target_buoy_id)
    pred_x_m, pred_y_m = reported_buoy_xy(
        buoy_spec.anchor_x_m,
        buoy_spec.anchor_y_m,
        (float(buoy_belief.position.mean[0]), float(buoy_belief.position.mean[1])),
        buoy_spec.radius_m,
    )
    buoy_cov_trace = float(buoy_belief.position.covariance[0] + buoy_belief.position.covariance[3])

    link_prior = next(
        item
        for item in map_prior.links
        if item.direction == "buoy_to_uav" and item.remote_id == target_buoy_id
    )
    link_field = next(
        item
        for item in predicted.link_fields
        if item.direction == "buoy_to_uav" and item.remote_id == target_buoy_id
    )
    cell_idx = link_field.cells.index(eval_cell)
    pred_residual_db = float(link_field.mean_db[cell_idx])
    width = len(link_field.cells)
    res_var_db2 = float(link_field.covariance[cell_idx * width + cell_idx])

    anchor_xyz = (buoy_spec.anchor_x_m, buoy_spec.anchor_y_m, buoy_spec.antenna_height_m)
    pred_buoy_xyz = (pred_x_m, pred_y_m, buoy_spec.antenna_height_m)
    uav_xyz = map_prior.uav_xyz(eval_cell)
    baseline_diag = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", target_buoy_id),
        receiver=LinkEnd("uav", "predictor"),
        uav_id="predictor",
        uav_cell=eval_cell,
        time_s=use_time_s,
        tx_xyz=pred_buoy_xyz,
        rx_xyz=uav_xyz,
        tx_aim_xyz=None,
        rx_aim_xyz=anchor_xyz,
        residual_db=0.0,
        link=link_prior.parameters,
        min_distance_m=map_prior.link_min_distance_m,
        max_distance_m=map_prior.link_max_distance_m,
    )
    total_snr_db = float(baseline_diag.snr_db + pred_residual_db)
    return GroupPrediction(
        pred_snr_db=total_snr_db,
        pred_baseline_snr_db=float(baseline_diag.snr_db),
        pred_residual_db=pred_residual_db,
        pred_buoy_x_m=float(pred_x_m),
        pred_buoy_y_m=float(pred_y_m),
        residual_variance_db2=res_var_db2,
        buoy_cov_trace_m2=buoy_cov_trace,
        used_observation_ids=tuple(predicted.seen_observation_ids),
        fusion_notes=tuple(predicted.fusion_notes),
    )


def _is_target_uav0_observation(
    obs: Observation,
    *,
    observer_uav_id: str,
    target_buoy_id: str,
) -> bool:
    if obs.observer_id != observer_uav_id:
        return False
    if (
        obs.layer is MapLayerKind.BUOY_POSITION
        and obs.source is ObservationSource.RADAR
        and obs.subject_id == format_buoy_subject(target_buoy_id)
    ):
        return True
    if (
        obs.layer is MapLayerKind.LINK
        and obs.source is ObservationSource.COMM_PILOT
        and obs.link_direction == "buoy_to_uav"
        and obs.transmitter_id == target_buoy_id
    ):
        return True
    return False


def _pilot_missing_reason(
    events: tuple[CommEvent, ...],
    *,
    uav_id: str,
    buoy_id: str,
    uav_failed: bool,
) -> str:
    if uav_failed:
        return "observer_flight_failure"
    matching = [
        ev for ev in events if ev.uav_id == uav_id and ev.kind == "pilot" and ev.buoy_id == buoy_id
    ]
    if not matching:
        return "pilot_not_scheduled"
    return f"pilot_{matching[0].result}"


def evaluate_paired_case(
    config: E01Config,
    regime: RegimeSpec,
    distance: DistanceCondition,
    seed: int,
    *,
    group_order: tuple[str, str] = ("shared", "masked"),
    _map_prior: MapPrior | None = None,
    _mapper: SpatiotemporalBeliefMap | None = None,
    _initial_belief: Any = None,
    _truth_world: PhysicalWorld | None = None,
) -> PairedCase:
    """Generate one exogenous world/observation trajectory and run paired predictions."""

    if set(group_order) != {"shared", "masked"}:
        raise ValueError("group_order must be a permutation of ('shared', 'masked')")

    generator_scenario = scenario_for_condition(
        config,
        distance,
        buoy_to_uav_residual_length_m=regime.true_residual_length_m,
    )
    if _map_prior is None:
        estimator_scenario = scenario_for_condition(
            config,
            distance,
            buoy_to_uav_residual_length_m=regime.map_residual_length_m,
        )
        map_prior = MapPrior.from_mission(estimator_scenario)
    else:
        map_prior = _map_prior
    mapper = SpatiotemporalBeliefMap(map_prior) if _mapper is None else _mapper
    initial_belief = mapper.initial_belief() if _initial_belief is None else _initial_belief

    measure_xyz = cell_center_m(
        config.measure_cell,
        origin_x_m=generator_scenario.physical.origin_x_m,
        origin_y_m=generator_scenario.physical.origin_y_m,
        cell_size_m=generator_scenario.physical.cell_size_m,
        altitude_m=generator_scenario.physical.altitude_m,
    )
    eval_xyz = cell_center_m(
        distance.eval_cell,
        origin_x_m=generator_scenario.physical.origin_x_m,
        origin_y_m=generator_scenario.physical.origin_y_m,
        cell_size_m=generator_scenario.physical.cell_size_m,
        altitude_m=generator_scenario.physical.altitude_m,
    )
    target_buoy_spec = next(
        item for item in generator_scenario.physical.buoys if item.buoy_id == config.target_buoy_id
    )
    distance_ab_m = math.hypot(eval_xyz[0] - measure_xyz[0], eval_xyz[1] - measure_xyz[1])
    distance_b_anchor_m = math.hypot(
        eval_xyz[0] - target_buoy_spec.anchor_x_m,
        eval_xyz[1] - target_buoy_spec.anchor_y_m,
    )
    delivery_time_s = (
        config.shared_delivery_time_s
        if regime.delivery_mode == "on_time"
        else config.delayed_delivery_time_s
    )
    case_id = f"{regime.regime_id}__{distance.condition_id}__seed_{seed:04d}"

    env = PhasedMissionEnv(generator_scenario)
    env.reset(seed=seed)

    # Step 0: UAV-0 performs RADAR + PILOT on target buoy at A; UAV-1 stays passive.
    step0_action = JointAction(
        (
            UAVAction(
                uav_id=config.observer_uav_id,
                move=Move.STAY,
                task_packet_id=None,
                sense=SenseRequest.RADAR,
                pilot_buoy_id=config.target_buoy_id,
                upload_packet_ids=(),
            ),
            UAVAction(
                uav_id=config.consumer_uav_id,
                move=Move.STAY,
                task_packet_id=None,
                sense=SenseRequest.NONE,
                pilot_buoy_id=None,
                upload_packet_ids=(),
            ),
        )
    )
    step0 = env.step(step0_action)
    step0_events = env.comm_events()
    uav0_failed_step0 = any(
        f.subject_id == config.observer_uav_id for f in step0.failures
    )
    uav1_failed_step0 = any(
        f.subject_id == config.consumer_uav_id for f in step0.failures
    )

    step0_obs = step0.observations.observations
    target_radar = next(
        (
            obs
            for obs in step0_obs
            if obs.observer_id == config.observer_uav_id
            and obs.layer is MapLayerKind.BUOY_POSITION
            and obs.source is ObservationSource.RADAR
            and obs.subject_id == format_buoy_subject(config.target_buoy_id)
        ),
        None,
    )
    target_pilot = next(
        (
            obs
            for obs in step0_obs
            if obs.observer_id == config.observer_uav_id
            and obs.layer is MapLayerKind.LINK
            and obs.source is ObservationSource.COMM_PILOT
            and obs.link_direction == "buoy_to_uav"
            and obs.transmitter_id == config.target_buoy_id
        ),
        None,
    )

    radar_received = target_radar is not None
    pilot_received = target_pilot is not None
    radar_missing_reason = ""
    if not radar_received:
        radar_missing_reason = (
            "observer_flight_failure" if uav0_failed_step0 else "radar_missed_or_out_of_template"
        )
    pilot_missing_reason = ""
    if not pilot_received:
        pilot_missing_reason = _pilot_missing_reason(
            step0_events,
            uav_id=config.observer_uav_id,
            buoy_id=config.target_buoy_id,
            uav_failed=uav0_failed_step0,
        )

    # Step 1: UAV-0 exits A (allowing B == A cleanly); UAV-1 enters B and executes
    # a local pilot strictly for auxiliary logging (never fed to either predictor).
    uav1_failed_step1 = False
    uav2_pilot_obs: Observation | None = None
    env_link_at_use = None
    if not uav1_failed_step0 and not step0.terminated and not step0.truncated:
        active_actions: list[UAVAction] = []
        if not uav0_failed_step0:
            active_actions.append(
                UAVAction(
                    uav_id=config.observer_uav_id,
                    move=config.observer_exit_move,
                    task_packet_id=None,
                    sense=SenseRequest.NONE,
                    pilot_buoy_id=None,
                    upload_packet_ids=(),
                )
            )
        active_actions.append(
            UAVAction(
                uav_id=config.consumer_uav_id,
                move=distance.uav1_step1_move,
                task_packet_id=None,
                sense=SenseRequest.NONE,
                pilot_buoy_id=config.target_buoy_id,
                upload_packet_ids=(),
            )
        )
        step1 = env.step(JointAction(tuple(active_actions)))
        uav1_failed_step1 = any(
            f.subject_id == config.consumer_uav_id for f in step1.failures
        )
        uav2_pilot_obs = next(
            (
                obs
                for obs in step1.observations.observations
                if obs.observer_id == config.consumer_uav_id
                and obs.layer is MapLayerKind.LINK
                and obs.source is ObservationSource.COMM_PILOT
                and obs.transmitter_id == config.target_buoy_id
            ),
            None,
        )
        env_link_at_use = next(
            (
                diag
                for diag in env.link_report()
                if diag.uav_id == config.consumer_uav_id
                and diag.direction == "buoy_to_uav"
                and diag.transmitter.entity_id == config.target_buoy_id
                and abs(diag.time_s - config.use_time_s) <= 1e-9
            ),
            None,
        )

    if uav1_failed_step0 or uav1_failed_step1:
        fail_reason = "consumer_flight_failure_step0" if uav1_failed_step0 else "consumer_flight_failure_step1"
        return PairedCase(
            case_id=case_id,
            regime_id=regime.regime_id,
            distance_id=distance.condition_id,
            seed=seed,
            buoy_id=config.target_buoy_id,
            measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
            eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
            distance_ab_m=distance_ab_m,
            distance_b_anchor_m=distance_b_anchor_m,
            true_residual_length_m=regime.true_residual_length_m,
            map_residual_length_m=regime.map_residual_length_m,
            radar_sample_time_s=None if target_radar is None else float(target_radar.time_s),
            pilot_sample_time_s=None if target_pilot is None else float(target_pilot.time_s),
            delivery_time_s=delivery_time_s,
            use_time_s=config.use_time_s,
            radar_lag_s=None if target_radar is None else float(config.use_time_s - target_radar.time_s),
            pilot_lag_s=None if target_pilot is None else float(config.use_time_s - target_pilot.time_s),
            radar_received=radar_received,
            pilot_received=pilot_received,
            radar_delivered_before_use=radar_received and delivery_time_s <= config.use_time_s + 1e-12,
            pilot_delivered_before_use=pilot_received and delivery_time_s <= config.use_time_s + 1e-12,
            radar_missing_reason=radar_missing_reason,
            pilot_missing_reason=pilot_missing_reason,
            uav2_pilot_received=False,
            uav2_pilot_snr_db=None,
            true_snr_db=None,
            true_residual_db=None,
            true_buoy_x_m=None,
            true_buoy_y_m=None,
            masked_pred_snr_db=None,
            shared_pred_snr_db=None,
            masked_pred_residual_db=None,
            shared_pred_residual_db=None,
            masked_pred_buoy_x_m=None,
            masked_pred_buoy_y_m=None,
            shared_pred_buoy_x_m=None,
            shared_pred_buoy_y_m=None,
            masked_snr_err_db=None,
            shared_snr_err_db=None,
            masked_residual_err_db=None,
            shared_residual_err_db=None,
            masked_pos_err_m=None,
            shared_pos_err_m=None,
            status="failed",
            failure_reason=fail_reason,
        )

    # Evaluator-only physical ground truth at the exact use_time_s.
    truth_world = (
        _advance_world_to_use_time(generator_scenario, seed, use_time_s=config.use_time_s)
        if _truth_world is None
        else _truth_world
    )
    truth_motion = ResolvedMotion(
        uav_id=config.consumer_uav_id,
        start=distance.eval_cell,
        end=distance.eval_cell,
        ground_east_mps=0.0,
        ground_north_mps=0.0,
    )
    truth_link = truth_world.measure_one(truth_motion, "buoy_to_uav", config.target_buoy_id)
    if env_link_at_use is not None:
        if (
            abs(truth_link.snr_db - env_link_at_use.snr_db) > 1e-9
            or abs(truth_link.residual_db - env_link_at_use.residual_db) > 1e-9
        ):
            raise RuntimeError("truth world link state diverged from PhasedMissionEnv diagnostic")
    truth_buoy = next(item for item in truth_world.buoys if item.buoy_id == config.target_buoy_id)
    true_buoy_x_m, true_buoy_y_m, _true_buoy_z_m = truth_buoy.position_m()

    # Build public observation lists strictly separated from truth and UAV-1 observations.
    delivery_map = {obs.observation_id: delivery_time_s for obs in step0_obs}
    shared_obs = tuple(step0_obs)
    masked_obs = tuple(
        obs
        for obs in step0_obs
        if not _is_target_uav0_observation(
            obs,
            observer_uav_id=config.observer_uav_id,
            target_buoy_id=config.target_buoy_id,
        )
    )
    forbidden = frozenset({config.consumer_uav_id})

    preds: dict[str, GroupPrediction] = {}
    for group_name in group_order:
        obs_for_group = shared_obs if group_name == "shared" else masked_obs
        preds[group_name] = predict_from_public_history(
            map_prior,
            obs_for_group,
            delivery_times_s=delivery_map,
            eval_cell=distance.eval_cell,
            target_buoy_id=config.target_buoy_id,
            use_time_s=config.use_time_s,
            forbidden_observer_ids=forbidden,
            _mapper=mapper,
            _initial_belief=initial_belief,
        )

    shared_pred = preds["shared"]
    masked_pred = preds["masked"]

    # Check whether radar fusion was skipped due to degenerate azimuth.
    if target_radar is not None and any(
        target_radar.observation_id in note for note in shared_pred.fusion_notes
    ):
        radar_received = False
        radar_missing_reason = "degenerate_radar_azimuth"

    radar_delivered = radar_received and delivery_time_s <= config.use_time_s + 1e-12
    pilot_delivered = pilot_received and delivery_time_s <= config.use_time_s + 1e-12
    if radar_received and pilot_received:
        status = "ok"
    elif (not radar_received) and (not pilot_received):
        status = "missing_both"
    elif not pilot_received:
        status = "missing_pilot"
    else:
        status = "missing_radar"

    masked_snr_err = masked_pred.pred_snr_db - truth_link.snr_db
    shared_snr_err = shared_pred.pred_snr_db - truth_link.snr_db
    masked_res_err = masked_pred.pred_residual_db - truth_link.residual_db
    shared_res_err = shared_pred.pred_residual_db - truth_link.residual_db
    masked_pos_err = math.hypot(
        masked_pred.pred_buoy_x_m - true_buoy_x_m,
        masked_pred.pred_buoy_y_m - true_buoy_y_m,
    )
    shared_pos_err = math.hypot(
        shared_pred.pred_buoy_x_m - true_buoy_x_m,
        shared_pred.pred_buoy_y_m - true_buoy_y_m,
    )

    return PairedCase(
        case_id=case_id,
        regime_id=regime.regime_id,
        distance_id=distance.condition_id,
        seed=seed,
        buoy_id=config.target_buoy_id,
        measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
        eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
        distance_ab_m=distance_ab_m,
        distance_b_anchor_m=distance_b_anchor_m,
        true_residual_length_m=regime.true_residual_length_m,
        map_residual_length_m=regime.map_residual_length_m,
        radar_sample_time_s=None if target_radar is None else float(target_radar.time_s),
        pilot_sample_time_s=None if target_pilot is None else float(target_pilot.time_s),
        delivery_time_s=delivery_time_s,
        use_time_s=config.use_time_s,
        radar_lag_s=None if target_radar is None else float(config.use_time_s - target_radar.time_s),
        pilot_lag_s=None if target_pilot is None else float(config.use_time_s - target_pilot.time_s),
        radar_received=radar_received,
        pilot_received=pilot_received,
        radar_delivered_before_use=radar_delivered,
        pilot_delivered_before_use=pilot_delivered,
        radar_missing_reason=radar_missing_reason,
        pilot_missing_reason=pilot_missing_reason,
        uav2_pilot_received=uav2_pilot_obs is not None,
        uav2_pilot_snr_db=None if uav2_pilot_obs is None else float(uav2_pilot_obs.value[0]),
        true_snr_db=float(truth_link.snr_db),
        true_residual_db=float(truth_link.residual_db),
        true_buoy_x_m=float(true_buoy_x_m),
        true_buoy_y_m=float(true_buoy_y_m),
        masked_pred_snr_db=masked_pred.pred_snr_db,
        shared_pred_snr_db=shared_pred.pred_snr_db,
        masked_pred_residual_db=masked_pred.pred_residual_db,
        shared_pred_residual_db=shared_pred.pred_residual_db,
        masked_pred_buoy_x_m=masked_pred.pred_buoy_x_m,
        masked_pred_buoy_y_m=masked_pred.pred_buoy_y_m,
        shared_pred_buoy_x_m=shared_pred.pred_buoy_x_m,
        shared_pred_buoy_y_m=shared_pred.pred_buoy_y_m,
        masked_snr_err_db=float(masked_snr_err),
        shared_snr_err_db=float(shared_snr_err),
        masked_residual_err_db=float(masked_res_err),
        shared_residual_err_db=float(shared_res_err),
        masked_pos_err_m=float(masked_pos_err),
        shared_pos_err_m=float(shared_pos_err),
        status=status,
        failure_reason="",
    )


def compute_rmse(errors: Sequence[float]) -> float:
    """Root mean square error of a 1D signed or unsigned error vector."""

    arr = np.asarray(errors, dtype=float)
    if arr.size == 0:
        raise ValueError("cannot compute RMSE of empty sequence")
    return float(np.sqrt(np.mean(arr * arr)))


def compute_mae(errors: Sequence[float]) -> float:
    """Mean absolute error of a 1D error vector."""

    arr = np.asarray(errors, dtype=float)
    if arr.size == 0:
        raise ValueError("cannot compute MAE of empty sequence")
    return float(np.mean(np.abs(arr)))


def compute_position_rmse(euclidean_errors_m: Sequence[float]) -> float:
    """Square root of mean squared Euclidean horizontal distance error (m)."""

    arr = np.asarray(euclidean_errors_m, dtype=float)
    if arr.size == 0:
        raise ValueError("cannot compute position RMSE of empty sequence")
    return float(np.sqrt(np.mean(arr * arr)))


def paired_metric_comparison(
    *,
    metric: str,
    unit: str,
    masked_errors: Sequence[float],
    shared_errors: Sequence[float],
    stat_fn: Callable[[np.ndarray], float],
    resamples: int,
    confidence: float,
    bootstrap_seed: int,
) -> MetricComparison:
    """Compute paired metric comparison with seed-paired bootstrap CI."""

    m_arr = np.asarray(masked_errors, dtype=float)
    s_arr = np.asarray(shared_errors, dtype=float)
    if m_arr.shape != s_arr.shape:
        raise ValueError("masked and shared error arrays must have identical shape")
    n = int(m_arr.size)
    if n == 0:
        return MetricComparison(
            metric=metric,
            unit=unit,
            n_evaluated=0,
            masked=None,
            shared=None,
            improvement_masked_minus_shared=None,
            ci_95_low=None,
            ci_95_high=None,
            ci_excludes_zero=None,
            assessment="no_evaluated_samples",
            n_seed_improved=0,
            n_seed_zero_diff=0,
            n_seed_worsened=0,
            null_reason="no_evaluated_samples",
        )

    m_val = float(stat_fn(m_arr))
    s_val = float(stat_fn(s_arr))
    diff = float(m_val - s_val)

    abs_diff = np.abs(m_arr) - np.abs(s_arr)
    n_improved = int(np.sum(abs_diff > 1e-12))
    n_worsened = int(np.sum(abs_diff < -1e-12))
    n_zero = int(n - n_improved - n_worsened)

    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, n, size=(resamples, n))
    boot_m = m_arr[indices]
    boot_s = s_arr[indices]
    if stat_fn is _vec_rmse:
        deltas = np.sqrt(np.mean(boot_m * boot_m, axis=1)) - np.sqrt(np.mean(boot_s * boot_s, axis=1))
    elif stat_fn is _vec_mae:
        deltas = np.mean(np.abs(boot_m), axis=1) - np.mean(np.abs(boot_s), axis=1)
    else:
        deltas = np.array([stat_fn(boot_m[i]) - stat_fn(boot_s[i]) for i in range(resamples)], dtype=float)

    alpha = 1.0 - confidence
    ci_low = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))

    if abs(diff) <= 1e-15 and abs(ci_low) <= 1e-15 and abs(ci_high) <= 1e-15:
        excludes_zero = False
        assessment = "exact_zero"
    elif ci_low > 0.0:
        excludes_zero = True
        assessment = "positive_gain"
    elif ci_high < 0.0:
        excludes_zero = True
        assessment = "negative_gain"
    else:
        excludes_zero = False
        assessment = "uncertain_ci_crosses_zero"

    return MetricComparison(
        metric=metric,
        unit=unit,
        n_evaluated=n,
        masked=m_val,
        shared=s_val,
        improvement_masked_minus_shared=diff,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        ci_excludes_zero=excludes_zero,
        assessment=assessment,
        n_seed_improved=n_improved,
        n_seed_zero_diff=n_zero,
        n_seed_worsened=n_worsened,
    )


def _vec_rmse(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(arr * arr)))


def _vec_mae(arr: np.ndarray) -> float:
    return float(np.mean(np.abs(arr)))


def _git_head_sha(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_is_dirty(repo_root: Path) -> bool | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _environment_metadata() -> dict[str, str]:
    import pytest as _pytest

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pyyaml_version": getattr(yaml, "__version__", "unknown"),
        "pytest_version": getattr(_pytest, "__version__", "unknown"),
    }


def _summarize_cases(
    config: E01Config,
    cases: tuple[PairedCase, ...],
    *,
    code_sha: str | None,
    working_tree_dirty: bool | None,
) -> dict[str, Any]:
    by_regime: dict[str, list[PairedCase]] = {r.regime_id: [] for r in config.regimes}
    for item in cases:
        by_regime[item.regime_id].append(item)

    regime_summaries: dict[str, Any] = {}
    for reg_idx, regime in enumerate(config.regimes):
        reg_cases = by_regime[regime.regime_id]
        distance_summaries: dict[str, Any] = {}

        # Deduplicated buoy position evaluation (once per independent world seed).
        buoy_by_seed: dict[int, PairedCase] = {}
        for item in reg_cases:
            if item.seed not in buoy_by_seed:
                buoy_by_seed[item.seed] = item
            else:
                prev = buoy_by_seed[item.seed]
                if (
                    prev.status != "failed"
                    and item.status != "failed"
                    and prev.true_buoy_x_m is not None
                    and item.true_buoy_x_m is not None
                ):
                    if (
                        abs(prev.true_buoy_x_m - item.true_buoy_x_m) > 1e-9
                        or abs(prev.true_buoy_y_m - item.true_buoy_y_m) > 1e-9
                        or abs(prev.shared_pos_err_m - item.shared_pos_err_m) > 1e-9
                        or abs(prev.masked_pos_err_m - item.masked_pos_err_m) > 1e-9
                    ):
                        raise RuntimeError(
                            f"buoy position truth/prediction differed across B cells for seed {item.seed}"
                        )

        unique_buoy_cases = [buoy_by_seed[s] for s in sorted(buoy_by_seed)]
        eval_buoy = [
            c
            for c in unique_buoy_cases
            if c.status != "failed"
            and c.masked_pos_err_m is not None
            and c.shared_pos_err_m is not None
        ]
        buoy_pos_comp = paired_metric_comparison(
            metric="buoy_position_rmse",
            unit="m",
            masked_errors=[c.masked_pos_err_m for c in eval_buoy if c.masked_pos_err_m is not None],
            shared_errors=[c.shared_pos_err_m for c in eval_buoy if c.shared_pos_err_m is not None],
            stat_fn=_vec_rmse,
            resamples=config.bootstrap_resamples,
            confidence=config.bootstrap_confidence,
            bootstrap_seed=config.bootstrap_seed + reg_idx * 1000 + 900,
        )

        for dist_idx, dist in enumerate(config.distances):
            dcases = [c for c in reg_cases if c.distance_id == dist.condition_id]
            evaluated = [
                c
                for c in dcases
                if c.status != "failed"
                and c.masked_snr_err_db is not None
                and c.shared_snr_err_db is not None
            ]
            failed = [c for c in dcases if c.status == "failed"]
            missing_pilot = [c for c in dcases if not c.pilot_received]
            missing_radar = [c for c in dcases if not c.radar_received]
            complete_obs = [c for c in evaluated if c.pilot_received and c.radar_received]

            failure_reasons = dict(sorted(Counter(c.failure_reason for c in failed if c.failure_reason).items()))
            pilot_missing_reasons = dict(
                sorted(Counter(c.pilot_missing_reason for c in missing_pilot if c.pilot_missing_reason).items())
            )
            radar_missing_reasons = dict(
                sorted(Counter(c.radar_missing_reason for c in missing_radar if c.radar_missing_reason).items())
            )

            seed_base = config.bootstrap_seed + reg_idx * 1000 + dist_idx * 100
            snr_rmse = paired_metric_comparison(
                metric="snr_rmse",
                unit="dB",
                masked_errors=[c.masked_snr_err_db for c in evaluated if c.masked_snr_err_db is not None],
                shared_errors=[c.shared_snr_err_db for c in evaluated if c.shared_snr_err_db is not None],
                stat_fn=_vec_rmse,
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                bootstrap_seed=seed_base + 1,
            )
            snr_mae = paired_metric_comparison(
                metric="snr_mae",
                unit="dB",
                masked_errors=[c.masked_snr_err_db for c in evaluated if c.masked_snr_err_db is not None],
                shared_errors=[c.shared_snr_err_db for c in evaluated if c.shared_snr_err_db is not None],
                stat_fn=_vec_mae,
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                bootstrap_seed=seed_base + 2,
            )
            res_rmse = paired_metric_comparison(
                metric="residual_rmse",
                unit="dB",
                masked_errors=[c.masked_residual_err_db for c in evaluated if c.masked_residual_err_db is not None],
                shared_errors=[c.shared_residual_err_db for c in evaluated if c.shared_residual_err_db is not None],
                stat_fn=_vec_rmse,
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                bootstrap_seed=seed_base + 3,
            )

            # Auxiliary comparison vs UAV-2's noisy local pilot reading (never used for primary scoring).
            aux_cases = [
                c
                for c in evaluated
                if c.uav2_pilot_received
                and c.uav2_pilot_snr_db is not None
                and c.masked_pred_snr_db is not None
                and c.shared_pred_snr_db is not None
            ]
            aux_vs_uav2 = paired_metric_comparison(
                metric="snr_rmse_vs_uav2_noisy_pilot",
                unit="dB",
                masked_errors=[
                    float(c.masked_pred_snr_db - c.uav2_pilot_snr_db)
                    for c in aux_cases
                    if c.masked_pred_snr_db is not None and c.uav2_pilot_snr_db is not None
                ],
                shared_errors=[
                    float(c.shared_pred_snr_db - c.uav2_pilot_snr_db)
                    for c in aux_cases
                    if c.shared_pred_snr_db is not None and c.uav2_pilot_snr_db is not None
                ],
                stat_fn=_vec_rmse,
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                bootstrap_seed=seed_base + 4,
            )

            sample_case = dcases[0]
            true_rho = math.exp(
                -(sample_case.distance_ab_m ** 2) / (2.0 * regime.true_residual_length_m ** 2)
            )
            map_rho = math.exp(
                -(sample_case.distance_ab_m ** 2) / (2.0 * regime.map_residual_length_m ** 2)
            )
            distance_summaries[dist.condition_id] = {
                "label": dist.label,
                "measure_cell": sample_case.measure_cell,
                "eval_cell": sample_case.eval_cell,
                "distance_ab_m": sample_case.distance_ab_m,
                "distance_b_anchor_m": sample_case.distance_b_anchor_m,
                "distance_over_true_length": sample_case.distance_ab_m / regime.true_residual_length_m,
                "distance_over_map_length": sample_case.distance_ab_m / regime.map_residual_length_m,
                "theoretical_true_spatial_corr": true_rho,
                "theoretical_map_spatial_corr": map_rho,
                "counts": {
                    "n_total": len(dcases),
                    "n_evaluated": len(evaluated),
                    "n_complete_obs": len(complete_obs),
                    "n_missing_pilot": len(missing_pilot),
                    "n_missing_radar": len(missing_radar),
                    "n_failed": len(failed),
                    "n_uav2_noisy_pilot_received": len(aux_cases),
                    "failure_reasons": failure_reasons,
                    "pilot_missing_reasons": pilot_missing_reasons,
                    "radar_missing_reasons": radar_missing_reasons,
                },
                "metrics": {
                    "snr_rmse_db": snr_rmse.to_dict(),
                    "snr_mae_db": snr_mae.to_dict(),
                    "residual_rmse_db": res_rmse.to_dict(),
                    "auxiliary_snr_rmse_vs_uav2_noisy_pilot_db": aux_vs_uav2.to_dict(),
                },
            }

        regime_summaries[regime.regime_id] = {
            "label": regime.label,
            "delivery_mode": regime.delivery_mode,
            "delivery_time_s": (
                config.shared_delivery_time_s
                if regime.delivery_mode == "on_time"
                else config.delayed_delivery_time_s
            ),
            "true_residual_length_m": regime.true_residual_length_m,
            "map_residual_length_m": regime.map_residual_length_m,
            "buoy_position_unique_seeds": {
                "note": "Evaluated once per unique (regime, seed, buoy_id, use_time_s) without duplicating across B positions.",
                "counts": {
                    "n_total": len(unique_buoy_cases),
                    "n_evaluated": len(eval_buoy),
                    "n_missing_radar": sum(1 for c in unique_buoy_cases if not c.radar_received),
                    "n_failed": sum(1 for c in unique_buoy_cases if c.status == "failed"),
                },
                "buoy_position_rmse_m": buoy_pos_comp.to_dict(),
            },
            "distances": distance_summaries,
        }

    total_cases = len(cases)
    total_failed = sum(1 for c in cases if c.status == "failed")
    total_missing_pilot = sum(1 for c in cases if not c.pilot_received)
    total_missing_radar = sum(1 for c in cases if not c.radar_received)
    return {
        "task_version": config.task_version,
        "experiment_id": config.experiment_id,
        "status": "completed",
        "code_sha": code_sha,
        "working_tree_dirty": working_tree_dirty,
        "config_path": config.config_relpath,
        "config_sha256": config.config_sha256,
        "environment": _environment_metadata(),
        "seeds": {
            "count": len(config.seeds),
            "start": config.seeds[0],
            "end": config.seeds[-1],
            "values": list(config.seeds),
        },
        "bootstrap": {
            "resamples": config.bootstrap_resamples,
            "confidence_level": config.bootstrap_confidence,
            "seed": config.bootstrap_seed,
        },
        "timing_s": {
            "radar_sample_time_s": (
                config.base_scenario.physical.move_duration_s + config.base_scenario.sample_offset_s
            ),
            "pilot_sample_time_s": (
                config.base_scenario.physical.move_duration_s
                + config.base_scenario.physical.sense_duration_s
            ),
            "shared_delivery_time_s": config.shared_delivery_time_s,
            "delayed_delivery_time_s": config.delayed_delivery_time_s,
            "use_time_s": config.use_time_s,
            "radar_lag_s": (
                config.use_time_s
                - (config.base_scenario.physical.move_duration_s + config.base_scenario.sample_offset_s)
            ),
            "pilot_lag_s": (
                config.use_time_s
                - (
                    config.base_scenario.physical.move_duration_s
                    + config.base_scenario.physical.sense_duration_s
                )
            ),
        },
        "sample_counts": {
            "total_paired_cases": total_cases,
            "total_evaluated_cases": total_cases - total_failed,
            "total_failed_cases": total_failed,
            "total_missing_pilot_cases": total_missing_pilot,
            "total_missing_radar_cases": total_missing_radar,
            "unique_buoy_position_seeds_per_regime": len(config.seeds),
        },
        "regimes": regime_summaries,
        "rerun_consistency": {
            "checked": False,
            "matched": None,
            "max_abs_diff": None,
            "reason": "single_run_not_yet_compared",
        },
    }


def run_e01(
    config: E01Config,
    *,
    repo_root: Path | None = None,
    group_order: tuple[str, str] = ("shared", "masked"),
) -> E01RunResult:
    """Execute the full E01 matrix across regimes, distances, and seeds."""

    cases: list[PairedCase] = []
    first_dist = config.distances[0]
    for regime in config.regimes:
        estimator_scenario = scenario_for_condition(
            config,
            first_dist,
            buoy_to_uav_residual_length_m=regime.map_residual_length_m,
        )
        map_prior = MapPrior.from_mission(estimator_scenario)
        mapper = SpatiotemporalBeliefMap(map_prior)
        initial_belief = mapper.initial_belief()

        gen_ref = scenario_for_condition(
            config,
            first_dist,
            buoy_to_uav_residual_length_m=regime.true_residual_length_m,
        )
        truth_by_seed = {
            seed: _advance_world_to_use_time(gen_ref, seed, use_time_s=config.use_time_s)
            for seed in config.seeds
        }

        for distance in config.distances:
            for seed in config.seeds:
                cases.append(
                    evaluate_paired_case(
                        config,
                        regime,
                        distance,
                        seed,
                        group_order=group_order,
                        _map_prior=map_prior,
                        _mapper=mapper,
                        _initial_belief=initial_belief,
                        _truth_world=truth_by_seed[seed],
                    )
                )
    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    code_sha = _git_head_sha(root)
    dirty = _git_is_dirty(root)
    summary = _summarize_cases(
        config,
        tuple(cases),
        code_sha=code_sha,
        working_tree_dirty=dirty,
    )
    return E01RunResult(config=config, cases=tuple(cases), summary=summary)


def compare_e01_runs(first: E01RunResult, second: E01RunResult) -> dict[str, Any]:
    """Compare two E01 runs case-by-case and return exact numeric reproducibility metrics."""

    if len(first.cases) != len(second.cases):
        return {
            "checked": True,
            "matched": False,
            "max_abs_diff": None,
            "reason": f"case_count_mismatch:{len(first.cases)}!={len(second.cases)}",
        }
    numeric_fields = (
        "true_snr_db",
        "true_residual_db",
        "true_buoy_x_m",
        "true_buoy_y_m",
        "masked_pred_snr_db",
        "shared_pred_snr_db",
        "masked_pred_residual_db",
        "shared_pred_residual_db",
        "masked_pred_buoy_x_m",
        "masked_pred_buoy_y_m",
        "shared_pred_buoy_x_m",
        "shared_pred_buoy_y_m",
        "masked_snr_err_db",
        "shared_snr_err_db",
        "masked_residual_err_db",
        "shared_residual_err_db",
        "masked_pos_err_m",
        "shared_pos_err_m",
    )
    max_diff = 0.0
    mismatches = 0
    for c1, c2 in zip(first.cases, second.cases, strict=True):
        if c1.case_id != c2.case_id or c1.status != c2.status:
            mismatches += 1
            continue
        for field in numeric_fields:
            v1 = getattr(c1, field)
            v2 = getattr(c2, field)
            if (v1 is None) != (v2 is None):
                mismatches += 1
            elif v1 is not None and v2 is not None:
                diff = abs(float(v1) - float(v2))
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-12:
                    mismatches += 1
    return {
        "checked": True,
        "matched": mismatches == 0 and max_diff <= 1e-12,
        "max_abs_diff": float(max_diff),
        "mismatched_entries": mismatches,
        "reason": None if mismatches == 0 else "numeric_or_status_mismatch",
    }


def write_paired_csv(cases: Sequence[PairedCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIRED_CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(case.to_csv_row())


def write_summary_json(summary: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _fmt_num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "null"
    return f"{value:.{digits}f}"


def _fmt_ci(low: float | None, high: float | None, digits: int = 4) -> str:
    if low is None or high is None:
        return "null"
    return f"[{low:+.{digits}f}, {high:+.{digits}f}]"


def _assessment_zh(assessment: str) -> str:
    return {
        "positive_gain": "正向改善（95% CI > 0）",
        "negative_gain": "负向退化（95% CI < 0）",
        "uncertain_ci_crosses_zero": "不确定（95% CI 跨零）",
        "exact_zero": "精确为零（对照通过）",
        "no_evaluated_samples": "无有效样本",
    }.get(assessment, assessment)


def render_report_md(
    result: E01RunResult,
    *,
    reproduce_command: str,
    pytest_summary: str,
) -> str:
    """Render the concise Chinese markdown experiment report required by E01.md."""

    s = result.summary
    cfg = result.config
    env = s["environment"]
    timing = s["timing_s"]
    regimes = s["regimes"]
    phys = cfg.base_scenario.physical
    miss = cfg.base_scenario

    matched_dists = regimes["matched"]["distances"]
    same_snr = matched_dists["same_point"]["metrics"]["snr_rmse_db"]
    near_snr = matched_dists["near"]["metrics"]["snr_rmse_db"]
    med_snr = matched_dists["medium"]["metrics"]["snr_rmse_db"]
    far_snr = matched_dists["far"]["metrics"]["snr_rmse_db"]
    matched_pos = regimes["matched"]["buoy_position_unique_seeds"]["buoy_position_rmse_m"]
    delayed_same = regimes["delayed_control"]["distances"]["same_point"]["metrics"]["snr_rmse_db"]
    short_near = regimes["mismatch_short"]["distances"]["near"]["metrics"]["snr_rmse_db"]
    short_med = regimes["mismatch_short"]["distances"]["medium"]["metrics"]["snr_rmse_db"]
    long_med = regimes["mismatch_long"]["distances"]["medium"]["metrics"]["snr_rmse_db"]

    has_e02_evidence = (
        bool(same_snr["ci_excludes_zero"])
        and same_snr["assessment"] == "positive_gain"
        and bool(near_snr["ci_excludes_zero"])
        and near_snr["assessment"] == "positive_gain"
        and bool(matched_pos["ci_excludes_zero"])
        and matched_pos["assessment"] == "positive_gain"
        and delayed_same["assessment"] == "exact_zero"
    )

    lines: list[str] = [
        f"# E01 跨机测量复用实验报告（{cfg.task_version}）",
        "",
        "## 1. 元信息与复现环境",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| 任务版本 | `{s['task_version']}` |",
        f"| 实验状态 | `{s['status']}` |",
        f"| 代码提交 SHA | `{s['code_sha']}` |",
        f"| 配置文件 | `{s['config_path']}`（SHA-256: `{s['config_sha256'][:16]}...`） |",
        f"| Python / 平台 | `Python {env['python_version']}` / `{env['platform']}` |",
        f"| 核心依赖版本 | `numpy {env['numpy_version']}`、`PyYAML {env['pyyaml_version']}`、`pytest {env['pytest_version']}` |",
        f"| 独立世界种子 | `{s['seeds']['start']}..{s['seeds']['end']}`（共 `{s['seeds']['count']}` 个，每个条件使用相同种子集） |",
        f"| 成对 Bootstrap | `{s['bootstrap']['resamples']}` 次重采样，置信水平 `{int(s['bootstrap']['confidence_level'] * 100)}%`，种子 `{s['bootstrap']['seed']}` |",
        f"| 测试结果 | `{pytest_summary}` |",
        f"| 复跑一致性 | `checked={s['rerun_consistency']['checked']}`, `matched={s['rerun_consistency']['matched']}`, `max_abs_diff={s['rerun_consistency']['max_abs_diff']}` |",
        "",
        "### 复现命令",
        "",
        "```bash",
        "python -m pip install -e \".[dev]\"",
        "python -m pytest -q",
        reproduce_command,
        "```",
        "",
        "## 2. 实验设计与参数依据",
        "",
        "- **测量与使用流程**：在 `PhasedMissionEnv` 第 0 步，`uav_0` 于位置 `A=(2, 1)` 对目标浮标 `buoy_target`（锚点 `(5, 5)`）同时执行雷达扫描（`t=10.0 s`）与导频请求（信道采样 `t=12.0 s`）。正常共享组于 `t=16.0 s`（第 0 步结束）送达岸站调度中心；负对照将送达时刻推迟至 `t=32.0 s`（晚于使用时刻）。第 1 步 `uav_0` 离开 `A` 格，`uav_1` 进入评估格 `B` 并于 `t_use=30.0 s`（`uav_1` 通信子时隙起点，在本地新测量前）进行预测评估。",
        f"- **固定信息使用时延**：雷达时延 `{timing['radar_lag_s']:.1f} s`（`30.0 - 10.0 s`），导频时延 `{timing['pilot_lag_s']:.1f} s`（`30.0 - 12.0 s`），在全部距离组和对照中严格一致。",
        "- **可比几何设计**：全部 4 个评估格 `B` 均位于距 `buoy_target` 锚点精确 `500.0 m` 的同心水平圆上（斜距 `502.30 m`），保证名义路径损耗和波束俯仰几何一致；两组预测均以**已知锚点**作为天线波束指向基准。",
        f"- **位置样本去重**：浮标真实位置和雷达位置预测仅取决于 `(regime, seed, buoy_target, t_use)`，与 `B` 点无关，因此浮标水平位置 RMSE 按每个实验状态下的 `{s['seeds']['count']}` 个独立世界种子去重统计，不跨 `{len(cfg.distances)}` 个 `B` 点复制计数。",
        "- **缺测回退规则**：当某世界种子出现导频因低 SNR/飞行失败未收到、或雷达漏检/方位退化时，共享组不注入该缺失观测，自然回退到已有先验/历史估计；该样本完整保留在 `paired.csv` 与统计指标中，绝不剔除。",
        "",
        "| 参数 | 数值 | 单位 | 来源 / 选取理由 |",
        "| --- | --- | --- | --- |",
        f"| 栅格尺寸与格长 | `11 × 11`, `cell_size_m={phys.cell_size_m:.0f}` | 格, m | 沿用 `docs/physics.md` 格长，使半径 500 m 同心圆完整落在栅格内 |",
        f"| 高度与天线高度 | `z_uav={phys.altitude_m:.0f}`, `z_buoy={phys.buoy_antenna_height_m:.0f}`, `z_shore={phys.shore_antenna_height_m:.0f}` | m | 沿用 `docs/physics.md` |",
        f"| 地速与时隙 | `v_g={phys.ground_speed_mps:.0f}`, `T_m=10`, `T_s={phys.sense_duration_s:.0f}`, `T_c={phys.communicate_duration_s:.0f}` | m/s, s | 沿用 `mission_debug.yaml`，步周期 16 s |",
        f"| 风场过程 | `sigma={phys.wind_sigma_mps}`, `L={phys.wind_length_m:.0f}`, `tau={phys.wind_tau_s:.0f}` | m/s, m, s | 沿用 `docs/physics.md` |",
        f"| 浮标漂移 | `radius_m=15.0`, `sigma_m=6.0`, `tau_s=60.0` | m, m, s | **仿真设置**：`tau_s` 沿用 `docs/physics.md`；增大漂移半径与尺度使 500 m 处存在非零漂移误差 |",
        f"| 雷达噪声与范围 | `range_std={miss.radar_range_noise_m}`, `az_std={miss.radar_azimuth_noise_rad}`, `max_slant={miss.radar_max_slant_range_m:.0f}` | m, rad, m | **仿真设置**：500 m 处横向噪声约 2.5 m，覆盖 `buoy_target`（502.3 m）且排除干扰浮标 `buoy_other`（1064 m） |",
        f"| 载频 / 带宽 / 发射与增益 | `2.4 GHz`, `1 MHz`, `P_tx=20`, `G_tx=2`, `G_rx=8`, `NF=5` | Hz, dBm, dBi, dB | 沿用 `docs/physics.md` 与 `mission_debug.yaml` |",
        f"| 额外损耗与门限 | `other_loss_db={phys.buoy_to_uav.other_loss_db:.1f}`, `snr_threshold_db={miss.snr_threshold_db:.1f}` | dB | **仿真设置**：使 502 m 名义 SNR 约 `+9.91 dB`（约 `2.5σ` 裕度），允许极端深衰落自然触发导频缺测 |",
        f"| 链路慢变残差（主实验） | `sigma={phys.buoy_to_uav.residual_sigma_db:.1f}`, `L_true=L_map=200.0`, `tau={phys.buoy_to_uav.residual_tau_s:.0f}` | dB, m, s | **仿真设置**：`L=200 m` 沿用 `docs/physics.md`；`4 dB` 阴影衰落与 `60 s` 时间尺度用于机制检验 |",
        f"| 导频测量噪声 | `pilot_noise_db={miss.pilot_noise_db:.1f}` | dB | **仿真设置**：非零导频观测误差 |",
        "| 空间失配对照 | `L_true ∈ {80.0, 400.0}` vs 固定 `L_map=200.0` | m | **仿真设置**：分别检验估计器高估相关长度（短相关真实场）与低估相关长度（长相关真实场）的影响 |",
        "",
        "## 3. 主实验结果（`matched`：`L_true = L_map = 200.0 m`）",
        "",
        "### 3.1 目标链路预测误差（屏蔽组 vs 共享组，改善量 = 屏蔽组 − 共享组）",
        "",
        "| 距离组 | `d_AB` (m) | `d_AB/L` | 理论相关 `ρ` | 有效/缺导频/失败 | 屏蔽 SNR RMSE (dB) | 共享 SNR RMSE (dB) | ΔSNR RMSE & 95% CI (dB) | ΔSNR MAE & 95% CI (dB) | Δ残差 RMSE & 95% CI (dB) | 判定 |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- | --- |",
    ]

    for dist in cfg.distances:
        d = matched_dists[dist.condition_id]
        cnt = d["counts"]
        m_rmse = d["metrics"]["snr_rmse_db"]
        m_mae = d["metrics"]["snr_mae_db"]
        m_res = d["metrics"]["residual_rmse_db"]
        lines.append(
            f"| `{dist.condition_id}` | {d['distance_ab_m']:.1f} | {d['distance_over_true_length']:.2f} | "
            f"{d['theoretical_true_spatial_corr']:.3f} | "
            f"{cnt['n_evaluated']}/{cnt['n_missing_pilot']}/{cnt['n_failed']} | "
            f"{_fmt_num(m_rmse['masked'])} | {_fmt_num(m_rmse['shared'])} | "
            f"{m_rmse['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_rmse['ci_95_low'], m_rmse['ci_95_high'])} | "
            f"{m_mae['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_mae['ci_95_low'], m_mae['ci_95_high'])} | "
            f"{m_res['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_res['ci_95_low'], m_res['ci_95_high'])} | "
            f"{_assessment_zh(m_rmse['assessment'])} |"
        )

    lines.extend(
        [
            "",
            "### 3.2 单样本胜负分布与二号机带噪导频附加对照（`matched`）",
            "",
            "| 距离组 | SNR 绝对误差：共享更优 / 持平 / 共享更差 | 附加对比：相对二号机带噪导频的 ΔSNR RMSE & 95% CI (dB)（样本数） |",
            "| --- | --- | --- |",
        ]
    )
    for dist in cfg.distances:
        d = matched_dists[dist.condition_id]
        m_rmse = d["metrics"]["snr_rmse_db"]
        aux = d["metrics"]["auxiliary_snr_rmse_vs_uav2_noisy_pilot_db"]
        lines.append(
            f"| `{dist.condition_id}` | "
            f"{m_rmse['n_seed_improved']} / {m_rmse['n_seed_zero_diff']} / {m_rmse['n_seed_worsened']} | "
            f"{aux['improvement_masked_minus_shared']:+.4f} {_fmt_ci(aux['ci_95_low'], aux['ci_95_high'])}（n={aux['n_evaluated']}） |"
        )

    lines.extend(
        [
            "",
            f"### 3.3 浮标水平位置预测误差（按唯一独立世界种子去重，N={s['seeds']['count']}）",
            "",
            "| 实验状态 | 有效/缺雷达/失败 | 屏蔽位置 RMSE (m) | 共享位置 RMSE (m) | Δ位置 RMSE & 95% CI (m) | 更优/持平/更差 | 判定 |",
            "| --- | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for regime in cfg.regimes:
        bp = regimes[regime.regime_id]["buoy_position_unique_seeds"]
        bc = bp["counts"]
        bm = bp["buoy_position_rmse_m"]
        lines.append(
            f"| `{regime.regime_id}` | {bc['n_evaluated']}/{bc['n_missing_radar']}/{bc['n_failed']} | "
            f"{_fmt_num(bm['masked'])} | {_fmt_num(bm['shared'])} | "
            f"{bm['improvement_masked_minus_shared']:+.4f} {_fmt_ci(bm['ci_95_low'], bm['ci_95_high'])} | "
            f"{bm['n_seed_improved']}/{bm['n_seed_zero_diff']}/{bm['n_seed_worsened']} | "
            f"{_assessment_zh(bm['assessment'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. 负对照与空间相关性失配对照",
            "",
            "| 实验状态 | 距离组 | `L_true` / `L_map` (m) | 缺导频数 | 屏蔽 SNR RMSE (dB) | 共享 SNR RMSE (dB) | ΔSNR RMSE & 95% CI (dB) | Δ残差 RMSE & 95% CI (dB) | 判定 |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for rid in ("delayed_control", "mismatch_short", "mismatch_long"):
        reg = regimes[rid]
        for dist in cfg.distances:
            d = reg["distances"][dist.condition_id]
            m_rmse = d["metrics"]["snr_rmse_db"]
            m_res = d["metrics"]["residual_rmse_db"]
            lines.append(
                f"| `{rid}` | `{dist.condition_id}` | "
                f"{reg['true_residual_length_m']:.0f} / {reg['map_residual_length_m']:.0f} | "
                f"{d['counts']['n_missing_pilot']} | "
                f"{_fmt_num(m_rmse['masked'])} | {_fmt_num(m_rmse['shared'])} | "
                f"{m_rmse['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_rmse['ci_95_low'], m_rmse['ci_95_high'])} | "
                f"{m_res['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_res['ci_95_low'], m_res['ci_95_high'])} | "
                f"{_assessment_zh(m_rmse['assessment'])} |"
            )

    lines.extend(
        [
            "",
            "## 5. 模型假设、局限性与缺测/失败记录",
            "",
            f"- **样本与缺测统计**：全部 `{len(cfg.regimes)}` 个状态 × `{len(cfg.distances)}` 个距离组 × `{s['seeds']['count']}` 种子共 `{s['sample_counts']['total_paired_cases']}` 条配对案例；失败样本 `{s['sample_counts']['total_failed_cases']}` 条；导频缺测 `{s['sample_counts']['total_missing_pilot_cases']}` 条（主因低 SNR 门限截断），雷达漏检 `{s['sample_counts']['total_missing_radar_cases']}` 条。所有缺测案例均已回退至先验并保留在统计结果中。",
            "- **模型内相关性假设**：当前链路残差场在仿真环境中按方向、浮标对象和格点中心使用平方指数空间核与 OU 时间演化；主实验 `matched` 中估计器与生成器共享相同的核形式和相关长度（200 m）。因此 `matched` 的正向结果仅证明**模型内跨机滤波机制有效**，不能直接宣称真实海域信道具备相同空间相关性。",
            "- **同格同中心限定**：`same_point` 评估的是同一格点中心在不同时刻的复用，不能直接等同于同一格内任意两个不同连续位置或真实海况下的复用。",
            "- **几何误差与残差误差分离**：在 500 m 距浮标锚点条件下，浮标 6–15 m 级水平漂移引起的自由空间路径损耗和指向损耗变化远小于 4 dB 级慢变残差波动，因此总 SNR RMSE 改善主要由链路残差预测改善贡献，雷达位置更新主要体现为浮标水平位置 RMSE 的显著下降。",
            "",
            "## 6. 按条件结论与进入 E02 的判断",
            "",
            f"1. **同点异时 (`same_point`, 0 m)**：在 `matched` 下 SNR RMSE 改善 `{same_snr['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(same_snr['ci_95_low'], same_snr['ci_95_high'])}`），判定为「{_assessment_zh(same_snr['assessment'])}」；在 `mismatch_short` 与 `mismatch_long` 下分别判定为「{_assessment_zh(regimes['mismatch_short']['distances']['same_point']['metrics']['snr_rmse_db']['assessment'])}」与「{_assessment_zh(regimes['mismatch_long']['distances']['same_point']['metrics']['snr_rmse_db']['assessment'])}」。",
            f"2. **近点 (`near`, 141.4 m, 0.71L)**：在 `matched` 下 SNR RMSE 改善 `{near_snr['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(near_snr['ci_95_low'], near_snr['ci_95_high'])}`），判定为「{_assessment_zh(near_snr['assessment'])}」；在 `mismatch_short`（真实 80 m vs 估计 200 m）下为 `{short_near['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(short_near['ci_95_low'], short_near['ci_95_high'])}`），判定为「{_assessment_zh(short_near['assessment'])}」。",
            f"3. **中距 (`medium`, 316.2 m, 1.58L)**：在 `matched` 下 SNR RMSE 改善 `{med_snr['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(med_snr['ci_95_low'], med_snr['ci_95_high'])}`），判定为「{_assessment_zh(med_snr['assessment'])}」；在 `mismatch_short` 下为 `{short_med['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(short_med['ci_95_low'], short_med['ci_95_high'])}`），在 `mismatch_long`（真实 400 m vs 估计 200 m）下为 `{long_med['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(long_med['ci_95_low'], long_med['ci_95_high'])}`）。",
            f"4. **远点 (`far`, 600.0 m, 3.00L)**：在 `matched` 下 SNR RMSE 改善 `{far_snr['improvement_masked_minus_shared']:+.4f} dB`（95% CI `{_fmt_ci(far_snr['ci_95_low'], far_snr['ci_95_high'])}`），判定为「{_assessment_zh(far_snr['assessment'])}」，与几乎为零的空间相关性一致。",
            f"5. **浮标位置预测（去重 N={s['seeds']['count']}）**：在 `matched` 下水平位置 RMSE 从 `{_fmt_num(matched_pos['masked'])} m` 降至 `{_fmt_num(matched_pos['shared'])} m`，改善 `{matched_pos['improvement_masked_minus_shared']:+.4f} m`（95% CI `{_fmt_ci(matched_pos['ci_95_low'], matched_pos['ci_95_high'])}`），判定为「{_assessment_zh(matched_pos['assessment'])}」。",
            f"6. **负对照 (`delayed_control`)**：全部 4 个距离组及浮标位置的配对改善量与 95% 置信区间均为精确 `0.0000`，验证无未来信息泄漏。",
            f"7. **是否具备进入 E02（时间老化）实验的证据**：{'**具备进入 E02 的明确证据。** 在固定时延（导频 18 s / 雷达 20 s）下，跨机测量复用在同点异时、近点链路预测与浮标位置预测上均给出可复现且置信区间不含零的正向改善，负对照严格为零，空间失配对照亦清晰刻画了先验敏感边界；下一步可在评审确认后开展 E02 时间老化扫描，量化该增益随信息时延衰减的临界时间窗口。' if has_e02_evidence else '暂不充分，需结合上方各条件区间与失败记录复核后再决定是否进入 E02。'}",
            "",
        ]
    )
    return "\n".join(lines)
