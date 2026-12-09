"""E02-v1: Temporal aging of shared cross-UAV measurements.

Evaluates how UAV-0's single step-0 radar (10 s) and pilot (12 s) measurements
decay in predictive value across UAV-1's evaluation times (30, 46, 62, 94, 158,
and 222 s) at two fixed 500 m-from-anchor positions (same_point 0 m and near
141.4 m), under matched (60 s vs 60 s), fast-fading (20 s vs 60 s),
slow-fading (120 s vs 60 s), and delayed-delivery (224 s > 222 s) regimes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
from maritime_uav.envs.mission_env import PhasedMissionEnv
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.experiments.e01_cross_uav_reuse import (
    DistanceCondition,
    GroupPrediction,
    MetricComparison,
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _is_target_uav0_observation,
    _mission_from_document,
    _parse_coord,
    _parse_move,
    _pilot_missing_reason,
    _repo_relative_path,
    _vec_mae,
    _vec_rmse,
    paired_metric_comparison,
    predict_from_public_history,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import LinkEnd, propagation
from maritime_uav.physics.timing import sense_substep_durations, substep_durations
from maritime_uav.physics.world import ResolvedMotion, build_world


@dataclass(frozen=True, slots=True)
class EvalTimePoint:
    """One scheduled UAV-1 evaluation step and exact communication-slot time."""

    step: int
    use_time_s: float


@dataclass(frozen=True, slots=True)
class E02RegimeSpec:
    """One E02 regime separating generator vs map link residual time constants."""

    regime_id: str
    label: str
    delivery_mode: str
    true_residual_tau_s: float
    map_residual_tau_s: float


@dataclass(frozen=True, slots=True)
class E02Config:
    """Validated E02 experiment configuration."""

    task_version: str
    experiment_id: str
    description: str
    config_relpath: str
    config_sha256: str
    seeds: tuple[int, ...]
    bootstrap_resamples: int
    bootstrap_confidence: float
    bootstrap_seed: int
    e01_paired_csv_relpath: str
    e01_ref_regime_id: str
    e01_ref_use_time_s: float
    e01_ref_float_tolerance: float
    target_buoy_id: str
    distractor_buoy_id: str
    observer_uav_id: str
    consumer_uav_id: str
    measure_cell: GridCoord
    observer_exit_move: Move
    measure_step: int
    shared_delivery_time_s: float
    delayed_delivery_time_s: float
    spatial_correlation_length_m: float
    eval_schedule: tuple[EvalTimePoint, ...]
    decay_regime_id: str
    decay_distance_id: str
    decay_early_use_time_s: float
    decay_late_use_time_s: float
    distances: tuple[DistanceCondition, ...]
    regimes: tuple[E02RegimeSpec, ...]
    base_scenario_raw: dict[str, Any]
    base_scenario: MissionScenario


@dataclass(frozen=True, slots=True)
class _TruthAtTime:
    """Immutable evaluator-only physical truth captured at one ``use_time_s``."""

    world_time_s: float
    buoy_x_m: float
    buoy_y_m: float
    link_by_distance: Mapping[str, tuple[float, float]]  # dist_id -> (snr_db, residual_db)


@dataclass(frozen=True, slots=True)
class E02PairedCase:
    """One paired E02 record for ``(regime, distance, eval_time, seed)``."""

    case_id: str
    regime_id: str
    distance_id: str
    seed: int
    buoy_id: str
    measure_cell: str
    eval_cell: str
    actual_uav1_cell: str
    distance_ab_m: float
    distance_b_anchor_m: float
    true_residual_length_m: float
    map_residual_length_m: float
    true_residual_tau_s: float
    map_residual_tau_s: float
    use_step: int
    radar_sample_time_s: float | None
    pilot_sample_time_s: float | None
    delivery_time_s: float
    use_time_s: float
    actual_world_time_s: float | None
    actual_env_diag_time_s: float | None
    actual_uav2_pilot_time_s: float | None
    radar_age_s: float | None
    pilot_age_s: float | None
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
    clock_and_cell_verified: bool
    env_diag_max_diff_db: float | None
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

        return {field: fmt(getattr(self, field)) for field in E02_PAIRED_CSV_FIELDS}


E02_PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "regime_id",
    "distance_id",
    "seed",
    "buoy_id",
    "measure_cell",
    "eval_cell",
    "actual_uav1_cell",
    "distance_ab_m",
    "distance_b_anchor_m",
    "true_residual_length_m",
    "map_residual_length_m",
    "true_residual_tau_s",
    "map_residual_tau_s",
    "use_step",
    "radar_sample_time_s",
    "pilot_sample_time_s",
    "delivery_time_s",
    "use_time_s",
    "actual_world_time_s",
    "actual_env_diag_time_s",
    "actual_uav2_pilot_time_s",
    "radar_age_s",
    "pilot_age_s",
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
    "clock_and_cell_verified",
    "env_diag_max_diff_db",
    "status",
    "failure_reason",
)


@dataclass(frozen=True, slots=True)
class DecayComparison:
    """Direct paired comparison of improvement at early vs late use time."""

    metric: str
    unit: str
    early_use_time_s: float
    late_use_time_s: float
    n_evaluated: int
    early_improvement: float | None
    late_improvement: float | None
    decay_early_minus_late: float | None
    ci_95_low: float | None
    ci_95_high: float | None
    ci_excludes_zero: bool | None
    assessment: str
    null_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "unit": self.unit,
            "early_use_time_s": self.early_use_time_s,
            "late_use_time_s": self.late_use_time_s,
            "n_evaluated": self.n_evaluated,
            "early_improvement": self.early_improvement,
            "late_improvement": self.late_improvement,
            "decay_early_minus_late": self.decay_early_minus_late,
            "ci_95_low": self.ci_95_low,
            "ci_95_high": self.ci_95_high,
            "ci_excludes_zero": self.ci_excludes_zero,
            "assessment": self.assessment,
            "null_reason": self.null_reason,
        }


@dataclass(frozen=True, slots=True)
class E02RunResult:
    """Complete E02 outputs ready for serialization and reporting."""

    config: E02Config
    cases: tuple[E02PairedCase, ...]
    summary: dict[str, Any]


def load_e02_config(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E02Config:
    """Load and validate ``configs/scenarios/e02.yaml``."""

    source = Path(path)
    raw_bytes = source.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise PhysicalConfigError("E02 config root must be a mapping")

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

    ref_block = raw.get("e01_reference", {})
    if not isinstance(ref_block, dict):
        raise PhysicalConfigError("e01_reference must be a mapping")

    ev = raw.get("evaluation")
    if not isinstance(ev, dict):
        raise PhysicalConfigError("missing evaluation block")
    base_raw = raw.get("base_scenario")
    if not isinstance(base_raw, dict):
        raise PhysicalConfigError("missing base_scenario block")
    base_scenario = _mission_from_document(base_raw)

    schedule: list[EvalTimePoint] = []
    seen_steps: set[int] = set()
    for idx, item in enumerate(ev.get("eval_schedule", ())):
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"evaluation.eval_schedule[{idx}] must be a mapping")
        step = item["step"]
        use_time_s = float(item["use_time_s"])
        if type(step) is not int or step <= 0 or step in seen_steps:
            raise PhysicalConfigError(f"invalid or duplicate eval step: {step}")
        seen_steps.add(step)
        schedule.append(EvalTimePoint(step=step, use_time_s=use_time_s))
    if not schedule:
        raise PhysicalConfigError("evaluation.eval_schedule must be non-empty")
    schedule.sort(key=lambda pt: pt.step)
    if max(pt.step for pt in schedule) >= base_scenario.physical.motion.max_motion_steps:
        raise PhysicalConfigError("base_scenario max_motion_steps is too small for eval_schedule")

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

    regimes: list[E02RegimeSpec] = []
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
        true_tau = float(item["true_residual_tau_s"])
        map_tau = float(item["map_residual_tau_s"])
        if true_tau <= 0.0 or map_tau <= 0.0:
            raise PhysicalConfigError("residual time constants must be positive")
        regimes.append(
            E02RegimeSpec(
                regime_id=rid,
                label=str(item.get("label", rid)),
                delivery_mode=delivery_mode,
                true_residual_tau_s=true_tau,
                map_residual_tau_s=map_tau,
            )
        )
    if not regimes:
        raise PhysicalConfigError("evaluation.regimes must be non-empty")

    decay_block = ev.get("decay_comparison", {})
    if not isinstance(decay_block, dict):
        raise PhysicalConfigError("evaluation.decay_comparison must be a mapping")

    delayed_delivery = float(ev["delayed_delivery_time_s"])
    max_use_time = max(pt.use_time_s for pt in schedule)
    if delayed_delivery <= max_use_time:
        raise PhysicalConfigError(
            f"delayed_delivery_time_s ({delayed_delivery}) must exceed max use_time_s ({max_use_time})"
        )

    return E02Config(
        task_version=str(raw["task_version"]),
        experiment_id=str(raw["experiment_id"]),
        description=str(raw.get("description", "")),
        config_relpath=_repo_relative_path(source, repo_root),
        config_sha256=config_sha256,
        seeds=seeds,
        bootstrap_resamples=resamples,
        bootstrap_confidence=confidence,
        bootstrap_seed=boot_seed,
        e01_paired_csv_relpath=str(ref_block.get("paired_csv", "docs/experiments/results/E01/paired.csv")),
        e01_ref_regime_id=str(ref_block.get("regime_id", "matched")),
        e01_ref_use_time_s=float(ref_block.get("use_time_s", 30.0)),
        e01_ref_float_tolerance=float(ref_block.get("float_tolerance", 1e-8)),
        target_buoy_id=str(ev["target_buoy_id"]),
        distractor_buoy_id=str(ev["distractor_buoy_id"]),
        observer_uav_id=str(ev["observer_uav_id"]),
        consumer_uav_id=str(ev["consumer_uav_id"]),
        measure_cell=_parse_coord(ev["measure_cell"], "evaluation.measure_cell"),
        observer_exit_move=_parse_move(ev["observer_exit_move"], "evaluation.observer_exit_move"),
        measure_step=int(ev["measure_step"]),
        shared_delivery_time_s=float(ev["shared_delivery_time_s"]),
        delayed_delivery_time_s=delayed_delivery,
        spatial_correlation_length_m=float(ev["spatial_correlation_length_m"]),
        eval_schedule=tuple(schedule),
        decay_regime_id=str(decay_block.get("regime_id", "matched")),
        decay_distance_id=str(decay_block.get("distance_id", "same_point")),
        decay_early_use_time_s=float(decay_block.get("early_use_time_s", 30.0)),
        decay_late_use_time_s=float(decay_block.get("late_use_time_s", 222.0)),
        distances=tuple(distances),
        regimes=tuple(regimes),
        base_scenario_raw=base_raw,
        base_scenario=base_scenario,
    )


def scenario_for_e02(
    config: E02Config,
    distance: DistanceCondition,
    *,
    buoy_to_uav_residual_tau_s: float,
) -> MissionScenario:
    """Build an isolated ``MissionScenario`` with explicit UAV placement and link ``tau_s``."""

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
        residual_length_m=float(config.spatial_correlation_length_m),
        residual_tau_s=float(buoy_to_uav_residual_tau_s),
    )
    physical = replace(base.physical, motion=motion, buoy_to_uav=buoy_link)
    return replace(base, physical=physical)


def _capture_truth_schedule(
    config: E02Config,
    scenario: MissionScenario,
    seed: int,
) -> dict[float, _TruthAtTime]:
    """Advance ONE ``PhysicalWorld`` along exact physics knots and record truth at every ``use_time_s``."""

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

    target_times = sorted({pt.use_time_s for pt in config.eval_schedule})
    captured: dict[float, _TruthAtTime] = {}
    target_idx = 0

    def record_current(expected_time: float) -> None:
        buoy = next(item for item in world.buoys if item.buoy_id == config.target_buoy_id)
        bx, by, _bz = buoy.position_m()
        links: dict[str, tuple[float, float]] = {}
        for dist in config.distances:
            motion = ResolvedMotion(
                uav_id=config.consumer_uav_id,
                start=dist.eval_cell,
                end=dist.eval_cell,
                ground_east_mps=0.0,
                ground_north_mps=0.0,
            )
            diag = world.measure_one(motion, "buoy_to_uav", config.target_buoy_id)
            links[dist.condition_id] = (float(diag.snr_db), float(diag.residual_db))
        captured[expected_time] = _TruthAtTime(
            world_time_s=float(world.time_s),
            buoy_x_m=float(bx),
            buoy_y_m=float(by),
            link_by_distance=links,
        )

    max_time = target_times[-1]
    while target_idx < len(target_times) and world.time_s + 1e-9 < max_time:
        for dt_s in per_step:
            if target_idx >= len(target_times):
                break
            if abs(world.time_s - target_times[target_idx]) <= 1e-9:
                record_current(target_times[target_idx])
                target_idx += 1
                if target_idx >= len(target_times):
                    break
            next_target = target_times[target_idx]
            if world.time_s + dt_s > next_target + 1e-9:
                raise ValueError(
                    f"use_time_s={next_target} does not align with physics substep knot "
                    f"(world.time_s={world.time_s}, dt_s={dt_s})"
                )
            world.advance(dt_s)
            if abs(world.time_s - next_target) <= 1e-9:
                record_current(next_target)
                target_idx += 1

    if len(captured) != len(target_times):
        missing = [t for t in target_times if t not in captured]
        raise ValueError(f"failed to capture truth at use_time_s={missing}")
    return captured


def _predict_from_belief_at_time(
    map_prior: MapPrior,
    mapper: SpatiotemporalBeliefMap,
    base_belief: Any,
    *,
    eval_cell: GridCoord,
    target_buoy_id: str,
    use_time_s: float,
) -> GroupPrediction:
    """Age an already-fused belief to ``use_time_s`` and extract target predictions."""

    predicted = mapper.predict_time(base_belief, use_time_s)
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
    return GroupPrediction(
        pred_snr_db=float(baseline_diag.snr_db + pred_residual_db),
        pred_baseline_snr_db=float(baseline_diag.snr_db),
        pred_residual_db=pred_residual_db,
        pred_buoy_x_m=float(pred_x_m),
        pred_buoy_y_m=float(pred_y_m),
        residual_variance_db2=res_var_db2,
        buoy_cov_trace_m2=buoy_cov_trace,
        used_observation_ids=tuple(predicted.seen_observation_ids),
        fusion_notes=tuple(predicted.fusion_notes),
    )


def evaluate_e02_trajectory(
    config: E02Config,
    regime: E02RegimeSpec,
    distance: DistanceCondition,
    seed: int,
    *,
    group_order: tuple[str, str] = ("shared", "masked"),
    _map_prior: MapPrior | None = None,
    _mapper: SpatiotemporalBeliefMap | None = None,
    _initial_belief: Any = None,
    _truth_schedule: Mapping[float, _TruthAtTime] | None = None,
    _masked_by_time: Mapping[float, GroupPrediction] | None = None,
    require_env_diagnostics: bool = True,
) -> tuple[E02PairedCase, ...]:
    """Run ONE exogenous 14-step trajectory for ``(regime, distance, seed)`` across all eval times."""

    if set(group_order) != {"shared", "masked"}:
        raise ValueError("group_order must be a permutation of ('shared', 'masked')")

    generator_scenario = scenario_for_e02(
        config,
        distance,
        buoy_to_uav_residual_tau_s=regime.true_residual_tau_s,
    )
    if _map_prior is None:
        estimator_scenario = scenario_for_e02(
            config,
            distance,
            buoy_to_uav_residual_tau_s=regime.map_residual_tau_s,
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

    truth_schedule = (
        _capture_truth_schedule(config, generator_scenario, seed)
        if _truth_schedule is None
        else _truth_schedule
    )

    env = PhasedMissionEnv(generator_scenario)
    env.reset(seed=seed)

    # Step 0: UAV-0 executes RADAR + PILOT once at A; UAV-1 stays passive.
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
    uav0_failed = any(f.subject_id == config.observer_uav_id for f in step0.failures)
    uav1_failed = any(f.subject_id == config.consumer_uav_id for f in step0.failures)
    uav1_fail_step: int | None = 0 if uav1_failed else None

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

    radar_received_raw = target_radar is not None
    pilot_received = target_pilot is not None
    radar_missing_reason_raw = (
        ""
        if radar_received_raw
        else ("observer_flight_failure" if uav0_failed else "radar_missed_or_out_of_template")
    )
    pilot_missing_reason = (
        ""
        if pilot_received
        else _pilot_missing_reason(
            step0_events,
            uav_id=config.observer_uav_id,
            buoy_id=config.target_buoy_id,
            uav_failed=uav0_failed,
        )
    )

    # Step 1..max_eval_step: UAV-0 exits A on step 1 then stays; UAV-1 enters B on step 1 and stays.
    eval_by_step = {pt.step: pt for pt in config.eval_schedule}
    max_step = max(eval_by_step)
    env_closed = step0.terminated or step0.truncated

    # Per eval step, store actual UAV-1 cell, env diagnostic, and isolated auxiliary local pilot.
    step_records: dict[int, dict[str, Any]] = {}
    for step_idx in range(1, max_step + 1):
        if uav1_failed or env_closed:
            if step_idx in eval_by_step:
                step_records[step_idx] = {
                    "failed": True,
                    "failure_reason": (
                        f"consumer_flight_failure_step{uav1_fail_step}"
                        if uav1_failed
                        else "episode_closed_before_eval_step"
                    ),
                    "actual_cell": "",
                    "env_diag": None,
                    "uav2_pilot_obs": None,
                }
            continue

        actions: list[UAVAction] = []
        if not uav0_failed:
            actions.append(
                UAVAction(
                    uav_id=config.observer_uav_id,
                    move=config.observer_exit_move if step_idx == 1 else Move.STAY,
                    task_packet_id=None,
                    sense=SenseRequest.NONE,
                    pilot_buoy_id=None,
                    upload_packet_ids=(),
                )
            )
        is_eval = step_idx in eval_by_step
        actions.append(
            UAVAction(
                uav_id=config.consumer_uav_id,
                move=distance.uav1_step1_move if step_idx == 1 else Move.STAY,
                task_packet_id=None,
                sense=SenseRequest.NONE,
                pilot_buoy_id=config.target_buoy_id if is_eval else None,
                upload_packet_ids=(),
            )
        )
        step_out = env.step(JointAction(tuple(actions)))
        env_closed = step_out.terminated or step_out.truncated
        if any(f.subject_id == config.observer_uav_id for f in step_out.failures):
            uav0_failed = True
        if any(f.subject_id == config.consumer_uav_id for f in step_out.failures):
            uav1_failed = True
            uav1_fail_step = step_idx

        if is_eval:
            expected_t = eval_by_step[step_idx].use_time_s
            uav1_state = next(
                u for u in step_out.view.resources.uavs if u.uav_id == config.consumer_uav_id
            )
            actual_cell_str = f"{uav1_state.cell.row},{uav1_state.cell.col}"
            if uav1_failed:
                step_records[step_idx] = {
                    "failed": True,
                    "failure_reason": f"consumer_flight_failure_step{step_idx}",
                    "actual_cell": actual_cell_str,
                    "env_diag": None,
                    "uav2_pilot_obs": None,
                }
                continue

            env_diag = next(
                (
                    diag
                    for diag in env.link_report()
                    if diag.uav_id == config.consumer_uav_id
                    and diag.direction == "buoy_to_uav"
                    and diag.transmitter.entity_id == config.target_buoy_id
                    and abs(diag.time_s - expected_t) <= 1e-9
                ),
                None,
            )
            uav2_pilot = next(
                (
                    obs
                    for obs in step_out.observations.observations
                    if obs.observer_id == config.consumer_uav_id
                    and obs.layer is MapLayerKind.LINK
                    and obs.source is ObservationSource.COMM_PILOT
                    and obs.transmitter_id == config.target_buoy_id
                ),
                None,
            )
            if uav2_pilot is not None and (
                uav2_pilot.time_s is None or abs(float(uav2_pilot.time_s) - expected_t) > 1e-9
            ):
                raise RuntimeError(
                    f"uav_1 local pilot sample time {uav2_pilot.time_s} != expected {expected_t}"
                )
            if uav1_state.cell != distance.eval_cell:
                step_records[step_idx] = {
                    "failed": True,
                    "failure_reason": f"uav1_cell_mismatch:{actual_cell_str}!={distance.eval_cell.row},{distance.eval_cell.col}",
                    "actual_cell": actual_cell_str,
                    "env_diag": env_diag,
                    "uav2_pilot_obs": uav2_pilot,
                }
            elif require_env_diagnostics and env_diag is None:
                step_records[step_idx] = {
                    "failed": True,
                    "failure_reason": f"missing_expected_env_link_diagnostic:t={expected_t}",
                    "actual_cell": actual_cell_str,
                    "env_diag": None,
                    "uav2_pilot_obs": uav2_pilot,
                }
            else:
                step_records[step_idx] = {
                    "failed": False,
                    "failure_reason": "",
                    "actual_cell": actual_cell_str,
                    "env_diag": env_diag,
                    "uav2_pilot_obs": uav2_pilot,
                }

    # Build public observation pools strictly from step 0 only (NEVER step >= 1).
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

    # Pre-validate & fuse step-0 delivered observations once for shared (if delivered before first use).
    # Note: delivery_time_s is constant across all eval_schedule points for a regime (either 16.0 or 224.0).
    min_use_time = config.eval_schedule[0].use_time_s
    max_use_time = config.eval_schedule[-1].use_time_s
    for obs in shared_obs:
        if obs.observer_id in forbidden:
            raise ValueError(f"forbidden_observer_leak:{obs.observer_id}:{obs.observation_id}")
        if obs.time_s is None or not math.isfinite(obs.time_s):
            raise ValueError(f"missing_sample_time:{obs.observation_id}")
        if obs.time_s >= min_use_time - 1e-12:
            raise ValueError(
                f"future_or_concurrent_observation_leak:{obs.observation_id}:{obs.time_s}>={min_use_time}"
            )

    # Check whether delivery occurs strictly before all eval times or strictly after all eval times.
    uniform_delivery = (delivery_time_s <= min_use_time + 1e-12) or (
        delivery_time_s > max_use_time + 1e-12
    )
    shared_fused_belief = None
    masked_fused_belief = None
    if uniform_delivery:
        shared_delivered = tuple(
            obs for obs in shared_obs if delivery_map[obs.observation_id] <= min_use_time + 1e-12
        )
        masked_delivered = tuple(
            obs for obs in masked_obs if delivery_map[obs.observation_id] <= min_use_time + 1e-12
        )
        shared_fused_belief = (
            mapper.update(initial_belief, ObservationBatch(shared_delivered))
            if shared_delivered
            else initial_belief
        )
        masked_fused_belief = (
            mapper.update(initial_belief, ObservationBatch(masked_delivered))
            if masked_delivered
            else initial_belief
        )

    cases: list[E02PairedCase] = []
    for pt in config.eval_schedule:
        rec = step_records[pt.step]
        case_id = (
            f"{regime.regime_id}__{distance.condition_id}__step_{pt.step:02d}"
            f"__t_{int(round(pt.use_time_s)):03d}__seed_{seed:04d}"
        )
        if rec["failed"]:
            cases.append(
                E02PairedCase(
                    case_id=case_id,
                    regime_id=regime.regime_id,
                    distance_id=distance.condition_id,
                    seed=seed,
                    buoy_id=config.target_buoy_id,
                    measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
                    eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
                    actual_uav1_cell=str(rec["actual_cell"]),
                    distance_ab_m=distance_ab_m,
                    distance_b_anchor_m=distance_b_anchor_m,
                    true_residual_length_m=config.spatial_correlation_length_m,
                    map_residual_length_m=config.spatial_correlation_length_m,
                    true_residual_tau_s=regime.true_residual_tau_s,
                    map_residual_tau_s=regime.map_residual_tau_s,
                    use_step=pt.step,
                    radar_sample_time_s=None if target_radar is None else float(target_radar.time_s),
                    pilot_sample_time_s=None if target_pilot is None else float(target_pilot.time_s),
                    delivery_time_s=delivery_time_s,
                    use_time_s=pt.use_time_s,
                    actual_world_time_s=None,
                    actual_env_diag_time_s=None,
                    actual_uav2_pilot_time_s=None,
                    radar_age_s=None if target_radar is None else float(pt.use_time_s - target_radar.time_s),
                    pilot_age_s=None if target_pilot is None else float(pt.use_time_s - target_pilot.time_s),
                    radar_received=radar_received_raw,
                    pilot_received=pilot_received,
                    radar_delivered_before_use=radar_received_raw and delivery_time_s <= pt.use_time_s + 1e-12,
                    pilot_delivered_before_use=pilot_received and delivery_time_s <= pt.use_time_s + 1e-12,
                    radar_missing_reason=radar_missing_reason_raw,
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
                    clock_and_cell_verified=False,
                    env_diag_max_diff_db=None,
                    status="failed",
                    failure_reason=str(rec["failure_reason"]),
                )
            )
            continue

        truth_at_t = truth_schedule[pt.use_time_s]
        true_snr_db, true_residual_db = truth_at_t.link_by_distance[distance.condition_id]
        true_buoy_x_m = truth_at_t.buoy_x_m
        true_buoy_y_m = truth_at_t.buoy_y_m

        env_diag = rec["env_diag"]
        env_diag_max_diff: float | None = None
        actual_env_diag_time: float | None = None
        if env_diag is not None:
            actual_env_diag_time = float(env_diag.time_s)
            env_diag_max_diff = max(
                abs(true_snr_db - float(env_diag.snr_db)),
                abs(true_residual_db - float(env_diag.residual_db)),
            )
            if env_diag_max_diff > 1e-9:
                raise RuntimeError(
                    f"truth world diverged from PhasedMissionEnv diagnostic at t={pt.use_time_s}: "
                    f"diff={env_diag_max_diff}"
                )

        preds: dict[str, GroupPrediction] = {}
        for group_name in group_order:
            if group_name == "masked" and _masked_by_time is not None and not masked_obs:
                preds[group_name] = _masked_by_time[pt.use_time_s]
            elif uniform_delivery:
                base_belief = shared_fused_belief if group_name == "shared" else masked_fused_belief
                preds[group_name] = _predict_from_belief_at_time(
                    map_prior,
                    mapper,
                    base_belief,
                    eval_cell=distance.eval_cell,
                    target_buoy_id=config.target_buoy_id,
                    use_time_s=pt.use_time_s,
                )
            else:
                obs_for_group = shared_obs if group_name == "shared" else masked_obs
                preds[group_name] = predict_from_public_history(
                    map_prior,
                    obs_for_group,
                    delivery_times_s=delivery_map,
                    eval_cell=distance.eval_cell,
                    target_buoy_id=config.target_buoy_id,
                    use_time_s=pt.use_time_s,
                    forbidden_observer_ids=forbidden,
                    _mapper=mapper,
                    _initial_belief=initial_belief,
                )

        shared_pred = preds["shared"]
        masked_pred = preds["masked"]

        radar_received = radar_received_raw
        radar_missing_reason = radar_missing_reason_raw
        if target_radar is not None and any(
            target_radar.observation_id in note for note in shared_pred.fusion_notes
        ):
            radar_received = False
            radar_missing_reason = "degenerate_radar_azimuth"

        radar_delivered = radar_received and delivery_time_s <= pt.use_time_s + 1e-12
        pilot_delivered = pilot_received and delivery_time_s <= pt.use_time_s + 1e-12
        if radar_received and pilot_received:
            status = "ok"
        elif (not radar_received) and (not pilot_received):
            status = "missing_both"
        elif not pilot_received:
            status = "missing_pilot"
        else:
            status = "missing_radar"

        uav2_pilot_obs = rec["uav2_pilot_obs"]
        clock_verified = (
            abs(truth_at_t.world_time_s - pt.use_time_s) <= 1e-9
            and rec["actual_cell"] == f"{distance.eval_cell.row},{distance.eval_cell.col}"
            and (actual_env_diag_time is None or abs(actual_env_diag_time - pt.use_time_s) <= 1e-9)
        )

        cases.append(
            E02PairedCase(
                case_id=case_id,
                regime_id=regime.regime_id,
                distance_id=distance.condition_id,
                seed=seed,
                buoy_id=config.target_buoy_id,
                measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
                eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
                actual_uav1_cell=str(rec["actual_cell"]),
                distance_ab_m=distance_ab_m,
                distance_b_anchor_m=distance_b_anchor_m,
                true_residual_length_m=config.spatial_correlation_length_m,
                map_residual_length_m=config.spatial_correlation_length_m,
                true_residual_tau_s=regime.true_residual_tau_s,
                map_residual_tau_s=regime.map_residual_tau_s,
                use_step=pt.step,
                radar_sample_time_s=None if target_radar is None else float(target_radar.time_s),
                pilot_sample_time_s=None if target_pilot is None else float(target_pilot.time_s),
                delivery_time_s=delivery_time_s,
                use_time_s=pt.use_time_s,
                actual_world_time_s=truth_at_t.world_time_s,
                actual_env_diag_time_s=actual_env_diag_time,
                actual_uav2_pilot_time_s=(
                    None if uav2_pilot_obs is None else float(uav2_pilot_obs.time_s)
                ),
                radar_age_s=None if target_radar is None else float(pt.use_time_s - target_radar.time_s),
                pilot_age_s=None if target_pilot is None else float(pt.use_time_s - target_pilot.time_s),
                radar_received=radar_received,
                pilot_received=pilot_received,
                radar_delivered_before_use=radar_delivered,
                pilot_delivered_before_use=pilot_delivered,
                radar_missing_reason=radar_missing_reason,
                pilot_missing_reason=pilot_missing_reason,
                uav2_pilot_received=uav2_pilot_obs is not None,
                uav2_pilot_snr_db=None if uav2_pilot_obs is None else float(uav2_pilot_obs.value[0]),
                true_snr_db=true_snr_db,
                true_residual_db=true_residual_db,
                true_buoy_x_m=true_buoy_x_m,
                true_buoy_y_m=true_buoy_y_m,
                masked_pred_snr_db=masked_pred.pred_snr_db,
                shared_pred_snr_db=shared_pred.pred_snr_db,
                masked_pred_residual_db=masked_pred.pred_residual_db,
                shared_pred_residual_db=shared_pred.pred_residual_db,
                masked_pred_buoy_x_m=masked_pred.pred_buoy_x_m,
                masked_pred_buoy_y_m=masked_pred.pred_buoy_y_m,
                shared_pred_buoy_x_m=shared_pred.pred_buoy_x_m,
                shared_pred_buoy_y_m=shared_pred.pred_buoy_y_m,
                masked_snr_err_db=float(masked_pred.pred_snr_db - true_snr_db),
                shared_snr_err_db=float(shared_pred.pred_snr_db - true_snr_db),
                masked_residual_err_db=float(masked_pred.pred_residual_db - true_residual_db),
                shared_residual_err_db=float(shared_pred.pred_residual_db - true_residual_db),
                masked_pos_err_m=float(
                    math.hypot(
                        masked_pred.pred_buoy_x_m - true_buoy_x_m,
                        masked_pred.pred_buoy_y_m - true_buoy_y_m,
                    )
                ),
                shared_pos_err_m=float(
                    math.hypot(
                        shared_pred.pred_buoy_x_m - true_buoy_x_m,
                        shared_pred.pred_buoy_y_m - true_buoy_y_m,
                    )
                ),
                clock_and_cell_verified=clock_verified,
                env_diag_max_diff_db=env_diag_max_diff,
                status=status,
                failure_reason="",
            )
        )
    return tuple(cases)


def paired_decay_comparison(
    *,
    metric: str,
    unit: str,
    early_use_time_s: float,
    late_use_time_s: float,
    early_masked: Sequence[float],
    early_shared: Sequence[float],
    late_masked: Sequence[float],
    late_shared: Sequence[float],
    stat_fn: Callable[[np.ndarray], float],
    resamples: int,
    confidence: float,
    bootstrap_seed: int,
) -> DecayComparison:
    """Test whether improvement at ``early_use_time_s`` exceeds ``late_use_time_s`` using shared seed indices."""

    em = np.asarray(early_masked, dtype=float)
    es = np.asarray(early_shared, dtype=float)
    lm = np.asarray(late_masked, dtype=float)
    ls = np.asarray(late_shared, dtype=float)
    if not (em.shape == es.shape == lm.shape == ls.shape):
        raise ValueError("all four error arrays must share identical shape")
    n = int(em.size)
    if n == 0:
        return DecayComparison(
            metric=metric,
            unit=unit,
            early_use_time_s=early_use_time_s,
            late_use_time_s=late_use_time_s,
            n_evaluated=0,
            early_improvement=None,
            late_improvement=None,
            decay_early_minus_late=None,
            ci_95_low=None,
            ci_95_high=None,
            ci_excludes_zero=None,
            assessment="no_evaluated_samples",
            null_reason="no_evaluated_samples",
        )

    early_gain = float(stat_fn(em) - stat_fn(es))
    late_gain = float(stat_fn(lm) - stat_fn(ls))
    decay = float(early_gain - late_gain)

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n, size=(resamples, n))
    if stat_fn is _vec_rmse:
        boot_early = np.sqrt(np.mean(em[idx] ** 2, axis=1)) - np.sqrt(np.mean(es[idx] ** 2, axis=1))
        boot_late = np.sqrt(np.mean(lm[idx] ** 2, axis=1)) - np.sqrt(np.mean(ls[idx] ** 2, axis=1))
    elif stat_fn is _vec_mae:
        boot_early = np.mean(np.abs(em[idx]), axis=1) - np.mean(np.abs(es[idx]), axis=1)
        boot_late = np.mean(np.abs(lm[idx]), axis=1) - np.mean(np.abs(ls[idx]), axis=1)
    else:
        boot_early = np.array(
            [stat_fn(em[idx[i]]) - stat_fn(es[idx[i]]) for i in range(resamples)], dtype=float
        )
        boot_late = np.array(
            [stat_fn(lm[idx[i]]) - stat_fn(ls[idx[i]]) for i in range(resamples)], dtype=float
        )
    deltas = boot_early - boot_late
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))

    if abs(decay) <= 1e-15 and abs(ci_low) <= 1e-15 and abs(ci_high) <= 1e-15:
        excludes_zero = False
        assessment = "exact_zero"
    elif ci_low > 0.0:
        excludes_zero = True
        assessment = "decay_detected"
    elif ci_high < 0.0:
        excludes_zero = True
        assessment = "gain_increased"
    else:
        excludes_zero = False
        assessment = "uncertain_ci_crosses_zero"

    return DecayComparison(
        metric=metric,
        unit=unit,
        early_use_time_s=early_use_time_s,
        late_use_time_s=late_use_time_s,
        n_evaluated=n,
        early_improvement=early_gain,
        late_improvement=late_gain,
        decay_early_minus_late=decay,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        ci_excludes_zero=excludes_zero,
        assessment=assessment,
    )


def verify_against_e01_paired_csv(
    config: E02Config,
    cases: Sequence[E02PairedCase],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Compare E02 matched 30 s cases against ``docs/experiments/results/E01/paired.csv``."""

    ref_path = repo_root / config.e01_paired_csv_relpath
    if not ref_path.exists():
        return {
            "checked": False,
            "reference_path": config.e01_paired_csv_relpath,
            "float_tolerance": config.e01_ref_float_tolerance,
            "compared_rows": 0,
            "max_abs_diff": None,
            "mismatch_count": None,
            "matched": None,
            "reason": "e01_reference_csv_not_found",
        }

    e01_lookup: dict[tuple[str, str, int], dict[str, str]] = {}
    with ref_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            e01_lookup[(row["regime_id"], row["distance_id"], int(row["seed"]))] = row

    target_cases = [
        c
        for c in cases
        if c.regime_id == config.e01_ref_regime_id
        and abs(c.use_time_s - config.e01_ref_use_time_s) <= 1e-9
    ]
    float_fields = (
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
        "uav2_pilot_snr_db",
    )
    bool_fields = (
        "radar_received",
        "pilot_received",
        "radar_delivered_before_use",
        "pilot_delivered_before_use",
        "uav2_pilot_received",
    )

    tol = config.e01_ref_float_tolerance
    max_abs_diff = 0.0
    field_max_diffs = {f: 0.0 for f in float_fields}
    mismatch_count = 0
    compared_rows = 0

    for case in target_cases:
        ref = e01_lookup.get((case.regime_id, case.distance_id, case.seed))
        if ref is None:
            mismatch_count += 1
            continue
        compared_rows += 1
        row_ok = True
        if ref["status"] != case.status:
            row_ok = False
        for bf in bool_fields:
            expected_bool = ref[bf] == "true"
            if bool(getattr(case, bf)) != expected_bool:
                row_ok = False
        for ff in float_fields:
            ref_str = ref[ff]
            cur_val = getattr(case, ff)
            if ref_str == "" and cur_val is None:
                continue
            if (ref_str == "") != (cur_val is None):
                row_ok = False
                continue
            diff = abs(float(cur_val) - float(ref_str))
            if diff > field_max_diffs[ff]:
                field_max_diffs[ff] = diff
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > tol:
                row_ok = False
        if not row_ok:
            mismatch_count += 1

    return {
        "checked": True,
        "reference_path": config.e01_paired_csv_relpath,
        "regime_id": config.e01_ref_regime_id,
        "use_time_s": config.e01_ref_use_time_s,
        "float_tolerance": tol,
        "compared_rows": compared_rows,
        "max_abs_diff": float(max_abs_diff),
        "mismatch_count": mismatch_count,
        "matched": compared_rows == len(target_cases) and mismatch_count == 0,
        "field_max_diffs": field_max_diffs,
        "reason": None if mismatch_count == 0 else "e01_alignment_mismatch",
    }


def audit_delayed_control(
    cases: Sequence[E02PairedCase],
    *,
    regime_id: str = "delayed_control",
    float_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Check every delayed-control row across all timestamps for exact group equality."""

    delayed = [c for c in cases if c.regime_id == regime_id]
    pairs = (
        ("shared_pred_snr_db", "masked_pred_snr_db"),
        ("shared_pred_residual_db", "masked_pred_residual_db"),
        ("shared_pred_buoy_x_m", "masked_pred_buoy_x_m"),
        ("shared_pred_buoy_y_m", "masked_pred_buoy_y_m"),
    )
    max_abs_diff = 0.0
    anomaly_count = 0
    compared_rows = 0
    for case in delayed:
        if case.status == "failed":
            anomaly_count += 1
            continue
        compared_rows += 1
        row_bad = case.radar_delivered_before_use or case.pilot_delivered_before_use
        for left_name, right_name in pairs:
            left = getattr(case, left_name)
            right = getattr(case, right_name)
            if left is None or right is None:
                row_bad = True
                continue
            diff = abs(float(left) - float(right))
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > float_tolerance:
                row_bad = True
        if row_bad:
            anomaly_count += 1

    return {
        "regime_id": regime_id,
        "float_tolerance": float_tolerance,
        "total_rows": len(delayed),
        "compared_rows": compared_rows,
        "max_abs_diff": float(max_abs_diff),
        "anomaly_count": anomaly_count,
        "exact_match": len(delayed) > 0 and compared_rows == len(delayed) and anomaly_count == 0,
    }


def _summarize_e02_cases(
    config: E02Config,
    cases: tuple[E02PairedCase, ...],
    *,
    repo_root: Path,
    code_sha: str | None,
    working_tree_dirty: bool | None,
) -> dict[str, Any]:
    by_regime: dict[str, list[E02PairedCase]] = {r.regime_id: [] for r in config.regimes}
    for item in cases:
        by_regime[item.regime_id].append(item)

    regime_summaries: dict[str, Any] = {}
    point_classifications: dict[str, list[str]] = {
        "positive_gain": [],
        "uncertain_ci_crosses_zero": [],
        "negative_gain": [],
        "exact_zero": [],
    }

    for regime in config.regimes:
        reg_cases = by_regime[regime.regime_id]
        buoy_by_time: dict[str, Any] = {}
        distances_summary: dict[str, Any] = {}

        # Deduplicated buoy position summary per (regime, use_time_s) over unique seeds.
        for pt in config.eval_schedule:
            t_key = str(int(round(pt.use_time_s)))
            t_cases = [c for c in reg_cases if abs(c.use_time_s - pt.use_time_s) <= 1e-9]
            unique_by_seed: dict[int, E02PairedCase] = {}
            for item in t_cases:
                if item.seed not in unique_by_seed:
                    unique_by_seed[item.seed] = item
                else:
                    prev = unique_by_seed[item.seed]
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
                                f"buoy position truth/prediction differed across B cells at "
                                f"regime={regime.regime_id}, t={pt.use_time_s}, seed={item.seed}"
                            )
            ordered_unique = [unique_by_seed[s] for s in sorted(unique_by_seed)]
            eval_buoy = [
                c
                for c in ordered_unique
                if c.status != "failed"
                and c.masked_pos_err_m is not None
                and c.shared_pos_err_m is not None
            ]
            pos_comp = paired_metric_comparison(
                metric="buoy_position_rmse",
                unit="m",
                masked_errors=[c.masked_pos_err_m for c in eval_buoy if c.masked_pos_err_m is not None],
                shared_errors=[c.shared_pos_err_m for c in eval_buoy if c.shared_pos_err_m is not None],
                stat_fn=_vec_rmse,
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                bootstrap_seed=config.bootstrap_seed,
            )
            radar_sample_t = (
                config.base_scenario.physical.move_duration_s + config.base_scenario.sample_offset_s
            )
            buoy_by_time[t_key] = {
                "use_step": pt.step,
                "use_time_s": pt.use_time_s,
                "radar_age_s": pt.use_time_s - radar_sample_t,
                "counts": {
                    "n_unique_seeds": len(ordered_unique),
                    "n_evaluated": len(eval_buoy),
                    "n_missing_radar": sum(1 for c in ordered_unique if not c.radar_received),
                    "n_failed": sum(1 for c in ordered_unique if c.status == "failed"),
                },
                "buoy_position_rmse_m": pos_comp.to_dict(),
            }

        for dist in config.distances:
            times_summary: dict[str, Any] = {}
            for pt in config.eval_schedule:
                t_key = str(int(round(pt.use_time_s)))
                sub = sorted(
                    [
                        c
                        for c in reg_cases
                        if c.distance_id == dist.condition_id
                        and abs(c.use_time_s - pt.use_time_s) <= 1e-9
                    ],
                    key=lambda item: item.seed,
                )
                evaluated = [
                    c
                    for c in sub
                    if c.status != "failed"
                    and c.masked_snr_err_db is not None
                    and c.shared_snr_err_db is not None
                ]
                failed = [c for c in sub if c.status == "failed"]
                missing_pilot = [c for c in sub if not c.pilot_received]
                missing_radar = [c for c in sub if not c.radar_received]
                complete_obs = [c for c in evaluated if c.pilot_received and c.radar_received]

                snr_rmse = paired_metric_comparison(
                    metric="snr_rmse",
                    unit="dB",
                    masked_errors=[c.masked_snr_err_db for c in evaluated if c.masked_snr_err_db is not None],
                    shared_errors=[c.shared_snr_err_db for c in evaluated if c.shared_snr_err_db is not None],
                    stat_fn=_vec_rmse,
                    resamples=config.bootstrap_resamples,
                    confidence=config.bootstrap_confidence,
                    bootstrap_seed=config.bootstrap_seed,
                )
                snr_mae = paired_metric_comparison(
                    metric="snr_mae",
                    unit="dB",
                    masked_errors=[c.masked_snr_err_db for c in evaluated if c.masked_snr_err_db is not None],
                    shared_errors=[c.shared_snr_err_db for c in evaluated if c.shared_snr_err_db is not None],
                    stat_fn=_vec_mae,
                    resamples=config.bootstrap_resamples,
                    confidence=config.bootstrap_confidence,
                    bootstrap_seed=config.bootstrap_seed,
                )
                res_rmse = paired_metric_comparison(
                    metric="residual_rmse",
                    unit="dB",
                    masked_errors=[c.masked_residual_err_db for c in evaluated if c.masked_residual_err_db is not None],
                    shared_errors=[c.shared_residual_err_db for c in evaluated if c.shared_residual_err_db is not None],
                    stat_fn=_vec_rmse,
                    resamples=config.bootstrap_resamples,
                    confidence=config.bootstrap_confidence,
                    bootstrap_seed=config.bootstrap_seed,
                )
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
                    bootstrap_seed=config.bootstrap_seed,
                )

                sample_case = sub[0]
                pilot_sample_t = (
                    config.base_scenario.physical.move_duration_s
                    + config.base_scenario.physical.sense_duration_s
                )
                radar_sample_t = (
                    config.base_scenario.physical.move_duration_s
                    + config.base_scenario.sample_offset_s
                )
                pilot_age_s = pt.use_time_s - pilot_sample_t
                radar_age_s = pt.use_time_s - radar_sample_t
                spatial_rho = math.exp(
                    -(sample_case.distance_ab_m ** 2)
                    / (2.0 * config.spatial_correlation_length_m ** 2)
                )
                true_temporal_rho = math.exp(-pilot_age_s / regime.true_residual_tau_s)
                map_temporal_rho = math.exp(-pilot_age_s / regime.map_residual_tau_s)

                tag = f"{regime.regime_id}/{dist.condition_id}/t={int(round(pt.use_time_s))}s (pilot_age={int(round(pilot_age_s))}s)"
                if snr_rmse.assessment in point_classifications:
                    point_classifications[snr_rmse.assessment].append(tag)

                times_summary[t_key] = {
                    "use_step": pt.step,
                    "use_time_s": pt.use_time_s,
                    "pilot_age_s": pilot_age_s,
                    "radar_age_s": radar_age_s,
                    "theoretical_spatial_corr": spatial_rho,
                    "theoretical_true_temporal_corr": true_temporal_rho,
                    "theoretical_map_temporal_corr": map_temporal_rho,
                    "theoretical_true_spatiotemporal_corr": spatial_rho * true_temporal_rho,
                    "theoretical_map_spatiotemporal_corr": spatial_rho * map_temporal_rho,
                    "counts": {
                        "n_total": len(sub),
                        "n_evaluated": len(evaluated),
                        "n_complete_obs": len(complete_obs),
                        "n_missing_pilot": len(missing_pilot),
                        "n_missing_radar": len(missing_radar),
                        "n_failed": len(failed),
                        "n_uav2_noisy_pilot_received": len(aux_cases),
                        "failure_reasons": dict(
                            sorted(Counter(c.failure_reason for c in failed if c.failure_reason).items())
                        ),
                        "pilot_missing_reasons": dict(
                            sorted(
                                Counter(
                                    c.pilot_missing_reason for c in missing_pilot if c.pilot_missing_reason
                                ).items()
                            )
                        ),
                        "radar_missing_reasons": dict(
                            sorted(
                                Counter(
                                    c.radar_missing_reason for c in missing_radar if c.radar_missing_reason
                                ).items()
                            )
                        ),
                    },
                    "metrics": {
                        "snr_rmse_db": snr_rmse.to_dict(),
                        "snr_mae_db": snr_mae.to_dict(),
                        "residual_rmse_db": res_rmse.to_dict(),
                        "auxiliary_snr_rmse_vs_uav2_noisy_pilot_db": aux_vs_uav2.to_dict(),
                    },
                }

            first_case = next(c for c in reg_cases if c.distance_id == dist.condition_id)
            distances_summary[dist.condition_id] = {
                "label": dist.label,
                "measure_cell": first_case.measure_cell,
                "eval_cell": first_case.eval_cell,
                "distance_ab_m": first_case.distance_ab_m,
                "distance_b_anchor_m": first_case.distance_b_anchor_m,
                "times": times_summary,
            }

        regime_summaries[regime.regime_id] = {
            "label": regime.label,
            "delivery_mode": regime.delivery_mode,
            "delivery_time_s": (
                config.shared_delivery_time_s
                if regime.delivery_mode == "on_time"
                else config.delayed_delivery_time_s
            ),
            "true_residual_length_m": config.spatial_correlation_length_m,
            "map_residual_length_m": config.spatial_correlation_length_m,
            "true_residual_tau_s": regime.true_residual_tau_s,
            "map_residual_tau_s": regime.map_residual_tau_s,
            "buoy_position_unique_seeds_by_time": buoy_by_time,
            "distances": distances_summary,
        }

    # Direct decay test in matched regime: early (30 s) improvement minus late (222 s) improvement.
    early_t = config.decay_early_use_time_s
    late_t = config.decay_late_use_time_s
    decay_reg_cases = by_regime[config.decay_regime_id]
    early_snr_by_seed = {
        c.seed: c
        for c in decay_reg_cases
        if c.distance_id == config.decay_distance_id
        and abs(c.use_time_s - early_t) <= 1e-9
        and c.status != "failed"
    }
    late_snr_by_seed = {
        c.seed: c
        for c in decay_reg_cases
        if c.distance_id == config.decay_distance_id
        and abs(c.use_time_s - late_t) <= 1e-9
        and c.status != "failed"
    }
    common_seeds = sorted(set(early_snr_by_seed) & set(late_snr_by_seed))

    decay_snr_rmse = paired_decay_comparison(
        metric="snr_rmse_decay_30_minus_222",
        unit="dB",
        early_use_time_s=early_t,
        late_use_time_s=late_t,
        early_masked=[early_snr_by_seed[s].masked_snr_err_db for s in common_seeds],
        early_shared=[early_snr_by_seed[s].shared_snr_err_db for s in common_seeds],
        late_masked=[late_snr_by_seed[s].masked_snr_err_db for s in common_seeds],
        late_shared=[late_snr_by_seed[s].shared_snr_err_db for s in common_seeds],
        stat_fn=_vec_rmse,
        resamples=config.bootstrap_resamples,
        confidence=config.bootstrap_confidence,
        bootstrap_seed=config.bootstrap_seed,
    )
    decay_snr_mae = paired_decay_comparison(
        metric="snr_mae_decay_30_minus_222",
        unit="dB",
        early_use_time_s=early_t,
        late_use_time_s=late_t,
        early_masked=[early_snr_by_seed[s].masked_snr_err_db for s in common_seeds],
        early_shared=[early_snr_by_seed[s].shared_snr_err_db for s in common_seeds],
        late_masked=[late_snr_by_seed[s].masked_snr_err_db for s in common_seeds],
        late_shared=[late_snr_by_seed[s].shared_snr_err_db for s in common_seeds],
        stat_fn=_vec_mae,
        resamples=config.bootstrap_resamples,
        confidence=config.bootstrap_confidence,
        bootstrap_seed=config.bootstrap_seed,
    )
    decay_res_rmse = paired_decay_comparison(
        metric="residual_rmse_decay_30_minus_222",
        unit="dB",
        early_use_time_s=early_t,
        late_use_time_s=late_t,
        early_masked=[early_snr_by_seed[s].masked_residual_err_db for s in common_seeds],
        early_shared=[early_snr_by_seed[s].shared_residual_err_db for s in common_seeds],
        late_masked=[late_snr_by_seed[s].masked_residual_err_db for s in common_seeds],
        late_shared=[late_snr_by_seed[s].shared_residual_err_db for s in common_seeds],
        stat_fn=_vec_rmse,
        resamples=config.bootstrap_resamples,
        confidence=config.bootstrap_confidence,
        bootstrap_seed=config.bootstrap_seed,
    )
    decay_buoy_pos = paired_decay_comparison(
        metric="buoy_position_rmse_decay_30_minus_222",
        unit="m",
        early_use_time_s=early_t,
        late_use_time_s=late_t,
        early_masked=[early_snr_by_seed[s].masked_pos_err_m for s in common_seeds],
        early_shared=[early_snr_by_seed[s].shared_pos_err_m for s in common_seeds],
        late_masked=[late_snr_by_seed[s].masked_pos_err_m for s in common_seeds],
        late_shared=[late_snr_by_seed[s].shared_pos_err_m for s in common_seeds],
        stat_fn=_vec_rmse,
        resamples=config.bootstrap_resamples,
        confidence=config.bootstrap_confidence,
        bootstrap_seed=config.bootstrap_seed,
    )

    e01_alignment = verify_against_e01_paired_csv(config, cases, repo_root=repo_root)
    delayed_audit = audit_delayed_control(cases)

    total_rows = len(cases)
    total_failed = sum(1 for c in cases if c.status == "failed")
    total_missing_pilot_rows = sum(1 for c in cases if not c.pilot_received)
    total_missing_radar_rows = sum(1 for c in cases if not c.radar_received)
    unique_missing_pilot_worlds = len({(c.regime_id, c.seed) for c in cases if not c.pilot_received})
    unique_missing_radar_worlds = len({(c.regime_id, c.seed) for c in cases if not c.radar_received})
    clock_cell_unverified = sum(1 for c in cases if not c.clock_and_cell_verified)
    max_env_diag_diff = max(
        (c.env_diag_max_diff_db for c in cases if c.env_diag_max_diff_db is not None),
        default=None,
    )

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
            "seed_pairing_note": "Shared world-seed resampling indices (seed 202601) preserve pairing across distances and timestamps.",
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
            "eval_schedule": [
                {
                    "use_step": pt.step,
                    "use_time_s": pt.use_time_s,
                    "pilot_age_s": pt.use_time_s
                    - (
                        config.base_scenario.physical.move_duration_s
                        + config.base_scenario.physical.sense_duration_s
                    ),
                    "radar_age_s": pt.use_time_s
                    - (
                        config.base_scenario.physical.move_duration_s
                        + config.base_scenario.sample_offset_s
                    ),
                }
                for pt in config.eval_schedule
            ],
        },
        "sample_counts": {
            "total_paired_rows": total_rows,
            "total_evaluated_rows": total_rows - total_failed,
            "total_failed_rows": total_failed,
            "total_missing_pilot_rows": total_missing_pilot_rows,
            "total_missing_radar_rows": total_missing_radar_rows,
            "unique_independent_worlds_per_regime": len(config.seeds),
            "unique_independent_regime_worlds": len(config.regimes) * len(config.seeds),
            "unique_missing_pilot_regime_worlds": unique_missing_pilot_worlds,
            "unique_missing_radar_regime_worlds": unique_missing_radar_worlds,
            "clock_and_cell_unverified_rows": clock_cell_unverified,
            "max_env_diag_diff_db": max_env_diag_diff,
        },
        "verifications": {
            "e01_30s_alignment": e01_alignment,
            "delayed_control_audit": delayed_audit,
        },
        "decay_tests": {
            "regime_id": config.decay_regime_id,
            "distance_id": config.decay_distance_id,
            "early_use_time_s": early_t,
            "late_use_time_s": late_t,
            "same_point_snr_rmse_db": decay_snr_rmse.to_dict(),
            "same_point_snr_mae_db": decay_snr_mae.to_dict(),
            "same_point_residual_rmse_db": decay_res_rmse.to_dict(),
            "buoy_position_rmse_m": decay_buoy_pos.to_dict(),
        },
        "snr_rmse_point_classifications": point_classifications,
        "regimes": regime_summaries,
        "rerun_consistency": {
            "checked": False,
            "matched": None,
            "max_abs_diff": None,
            "reason": "single_run_not_yet_compared",
        },
    }


def run_e02(
    config: E02Config,
    *,
    repo_root: Path | None = None,
    group_order: tuple[str, str] = ("shared", "masked"),
) -> E02RunResult:
    """Execute the full E02 matrix across regimes, distances, evaluation times, and seeds."""

    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    cases: list[E02PairedCase] = []
    first_dist = config.distances[0]

    for regime in config.regimes:
        estimator_scenario = scenario_for_e02(
            config,
            first_dist,
            buoy_to_uav_residual_tau_s=regime.map_residual_tau_s,
        )
        map_prior = MapPrior.from_mission(estimator_scenario)
        mapper = SpatiotemporalBeliefMap(map_prior)
        initial_belief = mapper.initial_belief()

        # Precompute public-prior-only predictions for each (distance, eval_time) once.
        masked_by_dist: dict[str, dict[float, GroupPrediction]] = {}
        for dist in config.distances:
            masked_by_dist[dist.condition_id] = {
                pt.use_time_s: _predict_from_belief_at_time(
                    map_prior,
                    mapper,
                    initial_belief,
                    eval_cell=dist.eval_cell,
                    target_buoy_id=config.target_buoy_id,
                    use_time_s=pt.use_time_s,
                )
                for pt in config.eval_schedule
            }

        gen_ref = scenario_for_e02(
            config,
            first_dist,
            buoy_to_uav_residual_tau_s=regime.true_residual_tau_s,
        )
        truth_by_seed = {
            seed: _capture_truth_schedule(config, gen_ref, seed) for seed in config.seeds
        }

        for distance in config.distances:
            for seed in config.seeds:
                cases.extend(
                    evaluate_e02_trajectory(
                        config,
                        regime,
                        distance,
                        seed,
                        group_order=group_order,
                        _map_prior=map_prior,
                        _mapper=mapper,
                        _initial_belief=initial_belief,
                        _truth_schedule=truth_by_seed[seed],
                        _masked_by_time=masked_by_dist[distance.condition_id],
                    )
                )

    code_sha = _git_head_sha(root)
    dirty = _git_is_dirty(root)
    summary = _summarize_e02_cases(
        config,
        tuple(cases),
        repo_root=root,
        code_sha=code_sha,
        working_tree_dirty=dirty,
    )
    return E02RunResult(config=config, cases=tuple(cases), summary=summary)


def compare_e02_runs(first: E02RunResult, second: E02RunResult) -> dict[str, Any]:
    """Compare two E02 runs row-by-row for exact numerical reproducibility."""

    if len(first.cases) != len(second.cases):
        return {
            "checked": True,
            "matched": False,
            "max_abs_diff": None,
            "reason": f"case_count_mismatch:{len(first.cases)}!={len(second.cases)}",
        }
    numeric_fields = (
        "actual_world_time_s",
        "actual_env_diag_time_s",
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


def write_e02_paired_csv(cases: Sequence[E02PairedCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=E02_PAIRED_CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(case.to_csv_row())


def write_e02_summary_json(summary: Mapping[str, Any], path: Path) -> None:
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


def _assessment_label(assessment: str) -> str:
    return {
        "positive_gain": "有改善（95% CI > 0）",
        "negative_gain": "出现退化（95% CI < 0）",
        "uncertain_ci_crosses_zero": "证据不确定（95% CI 含零）",
        "exact_zero": "精确为零",
        "decay_detected": "存在衰减（95% CI > 0）",
        "gain_increased": "后期高于前期（95% CI < 0）",
        "no_evaluated_samples": "无有效样本",
    }.get(assessment, assessment)


def render_e02_report_md(
    result: E02RunResult,
    *,
    reproduce_command: str,
    pytest_summary: str,
) -> str:
    """Render the Chinese E02 markdown report strictly from measured outputs."""

    s = result.summary
    cfg = result.config
    env = s["environment"]
    counts = s["sample_counts"]
    ver = s["verifications"]
    e01_ver = ver["e01_30s_alignment"]
    del_ver = ver["delayed_control_audit"]
    dec = s["decay_tests"]
    cls = s["snr_rmse_point_classifications"]
    regimes = s["regimes"]

    lines: list[str] = [
        f"# E02 共享测量时间老化实验报告（{cfg.task_version}）",
        "",
        "## 1. 元信息与复现环境",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| 任务版本 | `{s['task_version']}` |",
        f"| 实验状态 | `{s['status']}` |",
        f"| 代码提交 SHA | `{s['code_sha']}` |",
        f"| 工作区干净 | `{not bool(s['working_tree_dirty'])}` |",
        f"| 配置文件 | `{s['config_path']}`（SHA-256: `{s['config_sha256'][:16]}...`） |",
        f"| Python / 平台 | `Python {env['python_version']}` / `{env['platform']}` |",
        f"| 核心依赖版本 | `numpy {env['numpy_version']}`、`PyYAML {env['pyyaml_version']}`、`pytest {env['pytest_version']}` |",
        f"| 独立世界种子 | `{s['seeds']['start']}..{s['seeds']['end']}`（每状态 `{s['seeds']['count']}` 个独立世界，共 `{counts['unique_independent_regime_worlds']}` 个状态-世界） |",
        f"| 配对总行数与去重口径 | `paired.csv` 共 `{counts['total_paired_rows']}` 行（`4 状态 × 2 距离 × 6 时刻 × {s['seeds']['count']} 种子`）；位置误差按 `(状态, 种子, 浮标, 时刻)` 去重为每时刻 `{s['seeds']['count']}` 独立世界 |",
        f"| 成对 Bootstrap | `{s['bootstrap']['resamples']}` 次重采样，置信水平 `{int(s['bootstrap']['confidence_level'] * 100)}%`，共享种子 `{s['bootstrap']['seed']}` |",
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
        "## 2. 实验设置与核验结果",
        "",
        "- **测量与时序推进**：沿用 E01 几何与传感器参数（目标浮标锚点 `(5, 5)`，测量点 `A=(2, 1)`，评估点 `same_point=(2, 1)`（0 m）与 `near=(1, 2)`（141.4 m）均距锚点 `500.0 m`，空间相关长度固定 `200.0 m`，波束统一指向已知锚点）。第 0 步 `uav_0` 测量一次（雷达 `10.0 s`、导频 `12.0 s`），正常送达 `16.0 s`，迟到对照送达 `224.0 s`。第 1 步 `uav_0` 让出 A，`uav_1` 进入 B 并保持至第 13 步（`224.0 s`），在步 `1, 2, 3, 5, 9, 13` 对应使用时刻 `30, 46, 62, 94, 158, 222 s`（导频年龄 `18..210 s`、雷达年龄 `20..212 s`）执行评估。",
        "- **时间常数设定（仿真设置）**：浮标漂移全程固定为 `radius_m=15.0 m, sigma_m=6.0 m, tau_s=60.0 s`；链路慢变残差时间常数在地图端固定为 `60.0 s`，生成器端分别取 `60.0 s`（`matched`）、`20.0 s`（`fast_fading`）、`120.0 s`（`slow_fading`）。",
        "",
        "### 2.1 一致性与隔离核验",
        "",
        "| 核验项 | 比较数 | 浮点容差 | 最大绝对差 | 不符 / 异常数 | 核验结论 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| E01 `matched` 30 s 逐行对齐（[paired.csv](../E01/paired.csv)） | {e01_ver['compared_rows']} | {e01_ver['float_tolerance']:.1e} | {_fmt_num(e01_ver['max_abs_diff'], 12)} | {e01_ver['mismatch_count']} | `matched={e01_ver['matched']}` |",
        f"| `delayed_control` 全 6 时刻逐条核验 | {del_ver['compared_rows']} | {del_ver['float_tolerance']:.1e} | {_fmt_num(del_ver['max_abs_diff'], 12)} | {del_ver['anomaly_count']} | `exact_match={del_ver['exact_match']}` |",
        f"| 物理世界时间/位置与环境诊断对齐 | {counts['total_evaluated_rows']} | 1.0e-09 | {_fmt_num(counts['max_env_diag_diff_db'], 12)} | {counts['clock_and_cell_unverified_rows']} | `unverified_rows={counts['clock_and_cell_unverified_rows']}` |",
        "",
        f"- **全局缺测与失败统计**：全表 `{counts['total_paired_rows']}` 行中，有效评估 `{counts['total_evaluated_rows']}` 行，失败 `{counts['total_failed_rows']}` 行；导频缺测 `{counts['total_missing_pilot_rows']}` 行（对应 `{counts['unique_missing_pilot_regime_worlds']}` 个独立状态-世界因首帧导频低于门限缺测，跨 2 距离 × 6 时刻重复记录），雷达漏检 `{counts['total_missing_radar_rows']}` 行（`{counts['unique_missing_radar_regime_worlds']}` 个独立状态-世界）。所有缺测样本均回退至先验并保留在统计中。",
        "",
        "## 3. 链路预测误差随信息年龄变化（改善量 = 屏蔽组 − 共享组）",
        "",
    ]

    for regime in cfg.regimes:
        reg = regimes[regime.regime_id]
        lines.extend(
            [
                f"### 3.{cfg.regimes.index(regime) + 1} `{regime.regime_id}`（`τ_true={reg['true_residual_tau_s']:.0f} s`, `τ_map={reg['map_residual_tau_s']:.0f} s`, 送达 `{reg['delivery_time_s']:.0f} s`）",
                "",
                "| 距离组 | 使用步 / 时刻 (s) | 导频年龄 (s) | 有效/缺导频/失败 | 屏蔽 SNR RMSE (dB) | 共享 SNR RMSE (dB) | ΔSNR RMSE & 95% CI (dB) | ΔSNR MAE & 95% CI (dB) | Δ残差 RMSE & 95% CI (dB) | 数据判定 |",
                "| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | --- |",
            ]
        )
        for dist in cfg.distances:
            d_data = reg["distances"][dist.condition_id]
            for pt in cfg.eval_schedule:
                t_key = str(int(round(pt.use_time_s)))
                td = d_data["times"][t_key]
                cnt = td["counts"]
                m_rmse = td["metrics"]["snr_rmse_db"]
                m_mae = td["metrics"]["snr_mae_db"]
                m_res = td["metrics"]["residual_rmse_db"]
                lines.append(
                    f"| `{dist.condition_id}` | step {td['use_step']} / {td['use_time_s']:.0f} | "
                    f"{td['pilot_age_s']:.0f} | {cnt['n_evaluated']}/{cnt['n_missing_pilot']}/{cnt['n_failed']} | "
                    f"{_fmt_num(m_rmse['masked'])} | {_fmt_num(m_rmse['shared'])} | "
                    f"{m_rmse['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_rmse['ci_95_low'], m_rmse['ci_95_high'])} | "
                    f"{m_mae['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_mae['ci_95_low'], m_mae['ci_95_high'])} | "
                    f"{m_res['improvement_masked_minus_shared']:+.4f} {_fmt_ci(m_res['ci_95_low'], m_res['ci_95_high'])} | "
                    f"{_assessment_label(m_rmse['assessment'])} |"
                )
        lines.append("")

    lines.extend(
        [
            f"## 4. 浮标水平位置 RMSE 随雷达年龄变化（按独立世界种子去重，每时刻 N={s['seeds']['count']}）",
            "",
            "| 实验状态 | 使用步 / 时刻 (s) | 雷达年龄 (s) | 有效/缺雷达/失败 | 屏蔽位置 RMSE (m) | 共享位置 RMSE (m) | Δ位置 RMSE & 95% CI (m) | 优/平/差 | 数据判定 |",
            "| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for regime in cfg.regimes:
        bp_map = regimes[regime.regime_id]["buoy_position_unique_seeds_by_time"]
        for pt in cfg.eval_schedule:
            t_key = str(int(round(pt.use_time_s)))
            item = bp_map[t_key]
            bc = item["counts"]
            bm = item["buoy_position_rmse_m"]
            lines.append(
                f"| `{regime.regime_id}` | step {item['use_step']} / {item['use_time_s']:.0f} | "
                f"{item['radar_age_s']:.0f} | {bc['n_evaluated']}/{bc['n_missing_radar']}/{bc['n_failed']} | "
                f"{_fmt_num(bm['masked'])} | {_fmt_num(bm['shared'])} | "
                f"{bm['improvement_masked_minus_shared']:+.4f} {_fmt_ci(bm['ci_95_low'], bm['ci_95_high'])} | "
                f"{bm['n_seed_improved']}/{bm['n_seed_zero_diff']}/{bm['n_seed_worsened']} | "
                f"{_assessment_label(bm['assessment'])} |"
            )

    lines.extend(
        [
            "",
            "## 5. 收益衰减直接检验（`matched`：30 s 改善量 − 222 s 改善量，共享种子重采样索引）",
            "",
            "| 检验指标 | 30 s 改善量 | 222 s 改善量 | 衰减差值 (30 s − 222 s) | 95% 配对区间 | 样本数 | 数据判定 |",
            "| --- | ---: | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for key, label in (
        ("same_point_snr_rmse_db", "同点 SNR RMSE (dB)"),
        ("same_point_snr_mae_db", "同点 SNR MAE (dB)"),
        ("same_point_residual_rmse_db", "同点慢变残差 RMSE (dB)"),
        ("buoy_position_rmse_m", "浮标水平位置 RMSE (m)"),
    ):
        d = dec[key]
        lines.append(
            f"| {label} | {d['early_improvement']:+.4f} | {d['late_improvement']:+.4f} | "
            f"{d['decay_early_minus_late']:+.4f} | {_fmt_ci(d['ci_95_low'], d['ci_95_high'])} | "
            f"{d['n_evaluated']} | {_assessment_label(d['assessment'])} |"
        )

    def _fmt_list(items: list[str]) -> str:
        return "、".join(f"`{x}`" for x in items) if items else "无"

    lines.extend(
        [
            "",
            "## 6. 采样点分类汇总与结论说明",
            "",
            f"- **SNR RMSE 有改善采样点（95% CI > 0，共 {len(cls['positive_gain'])} 处）**：{_fmt_list(cls['positive_gain'])}。",
            f"- **SNR RMSE 证据不确定采样点（95% CI 含零，共 {len(cls['uncertain_ci_crosses_zero'])} 处）**：{_fmt_list(cls['uncertain_ci_crosses_zero'])}。",
            f"- **SNR RMSE 出现退化采样点（95% CI < 0，共 {len(cls['negative_gain'])} 处）**：{_fmt_list(cls['negative_gain'])}。",
            f"- **SNR RMSE 精确为零采样点（共 {len(cls['exact_zero'])} 处）**：{_fmt_list(cls['exact_zero'])}。",
            "- **统计口径提示**：单个采样点的 95% 区间首次包含零仅表示在该有限样本（N=100）和该离散网格点上尚不足以排除零效应，**不能据此确定精确的信息失效时刻**；时间衰减判断应以第 5 节的配对差值检验与整体年龄曲线为准。",
            "- **模型范围限定**：上述结果基于仿真 OU 时间过程与高斯观测模型，用于检验跨机信息的时间老化机制与先验时间常数失配敏感性，尚未检验网格尺度效应或实际任务准时交付收益。",
            "",
        ]
    )
    return "\n".join(lines)
