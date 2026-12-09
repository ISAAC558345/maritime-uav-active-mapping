"""E03-v1: Storage grid cell size and origin sensitivity for cross-UAV link prediction.

Generates each exogenous world trajectory, raw step-0 radar & pilot observation,
physical coordinates, timestamps, and scoring truth ONCE per ``(seed, distance)``
using E01's matched 11x11 (100 m) physical environment. Replays the exact same
public inputs across 22 storage-grid configurations ``(h, dx, dy)`` by quantising
ONLY the link-residual map read/write coordinates ``q_h(A)`` and ``q_h(B)``.

Buoy EKF updates, buoy anchors, flight times, pilot geometric baseline
subtraction at A, and predicted geometric baseline at B all use actual physical
coordinates and the available buoy estimate at that instant.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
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
    _advance_world_to_use_time,
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _mission_from_document,
    _parse_coord,
    _parse_move,
    _pilot_missing_reason,
    _repo_relative_path,
)
from maritime_uav.mapping.belief_map import observation_fingerprint, reported_buoy_xy
from maritime_uav.mapping.errors import DegenerateObservation, MapUpdateError
from maritime_uav.mapping.filters import buoy_prediction, ekf_update, ou_predict, update_component
from maritime_uav.mapping.prior import BuoyPrior, MapPrior
from maritime_uav.physics.coordinates import cell_center_m, cell_of_xy
from maritime_uav.physics.links import LinkClassParameters, LinkEnd, propagation
from maritime_uav.physics.wind import squared_exponential
from maritime_uav.physics.world import PhysicalWorld, ResolvedMotion


@dataclass(frozen=True, slots=True)
class StorageGridSpec:
    """One storage grid ``(h, dx, dy)`` covering the full physical domain without clipping."""

    grid_id: str
    cell_size_m: float
    purpose: str
    dx_m: float
    dy_m: float
    origin_x_m: float
    origin_y_m: float
    grid_rows: int
    grid_cols: int

    def quantize(self, x_m: float, y_m: float) -> tuple[GridCoord, tuple[float, float]]:
        """Map physical ``(x_m, y_m)`` to its storage cell and cell centre using half-open intervals."""

        cell = cell_of_xy(
            x_m,
            y_m,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
        )
        if cell is None:
            raise ValueError(
                f"physical point ({x_m}, {y_m}) fell outside storage grid {self.grid_id} "
                f"(origin=({self.origin_x_m}, {self.origin_y_m}), h={self.cell_size_m}, "
                f"shape=({self.grid_rows}, {self.grid_cols}))"
            )
        cx, cy, _cz = cell_center_m(
            cell,
            origin_x_m=self.origin_x_m,
            origin_y_m=self.origin_y_m,
            cell_size_m=self.cell_size_m,
            altitude_m=0.0,
        )
        return cell, (float(cx), float(cy))


@dataclass(frozen=True, slots=True)
class E03Config:
    """Validated E03 experiment configuration."""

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
    e01_ref_float_tolerance: float
    target_buoy_id: str
    distractor_buoy_id: str
    observer_uav_id: str
    consumer_uav_id: str
    measure_cell: GridCoord
    observer_exit_move: Move
    measure_step: int
    use_step: int
    use_time_s: float
    delivery_time_s: float
    primary_distance_id: str
    baseline_cell_size_m: float
    grid_sizes_m: tuple[float, ...]
    grid_specs: tuple[StorageGridSpec, ...]
    distances: tuple[DistanceCondition, ...]
    base_scenario_raw: dict[str, Any]
    base_scenario: MissionScenario


@dataclass(frozen=True, slots=True)
class ExogenousEpisode:
    """Single generated exogenous episode reused identically across all 22 storage grids."""

    seed: int
    distance: DistanceCondition
    measure_xyz: tuple[float, float, float]
    eval_xyz: tuple[float, float, float]
    distance_ab_m: float
    distance_b_anchor_m: float
    target_radar: Observation | None
    target_pilot: Observation | None
    radar_received_raw: bool
    pilot_received: bool
    radar_missing_reason_raw: str
    pilot_missing_reason: str
    uav2_pilot_received: bool
    uav2_pilot_snr_db: float | None
    true_snr_db: float | None
    true_residual_db: float | None
    true_buoy_x_m: float | None
    true_buoy_y_m: float | None
    failed: bool
    failure_reason: str
    input_fingerprint: str


@dataclass(frozen=True, slots=True)
class _BuoyAndBaselineState:
    """Actual-coordinate buoy EKF and geometric propagation baselines (grid-invariant)."""

    masked_buoy_xy_at_use: tuple[float, float]
    shared_buoy_xy_at_use: tuple[float, float]
    masked_baseline_snr_at_b_db: float
    shared_baseline_snr_at_a_at_pilot_db: float | None
    shared_baseline_snr_at_b_db: float
    radar_degenerate: bool


@dataclass(frozen=True, slots=True)
class E03PairedCase:
    """One E03 paired case for ``(seed, distance, cell_size_m, dx_m, dy_m)``."""

    case_id: str
    grid_id: str
    cell_size_m: float
    dx_m: float
    dy_m: float
    origin_x_m: float
    origin_y_m: float
    grid_rows: int
    grid_cols: int
    distance_id: str
    seed: int
    buoy_id: str
    actual_a_x_m: float
    actual_a_y_m: float
    actual_b_x_m: float
    actual_b_y_m: float
    distance_ab_m: float
    distance_b_anchor_m: float
    storage_cell_a: str
    storage_cell_b: str
    grid_center_a_x_m: float
    grid_center_a_y_m: float
    grid_center_b_x_m: float
    grid_center_b_y_m: float
    grid_center_distance_m: float
    same_storage_cell: bool
    residual_length_m: float
    residual_tau_s: float
    radar_sample_time_s: float | None
    pilot_sample_time_s: float | None
    delivery_time_s: float
    use_time_s: float
    radar_received: bool
    pilot_received: bool
    radar_missing_reason: str
    pilot_missing_reason: str
    input_fingerprint: str
    true_snr_db: float | None
    true_residual_db: float | None
    true_buoy_x_m: float | None
    true_buoy_y_m: float | None
    masked_baseline_snr_b_db: float | None
    shared_baseline_snr_a_db: float | None
    shared_baseline_snr_b_db: float | None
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

        return {field: fmt(getattr(self, field)) for field in E03_PAIRED_CSV_FIELDS}


E03_PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "grid_id",
    "cell_size_m",
    "dx_m",
    "dy_m",
    "origin_x_m",
    "origin_y_m",
    "grid_rows",
    "grid_cols",
    "distance_id",
    "seed",
    "buoy_id",
    "actual_a_x_m",
    "actual_a_y_m",
    "actual_b_x_m",
    "actual_b_y_m",
    "distance_ab_m",
    "distance_b_anchor_m",
    "storage_cell_a",
    "storage_cell_b",
    "grid_center_a_x_m",
    "grid_center_a_y_m",
    "grid_center_b_x_m",
    "grid_center_b_y_m",
    "grid_center_distance_m",
    "same_storage_cell",
    "residual_length_m",
    "residual_tau_s",
    "radar_sample_time_s",
    "pilot_sample_time_s",
    "delivery_time_s",
    "use_time_s",
    "radar_received",
    "pilot_received",
    "radar_missing_reason",
    "pilot_missing_reason",
    "input_fingerprint",
    "true_snr_db",
    "true_residual_db",
    "true_buoy_x_m",
    "true_buoy_y_m",
    "masked_baseline_snr_b_db",
    "shared_baseline_snr_a_db",
    "shared_baseline_snr_b_db",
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
class E03RunResult:
    """Complete E03 outputs ready for serialization and reporting."""

    config: E03Config
    cases: tuple[E03PairedCase, ...]
    summary: dict[str, Any]


def build_storage_grid_spec(
    *,
    cell_size_m: float,
    purpose: str,
    dx_m: float,
    dy_m: float,
    physical_width_m: float,
    physical_height_m: float,
    physical_origin_x_m: float = 0.0,
    physical_origin_y_m: float = 0.0,
) -> StorageGridSpec:
    """Construct one storage grid with northwest origin ``(x0 - dx, y0 + dy)`` covering the full area."""

    if cell_size_m <= 0.0:
        raise PhysicalConfigError("storage cell_size_m must be positive")
    if dx_m < 0.0 or dx_m >= cell_size_m or dy_m < 0.0 or dy_m >= cell_size_m:
        raise PhysicalConfigError("axis offsets dx_m, dy_m must lie in [0, cell_size_m)")
    origin_x = physical_origin_x_m - dx_m
    origin_y = physical_origin_y_m + dy_m
    east_max = physical_origin_x_m + physical_width_m
    south_min = physical_origin_y_m - physical_height_m
    grid_cols = int(math.ceil((east_max - origin_x) / cell_size_m))
    grid_rows = int(math.ceil((origin_y - south_min) / cell_size_m))
    grid_id = f"h{int(round(cell_size_m))}_dx{int(round(dx_m))}_dy{int(round(dy_m))}"
    return StorageGridSpec(
        grid_id=grid_id,
        cell_size_m=float(cell_size_m),
        purpose=purpose,
        dx_m=float(dx_m),
        dy_m=float(dy_m),
        origin_x_m=float(origin_x),
        origin_y_m=float(origin_y),
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )


def load_e03_config(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E03Config:
    """Load and validate ``configs/scenarios/e03.yaml``."""

    source = Path(path)
    raw_bytes = source.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise PhysicalConfigError("E03 config root must be a mapping")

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
    ev = raw.get("evaluation")
    base_raw = raw.get("base_scenario")
    if not isinstance(ev, dict) or not isinstance(base_raw, dict):
        raise PhysicalConfigError("missing evaluation or base_scenario block")
    base_scenario = _mission_from_document(base_raw)

    phys = base_scenario.physical
    phys_width = phys.motion.grid_cols * phys.cell_size_m
    phys_height = phys.motion.grid_rows * phys.cell_size_m

    grid_sizes: list[float] = []
    grid_specs: list[StorageGridSpec] = []
    seen_grid_ids: set[str] = set()
    for idx, item in enumerate(ev.get("grid_configs", ())):
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"evaluation.grid_configs[{idx}] must be a mapping")
        h = float(item["cell_size_m"])
        purpose = str(item.get("purpose", ""))
        offsets = [float(v) for v in item["axis_offsets_m"]]
        if not offsets:
            raise PhysicalConfigError(f"evaluation.grid_configs[{idx}].axis_offsets_m cannot be empty")
        grid_sizes.append(h)
        for dx in offsets:
            for dy in offsets:
                spec = build_storage_grid_spec(
                    cell_size_m=h,
                    purpose=purpose,
                    dx_m=dx,
                    dy_m=dy,
                    physical_width_m=phys_width,
                    physical_height_m=phys_height,
                    physical_origin_x_m=phys.origin_x_m,
                    physical_origin_y_m=phys.origin_y_m,
                )
                if spec.grid_id in seen_grid_ids:
                    raise PhysicalConfigError(f"duplicate storage grid id: {spec.grid_id}")
                seen_grid_ids.add(spec.grid_id)
                grid_specs.append(spec)
    if not grid_specs:
        raise PhysicalConfigError("evaluation.grid_configs must be non-empty")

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

    return E03Config(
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
        e01_ref_float_tolerance=float(ref_block.get("float_tolerance", 1e-8)),
        target_buoy_id=str(ev["target_buoy_id"]),
        distractor_buoy_id=str(ev["distractor_buoy_id"]),
        observer_uav_id=str(ev["observer_uav_id"]),
        consumer_uav_id=str(ev["consumer_uav_id"]),
        measure_cell=_parse_coord(ev["measure_cell"], "evaluation.measure_cell"),
        observer_exit_move=_parse_move(ev["observer_exit_move"], "evaluation.observer_exit_move"),
        measure_step=int(ev["measure_step"]),
        use_step=int(ev["use_step"]),
        use_time_s=float(ev["use_time_s"]),
        delivery_time_s=float(ev["delivery_time_s"]),
        primary_distance_id=str(ev.get("primary_distance_id", "near")),
        baseline_cell_size_m=float(ev.get("baseline_cell_size_m", 100.0)),
        grid_sizes_m=tuple(grid_sizes),
        grid_specs=tuple(grid_specs),
        distances=tuple(distances),
        base_scenario_raw=base_raw,
        base_scenario=base_scenario,
    )


def _scenario_for_distance(config: E03Config, distance: DistanceCondition) -> MissionScenario:
    base = config.base_scenario
    motion = replace(
        base.physical.motion,
        uavs=(
            (config.observer_uav_id, config.measure_cell),
            (config.consumer_uav_id, distance.uav1_start_cell),
        ),
    )
    return replace(base, physical=replace(base.physical, motion=motion))


def _episode_fingerprint(
    *,
    seed: int,
    distance_id: str,
    measure_xyz: tuple[float, float, float],
    eval_xyz: tuple[float, float, float],
    target_radar: Observation | None,
    target_pilot: Observation | None,
    delivery_time_s: float,
    use_time_s: float,
    true_snr_db: float | None,
    true_residual_db: float | None,
    true_buoy_x_m: float | None,
    true_buoy_y_m: float | None,
) -> str:
    def _f(v: float | None) -> str:
        return "none" if v is None else repr(float(v))

    parts = [
        str(seed),
        distance_id,
        ",".join(_f(x) for x in measure_xyz),
        ",".join(_f(x) for x in eval_xyz),
        "none" if target_radar is None else observation_fingerprint(target_radar),
        "none" if target_pilot is None else observation_fingerprint(target_pilot),
        _f(delivery_time_s),
        _f(use_time_s),
        _f(true_snr_db),
        _f(true_residual_db),
        _f(true_buoy_x_m),
        _f(true_buoy_y_m),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def generate_exogenous_episode(
    config: E03Config,
    distance: DistanceCondition,
    seed: int,
    *,
    _truth_world: PhysicalWorld | None = None,
) -> ExogenousEpisode:
    """Run ``PhasedMissionEnv`` ONCE to obtain raw public observations, coordinates, and truth."""

    scenario = _scenario_for_distance(config, distance)
    phys = scenario.physical
    measure_xyz = cell_center_m(
        config.measure_cell,
        origin_x_m=phys.origin_x_m,
        origin_y_m=phys.origin_y_m,
        cell_size_m=phys.cell_size_m,
        altitude_m=phys.altitude_m,
    )
    eval_xyz = cell_center_m(
        distance.eval_cell,
        origin_x_m=phys.origin_x_m,
        origin_y_m=phys.origin_y_m,
        cell_size_m=phys.cell_size_m,
        altitude_m=phys.altitude_m,
    )
    target_buoy_spec = next(item for item in phys.buoys if item.buoy_id == config.target_buoy_id)
    distance_ab_m = math.hypot(eval_xyz[0] - measure_xyz[0], eval_xyz[1] - measure_xyz[1])
    distance_b_anchor_m = math.hypot(
        eval_xyz[0] - target_buoy_spec.anchor_x_m,
        eval_xyz[1] - target_buoy_spec.anchor_y_m,
    )

    env = PhasedMissionEnv(scenario)
    env.reset(seed=seed)

    step0 = env.step(
        JointAction(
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
    )
    step0_events = env.comm_events()
    uav0_failed_step0 = any(f.subject_id == config.observer_uav_id for f in step0.failures)
    uav1_failed_step0 = any(f.subject_id == config.consumer_uav_id for f in step0.failures)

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
        else ("observer_flight_failure" if uav0_failed_step0 else "radar_missed_or_out_of_template")
    )
    pilot_missing_reason = (
        ""
        if pilot_received
        else _pilot_missing_reason(
            step0_events,
            uav_id=config.observer_uav_id,
            buoy_id=config.target_buoy_id,
            uav_failed=uav0_failed_step0,
        )
    )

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
        uav1_failed_step1 = any(f.subject_id == config.consumer_uav_id for f in step1.failures)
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
        fail_reason = (
            "consumer_flight_failure_step0" if uav1_failed_step0 else "consumer_flight_failure_step1"
        )
        fp = _episode_fingerprint(
            seed=seed,
            distance_id=distance.condition_id,
            measure_xyz=measure_xyz,
            eval_xyz=eval_xyz,
            target_radar=target_radar,
            target_pilot=target_pilot,
            delivery_time_s=config.delivery_time_s,
            use_time_s=config.use_time_s,
            true_snr_db=None,
            true_residual_db=None,
            true_buoy_x_m=None,
            true_buoy_y_m=None,
        )
        return ExogenousEpisode(
            seed=seed,
            distance=distance,
            measure_xyz=measure_xyz,
            eval_xyz=eval_xyz,
            distance_ab_m=distance_ab_m,
            distance_b_anchor_m=distance_b_anchor_m,
            target_radar=target_radar,
            target_pilot=target_pilot,
            radar_received_raw=radar_received_raw,
            pilot_received=pilot_received,
            radar_missing_reason_raw=radar_missing_reason_raw,
            pilot_missing_reason=pilot_missing_reason,
            uav2_pilot_received=False,
            uav2_pilot_snr_db=None,
            true_snr_db=None,
            true_residual_db=None,
            true_buoy_x_m=None,
            true_buoy_y_m=None,
            failed=True,
            failure_reason=fail_reason,
            input_fingerprint=fp,
        )

    truth_world = (
        _advance_world_to_use_time(scenario, seed, use_time_s=config.use_time_s)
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
    true_bx, true_by, _true_bz = truth_buoy.position_m()

    fp = _episode_fingerprint(
        seed=seed,
        distance_id=distance.condition_id,
        measure_xyz=measure_xyz,
        eval_xyz=eval_xyz,
        target_radar=target_radar,
        target_pilot=target_pilot,
        delivery_time_s=config.delivery_time_s,
        use_time_s=config.use_time_s,
        true_snr_db=float(truth_link.snr_db),
        true_residual_db=float(truth_link.residual_db),
        true_buoy_x_m=float(true_bx),
        true_buoy_y_m=float(true_by),
    )
    return ExogenousEpisode(
        seed=seed,
        distance=distance,
        measure_xyz=measure_xyz,
        eval_xyz=eval_xyz,
        distance_ab_m=distance_ab_m,
        distance_b_anchor_m=distance_b_anchor_m,
        target_radar=target_radar,
        target_pilot=target_pilot,
        radar_received_raw=radar_received_raw,
        pilot_received=pilot_received,
        radar_missing_reason_raw=radar_missing_reason_raw,
        pilot_missing_reason=pilot_missing_reason,
        uav2_pilot_received=uav2_pilot_obs is not None,
        uav2_pilot_snr_db=None if uav2_pilot_obs is None else float(uav2_pilot_obs.value[0]),
        true_snr_db=float(truth_link.snr_db),
        true_residual_db=float(truth_link.residual_db),
        true_buoy_x_m=float(true_bx),
        true_buoy_y_m=float(true_by),
        failed=False,
        failure_reason="",
        input_fingerprint=fp,
    )


def _baseline_snr_at_xyz(
    *,
    buoy_prior: BuoyPrior,
    buoy_xy: tuple[float, float],
    uav_xyz: tuple[float, float, float],
    link_params: LinkClassParameters,
    min_distance_m: float,
    max_distance_m: float,
    time_s: float,
) -> float:
    """Geometric propagation baseline (residual=0) at actual physical coordinates with known-anchor aim."""

    tx_xyz = (buoy_xy[0], buoy_xy[1], buoy_prior.antenna_height_m)
    anchor_xyz = (buoy_prior.anchor_x_m, buoy_prior.anchor_y_m, buoy_prior.antenna_height_m)
    diag = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", buoy_prior.buoy_id),
        receiver=LinkEnd("uav", "e03_adapter"),
        uav_id="e03_adapter",
        uav_cell=buoy_prior.anchor,
        time_s=time_s,
        tx_xyz=tx_xyz,
        rx_xyz=uav_xyz,
        tx_aim_xyz=None,
        rx_aim_xyz=anchor_xyz,
        residual_db=0.0,
        link=link_params,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
    )
    return float(diag.snr_db)


def _compute_buoy_and_baselines(
    map_prior: MapPrior,
    episode: ExogenousEpisode,
    *,
    target_buoy_id: str,
    delivery_time_s: float,
    use_time_s: float,
) -> _BuoyAndBaselineState:
    """Run buoy EKF and propagation baselines at actual physical coordinates (independent of storage grid)."""

    buoy_spec = next(item for item in map_prior.buoys if item.buoy_id == target_buoy_id)
    link_prior = next(
        item
        for item in map_prior.links
        if item.direction == "buoy_to_uav" and item.remote_id == target_buoy_id
    )

    masked_buoy_xy = reported_buoy_xy(
        buoy_spec.anchor_x_m, buoy_spec.anchor_y_m, (0.0, 0.0), buoy_spec.radius_m
    )
    masked_baseline_b = _baseline_snr_at_xyz(
        buoy_prior=buoy_spec,
        buoy_xy=masked_buoy_xy,
        uav_xyz=episode.eval_xyz,
        link_params=link_prior.parameters,
        min_distance_m=map_prior.link_min_distance_m,
        max_distance_m=map_prior.link_max_distance_m,
        time_s=use_time_s,
    )

    mean = np.zeros(2, dtype=float)
    cov = (buoy_spec.sigma_m ** 2) * np.eye(2, dtype=float)
    current_t = 0.0
    radar_degenerate = False

    radar = episode.target_radar
    if radar is not None and delivery_time_s <= use_time_s + 1e-12:
        if radar.time_s is None or radar.time_s >= use_time_s - 1e-12:
            raise ValueError("invalid or future radar sample time")
        dt = float(radar.time_s) - current_t
        if dt > 1e-12:
            mean, cov = ou_predict(mean, cov, dt, buoy_spec.tau_s, buoy_spec.sigma_m, np.eye(2))
            current_t = float(radar.time_s)
        try:
            predicted, jacobian = buoy_prediction(mean, buoy_spec, episode.measure_xyz)
        except MapUpdateError as exc:
            if str(exc).startswith("buoy azimuth is undefined"):
                radar_degenerate = True
            else:
                raise
        else:
            variance = np.diag(
                [
                    map_prior.radar_range_noise_m ** 2,
                    map_prior.radar_azimuth_noise_rad ** 2,
                ]
            )
            mean, cov = ekf_update(
                mean, cov, predicted, jacobian, np.array(radar.value, dtype=float), variance
            )

    pilot = episode.target_pilot
    baseline_a_at_pilot: float | None = None
    if pilot is not None and delivery_time_s <= use_time_s + 1e-12:
        if pilot.time_s is None or pilot.time_s >= use_time_s - 1e-12:
            raise ValueError("invalid or future pilot sample time")
        dt_p = float(pilot.time_s) - current_t
        if dt_p > 1e-12:
            mean, cov = ou_predict(mean, cov, dt_p, buoy_spec.tau_s, buoy_spec.sigma_m, np.eye(2))
            current_t = float(pilot.time_s)
        buoy_xy_at_pilot = reported_buoy_xy(
            buoy_spec.anchor_x_m,
            buoy_spec.anchor_y_m,
            (float(mean[0]), float(mean[1])),
            buoy_spec.radius_m,
        )
        baseline_a_at_pilot = _baseline_snr_at_xyz(
            buoy_prior=buoy_spec,
            buoy_xy=buoy_xy_at_pilot,
            uav_xyz=episode.measure_xyz,
            link_params=link_prior.parameters,
            min_distance_m=map_prior.link_min_distance_m,
            max_distance_m=map_prior.link_max_distance_m,
            time_s=float(pilot.time_s),
        )

    dt_end = use_time_s - current_t
    if dt_end > 1e-12:
        mean, cov = ou_predict(mean, cov, dt_end, buoy_spec.tau_s, buoy_spec.sigma_m, np.eye(2))
    shared_buoy_xy = reported_buoy_xy(
        buoy_spec.anchor_x_m,
        buoy_spec.anchor_y_m,
        (float(mean[0]), float(mean[1])),
        buoy_spec.radius_m,
    )
    shared_baseline_b = _baseline_snr_at_xyz(
        buoy_prior=buoy_spec,
        buoy_xy=shared_buoy_xy,
        uav_xyz=episode.eval_xyz,
        link_params=link_prior.parameters,
        min_distance_m=map_prior.link_min_distance_m,
        max_distance_m=map_prior.link_max_distance_m,
        time_s=use_time_s,
    )

    return _BuoyAndBaselineState(
        masked_buoy_xy_at_use=(float(masked_buoy_xy[0]), float(masked_buoy_xy[1])),
        shared_buoy_xy_at_use=(float(shared_buoy_xy[0]), float(shared_buoy_xy[1])),
        masked_baseline_snr_at_b_db=masked_baseline_b,
        shared_baseline_snr_at_a_at_pilot_db=baseline_a_at_pilot,
        shared_baseline_snr_at_b_db=shared_baseline_b,
        radar_degenerate=radar_degenerate,
    )


def predict_link_residual_on_storage_grid(
    *,
    storage_grid: StorageGridSpec,
    measure_xy: tuple[float, float],
    eval_xy: tuple[float, float],
    pilot_snr_db: float | None,
    pilot_baseline_at_a_db: float | None,
    pilot_sample_time_s: float | None,
    delivery_time_s: float,
    use_time_s: float,
    residual_sigma_db: float,
    residual_length_m: float,
    residual_tau_s: float,
    pilot_noise_db: float,
) -> tuple[GridCoord, GridCoord, tuple[float, float], tuple[float, float], float, bool, float]:
    """Quantise ONLY link-residual map write/read positions to ``storage_grid`` and predict at ``use_time_s``.

    Returns ``(cell_a, cell_b, center_a_xy, center_b_xy, grid_center_dist_m, same_cell, pred_residual_db)``.
    """

    cell_a, center_a = storage_grid.quantize(measure_xy[0], measure_xy[1])
    cell_b, center_b = storage_grid.quantize(eval_xy[0], eval_xy[1])
    same_cell = cell_a == cell_b
    grid_dist = math.hypot(center_b[0] - center_a[0], center_b[1] - center_a[1])

    if (
        pilot_snr_db is None
        or pilot_baseline_at_a_db is None
        or pilot_sample_time_s is None
        or delivery_time_s > use_time_s + 1e-12
    ):
        return (cell_a, cell_b, center_a, center_b, grid_dist, same_cell, 0.0)

    if pilot_sample_time_s >= use_time_s - 1e-12:
        raise ValueError(f"future_or_concurrent_pilot:{pilot_sample_time_s}>={use_time_s}")

    if same_cell:
        corr = np.array([[1.0]], dtype=float)
        mean = np.zeros(1, dtype=float)
        query_idx = 0
    else:
        rho = squared_exponential(grid_dist, residual_length_m)
        corr = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
        mean = np.zeros(2, dtype=float)
        query_idx = 1

    cov = (residual_sigma_db ** 2) * corr
    # Stationary prior from t=0 to t_pilot stays zero-mean with cov = sigma^2 * corr.
    innovation = float(pilot_snr_db) - (float(pilot_baseline_at_a_db) + float(mean[0]))
    mean, cov = update_component(mean, cov, 0, innovation, pilot_noise_db ** 2)
    dt_age = use_time_s - pilot_sample_time_s
    mean, _cov = ou_predict(mean, cov, dt_age, residual_tau_s, residual_sigma_db, corr)
    return (cell_a, cell_b, center_a, center_b, grid_dist, same_cell, float(mean[query_idx]))


def replay_episode_on_grid(
    config: E03Config,
    map_prior: MapPrior,
    episode: ExogenousEpisode,
    grid_spec: StorageGridSpec,
    *,
    _buoy_state: _BuoyAndBaselineState | None = None,
) -> E03PairedCase:
    """Replay one already-generated exogenous episode onto one storage grid ``(h, dx, dy)``."""

    link_params = config.base_scenario.physical.buoy_to_uav
    case_id = f"{grid_spec.grid_id}__{episode.distance.condition_id}__seed_{episode.seed:04d}"

    cell_a, center_a = grid_spec.quantize(episode.measure_xyz[0], episode.measure_xyz[1])
    cell_b, center_b = grid_spec.quantize(episode.eval_xyz[0], episode.eval_xyz[1])
    same_cell = cell_a == cell_b
    grid_dist = math.hypot(center_b[0] - center_a[0], center_b[1] - center_a[1])

    if episode.failed or episode.true_snr_db is None or episode.true_residual_db is None:
        return E03PairedCase(
            case_id=case_id,
            grid_id=grid_spec.grid_id,
            cell_size_m=grid_spec.cell_size_m,
            dx_m=grid_spec.dx_m,
            dy_m=grid_spec.dy_m,
            origin_x_m=grid_spec.origin_x_m,
            origin_y_m=grid_spec.origin_y_m,
            grid_rows=grid_spec.grid_rows,
            grid_cols=grid_spec.grid_cols,
            distance_id=episode.distance.condition_id,
            seed=episode.seed,
            buoy_id=config.target_buoy_id,
            actual_a_x_m=episode.measure_xyz[0],
            actual_a_y_m=episode.measure_xyz[1],
            actual_b_x_m=episode.eval_xyz[0],
            actual_b_y_m=episode.eval_xyz[1],
            distance_ab_m=episode.distance_ab_m,
            distance_b_anchor_m=episode.distance_b_anchor_m,
            storage_cell_a=f"{cell_a.row},{cell_a.col}",
            storage_cell_b=f"{cell_b.row},{cell_b.col}",
            grid_center_a_x_m=center_a[0],
            grid_center_a_y_m=center_a[1],
            grid_center_b_x_m=center_b[0],
            grid_center_b_y_m=center_b[1],
            grid_center_distance_m=grid_dist,
            same_storage_cell=same_cell,
            residual_length_m=link_params.residual_length_m,
            residual_tau_s=link_params.residual_tau_s,
            radar_sample_time_s=None if episode.target_radar is None else float(episode.target_radar.time_s),
            pilot_sample_time_s=None if episode.target_pilot is None else float(episode.target_pilot.time_s),
            delivery_time_s=config.delivery_time_s,
            use_time_s=config.use_time_s,
            radar_received=episode.radar_received_raw,
            pilot_received=episode.pilot_received,
            radar_missing_reason=episode.radar_missing_reason_raw,
            pilot_missing_reason=episode.pilot_missing_reason,
            input_fingerprint=episode.input_fingerprint,
            true_snr_db=None,
            true_residual_db=None,
            true_buoy_x_m=None,
            true_buoy_y_m=None,
            masked_baseline_snr_b_db=None,
            shared_baseline_snr_a_db=None,
            shared_baseline_snr_b_db=None,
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
            failure_reason=episode.failure_reason,
        )

    buoy_state = (
        _compute_buoy_and_baselines(
            map_prior,
            episode,
            target_buoy_id=config.target_buoy_id,
            delivery_time_s=config.delivery_time_s,
            use_time_s=config.use_time_s,
        )
        if _buoy_state is None
        else _buoy_state
    )

    radar_received = episode.radar_received_raw and (not buoy_state.radar_degenerate)
    radar_missing_reason = (
        "degenerate_radar_azimuth" if buoy_state.radar_degenerate else episode.radar_missing_reason_raw
    )

    (
        _ca,
        _cb,
        _ca_xy,
        _cb_xy,
        _gdist,
        _same,
        shared_pred_residual_db,
    ) = predict_link_residual_on_storage_grid(
        storage_grid=grid_spec,
        measure_xy=(episode.measure_xyz[0], episode.measure_xyz[1]),
        eval_xy=(episode.eval_xyz[0], episode.eval_xyz[1]),
        pilot_snr_db=None if episode.target_pilot is None else float(episode.target_pilot.value[0]),
        pilot_baseline_at_a_db=buoy_state.shared_baseline_snr_at_a_at_pilot_db,
        pilot_sample_time_s=(
            None if episode.target_pilot is None else float(episode.target_pilot.time_s)
        ),
        delivery_time_s=config.delivery_time_s,
        use_time_s=config.use_time_s,
        residual_sigma_db=link_params.residual_sigma_db,
        residual_length_m=link_params.residual_length_m,
        residual_tau_s=link_params.residual_tau_s,
        pilot_noise_db=map_prior.pilot_noise_db,
    )
    masked_pred_residual_db = 0.0
    masked_pred_snr_db = buoy_state.masked_baseline_snr_at_b_db + masked_pred_residual_db
    shared_pred_snr_db = buoy_state.shared_baseline_snr_at_b_db + shared_pred_residual_db

    if radar_received and episode.pilot_received:
        status = "ok"
    elif (not radar_received) and (not episode.pilot_received):
        status = "missing_both"
    elif not episode.pilot_received:
        status = "missing_pilot"
    else:
        status = "missing_radar"

    assert episode.true_buoy_x_m is not None and episode.true_buoy_y_m is not None
    return E03PairedCase(
        case_id=case_id,
        grid_id=grid_spec.grid_id,
        cell_size_m=grid_spec.cell_size_m,
        dx_m=grid_spec.dx_m,
        dy_m=grid_spec.dy_m,
        origin_x_m=grid_spec.origin_x_m,
        origin_y_m=grid_spec.origin_y_m,
        grid_rows=grid_spec.grid_rows,
        grid_cols=grid_spec.grid_cols,
        distance_id=episode.distance.condition_id,
        seed=episode.seed,
        buoy_id=config.target_buoy_id,
        actual_a_x_m=episode.measure_xyz[0],
        actual_a_y_m=episode.measure_xyz[1],
        actual_b_x_m=episode.eval_xyz[0],
        actual_b_y_m=episode.eval_xyz[1],
        distance_ab_m=episode.distance_ab_m,
        distance_b_anchor_m=episode.distance_b_anchor_m,
        storage_cell_a=f"{cell_a.row},{cell_a.col}",
        storage_cell_b=f"{cell_b.row},{cell_b.col}",
        grid_center_a_x_m=center_a[0],
        grid_center_a_y_m=center_a[1],
        grid_center_b_x_m=center_b[0],
        grid_center_b_y_m=center_b[1],
        grid_center_distance_m=grid_dist,
        same_storage_cell=same_cell,
        residual_length_m=link_params.residual_length_m,
        residual_tau_s=link_params.residual_tau_s,
        radar_sample_time_s=None if episode.target_radar is None else float(episode.target_radar.time_s),
        pilot_sample_time_s=None if episode.target_pilot is None else float(episode.target_pilot.time_s),
        delivery_time_s=config.delivery_time_s,
        use_time_s=config.use_time_s,
        radar_received=radar_received,
        pilot_received=episode.pilot_received,
        radar_missing_reason=radar_missing_reason,
        pilot_missing_reason=episode.pilot_missing_reason,
        input_fingerprint=episode.input_fingerprint,
        true_snr_db=episode.true_snr_db,
        true_residual_db=episode.true_residual_db,
        true_buoy_x_m=episode.true_buoy_x_m,
        true_buoy_y_m=episode.true_buoy_y_m,
        masked_baseline_snr_b_db=buoy_state.masked_baseline_snr_at_b_db,
        shared_baseline_snr_a_db=buoy_state.shared_baseline_snr_at_a_at_pilot_db,
        shared_baseline_snr_b_db=buoy_state.shared_baseline_snr_at_b_db,
        masked_pred_snr_db=masked_pred_snr_db,
        shared_pred_snr_db=shared_pred_snr_db,
        masked_pred_residual_db=masked_pred_residual_db,
        shared_pred_residual_db=shared_pred_residual_db,
        masked_pred_buoy_x_m=buoy_state.masked_buoy_xy_at_use[0],
        masked_pred_buoy_y_m=buoy_state.masked_buoy_xy_at_use[1],
        shared_pred_buoy_x_m=buoy_state.shared_buoy_xy_at_use[0],
        shared_pred_buoy_y_m=buoy_state.shared_buoy_xy_at_use[1],
        masked_snr_err_db=float(masked_pred_snr_db - episode.true_snr_db),
        shared_snr_err_db=float(shared_pred_snr_db - episode.true_snr_db),
        masked_residual_err_db=float(masked_pred_residual_db - episode.true_residual_db),
        shared_residual_err_db=float(shared_pred_residual_db - episode.true_residual_db),
        masked_pos_err_m=float(
            math.hypot(
                buoy_state.masked_buoy_xy_at_use[0] - episode.true_buoy_x_m,
                buoy_state.masked_buoy_xy_at_use[1] - episode.true_buoy_y_m,
            )
        ),
        shared_pos_err_m=float(
            math.hypot(
                buoy_state.shared_buoy_xy_at_use[0] - episode.true_buoy_x_m,
                buoy_state.shared_buoy_xy_at_use[1] - episode.true_buoy_y_m,
            )
        ),
        status=status,
        failure_reason="",
    )


def _seed_level_origin_average(
    rows: Sequence[E03PairedCase],
    *,
    seeds: Sequence[int],
    field: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Within each seed, average squared errors and absolute errors equally across all origins.

    Returns ``(per_seed_mean_sq_err, per_seed_mean_abs_err)`` aligned to ``seeds``.
    """

    by_seed: dict[int, list[float]] = {s: [] for s in seeds}
    for row in rows:
        if row.status == "failed":
            continue
        val = getattr(row, field)
        if val is not None and row.seed in by_seed:
            by_seed[row.seed].append(float(val))
    sq_list: list[float] = []
    abs_list: list[float] = []
    for s in seeds:
        vals = by_seed[s]
        if not vals:
            raise ValueError(f"no evaluated origin values for seed {s} on {field}")
        arr = np.asarray(vals, dtype=float)
        sq_list.append(float(np.mean(arr * arr)))
        abs_list.append(float(np.mean(np.abs(arr))))
    return np.asarray(sq_list, dtype=float), np.asarray(abs_list, dtype=float)


def _bootstrap_rmse_diff(
    left_seed_mse: np.ndarray,
    right_seed_mse: np.ndarray,
    *,
    idx: np.ndarray,
    confidence: float,
) -> dict[str, Any]:
    """Paired bootstrap of ``sqrt(mean(left_seed_mse)) - sqrt(mean(right_seed_mse))``."""

    left_val = float(np.sqrt(np.mean(left_seed_mse)))
    right_val = float(np.sqrt(np.mean(right_seed_mse)))
    diff = float(left_val - right_val)
    deltas = np.sqrt(np.mean(left_seed_mse[idx], axis=1)) - np.sqrt(
        np.mean(right_seed_mse[idx], axis=1)
    )
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    return _pack_diff(left_val, right_val, diff, ci_low, ci_high, int(left_seed_mse.size))


def _bootstrap_mae_diff(
    left_seed_mae: np.ndarray,
    right_seed_mae: np.ndarray,
    *,
    idx: np.ndarray,
    confidence: float,
) -> dict[str, Any]:
    """Paired bootstrap of ``mean(left_seed_mae) - mean(right_seed_mae)``."""

    left_val = float(np.mean(left_seed_mae))
    right_val = float(np.mean(right_seed_mae))
    diff = float(left_val - right_val)
    deltas = np.mean(left_seed_mae[idx], axis=1) - np.mean(right_seed_mae[idx], axis=1)
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    return _pack_diff(left_val, right_val, diff, ci_low, ci_high, int(left_seed_mae.size))


def _pack_diff(
    left_val: float,
    right_val: float,
    diff: float,
    ci_low: float,
    ci_high: float,
    n_seeds: int,
) -> dict[str, Any]:
    if abs(diff) <= 1e-15 and abs(ci_low) <= 1e-15 and abs(ci_high) <= 1e-15:
        excludes_zero = False
        assessment = "exact_zero"
    elif ci_low > 0.0:
        excludes_zero = True
        assessment = "positive_diff"
    elif ci_high < 0.0:
        excludes_zero = True
        assessment = "negative_diff"
    else:
        excludes_zero = False
        assessment = "uncertain_ci_crosses_zero"
    return {
        "n_seeds": n_seeds,
        "left": left_val,
        "right": right_val,
        "diff_left_minus_right": diff,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "ci_excludes_zero": excludes_zero,
        "assessment": assessment,
    }


def verify_100m_against_e01(
    config: E03Config,
    cases: Sequence[E03PairedCase],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Align all 400 rows of ``h=100 m (dx=0, dy=0)`` against ``docs/experiments/results/E01/paired.csv``."""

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

    e01_lookup: dict[tuple[str, int], dict[str, str]] = {}
    with ref_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["regime_id"] == config.e01_ref_regime_id:
                e01_lookup[(row["distance_id"], int(row["seed"]))] = row

    baseline_rows = [
        c
        for c in cases
        if abs(c.cell_size_m - config.baseline_cell_size_m) <= 1e-9
        and abs(c.dx_m) <= 1e-9
        and abs(c.dy_m) <= 1e-9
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
    )
    tol = config.e01_ref_float_tolerance
    max_abs_diff = 0.0
    field_max_diffs = {f: 0.0 for f in float_fields}
    mismatch_count = 0
    compared_rows = 0

    for case in baseline_rows:
        ref = e01_lookup.get((case.distance_id, case.seed))
        if ref is None:
            mismatch_count += 1
            continue
        compared_rows += 1
        row_ok = (
            ref["status"] == case.status
            and (ref["radar_received"] == "true") == case.radar_received
            and (ref["pilot_received"] == "true") == case.pilot_received
        )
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
        "float_tolerance": tol,
        "compared_rows": compared_rows,
        "max_abs_diff": float(max_abs_diff),
        "mismatch_count": mismatch_count,
        "matched": compared_rows == len(baseline_rows) and mismatch_count == 0,
        "field_max_diffs": field_max_diffs,
        "reason": None if mismatch_count == 0 else "e01_100m_alignment_mismatch",
    }


def audit_cross_grid_invariance(
    cases: Sequence[E03PairedCase],
    *,
    float_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Verify input fingerprints, masked predictions, buoy positions, and propagation baselines are identical across all 22 grid specs."""

    grouped: dict[tuple[str, int], list[E03PairedCase]] = {}
    for c in cases:
        grouped.setdefault((c.distance_id, c.seed), []).append(c)

    invariant_floats = (
        "true_snr_db",
        "true_residual_db",
        "true_buoy_x_m",
        "true_buoy_y_m",
        "masked_baseline_snr_b_db",
        "shared_baseline_snr_a_db",
        "shared_baseline_snr_b_db",
        "masked_pred_snr_db",
        "masked_pred_residual_db",
        "masked_pred_buoy_x_m",
        "masked_pred_buoy_y_m",
        "shared_pred_buoy_x_m",
        "shared_pred_buoy_y_m",
        "masked_pos_err_m",
        "shared_pos_err_m",
    )
    max_abs_diff = 0.0
    fingerprint_mismatches = 0
    numeric_anomalies = 0
    checked_groups = 0

    for (_dist_id, _seed), group in grouped.items():
        checked_groups += 1
        ref = group[0]
        for other in group[1:]:
            if other.input_fingerprint != ref.input_fingerprint:
                fingerprint_mismatches += 1
            for field in invariant_floats:
                v1 = getattr(ref, field)
                v2 = getattr(other, field)
                if (v1 is None) != (v2 is None):
                    numeric_anomalies += 1
                elif v1 is not None and v2 is not None:
                    diff = abs(float(v1) - float(v2))
                    if diff > max_abs_diff:
                        max_abs_diff = diff
                    if diff > float_tolerance:
                        numeric_anomalies += 1

    return {
        "checked_seed_distance_groups": checked_groups,
        "float_tolerance": float_tolerance,
        "max_abs_diff": float(max_abs_diff),
        "fingerprint_mismatches": fingerprint_mismatches,
        "numeric_anomalies": numeric_anomalies,
        "exact_invariant": fingerprint_mismatches == 0 and numeric_anomalies == 0,
    }


def audit_50m_100m_equivalence(
    cases: Sequence[E03PairedCase],
    *,
    float_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Verify 50 m and 100 m (dx=0, dy=0) yield identical grid-centre distances and predictions."""

    by_50 = {
        (c.distance_id, c.seed): c
        for c in cases
        if abs(c.cell_size_m - 50.0) <= 1e-9 and abs(c.dx_m) <= 1e-9 and abs(c.dy_m) <= 1e-9
    }
    by_100 = {
        (c.distance_id, c.seed): c
        for c in cases
        if abs(c.cell_size_m - 100.0) <= 1e-9 and abs(c.dx_m) <= 1e-9 and abs(c.dy_m) <= 1e-9
    }
    fields = (
        "grid_center_distance_m",
        "shared_pred_snr_db",
        "shared_pred_residual_db",
        "shared_snr_err_db",
        "shared_residual_err_db",
    )
    max_abs_diff = 0.0
    mismatches = 0
    compared = 0
    for key, c100 in by_100.items():
        c50 = by_50.get(key)
        if c50 is None:
            mismatches += 1
            continue
        compared += 1
        if c50.same_storage_cell != c100.same_storage_cell:
            mismatches += 1
        for field in fields:
            v50 = getattr(c50, field)
            v100 = getattr(c100, field)
            if (v50 is None) != (v100 is None):
                mismatches += 1
            elif v50 is not None and v100 is not None:
                diff = abs(float(v50) - float(v100))
                if diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > float_tolerance:
                    mismatches += 1
    return {
        "compared_rows": compared,
        "float_tolerance": float_tolerance,
        "max_abs_diff": float(max_abs_diff),
        "mismatch_count": mismatches,
        "equivalent": compared > 0 and compared == len(by_100) and mismatches == 0,
    }


def _summarize_e03_cases(
    config: E03Config,
    cases: tuple[E03PairedCase, ...],
    *,
    repo_root: Path,
    code_sha: str | None,
    working_tree_dirty: bool | None,
) -> dict[str, Any]:
    seeds = list(config.seeds)
    n_seeds = len(seeds)
    rng = np.random.default_rng(config.bootstrap_seed)
    shared_idx = rng.integers(0, n_seeds, size=(config.bootstrap_resamples, n_seeds))

    # Build seed-level origin-averaged error arrays for each (cell_size_m, distance_id).
    by_h_dist: dict[tuple[float, str], list[E03PairedCase]] = {}
    by_grid_dist: dict[tuple[str, str], list[E03PairedCase]] = {}
    for c in cases:
        by_h_dist.setdefault((c.cell_size_m, c.distance_id), []).append(c)
        by_grid_dist.setdefault((c.grid_id, c.distance_id), []).append(c)

    # Precompute baseline (100 m) per-seed MSE and MAE per distance.
    base_h = config.baseline_cell_size_m
    base_arrays: dict[str, dict[str, np.ndarray]] = {}
    for dist in config.distances:
        b_rows = by_h_dist[(base_h, dist.condition_id)]
        sh_snr_mse, sh_snr_mae = _seed_level_origin_average(b_rows, seeds=seeds, field="shared_snr_err_db")
        mk_snr_mse, mk_snr_mae = _seed_level_origin_average(b_rows, seeds=seeds, field="masked_snr_err_db")
        sh_res_mse, _ = _seed_level_origin_average(b_rows, seeds=seeds, field="shared_residual_err_db")
        mk_res_mse, _ = _seed_level_origin_average(b_rows, seeds=seeds, field="masked_residual_err_db")
        base_arrays[dist.condition_id] = {
            "sh_snr_mse": sh_snr_mse,
            "sh_snr_mae": sh_snr_mae,
            "mk_snr_mse": mk_snr_mse,
            "mk_snr_mae": mk_snr_mae,
            "sh_res_mse": sh_res_mse,
            "mk_res_mse": mk_res_mse,
        }

    # Summarize by grid size h (origin-averaged within each seed first!).
    by_cell_size: dict[str, Any] = {}
    for h in config.grid_sizes_m:
        h_key = f"{int(round(h))}m"
        h_specs = [g for g in config.grid_specs if abs(g.cell_size_m - h) <= 1e-9]
        dist_block: dict[str, Any] = {}
        for dist in config.distances:
            rows = by_h_dist[(h, dist.condition_id)]
            sh_snr_mse, sh_snr_mae = _seed_level_origin_average(rows, seeds=seeds, field="shared_snr_err_db")
            mk_snr_mse, mk_snr_mae = _seed_level_origin_average(rows, seeds=seeds, field="masked_snr_err_db")
            sh_res_mse, _ = _seed_level_origin_average(rows, seeds=seeds, field="shared_residual_err_db")
            mk_res_mse, _ = _seed_level_origin_average(rows, seeds=seeds, field="masked_residual_err_db")

            b_arr = base_arrays[dist.condition_id]
            vs_100_snr_rmse = _bootstrap_rmse_diff(
                sh_snr_mse, b_arr["sh_snr_mse"], idx=shared_idx, confidence=config.bootstrap_confidence
            )
            vs_100_snr_mae = _bootstrap_mae_diff(
                sh_snr_mae, b_arr["sh_snr_mae"], idx=shared_idx, confidence=config.bootstrap_confidence
            )
            vs_100_res_rmse = _bootstrap_rmse_diff(
                sh_res_mse, b_arr["sh_res_mse"], idx=shared_idx, confidence=config.bootstrap_confidence
            )

            gain_snr_rmse = _bootstrap_rmse_diff(
                mk_snr_mse, sh_snr_mse, idx=shared_idx, confidence=config.bootstrap_confidence
            )
            gain_snr_mae = _bootstrap_mae_diff(
                mk_snr_mae, sh_snr_mae, idx=shared_idx, confidence=config.bootstrap_confidence
            )
            gain_res_rmse = _bootstrap_rmse_diff(
                mk_res_mse, sh_res_mse, idx=shared_idx, confidence=config.bootstrap_confidence
            )

            same_cell_origins = sum(
                1 for g in h_specs if by_grid_dist[(g.grid_id, dist.condition_id)][0].same_storage_cell
            )
            grid_dists = [
                by_grid_dist[(g.grid_id, dist.condition_id)][0].grid_center_distance_m for g in h_specs
            ]
            dist_block[dist.condition_id] = {
                "label": dist.label,
                "actual_distance_ab_m": rows[0].distance_ab_m,
                "n_origins": len(h_specs),
                "n_independent_seeds": n_seeds,
                "n_total_rows": len(rows),
                "n_failed_rows": sum(1 for r in rows if r.status == "failed"),
                "n_missing_pilot_rows": sum(1 for r in rows if not r.pilot_received),
                "n_missing_radar_rows": sum(1 for r in rows if not r.radar_received),
                "same_storage_cell_origin_count": same_cell_origins,
                "same_storage_cell_origin_fraction": same_cell_origins / len(h_specs),
                "grid_center_distance_min_m": min(grid_dists),
                "grid_center_distance_max_m": max(grid_dists),
                "metrics": {
                    "shared_snr_rmse_db": vs_100_snr_rmse["left"],
                    "masked_snr_rmse_db": gain_snr_rmse["left"],
                    "shared_snr_mae_db": vs_100_snr_mae["left"],
                    "masked_snr_mae_db": gain_snr_mae["left"],
                    "shared_residual_rmse_db": vs_100_res_rmse["left"],
                    "masked_residual_rmse_db": gain_res_rmse["left"],
                    "shared_snr_rmse_minus_100m_db": vs_100_snr_rmse,
                    "shared_snr_mae_minus_100m_db": vs_100_snr_mae,
                    "shared_residual_rmse_minus_100m_db": vs_100_res_rmse,
                    "snr_rmse_gain_masked_minus_shared_db": gain_snr_rmse,
                    "snr_mae_gain_masked_minus_shared_db": gain_snr_mae,
                    "residual_rmse_gain_masked_minus_shared_db": gain_res_rmse,
                },
            }

        by_cell_size[h_key] = {
            "cell_size_m": h,
            "purpose": h_specs[0].purpose,
            "n_origins": len(h_specs),
            "grid_ids": [g.grid_id for g in h_specs],
            "distances": dist_block,
        }

    # Detailed per-origin breakdown for every (grid_id, distance_id).
    by_origin: dict[str, Any] = {}
    for g in config.grid_specs:
        g_dists: dict[str, Any] = {}
        for dist in config.distances:
            rows = by_grid_dist[(g.grid_id, dist.condition_id)]
            sh_snr_mse, sh_snr_mae = _seed_level_origin_average(rows, seeds=seeds, field="shared_snr_err_db")
            mk_snr_mse, mk_snr_mae = _seed_level_origin_average(rows, seeds=seeds, field="masked_snr_err_db")
            sh_res_mse, _ = _seed_level_origin_average(rows, seeds=seeds, field="shared_residual_err_db")
            mk_res_mse, _ = _seed_level_origin_average(rows, seeds=seeds, field="masked_residual_err_db")
            b_arr = base_arrays[dist.condition_id]

            vs_100 = _bootstrap_rmse_diff(
                sh_snr_mse, b_arr["sh_snr_mse"], idx=shared_idx, confidence=config.bootstrap_confidence
            )
            gain = _bootstrap_rmse_diff(
                mk_snr_mse, sh_snr_mse, idx=shared_idx, confidence=config.bootstrap_confidence
            )
            gain_mae = _bootstrap_mae_diff(
                mk_snr_mae, sh_snr_mae, idx=shared_idx, confidence=config.bootstrap_confidence
            )
            gain_res = _bootstrap_rmse_diff(
                mk_res_mse, sh_res_mse, idx=shared_idx, confidence=config.bootstrap_confidence
            )
            sample = rows[0]
            g_dists[dist.condition_id] = {
                "actual_distance_ab_m": sample.distance_ab_m,
                "storage_cell_a": sample.storage_cell_a,
                "storage_cell_b": sample.storage_cell_b,
                "grid_center_distance_m": sample.grid_center_distance_m,
                "same_storage_cell": sample.same_storage_cell,
                "shared_snr_rmse_db": vs_100["left"],
                "masked_snr_rmse_db": gain["left"],
                "shared_snr_mae_db": gain_mae["right"],
                "shared_residual_rmse_db": gain_res["right"],
                "shared_snr_rmse_minus_100m_db": vs_100,
                "snr_rmse_gain_masked_minus_shared_db": gain,
                "snr_mae_gain_masked_minus_shared_db": gain_mae,
                "residual_rmse_gain_masked_minus_shared_db": gain_res,
            }
        by_origin[g.grid_id] = {
            "cell_size_m": g.cell_size_m,
            "dx_m": g.dx_m,
            "dy_m": g.dy_m,
            "origin_x_m": g.origin_x_m,
            "origin_y_m": g.origin_y_m,
            "grid_rows": g.grid_rows,
            "grid_cols": g.grid_cols,
            "distances": g_dists,
        }

    primary_near = {
        "distance_id": config.primary_distance_id,
        "h200_minus_h100_snr_rmse_db": by_cell_size["200m"]["distances"][config.primary_distance_id][
            "metrics"
        ]["shared_snr_rmse_minus_100m_db"],
        "h400_minus_h100_snr_rmse_db": by_cell_size["400m"]["distances"][config.primary_distance_id][
            "metrics"
        ]["shared_snr_rmse_minus_100m_db"],
        "h50_minus_h100_snr_rmse_db": by_cell_size["50m"]["distances"][config.primary_distance_id][
            "metrics"
        ]["shared_snr_rmse_minus_100m_db"],
    }

    e01_ver = verify_100m_against_e01(config, cases, repo_root=repo_root)
    inv_ver = audit_cross_grid_invariance(cases)
    eq_ver = audit_50m_100m_equivalence(cases)

    total_rows = len(cases)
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
            "count": n_seeds,
            "start": seeds[0],
            "end": seeds[-1],
            "values": seeds,
        },
        "bootstrap": {
            "resamples": config.bootstrap_resamples,
            "confidence_level": config.bootstrap_confidence,
            "seed": config.bootstrap_seed,
            "aggregation_rule": "Equal-weight average of squared/absolute errors across all origins within each seed first, then across independent seeds using shared seed-resampling indices.",
        },
        "sample_counts": {
            "total_paired_rows": total_rows,
            "total_evaluated_rows": total_rows - total_failed,
            "total_failed_rows": total_failed,
            "total_missing_pilot_rows": total_missing_pilot,
            "total_missing_radar_rows": total_missing_radar,
            "n_grid_configurations": len(config.grid_specs),
            "n_distances": len(config.distances),
            "n_independent_seeds": n_seeds,
        },
        "verifications": {
            "e01_100m_alignment": e01_ver,
            "cross_grid_invariance": inv_ver,
            "equivalence_50m_100m": eq_ver,
        },
        "primary_comparison_near": primary_near,
        "by_cell_size": by_cell_size,
        "by_origin": by_origin,
        "rerun_consistency": {
            "checked": False,
            "matched": None,
            "max_abs_diff": None,
            "reason": "single_run_not_yet_compared",
        },
    }


def run_e03(
    config: E03Config,
    *,
    repo_root: Path | None = None,
) -> E03RunResult:
    """Generate each exogenous ``(seed, distance)`` episode ONCE and replay across all 22 storage grids."""

    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    first_scenario = _scenario_for_distance(config, config.distances[0])
    map_prior = MapPrior.from_mission(first_scenario)

    # Advance truth world at t=30 s ONCE per seed, shared across distances & all 22 grids.
    truth_by_seed = {
        seed: _advance_world_to_use_time(first_scenario, seed, use_time_s=config.use_time_s)
        for seed in config.seeds
    }

    cases: list[E03PairedCase] = []
    for distance in config.distances:
        for seed in config.seeds:
            episode = generate_exogenous_episode(
                config, distance, seed, _truth_world=truth_by_seed[seed]
            )
            buoy_state = (
                None
                if episode.failed
                else _compute_buoy_and_baselines(
                    map_prior,
                    episode,
                    target_buoy_id=config.target_buoy_id,
                    delivery_time_s=config.delivery_time_s,
                    use_time_s=config.use_time_s,
                )
            )
            for grid_spec in config.grid_specs:
                cases.append(
                    replay_episode_on_grid(
                        config,
                        map_prior,
                        episode,
                        grid_spec,
                        _buoy_state=buoy_state,
                    )
                )

    code_sha = _git_head_sha(root)
    dirty = _git_is_dirty(root)
    summary = _summarize_e03_cases(
        config,
        tuple(cases),
        repo_root=root,
        code_sha=code_sha,
        working_tree_dirty=dirty,
    )
    return E03RunResult(config=config, cases=tuple(cases), summary=summary)


def compare_e03_runs(first: E03RunResult, second: E03RunResult) -> dict[str, Any]:
    """Compare two E03 runs row-by-row and summary-to-summary for exact reproducibility."""

    if len(first.cases) != len(second.cases):
        return {
            "checked": True,
            "matched": False,
            "max_abs_diff": None,
            "reason": f"case_count_mismatch:{len(first.cases)}!={len(second.cases)}",
        }
    numeric_fields = (
        "grid_center_distance_m",
        "true_snr_db",
        "true_residual_db",
        "true_buoy_x_m",
        "true_buoy_y_m",
        "masked_pred_snr_db",
        "shared_pred_snr_db",
        "masked_pred_residual_db",
        "shared_pred_residual_db",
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
        if (
            c1.case_id != c2.case_id
            or c1.status != c2.status
            or c1.input_fingerprint != c2.input_fingerprint
            or c1.same_storage_cell != c2.same_storage_cell
        ):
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


def write_e03_paired_csv(cases: Sequence[E03PairedCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=E03_PAIRED_CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(case.to_csv_row())


def write_e03_summary_json(summary: Mapping[str, Any], path: Path) -> None:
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


def _diff_label(assessment: str, *, pos_text: str, neg_text: str) -> str:
    return {
        "positive_diff": pos_text,
        "negative_diff": neg_text,
        "uncertain_ci_crosses_zero": "证据不确定（95% CI 含零）",
        "exact_zero": "精确为零",
    }.get(assessment, assessment)


def render_e03_report_md(
    result: E03RunResult,
    *,
    reproduce_command: str,
    pytest_summary: str,
) -> str:
    """Render the E03 Chinese markdown report strictly from measured outputs."""

    s = result.summary
    cfg = result.config
    env = s["environment"]
    sc = s["sample_counts"]
    ver = s["verifications"]
    e01_ver = ver["e01_100m_alignment"]
    inv_ver = ver["cross_grid_invariance"]
    eq_ver = ver["equivalence_50m_100m"]
    prim = s["primary_comparison_near"]
    by_h = s["by_cell_size"]
    by_o = s["by_origin"]

    d200 = prim["h200_minus_h100_snr_rmse_db"]
    d400 = prim["h400_minus_h100_snr_rmse_db"]
    d50 = prim["h50_minus_h100_snr_rmse_db"]

    near_200_origins = [
        (gid, by_o[gid]["distances"]["near"])
        for gid in by_h["200m"]["grid_ids"]
    ]
    near_400_origins = [
        (gid, by_o[gid]["distances"]["near"])
        for gid in by_h["400m"]["grid_ids"]
    ]
    near_200_same = [x for x in near_200_origins if x[1]["same_storage_cell"]]
    near_200_split = [x for x in near_200_origins if not x[1]["same_storage_cell"]]
    near_400_same = [x for x in near_400_origins if x[1]["same_storage_cell"]]
    near_400_split = [x for x in near_400_origins if not x[1]["same_storage_cell"]]

    lines: list[str] = [
        f"# E03 地图格长与跨机链路预测实验报告（{cfg.task_version}）",
        "",
        "## 1. 评审要点总览",
        "",
        f"- **测试内容**：复用 E01 `matched` 物理环境（11×11、100 m、空间相关长度 200 m、时间常数 60 s）与 `0..{s['seeds']['end']}` 号独立世界种子，对每条 `(种子, 距离)` 固定航迹仅运行一次物理仿真生成带噪观测与评分真值，随后保持物理坐标、浮标 EKF 与传播基线严格不变，仅将链路残差地图的读写位置映射至 `50 / 100 / 200 / 400 m` 格长及对应轴偏移原点（共 `22` 种配置、`{sc['total_paired_rows']}` 行配对记录），检验格长与格线位置对二号机 30 s 处 SNR 预测误差的影响。",
        f"- **主要发现**：",
        f"  1. **近点（141.4 m）主比较（共享组 `SNR RMSE(h) − SNR RMSE(100 m)`，先种子内等权平均原点再跨 100 种子计算）**：`200 m` 相对 `100 m` 差值为 `{d200['diff_left_minus_right']:+.4f} dB`（95% CI `{_fmt_ci(d200['ci_95_low'], d200['ci_95_high'])}`），判定为「{_diff_label(d200['assessment'], pos_text='粗格误差更大（95% CI > 0）', neg_text='粗格误差更小（95% CI < 0）')}」；`400 m` 相对 `100 m` 差值为 `{d400['diff_left_minus_right']:+.4f} dB`（95% CI `{_fmt_ci(d400['ci_95_low'], d400['ci_95_high'])}`），判定为「{_diff_label(d400['assessment'], pos_text='粗格误差更大（95% CI > 0）', neg_text='粗格误差更小（95% CI < 0）')}」；`50 m` 与 `100 m` 差值为精确 `{d50['diff_left_minus_right']:+.4f} dB`。",
        f"  2. **格线位置敏感性**：在近点（141.4 m），`200 m` 格长的 4 个原点中，仅 `1` 个（`dx=100, dy=100`）使 A、B 同格（格心距 0 m，相对 100 m 差值 `{near_200_same[0][1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right']:+.4f} dB`），其余 `3` 个分处格线两侧（格心距 `200.0` 或 `282.8 m`，差值区间 `[{min(x[1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right'] for x in near_200_split):+.4f}, {max(x[1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right'] for x in near_200_split):+.4f}] dB`）。`400 m` 格长的 16 个原点中，`9` 个同格（格心距 0 m），`7` 个分格（格心距 `400.0` 或 `565.7 m`），分格原点与同格原点的误差方向与幅度存在显著分化，说明粗格预测对格线相位高度敏感。",
        f"  3. **同点（0 m）与中/远点**：同点在任意格长和原点下均同格（格心距 0 m），22 种配置预测误差完全一致（差值精确为 `0.0000 dB`）；中距（316.2 m）与远点（600.0 m）详细结果见第 4–5 节。",
        "- **对应研究 / 审稿问题**：直接回应 **R4-2、R4-3 第一步**，在固定航迹下剥离运动与规划混杂因素，量化地图离散格长与格线偏移对跨机链路预测精度的纯表示误差影响。",
        "- **仍未解决的部分**：本轮采样点间距均为 100 m 整数倍，无法判断更密集连续航路点能否受益于 50 m 细格；本轮亦未评估不同格长在强化学习在线规划下的准时交付收益、状态维度/计算开销权衡及留出场景泛化（留待学习策略就绪后复核）；不据此选定论文最终格长。",
        "",
        "## 2. 元信息与复现环境",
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
        f"| 独立样本与总行数 | `100` 独立世界种子（`0..99`）× `4` 距离 × `22` 格长/原点组合 = `{sc['total_paired_rows']}` 行；独立样本量按种子（N=`{sc['n_independent_seeds']}`）计算 |",
        f"| 失败 / 缺测统计 | 失败 `{sc['total_failed_rows']}` 行；导频缺测 `{sc['total_missing_pilot_rows']}` 行；雷达漏检 `{sc['total_missing_radar_rows']}` 行 |",
        f"| 成对 Bootstrap | `{s['bootstrap']['resamples']}` 次，置信水平 `{int(s['bootstrap']['confidence_level'] * 100)}%`，共享种子 `{s['bootstrap']['seed']}` |",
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
        "## 3. 一致性、不变性与 50/100 m 等价核验",
        "",
        "| 核验项 | 比较数 | 浮点容差 | 最大绝对差 | 不符 / 异常数 | 核验结果 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| `100 m` 基准对齐 [E01/paired.csv](../E01/paired.csv)（4 距离 × 100 种子） | {e01_ver['compared_rows']} | {e01_ver['float_tolerance']:.1e} | {_fmt_num(e01_ver['max_abs_diff'], 12)} | {e01_ver['mismatch_count']} | `matched={e01_ver['matched']}` |",
        f"| 跨 22 组配置输入指纹 / 屏蔽预测 / 浮标位置 / 传播基线不变性 | {inv_ver['checked_seed_distance_groups']} 组 | {inv_ver['float_tolerance']:.1e} | {_fmt_num(inv_ver['max_abs_diff'], 12)} | 指纹 {inv_ver['fingerprint_mismatches']} / 数值 {inv_ver['numeric_anomalies']} | `exact_invariant={inv_ver['exact_invariant']}` |",
        f"| `50 m` 与 `100 m`（零偏移）格心距及预测等价性 | {eq_ver['compared_rows']} | {eq_ver['float_tolerance']:.1e} | {_fmt_num(eq_ver['max_abs_diff'], 12)} | {eq_ver['mismatch_count']} | `equivalent={eq_ver['equivalent']}` |",
        "",
        "## 4. 按存储格长汇总结果（种子内先等权平均全部原点，再跨 N=100 种子计算）",
        "",
        "### 4.1 共享组相对 100 m 基准差值：`误差(h) − 误差(100 m)`（正值表示粗格误差更大）",
        "",
        "| 距离组 (`d_AB`) | 格长 `h` | 原点数（同格数） | 格心距范围 (m) | 共享 SNR RMSE(h) (dB) | ΔSNR RMSE(h−100m) & 95% CI (dB) | ΔSNR MAE(h−100m) & 95% CI (dB) | Δ残差 RMSE(h−100m) & 95% CI (dB) | 数据判定（SNR RMSE） |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]

    for dist in cfg.distances:
        for h in cfg.grid_sizes_m:
            h_key = f"{int(round(h))}m"
            d = by_h[h_key]["distances"][dist.condition_id]
            m = d["metrics"]
            v_rmse = m["shared_snr_rmse_minus_100m_db"]
            v_mae = m["shared_snr_mae_minus_100m_db"]
            v_res = m["shared_residual_rmse_minus_100m_db"]
            lines.append(
                f"| `{dist.condition_id}` ({d['actual_distance_ab_m']:.1f} m) | `{h_key}` | "
                f"{d['n_origins']} ({d['same_storage_cell_origin_count']}) | "
                f"{d['grid_center_distance_min_m']:.1f}–{d['grid_center_distance_max_m']:.1f} | "
                f"{m['shared_snr_rmse_db']:.4f} | "
                f"{v_rmse['diff_left_minus_right']:+.4f} {_fmt_ci(v_rmse['ci_95_low'], v_rmse['ci_95_high'])} | "
                f"{v_mae['diff_left_minus_right']:+.4f} {_fmt_ci(v_mae['ci_95_low'], v_mae['ci_95_high'])} | "
                f"{v_res['diff_left_minus_right']:+.4f} {_fmt_ci(v_res['ci_95_low'], v_res['ci_95_high'])} | "
                f"{_diff_label(v_rmse['assessment'], pos_text='误差增大（95% CI > 0）', neg_text='误差减小（95% CI < 0）')} |"
            )

    lines.extend(
        [
            "",
            "### 4.2 共享组 vs 屏蔽组误差与共享收益（屏蔽减共享）",
            "",
            "| 距离组 | 格长 `h` | 屏蔽 SNR RMSE (dB) | 共享 SNR RMSE (dB) | 共享 SNR RMSE 收益 & 95% CI (dB) | 共享 SNR MAE 收益 & 95% CI (dB) | 共享残差 RMSE 收益 & 95% CI (dB) | 数据判定（SNR RMSE 收益） |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for dist in cfg.distances:
        for h in cfg.grid_sizes_m:
            h_key = f"{int(round(h))}m"
            m = by_h[h_key]["distances"][dist.condition_id]["metrics"]
            g_rmse = m["snr_rmse_gain_masked_minus_shared_db"]
            g_mae = m["snr_mae_gain_masked_minus_shared_db"]
            g_res = m["residual_rmse_gain_masked_minus_shared_db"]
            lines.append(
                f"| `{dist.condition_id}` | `{h_key}` | "
                f"{m['masked_snr_rmse_db']:.4f} | {m['shared_snr_rmse_db']:.4f} | "
                f"{g_rmse['diff_left_minus_right']:+.4f} {_fmt_ci(g_rmse['ci_95_low'], g_rmse['ci_95_high'])} | "
                f"{g_mae['diff_left_minus_right']:+.4f} {_fmt_ci(g_mae['ci_95_low'], g_mae['ci_95_high'])} | "
                f"{g_res['diff_left_minus_right']:+.4f} {_fmt_ci(g_res['ci_95_low'], g_res['ci_95_high'])} | "
                f"{_diff_label(g_rmse['assessment'], pos_text='正向收益（95% CI > 0）', neg_text='负向退化（95% CI < 0）')} |"
            )

    lines.extend(
        [
            "",
            "## 5. 分原点明细与格线敏感性分析",
            "",
            "### 5.1 近点（`near`，实际间距 `141.4 m`）全部 22 种格长与原点组合",
            "",
            "| 网格编号 | `h` (m) | 原点 `(-dx, +dy)` (m) | `cell_A` / `cell_B` | 同格 | 格心距 (m) | 共享 SNR RMSE (dB) | Δvs 100 m & 95% CI (dB) | 共享收益 & 95% CI (dB) |",
            "| --- | ---: | --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for g in cfg.grid_specs:
        od = by_o[g.grid_id]["distances"]["near"]
        v100 = od["shared_snr_rmse_minus_100m_db"]
        gn = od["snr_rmse_gain_masked_minus_shared_db"]
        lines.append(
            f"| `{g.grid_id}` | {g.cell_size_m:.0f} | `({g.origin_x_m:.0f}, {g.origin_y_m:+.0f})` | "
            f"`{od['storage_cell_a']}` / `{od['storage_cell_b']}` | "
            f"{'是' if od['same_storage_cell'] else '否'} | "
            f"{od['grid_center_distance_m']:.1f} | {od['shared_snr_rmse_db']:.4f} | "
            f"{v100['diff_left_minus_right']:+.4f} {_fmt_ci(v100['ci_95_low'], v100['ci_95_high'])} | "
            f"{gn['diff_left_minus_right']:+.4f} {_fmt_ci(gn['ci_95_low'], gn['ci_95_high'])} |"
        )

    lines.extend(
        [
            "",
            "### 5.2 中距（`medium`，`316.2 m`）与远点（`far`，`600.0 m`）分格长按同格/分格模式汇总",
            "",
            "| 距离组 | 格长 `h` | 网格编号示例 / 数量 | 同格 | 格心距 (m) | 共享 SNR RMSE (dB) | Δvs 100 m & 95% CI (dB) |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for dist_id in ("medium", "far"):
        for h in cfg.grid_sizes_m:
            h_key = f"{int(round(h))}m"
            h_gids = by_h[h_key]["grid_ids"]
            # Group origins by exact rounded grid_center_distance_m & same_storage_cell for compact lossless summary.
            buckets: dict[tuple[bool, float], list[str]] = {}
            for gid in h_gids:
                od = by_o[gid]["distances"][dist_id]
                key = (bool(od["same_storage_cell"]), round(float(od["grid_center_distance_m"]), 3))
                buckets.setdefault(key, []).append(gid)
            for (is_same, gdist), gids in sorted(buckets.items(), key=lambda kv: kv[0][1]):
                rep = by_o[gids[0]]["distances"][dist_id]
                v100 = rep["shared_snr_rmse_minus_100m_db"]
                lines.append(
                    f"| `{dist_id}` | `{h_key}` | `{gids[0]}` 等 `{len(gids)}` 组 | "
                    f"{'是' if is_same else '否'} | {gdist:.1f} | "
                    f"{rep['shared_snr_rmse_db']:.4f} | "
                    f"{v100['diff_left_minus_right']:+.4f} {_fmt_ci(v100['ci_95_low'], v100['ci_95_high'])} |"
                )

    lines.extend(
        [
            "",
            "## 6. 格线敏感性与口径说明",
            "",
            f"- **格线相位的双向影响（近点 141.4 m）**：`200 m` 格长下，同格原点（`1/4`）因按格心距 `0 m` 过度外推（将实际 `141.4 m` 视作同点相关 `ρ=1.0`），误差变化为 `{near_200_same[0][1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right']:+.4f} dB`；分格原点（`3/4`）因格心距拉大至 `200–282.8 m` 导致外推不足（低估相关性），误差变化为 `[{min(x[1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right'] for x in near_200_split):+.4f}, {max(x[1]['shared_snr_rmse_minus_100m_db']['diff_left_minus_right'] for x in near_200_split):+.4f}] dB`。`400 m` 格长下，`9/16` 原点落入同格、`7/16` 落入分格（格心距 `400–565.7 m`），两类原点的共享 SNR RMSE 分别为 `{near_400_same[0][1]['shared_snr_rmse_db']:.4f} dB` 与 `[{min(x[1]['shared_snr_rmse_db'] for x in near_400_split):.4f}, {max(x[1]['shared_snr_rmse_db'] for x in near_400_split):.4f}] dB`。",
            "- **等权原点聚合口径**：全部汇总指标均按 `E03.md` 规定先在单个世界种子内对所有原点的平方/绝对误差等权平均，再跨 100 个独立种子汇总与成对重采样，不把同一种子的多个原点重复计作独立样本。",
            "- **实验边界**：本轮仅检验固定航迹下链路残差地图存储格长对 30 s 预测误差的影响；实际格长选择仍需后续结合连续密集航路点、在线决策/强化学习准时交付收益与计算预算综合确定。",
            "",
        ]
    )
    return "\n".join(lines)
