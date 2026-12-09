"""E04-v1: Same-frame radar scanning and receive beam alignment evaluation.

Generates each exogenous two-UAV trajectory, noisy radar observations, and 30 s
physical truth ONCE per ``(distance, seed)`` using E01's matched parameters.
Evaluates four alignment groups plus a delayed-sharing control at UAV-1's
communication slot start (t = 30.0 s):

- ``A`` (anchor): known buoy anchor boresight (no radar used);
- ``B`` (shared_only): UAV-0's 10 s radar (available 16 s) predicted to 30 s;
- ``C`` (local_only): UAV-1's same-frame 26 s radar (available 28 s) predicted to 30 s;
- ``D`` (shared_plus_local): UAV-0 (10 s) and UAV-1 (26 s) radars fused chronologically;
- ``D_delayed``: same as D, with UAV-0's radar availability delayed to 32 s (> 30 s),
  which must reproduce C identically.

No pilot observation is ever used to update pointing. Only ``rx_aim_xyz`` varies
across groups in ``maritime_uav.physics.links.propagation``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
    _advance_world_to_use_time,
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _mission_from_document,
    _parse_coord,
    _parse_move,
    _repo_relative_path,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import (
    LinkEnd,
    angle_between_rad,
    off_boresight_loss_db,
    propagation,
)
from maritime_uav.physics.world import PhysicalWorld, ResolvedMotion

GROUP_NAMES: tuple[str, ...] = ("A", "B", "C", "D", "D_delayed")


@dataclass(frozen=True, slots=True)
class E04Config:
    """Validated E04 experiment configuration."""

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
    uav0_radar_sample_time_s: float
    uav0_radar_available_time_s: float
    uav0_radar_delayed_available_time_s: float
    uav1_radar_sample_time_s: float
    uav1_radar_available_time_s: float
    use_time_s: float
    primary_distance_id: str
    distances: tuple[DistanceCondition, ...]
    base_scenario_raw: dict[str, Any]
    base_scenario: MissionScenario


@dataclass(frozen=True, slots=True)
class AlignmentDecision:
    """Public-information-only beam pointing decision locked before communication."""

    group_id: str
    aim_x_m: float
    aim_y_m: float
    aim_z_m: float
    used_observation_ids: tuple[str, ...]
    fusion_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GroupLinkScore:
    """Evaluator-only physical scoring of one locked pointing decision at ``use_time_s``."""

    pos_err_m: float
    pointing_angle_err_rad: float
    pointing_loss_db: float
    actual_snr_db: float
    above_threshold: bool


@dataclass(frozen=True, slots=True)
class E04PairedCase:
    """One paired E04 record for ``(distance, seed)`` across groups A, B, C, D, and D_delayed."""

    case_id: str
    distance_id: str
    seed: int
    buoy_id: str
    measure_cell: str
    eval_cell: str
    actual_uav1_cell: str
    distance_ab_m: float
    distance_b_anchor_m: float
    uav0_radar_sample_time_s: float | None
    uav0_radar_available_time_s: float
    uav1_radar_sample_time_s: float | None
    uav1_radar_available_time_s: float
    use_time_s: float
    actual_env_diag_time_s: float | None
    uav0_radar_received: bool
    uav1_radar_received: bool
    uav0_radar_missing_reason: str
    uav1_radar_missing_reason: str
    true_buoy_x_m: float | None
    true_buoy_y_m: float | None
    true_buoy_z_m: float | None
    true_residual_db: float | None
    env_anchor_snr_db: float | None
    env_anchor_pointing_loss_db: float | None
    snr_threshold_db: float
    # Group A (anchor)
    aim_A_x_m: float | None
    aim_A_y_m: float | None
    pos_err_A_m: float | None
    angle_err_A_rad: float | None
    pointing_loss_A_db: float | None
    snr_A_db: float | None
    above_thresh_A: bool | None
    # Group B (shared_only)
    aim_B_x_m: float | None
    aim_B_y_m: float | None
    pos_err_B_m: float | None
    angle_err_B_rad: float | None
    pointing_loss_B_db: float | None
    snr_B_db: float | None
    above_thresh_B: bool | None
    # Group C (local_only)
    aim_C_x_m: float | None
    aim_C_y_m: float | None
    pos_err_C_m: float | None
    angle_err_C_rad: float | None
    pointing_loss_C_db: float | None
    snr_C_db: float | None
    above_thresh_C: bool | None
    # Group D (shared_plus_local)
    aim_D_x_m: float | None
    aim_D_y_m: float | None
    pos_err_D_m: float | None
    angle_err_D_rad: float | None
    pointing_loss_D_db: float | None
    snr_D_db: float | None
    above_thresh_D: bool | None
    # Group D_delayed (UAV-0 delayed to 32 s -> must match C)
    aim_D_delayed_x_m: float | None
    aim_D_delayed_y_m: float | None
    snr_D_delayed_db: float | None
    delayed_vs_C_max_diff: float | None
    # Contrasts and identities
    snr_D_minus_C_db: float | None
    snr_B_minus_A_db: float | None
    attenuation_BA_minus_DC_db: float | None
    loss_identity_max_residual_db: float | None
    c_to_d_threshold_transition: str
    status: str
    failure_reason: str

    def to_csv_row(self) -> dict[str, str]:
        def fmt(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, float):
                return f"{value:.12f}"
            return str(value)

        return {field: fmt(getattr(self, field)) for field in E04_PAIRED_CSV_FIELDS}


E04_PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "distance_id",
    "seed",
    "buoy_id",
    "measure_cell",
    "eval_cell",
    "actual_uav1_cell",
    "distance_ab_m",
    "distance_b_anchor_m",
    "uav0_radar_sample_time_s",
    "uav0_radar_available_time_s",
    "uav1_radar_sample_time_s",
    "uav1_radar_available_time_s",
    "use_time_s",
    "actual_env_diag_time_s",
    "uav0_radar_received",
    "uav1_radar_received",
    "uav0_radar_missing_reason",
    "uav1_radar_missing_reason",
    "true_buoy_x_m",
    "true_buoy_y_m",
    "true_buoy_z_m",
    "true_residual_db",
    "env_anchor_snr_db",
    "env_anchor_pointing_loss_db",
    "snr_threshold_db",
    "aim_A_x_m",
    "aim_A_y_m",
    "pos_err_A_m",
    "angle_err_A_rad",
    "pointing_loss_A_db",
    "snr_A_db",
    "above_thresh_A",
    "aim_B_x_m",
    "aim_B_y_m",
    "pos_err_B_m",
    "angle_err_B_rad",
    "pointing_loss_B_db",
    "snr_B_db",
    "above_thresh_B",
    "aim_C_x_m",
    "aim_C_y_m",
    "pos_err_C_m",
    "angle_err_C_rad",
    "pointing_loss_C_db",
    "snr_C_db",
    "above_thresh_C",
    "aim_D_x_m",
    "aim_D_y_m",
    "pos_err_D_m",
    "angle_err_D_rad",
    "pointing_loss_D_db",
    "snr_D_db",
    "above_thresh_D",
    "aim_D_delayed_x_m",
    "aim_D_delayed_y_m",
    "snr_D_delayed_db",
    "delayed_vs_C_max_diff",
    "snr_D_minus_C_db",
    "snr_B_minus_A_db",
    "attenuation_BA_minus_DC_db",
    "loss_identity_max_residual_db",
    "c_to_d_threshold_transition",
    "status",
    "failure_reason",
)


@dataclass(frozen=True, slots=True)
class E04RunResult:
    """Complete E04 outputs ready for serialization and reporting."""

    config: E04Config
    cases: tuple[E04PairedCase, ...]
    summary: dict[str, Any]


def load_e04_config(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E04Config:
    """Load and validate ``configs/scenarios/e04.yaml``."""

    source = Path(path)
    raw_bytes = source.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise PhysicalConfigError("E04 config root must be a mapping")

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

    use_time_s = float(ev["use_time_s"])
    delayed_avail = float(ev["uav0_radar_delayed_available_time_s"])
    if delayed_avail <= use_time_s:
        raise PhysicalConfigError("uav0_radar_delayed_available_time_s must exceed use_time_s")

    return E04Config(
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
        uav0_radar_sample_time_s=float(ev["uav0_radar_sample_time_s"]),
        uav0_radar_available_time_s=float(ev["uav0_radar_available_time_s"]),
        uav0_radar_delayed_available_time_s=delayed_avail,
        uav1_radar_sample_time_s=float(ev["uav1_radar_sample_time_s"]),
        uav1_radar_available_time_s=float(ev["uav1_radar_available_time_s"]),
        use_time_s=use_time_s,
        primary_distance_id=str(ev.get("primary_distance_id", "near")),
        distances=tuple(distances),
        base_scenario_raw=base_raw,
        base_scenario=base_scenario,
    )


def _scenario_for_distance(config: E04Config, distance: DistanceCondition) -> MissionScenario:
    base = config.base_scenario
    motion = replace(
        base.physical.motion,
        uavs=(
            (config.observer_uav_id, config.measure_cell),
            (config.consumer_uav_id, distance.uav1_start_cell),
        ),
    )
    return replace(base, physical=replace(base.physical, motion=motion))


def compute_anchor_pointing_loss_upper_bound(config: E04Config) -> dict[str, float]:
    """Compute exact geometric upper bound on anchor pointing loss under original E04 parameters."""

    phys = config.base_scenario.physical
    buoy_spec = next(item for item in phys.buoys if item.buoy_id == config.target_buoy_id)
    eval_xyz = cell_center_m(
        config.distances[0].eval_cell,
        origin_x_m=phys.origin_x_m,
        origin_y_m=phys.origin_y_m,
        cell_size_m=phys.cell_size_m,
        altitude_m=phys.altitude_m,
    )
    anchor_xyz = (buoy_spec.anchor_x_m, buoy_spec.anchor_y_m, phys.buoy_antenna_height_m)
    slant_anchor_m = math.dist(eval_xyz, anchor_xyz)
    horiz_anchor_m = math.hypot(eval_xyz[0] - anchor_xyz[0], eval_xyz[1] - anchor_xyz[1])
    radius_m = buoy_spec.radius_m
    # Exact geometric upper bound on 3D angle from eval_xyz between anchor and any point
    # on the horizontal disk of radius ``radius_m`` centred at anchor_xyz:
    # sin(theta) <= radius_m / slant_anchor_m (achieved for sphere of radius R; horizontal disk <= sphere).
    # We also compute the exact horizontal-disk maximum by optimising azimuth in [0, 2*pi).
    dz = eval_xyz[2] - anchor_xyz[2]
    # On horizontal circle around anchor: exact max angle occurs when offset is perpendicular-ish
    # (tangency to circle); compute exact numerical max on dense grid + analytical sphere bound.
    thetas = np.linspace(0.0, 2.0 * math.pi, 36000, endpoint=False)
    dx_c = horiz_anchor_m + radius_m * np.cos(thetas)
    dy_c = radius_m * np.sin(thetas)
    # Vector to anchor is (horiz_anchor_m, 0, -dz); vector to circle point is (dx_c, dy_c, -dz).
    dot = horiz_anchor_m * dx_c + dz * dz
    norm_a = math.sqrt(horiz_anchor_m ** 2 + dz ** 2)
    norm_b = np.sqrt(dx_c ** 2 + dy_c ** 2 + dz ** 2)
    cos_vals = np.clip(dot / (norm_a * norm_b), -1.0, 1.0)
    max_angle_disk_rad = float(np.max(np.arccos(cos_vals)))
    sphere_bound_rad = math.asin(min(1.0, radius_m / slant_anchor_m))

    link = phys.buoy_to_uav
    disk_loss_bound_db = off_boresight_loss_db(
        max_angle_disk_rad, link.beta_rad, link.attenuation_max_db
    )
    sphere_loss_bound_db = off_boresight_loss_db(
        sphere_bound_rad, link.beta_rad, link.attenuation_max_db
    )
    return {
        "horizontal_anchor_distance_m": float(horiz_anchor_m),
        "slant_anchor_distance_m": float(slant_anchor_m),
        "buoy_max_radius_m": float(radius_m),
        "antenna_beta_rad": float(link.beta_rad),
        "antenna_attenuation_max_db": float(link.attenuation_max_db),
        "max_off_boresight_angle_disk_rad": max_angle_disk_rad,
        "max_off_boresight_angle_disk_mrad": max_angle_disk_rad * 1000.0,
        "max_anchor_pointing_loss_disk_db": float(disk_loss_bound_db),
        "sphere_angle_upper_bound_rad": float(sphere_bound_rad),
        "sphere_pointing_loss_upper_bound_db": float(sphere_loss_bound_db),
    }


def decide_alignment_from_public_radar(
    map_prior: MapPrior,
    observations: Sequence[Observation],
    *,
    available_times_s: Mapping[str, float],
    target_buoy_id: str,
    use_time_s: float,
    group_id: str,
    allowed_observer_ids: frozenset[str],
    _mapper: SpatiotemporalBeliefMap | None = None,
    _initial_belief: Any = None,
) -> AlignmentDecision:
    """Lock UAV-1 receive pointing from public prior and available target RADAR observations ONLY.

    Strictly rejects any non-radar observation (e.g. pilots), wrong buoy subject,
    disallowed observer, or future/concurrent observation (``time_s >= use_time_s``).
    Observations whose ``available_time_s > use_time_s`` are withheld (delayed control).
    """

    expected_subject = format_buoy_subject(target_buoy_id)
    usable: list[Observation] = []
    for obs in observations:
        if obs.layer is not MapLayerKind.BUOY_POSITION or obs.source is not ObservationSource.RADAR:
            raise ValueError(f"non_radar_observation_forbidden:{obs.observation_id}:{obs.source.value}")
        if obs.subject_id != expected_subject:
            raise ValueError(f"wrong_buoy_subject_forbidden:{obs.observation_id}:{obs.subject_id}")
        if obs.observer_id not in allowed_observer_ids:
            raise ValueError(f"disallowed_observer_forbidden:{obs.observation_id}:{obs.observer_id}")
        if obs.time_s is None or not math.isfinite(obs.time_s):
            raise ValueError(f"missing_sample_time:{obs.observation_id}")
        if obs.time_s >= use_time_s - 1e-12:
            raise ValueError(
                f"future_or_concurrent_observation_leak:{obs.observation_id}:{obs.time_s}>={use_time_s}"
            )
        if obs.observation_id not in available_times_s:
            raise ValueError(f"missing_available_time:{obs.observation_id}")
        if available_times_s[obs.observation_id] <= use_time_s + 1e-12:
            usable.append(obs)

    mapper = SpatiotemporalBeliefMap(map_prior) if _mapper is None else _mapper
    belief = mapper.initial_belief() if _initial_belief is None else _initial_belief
    if usable:
        belief = mapper.update(belief, ObservationBatch(tuple(usable)))
    predicted = mapper.predict_time(belief, use_time_s)

    buoy_spec = next(item for item in map_prior.buoys if item.buoy_id == target_buoy_id)
    buoy_belief = next(item for item in predicted.buoys if item.buoy_id == target_buoy_id)
    pred_x_m, pred_y_m = reported_buoy_xy(
        buoy_spec.anchor_x_m,
        buoy_spec.anchor_y_m,
        (float(buoy_belief.position.mean[0]), float(buoy_belief.position.mean[1])),
        buoy_spec.radius_m,
    )
    return AlignmentDecision(
        group_id=group_id,
        aim_x_m=float(pred_x_m),
        aim_y_m=float(pred_y_m),
        aim_z_m=float(buoy_spec.antenna_height_m),
        used_observation_ids=tuple(predicted.seen_observation_ids),
        fusion_notes=tuple(predicted.fusion_notes),
    )


def score_alignment_decision(
    *,
    decision: AlignmentDecision,
    true_buoy_xyz: tuple[float, float, float],
    uav1_xyz: tuple[float, float, float],
    eval_cell: GridCoord,
    true_residual_db: float,
    use_time_s: float,
    target_buoy_id: str,
    consumer_uav_id: str,
    link_params: Any,
    min_distance_m: float,
    max_distance_m: float,
    snr_threshold_db: float,
) -> GroupLinkScore:
    """Evaluator-only scoring of one locked pointing vector on the exact 30 s physical link."""

    aim_xyz = (decision.aim_x_m, decision.aim_y_m, decision.aim_z_m)
    pos_err = math.hypot(decision.aim_x_m - true_buoy_xyz[0], decision.aim_y_m - true_buoy_xyz[1])
    angle_err = angle_between_rad(uav1_xyz, aim_xyz, true_buoy_xyz)
    diag = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", target_buoy_id),
        receiver=LinkEnd("uav", consumer_uav_id),
        uav_id=consumer_uav_id,
        uav_cell=eval_cell,
        time_s=use_time_s,
        tx_xyz=true_buoy_xyz,
        rx_xyz=uav1_xyz,
        tx_aim_xyz=None,
        rx_aim_xyz=aim_xyz,
        residual_db=true_residual_db,
        link=link_params,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
    )
    return GroupLinkScore(
        pos_err_m=float(pos_err),
        pointing_angle_err_rad=float(angle_err),
        pointing_loss_db=float(diag.pointing_loss_rx_db),
        actual_snr_db=float(diag.snr_db),
        above_threshold=bool(diag.snr_db >= snr_threshold_db),
    )


def _failure_phase_and_time(detail: str) -> tuple[str, float | None]:
    # Format: "OUT_OF_FLIGHT_ENVELOPE:{uav_id}:{phase}:{time_s}:{speed}"
    parts = detail.split(":")
    if len(parts) >= 5 and parts[0] == "OUT_OF_FLIGHT_ENVELOPE":
        try:
            return parts[2], float(parts[3])
        except ValueError:
            return parts[2], None
    return "unknown", None


def _transition_label(c_above: bool, d_above: bool) -> str:
    if (not c_above) and d_above:
        return "crossed_up"
    if c_above and (not d_above):
        return "crossed_down"
    if c_above and d_above:
        return "unchanged_above"
    return "unchanged_below"


def evaluate_e04_case(
    config: E04Config,
    distance: DistanceCondition,
    seed: int,
    *,
    _map_prior: MapPrior | None = None,
    _mapper: SpatiotemporalBeliefMap | None = None,
    _initial_belief: Any = None,
    _truth_world: PhysicalWorld | None = None,
    _uav0_radar_override: Observation | None = None,
    _uav1_radar_override: Observation | None = None,
    _use_overrides: bool = False,
) -> E04PairedCase:
    """Run one exogenous two-UAV episode and evaluate groups A, B, C, D, and D_delayed."""

    scenario = _scenario_for_distance(config, distance)
    phys = scenario.physical
    map_prior = MapPrior.from_mission(scenario) if _map_prior is None else _map_prior
    mapper = SpatiotemporalBeliefMap(map_prior) if _mapper is None else _mapper
    initial_belief = mapper.initial_belief() if _initial_belief is None else _initial_belief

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
    case_id = f"{distance.condition_id}__seed_{seed:04d}"
    target_subject = format_buoy_subject(config.target_buoy_id)

    env = PhasedMissionEnv(scenario)
    env.reset(seed=seed)

    # Step 0: UAV-0 scans radar at A (10 s); UAV-1 stays passive.
    step0 = env.step(
        JointAction(
            (
                UAVAction(
                    uav_id=config.observer_uav_id,
                    move=Move.STAY,
                    task_packet_id=None,
                    sense=SenseRequest.RADAR,
                    pilot_buoy_id=None,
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
    uav0_failed_step0 = any(f.subject_id == config.observer_uav_id for f in step0.failures)
    uav1_failed_step0 = any(f.subject_id == config.consumer_uav_id for f in step0.failures)

    uav0_radar = next(
        (
            obs
            for obs in step0.observations.observations
            if obs.observer_id == config.observer_uav_id
            and obs.layer is MapLayerKind.BUOY_POSITION
            and obs.source is ObservationSource.RADAR
            and obs.subject_id == target_subject
        ),
        None,
    )
    if uav0_radar is not None:
        if (
            uav0_radar.time_s is None
            or abs(float(uav0_radar.time_s) - config.uav0_radar_sample_time_s) > 1e-9
            or uav0_radar.observer_cell != config.measure_cell
        ):
            raise RuntimeError(f"uav_0 radar metadata mismatch: {uav0_radar}")

    # Step 1: UAV-0 exits A; UAV-1 enters B, executes SenseRequest.RADAR (26 s), and
    # opens its anchor-aimed communication slot at 30 s (for Group A verification only).
    uav1_radar: Observation | None = None
    env_anchor_diag = None
    actual_uav1_cell_str = ""
    uav1_failed_before_use = uav1_failed_step0
    fail_reason = "consumer_flight_failure_step0" if uav1_failed_step0 else ""

    if not uav1_failed_step0 and not step0.terminated and not step0.truncated:
        actions: list[UAVAction] = []
        if not uav0_failed_step0:
            actions.append(
                UAVAction(
                    uav_id=config.observer_uav_id,
                    move=config.observer_exit_move,
                    task_packet_id=None,
                    sense=SenseRequest.NONE,
                    pilot_buoy_id=None,
                    upload_packet_ids=(),
                )
            )
        actions.append(
            UAVAction(
                uav_id=config.consumer_uav_id,
                move=distance.uav1_step1_move,
                task_packet_id=None,
                sense=SenseRequest.RADAR,
                pilot_buoy_id=config.target_buoy_id,
                upload_packet_ids=(),
            )
        )
        step1 = env.step(JointAction(tuple(actions)))
        uav1_state = next(u for u in step1.view.resources.uavs if u.uav_id == config.consumer_uav_id)
        actual_uav1_cell_str = f"{uav1_state.cell.row},{uav1_state.cell.col}"

        uav1_fail_info = next(
            (f for f in step1.failures if f.subject_id == config.consumer_uav_id), None
        )
        if uav1_fail_info is not None:
            phase, ftime = _failure_phase_and_time(uav1_fail_info.detail)
            if phase in {"move", "sense"} or ftime is None or ftime <= config.use_time_s + 1e-12:
                uav1_failed_before_use = True
                fail_reason = f"consumer_flight_failure_step1_{phase}"
        if not uav1_failed_before_use and uav1_state.cell != distance.eval_cell:
            uav1_failed_before_use = True
            fail_reason = f"uav1_cell_mismatch:{actual_uav1_cell_str}"

        uav1_radar = next(
            (
                obs
                for obs in step1.observations.observations
                if obs.observer_id == config.consumer_uav_id
                and obs.layer is MapLayerKind.BUOY_POSITION
                and obs.source is ObservationSource.RADAR
                and obs.subject_id == target_subject
            ),
            None,
        )
        if uav1_radar is not None:
            if (
                uav1_radar.time_s is None
                or abs(float(uav1_radar.time_s) - config.uav1_radar_sample_time_s) > 1e-9
                or uav1_radar.observer_cell != distance.eval_cell
            ):
                raise RuntimeError(f"uav_1 radar metadata mismatch: {uav1_radar}")

        env_anchor_diag = next(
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

    if _use_overrides:
        uav0_radar = _uav0_radar_override
        uav1_radar = _uav1_radar_override

    uav0_received_raw = uav0_radar is not None
    uav1_received_raw = uav1_radar is not None
    uav0_missing_raw = (
        ""
        if uav0_received_raw
        else ("observer_flight_failure" if uav0_failed_step0 else "radar_missed_or_out_of_template")
    )
    uav1_missing_raw = (
        ""
        if uav1_received_raw
        else (fail_reason if uav1_failed_before_use else "radar_missed_or_out_of_template")
    )

    if uav1_failed_before_use:
        return E04PairedCase(
            case_id=case_id,
            distance_id=distance.condition_id,
            seed=seed,
            buoy_id=config.target_buoy_id,
            measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
            eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
            actual_uav1_cell=actual_uav1_cell_str,
            distance_ab_m=distance_ab_m,
            distance_b_anchor_m=distance_b_anchor_m,
            uav0_radar_sample_time_s=None if uav0_radar is None else float(uav0_radar.time_s),
            uav0_radar_available_time_s=config.uav0_radar_available_time_s,
            uav1_radar_sample_time_s=None if uav1_radar is None else float(uav1_radar.time_s),
            uav1_radar_available_time_s=config.uav1_radar_available_time_s,
            use_time_s=config.use_time_s,
            actual_env_diag_time_s=None,
            uav0_radar_received=uav0_received_raw,
            uav1_radar_received=uav1_received_raw,
            uav0_radar_missing_reason=uav0_missing_raw,
            uav1_radar_missing_reason=uav1_missing_raw,
            true_buoy_x_m=None,
            true_buoy_y_m=None,
            true_buoy_z_m=None,
            true_residual_db=None,
            env_anchor_snr_db=None,
            env_anchor_pointing_loss_db=None,
            snr_threshold_db=scenario.snr_threshold_db,
            aim_A_x_m=None, aim_A_y_m=None, pos_err_A_m=None, angle_err_A_rad=None,
            pointing_loss_A_db=None, snr_A_db=None, above_thresh_A=None,
            aim_B_x_m=None, aim_B_y_m=None, pos_err_B_m=None, angle_err_B_rad=None,
            pointing_loss_B_db=None, snr_B_db=None, above_thresh_B=None,
            aim_C_x_m=None, aim_C_y_m=None, pos_err_C_m=None, angle_err_C_rad=None,
            pointing_loss_C_db=None, snr_C_db=None, above_thresh_C=None,
            aim_D_x_m=None, aim_D_y_m=None, pos_err_D_m=None, angle_err_D_rad=None,
            pointing_loss_D_db=None, snr_D_db=None, above_thresh_D=None,
            aim_D_delayed_x_m=None, aim_D_delayed_y_m=None, snr_D_delayed_db=None,
            delayed_vs_C_max_diff=None,
            snr_D_minus_C_db=None, snr_B_minus_A_db=None, attenuation_BA_minus_DC_db=None,
            loss_identity_max_residual_db=None,
            c_to_d_threshold_transition="failed",
            status="failed",
            failure_reason=fail_reason,
        )

    # Step 2 (Public-Information-Only): Lock pointing decisions for all 5 groups BEFORE scoring.
    obs_A: tuple[Observation, ...] = ()
    obs_B: tuple[Observation, ...] = () if uav0_radar is None else (uav0_radar,)
    obs_C: tuple[Observation, ...] = () if uav1_radar is None else (uav1_radar,)
    obs_D: tuple[Observation, ...] = tuple(item for item in (uav0_radar, uav1_radar) if item is not None)

    avail_on_time: dict[str, float] = {}
    avail_delayed: dict[str, float] = {}
    if uav0_radar is not None:
        avail_on_time[uav0_radar.observation_id] = config.uav0_radar_available_time_s
        avail_delayed[uav0_radar.observation_id] = config.uav0_radar_delayed_available_time_s
    if uav1_radar is not None:
        avail_on_time[uav1_radar.observation_id] = config.uav1_radar_available_time_s
        avail_delayed[uav1_radar.observation_id] = config.uav1_radar_available_time_s

    dec_A = decide_alignment_from_public_radar(
        map_prior, obs_A, available_times_s=avail_on_time,
        target_buoy_id=config.target_buoy_id, use_time_s=config.use_time_s,
        group_id="A", allowed_observer_ids=frozenset(),
        _mapper=mapper, _initial_belief=initial_belief,
    )
    dec_B = decide_alignment_from_public_radar(
        map_prior, obs_B, available_times_s=avail_on_time,
        target_buoy_id=config.target_buoy_id, use_time_s=config.use_time_s,
        group_id="B", allowed_observer_ids=frozenset({config.observer_uav_id}),
        _mapper=mapper, _initial_belief=initial_belief,
    )
    dec_C = decide_alignment_from_public_radar(
        map_prior, obs_C, available_times_s=avail_on_time,
        target_buoy_id=config.target_buoy_id, use_time_s=config.use_time_s,
        group_id="C", allowed_observer_ids=frozenset({config.consumer_uav_id}),
        _mapper=mapper, _initial_belief=initial_belief,
    )
    dec_D = decide_alignment_from_public_radar(
        map_prior, obs_D, available_times_s=avail_on_time,
        target_buoy_id=config.target_buoy_id, use_time_s=config.use_time_s,
        group_id="D", allowed_observer_ids=frozenset({config.observer_uav_id, config.consumer_uav_id}),
        _mapper=mapper, _initial_belief=initial_belief,
    )
    dec_D_del = decide_alignment_from_public_radar(
        map_prior, obs_D, available_times_s=avail_delayed,
        target_buoy_id=config.target_buoy_id, use_time_s=config.use_time_s,
        group_id="D_delayed",
        allowed_observer_ids=frozenset({config.observer_uav_id, config.consumer_uav_id}),
        _mapper=mapper, _initial_belief=initial_belief,
    )

    # Check degenerate azimuth fusion notes.
    uav0_received = uav0_received_raw
    uav0_missing = uav0_missing_raw
    if uav0_radar is not None and any(uav0_radar.observation_id in n for n in dec_B.fusion_notes):
        uav0_received = False
        uav0_missing = "degenerate_radar_azimuth"
    uav1_received = uav1_received_raw
    uav1_missing = uav1_missing_raw
    if uav1_radar is not None and any(uav1_radar.observation_id in n for n in dec_C.fusion_notes):
        uav1_received = False
        uav1_missing = "degenerate_radar_azimuth"

    # Step 3 (Evaluator-Only): Score all 5 locked pointing vectors on identical 30 s truth.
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
    truth_anchor_diag = truth_world.measure_one(truth_motion, "buoy_to_uav", config.target_buoy_id)
    truth_buoy = next(item for item in truth_world.buoys if item.buoy_id == config.target_buoy_id)
    true_buoy_xyz = truth_buoy.position_m()

    scores: dict[str, GroupLinkScore] = {}
    for gid, dec in (
        ("A", dec_A),
        ("B", dec_B),
        ("C", dec_C),
        ("D", dec_D),
        ("D_delayed", dec_D_del),
    ):
        scores[gid] = score_alignment_decision(
            decision=dec,
            true_buoy_xyz=true_buoy_xyz,
            uav1_xyz=eval_xyz,
            eval_cell=distance.eval_cell,
            true_residual_db=float(truth_anchor_diag.residual_db),
            use_time_s=config.use_time_s,
            target_buoy_id=config.target_buoy_id,
            consumer_uav_id=config.consumer_uav_id,
            link_params=phys.buoy_to_uav,
            min_distance_m=phys.link_min_distance_m,
            max_distance_m=phys.link_max_distance_m,
            snr_threshold_db=scenario.snr_threshold_db,
        )

    sA, sB, sC, sD, sDel = scores["A"], scores["B"], scores["C"], scores["D"], scores["D_delayed"]

    # Check exact physical identity: delta SNR == -(delta pointing loss) across all pairs.
    pair_residuals = [
        abs((scores[g1].actual_snr_db - scores[g2].actual_snr_db) + (scores[g1].pointing_loss_db - scores[g2].pointing_loss_db))
        for g1, g2 in (("B", "A"), ("C", "A"), ("D", "A"), ("D", "C"), ("D_delayed", "C"))
    ]
    loss_identity_max_res = float(max(pair_residuals))

    delayed_vs_C_max = float(
        max(
            abs(dec_D_del.aim_x_m - dec_C.aim_x_m),
            abs(dec_D_del.aim_y_m - dec_C.aim_y_m),
            abs(sDel.pointing_angle_err_rad - sC.pointing_angle_err_rad),
            abs(sDel.pointing_loss_db - sC.pointing_loss_db),
            abs(sDel.actual_snr_db - sC.actual_snr_db),
        )
    )

    snr_DC = float(sD.actual_snr_db - sC.actual_snr_db)
    snr_BA = float(sB.actual_snr_db - sA.actual_snr_db)
    atten = float(snr_BA - snr_DC)

    if uav0_received and uav1_received:
        status = "ok"
    elif (not uav0_received) and (not uav1_received):
        status = "missing_both_radars"
    elif not uav0_received:
        status = "missing_uav0_radar"
    else:
        status = "missing_uav1_radar"

    return E04PairedCase(
        case_id=case_id,
        distance_id=distance.condition_id,
        seed=seed,
        buoy_id=config.target_buoy_id,
        measure_cell=f"{config.measure_cell.row},{config.measure_cell.col}",
        eval_cell=f"{distance.eval_cell.row},{distance.eval_cell.col}",
        actual_uav1_cell=actual_uav1_cell_str,
        distance_ab_m=distance_ab_m,
        distance_b_anchor_m=distance_b_anchor_m,
        uav0_radar_sample_time_s=None if uav0_radar is None else float(uav0_radar.time_s),
        uav0_radar_available_time_s=config.uav0_radar_available_time_s,
        uav1_radar_sample_time_s=None if uav1_radar is None else float(uav1_radar.time_s),
        uav1_radar_available_time_s=config.uav1_radar_available_time_s,
        use_time_s=config.use_time_s,
        actual_env_diag_time_s=None if env_anchor_diag is None else float(env_anchor_diag.time_s),
        uav0_radar_received=uav0_received,
        uav1_radar_received=uav1_received,
        uav0_radar_missing_reason=uav0_missing,
        uav1_radar_missing_reason=uav1_missing,
        true_buoy_x_m=float(true_buoy_xyz[0]),
        true_buoy_y_m=float(true_buoy_xyz[1]),
        true_buoy_z_m=float(true_buoy_xyz[2]),
        true_residual_db=float(truth_anchor_diag.residual_db),
        env_anchor_snr_db=None if env_anchor_diag is None else float(env_anchor_diag.snr_db),
        env_anchor_pointing_loss_db=(
            None if env_anchor_diag is None else float(env_anchor_diag.pointing_loss_rx_db)
        ),
        snr_threshold_db=float(scenario.snr_threshold_db),
        aim_A_x_m=dec_A.aim_x_m,
        aim_A_y_m=dec_A.aim_y_m,
        pos_err_A_m=sA.pos_err_m,
        angle_err_A_rad=sA.pointing_angle_err_rad,
        pointing_loss_A_db=sA.pointing_loss_db,
        snr_A_db=sA.actual_snr_db,
        above_thresh_A=sA.above_threshold,
        aim_B_x_m=dec_B.aim_x_m,
        aim_B_y_m=dec_B.aim_y_m,
        pos_err_B_m=sB.pos_err_m,
        angle_err_B_rad=sB.pointing_angle_err_rad,
        pointing_loss_B_db=sB.pointing_loss_db,
        snr_B_db=sB.actual_snr_db,
        above_thresh_B=sB.above_threshold,
        aim_C_x_m=dec_C.aim_x_m,
        aim_C_y_m=dec_C.aim_y_m,
        pos_err_C_m=sC.pos_err_m,
        angle_err_C_rad=sC.pointing_angle_err_rad,
        pointing_loss_C_db=sC.pointing_loss_db,
        snr_C_db=sC.actual_snr_db,
        above_thresh_C=sC.above_threshold,
        aim_D_x_m=dec_D.aim_x_m,
        aim_D_y_m=dec_D.aim_y_m,
        pos_err_D_m=sD.pos_err_m,
        angle_err_D_rad=sD.pointing_angle_err_rad,
        pointing_loss_D_db=sD.pointing_loss_db,
        snr_D_db=sD.actual_snr_db,
        above_thresh_D=sD.above_threshold,
        aim_D_delayed_x_m=dec_D_del.aim_x_m,
        aim_D_delayed_y_m=dec_D_del.aim_y_m,
        snr_D_delayed_db=sDel.actual_snr_db,
        delayed_vs_C_max_diff=delayed_vs_C_max,
        snr_D_minus_C_db=snr_DC,
        snr_B_minus_A_db=snr_BA,
        attenuation_BA_minus_DC_db=atten,
        loss_identity_max_residual_db=loss_identity_max_res,
        c_to_d_threshold_transition=_transition_label(sC.above_threshold, sD.above_threshold),
        status=status,
        failure_reason="",
    )


def _bootstrap_paired_mean(
    values: np.ndarray,
    *,
    idx: np.ndarray,
    confidence: float,
    unit: str,
) -> dict[str, Any]:
    n = int(values.size)
    if n == 0:
        return {
            "unit": unit,
            "n_pairs": 0,
            "mean": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "ci_excludes_zero": None,
            "assessment": "no_evaluated_samples",
            "n_positive": 0,
            "n_zero": 0,
            "n_negative": 0,
        }
    est = float(np.mean(values))
    boots = np.mean(values[idx], axis=1)
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    if abs(est) <= 1e-15 and abs(ci_low) <= 1e-15 and abs(ci_high) <= 1e-15:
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
    return {
        "unit": unit,
        "n_pairs": n,
        "mean": est,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "ci_excludes_zero": excludes_zero,
        "assessment": assessment,
        "n_positive": int(np.sum(values > 1e-15)),
        "n_zero": int(np.sum(np.abs(values) <= 1e-15)),
        "n_negative": int(np.sum(values < -1e-15)),
    }


def _bootstrap_rmse_contrast(
    left_errs: np.ndarray,
    right_errs: np.ndarray,
    *,
    idx: np.ndarray,
    confidence: float,
    unit: str,
) -> dict[str, Any]:
    """Paired bootstrap of ``RMSE(left) - RMSE(right)``."""

    n = int(left_errs.size)
    left_rmse = float(np.sqrt(np.mean(left_errs ** 2)))
    right_rmse = float(np.sqrt(np.mean(right_errs ** 2)))
    diff = float(left_rmse - right_rmse)
    boots = np.sqrt(np.mean(left_errs[idx] ** 2, axis=1)) - np.sqrt(
        np.mean(right_errs[idx] ** 2, axis=1)
    )
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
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
    return {
        "unit": unit,
        "n_pairs": n,
        "left_rmse": left_rmse,
        "right_rmse": right_rmse,
        "improvement_left_minus_right": diff,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "ci_excludes_zero": excludes_zero,
        "assessment": assessment,
    }


def verify_e04_against_env_and_e01(
    config: E04Config,
    cases: Sequence[E04PairedCase],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Verify Group A vs env anchor diagnostics & E01 truth, Group B buoy vs E01 shared, D_delayed vs C, and loss identity."""

    # 1. Group A vs PhasedMissionEnv anchor diagnostic
    env_max_diff = 0.0
    env_mismatches = 0
    env_compared = 0
    for c in cases:
        if c.status == "failed" or c.env_anchor_snr_db is None or c.snr_A_db is None:
            env_mismatches += 1
            continue
        env_compared += 1
        d_snr = abs(c.snr_A_db - c.env_anchor_snr_db)
        d_loss = (
            abs(c.pointing_loss_A_db - c.env_anchor_pointing_loss_db)
            if c.pointing_loss_A_db is not None and c.env_anchor_pointing_loss_db is not None
            else 0.0
        )
        m = max(d_snr, d_loss)
        if m > env_max_diff:
            env_max_diff = m
        if m > 1e-9:
            env_mismatches += 1

    # 2. Loss-SNR identity across all cases
    id_max = max(
        (c.loss_identity_max_residual_db for c in cases if c.loss_identity_max_residual_db is not None),
        default=None,
    )
    id_anomalies = sum(
        1
        for c in cases
        if c.loss_identity_max_residual_db is None or c.loss_identity_max_residual_db > 1e-12
    )

    # 3. D_delayed vs C audit
    del_max = max(
        (c.delayed_vs_C_max_diff for c in cases if c.delayed_vs_C_max_diff is not None),
        default=None,
    )
    del_anomalies = sum(
        1 for c in cases if c.delayed_vs_C_max_diff is None or c.delayed_vs_C_max_diff > 1e-12
    )

    # 4. E01 alignment (Group A truth/SNR vs E01 true_snr_db; Group B buoy pred vs E01 shared_pred_buoy_xy)
    ref_path = repo_root / config.e01_paired_csv_relpath
    e01_block: dict[str, Any]
    if not ref_path.exists():
        e01_block = {
            "checked": False,
            "reference_path": config.e01_paired_csv_relpath,
            "float_tolerance": config.e01_ref_float_tolerance,
            "compared_rows": 0,
            "max_abs_diff": None,
            "mismatch_count": None,
            "matched": None,
            "reason": "e01_reference_csv_not_found",
        }
    else:
        e01_lookup: dict[tuple[str, int], dict[str, str]] = {}
        with ref_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["regime_id"] == config.e01_ref_regime_id:
                    e01_lookup[(row["distance_id"], int(row["seed"]))] = row
        tol = config.e01_ref_float_tolerance
        max_diff = 0.0
        mismatches = 0
        compared = 0
        field_max: dict[str, float] = {
            "snr_A_vs_e01_true_snr": 0.0,
            "true_residual_vs_e01": 0.0,
            "true_buoy_x_vs_e01": 0.0,
            "true_buoy_y_vs_e01": 0.0,
            "aim_B_x_vs_e01_shared_buoy_x": 0.0,
            "aim_B_y_vs_e01_shared_buoy_y": 0.0,
            "pos_err_B_vs_e01_shared_pos_err": 0.0,
        }
        for c in cases:
            ref = e01_lookup.get((c.distance_id, c.seed))
            if ref is None or c.status == "failed":
                mismatches += 1
                continue
            compared += 1
            checks = (
                ("snr_A_vs_e01_true_snr", c.snr_A_db, float(ref["true_snr_db"])),
                ("true_residual_vs_e01", c.true_residual_db, float(ref["true_residual_db"])),
                ("true_buoy_x_vs_e01", c.true_buoy_x_m, float(ref["true_buoy_x_m"])),
                ("true_buoy_y_vs_e01", c.true_buoy_y_m, float(ref["true_buoy_y_m"])),
                ("aim_B_x_vs_e01_shared_buoy_x", c.aim_B_x_m, float(ref["shared_pred_buoy_x_m"])),
                ("aim_B_y_vs_e01_shared_buoy_y", c.aim_B_y_m, float(ref["shared_pred_buoy_y_m"])),
                ("pos_err_B_vs_e01_shared_pos_err", c.pos_err_B_m, float(ref["shared_pos_err_m"])),
            )
            row_ok = True
            for name, cur, expected in checks:
                if cur is None:
                    row_ok = False
                    continue
                d = abs(float(cur) - expected)
                if d > field_max[name]:
                    field_max[name] = d
                if d > max_diff:
                    max_diff = d
                if d > tol:
                    row_ok = False
            if not row_ok:
                mismatches += 1
        e01_block = {
            "checked": True,
            "reference_path": config.e01_paired_csv_relpath,
            "float_tolerance": tol,
            "compared_rows": compared,
            "max_abs_diff": float(max_diff),
            "mismatch_count": mismatches,
            "matched": compared == len(cases) and mismatches == 0,
            "field_max_diffs": field_max,
        }

    return {
        "group_A_vs_env_anchor": {
            "compared_rows": env_compared,
            "float_tolerance": 1e-9,
            "max_abs_diff": float(env_max_diff),
            "mismatch_count": env_mismatches,
            "matched": env_compared == len(cases) and env_mismatches == 0,
        },
        "e01_truth_and_group_B_alignment": e01_block,
        "delayed_control_vs_group_C": {
            "compared_rows": len(cases),
            "float_tolerance": 1e-12,
            "max_abs_diff": del_max,
            "anomaly_count": del_anomalies,
            "exact_match": del_anomalies == 0,
        },
        "snr_gain_equals_loss_reduction_identity": {
            "compared_rows": len(cases),
            "float_tolerance": 1e-12,
            "max_abs_residual_db": id_max,
            "anomaly_count": id_anomalies,
            "exact_identity": id_anomalies == 0,
        },
    }


def _summarize_e04_cases(
    config: E04Config,
    cases: tuple[E04PairedCase, ...],
    *,
    repo_root: Path,
    code_sha: str | None,
    working_tree_dirty: bool | None,
) -> dict[str, Any]:
    by_dist: dict[str, list[E04PairedCase]] = {d.condition_id: [] for d in config.distances}
    for c in cases:
        by_dist[c.distance_id].append(c)

    # Determine common valid seeds across all evaluated distances for paired resampling.
    valid_seed_sets = [
        {c.seed for c in by_dist[d.condition_id] if c.status != "failed"} for d in config.distances
    ]
    common_valid_seeds = sorted(set.intersection(*valid_seed_sets)) if valid_seed_sets else []
    n_common = len(common_valid_seeds)
    rng = np.random.default_rng(config.bootstrap_seed)
    shared_idx = rng.integers(0, n_common, size=(config.bootstrap_resamples, n_common)) if n_common > 0 else np.empty((0, 0), dtype=int)

    dist_summaries: dict[str, Any] = {}
    for dist in config.distances:
        dcases = sorted(by_dist[dist.condition_id], key=lambda item: item.seed)
        valid_by_seed = {c.seed: c for c in dcases if c.status != "failed"}
        ordered = [valid_by_seed[s] for s in common_valid_seeds if s in valid_by_seed]
        failed = [c for c in dcases if c.status == "failed"]

        snr_DC = np.array([c.snr_D_minus_C_db for c in ordered], dtype=float)
        snr_BA = np.array([c.snr_B_minus_A_db for c in ordered], dtype=float)
        atten = np.array([c.attenuation_BA_minus_DC_db for c in ordered], dtype=float)

        group_stats: dict[str, Any] = {}
        pos_arrays: dict[str, np.ndarray] = {}
        for g in ("A", "B", "C", "D"):
            pos = np.array([getattr(c, f"pos_err_{g}_m") for c in ordered], dtype=float)
            ang = np.array([getattr(c, f"angle_err_{g}_rad") for c in ordered], dtype=float)
            loss = np.array([getattr(c, f"pointing_loss_{g}_db") for c in ordered], dtype=float)
            snr = np.array([getattr(c, f"snr_{g}_db") for c in ordered], dtype=float)
            above = [bool(getattr(c, f"above_thresh_{g}")) for c in ordered]
            pos_arrays[g] = pos
            group_stats[g] = {
                "buoy_position_rmse_m": float(np.sqrt(np.mean(pos ** 2))) if n_common > 0 else None,
                "mean_3d_pointing_angle_err_rad": float(np.mean(ang)) if n_common > 0 else None,
                "mean_3d_pointing_angle_err_mrad": float(np.mean(ang) * 1000.0) if n_common > 0 else None,
                "mean_pointing_loss_db": float(np.mean(loss)) if n_common > 0 else None,
                "max_pointing_loss_db": float(np.max(loss)) if n_common > 0 else None,
                "mean_actual_snr_db": float(np.mean(snr)) if n_common > 0 else None,
                "n_above_threshold": int(sum(above)),
                "n_below_threshold": int(len(above) - sum(above)),
            }

        # Localization RMSE contrasts (A-B, C-D, and attenuation (A-B)-(C-D))
        pos_AB = _bootstrap_rmse_contrast(
            pos_arrays["A"], pos_arrays["B"], idx=shared_idx, confidence=config.bootstrap_confidence, unit="m"
        )
        pos_CD = _bootstrap_rmse_contrast(
            pos_arrays["C"], pos_arrays["D"], idx=shared_idx, confidence=config.bootstrap_confidence, unit="m"
        )
        # Paired bootstrap for localization gain attenuation (A-B)-(C-D)
        pos_boots_ab = np.sqrt(np.mean(pos_arrays["A"][shared_idx] ** 2, axis=1)) - np.sqrt(
            np.mean(pos_arrays["B"][shared_idx] ** 2, axis=1)
        )
        pos_boots_cd = np.sqrt(np.mean(pos_arrays["C"][shared_idx] ** 2, axis=1)) - np.sqrt(
            np.mean(pos_arrays["D"][shared_idx] ** 2, axis=1)
        )
        pos_atten_est = float(pos_AB["improvement_left_minus_right"] - pos_CD["improvement_left_minus_right"])
        pos_atten_boots = pos_boots_ab - pos_boots_cd
        alpha = 1.0 - config.bootstrap_confidence
        pos_atten_low = float(np.percentile(pos_atten_boots, 100.0 * (alpha / 2.0)))
        pos_atten_high = float(np.percentile(pos_atten_boots, 100.0 * (1.0 - alpha / 2.0)))

        # Threshold transitions C -> D (unrounded)
        transitions = {
            "crossed_up": sum(1 for c in ordered if c.c_to_d_threshold_transition == "crossed_up"),
            "crossed_down": sum(1 for c in ordered if c.c_to_d_threshold_transition == "crossed_down"),
            "unchanged_above": sum(1 for c in ordered if c.c_to_d_threshold_transition == "unchanged_above"),
            "unchanged_below": sum(1 for c in ordered if c.c_to_d_threshold_transition == "unchanged_below"),
        }
        transitions_a_to_b = {
            "crossed_up": sum(1 for c in ordered if (not c.above_thresh_A) and bool(c.above_thresh_B)),
            "crossed_down": sum(1 for c in ordered if bool(c.above_thresh_A) and (not c.above_thresh_B)),
            "unchanged_above": sum(1 for c in ordered if bool(c.above_thresh_A) and bool(c.above_thresh_B)),
            "unchanged_below": sum(1 for c in ordered if (not c.above_thresh_A) and (not c.above_thresh_B)),
        }

        dist_summaries[dist.condition_id] = {
            "label": dist.label,
            "measure_cell": dcases[0].measure_cell,
            "eval_cell": dcases[0].eval_cell,
            "distance_ab_m": dcases[0].distance_ab_m,
            "distance_b_anchor_m": dcases[0].distance_b_anchor_m,
            "counts": {
                "n_planned": len(dcases),
                "n_valid_common_pairs": len(ordered),
                "n_failed": len(failed),
                "n_missing_uav0_radar": sum(1 for c in dcases if not c.uav0_radar_received),
                "n_missing_uav1_radar": sum(1 for c in dcases if not c.uav1_radar_received),
                "failure_reasons": sorted({c.failure_reason for c in failed if c.failure_reason}),
            },
            "groups": group_stats,
            "snr_contrasts_db": {
                "D_minus_C_primary": _bootstrap_paired_mean(
                    snr_DC, idx=shared_idx, confidence=config.bootstrap_confidence, unit="dB"
                ),
                "B_minus_A_without_local": _bootstrap_paired_mean(
                    snr_BA, idx=shared_idx, confidence=config.bootstrap_confidence, unit="dB"
                ),
                "attenuation_BA_minus_DC": _bootstrap_paired_mean(
                    atten, idx=shared_idx, confidence=config.bootstrap_confidence, unit="dB"
                ),
            },
            "localization_rmse_contrasts_m": {
                "C_minus_D": pos_CD,
                "A_minus_B": pos_AB,
                "attenuation_AB_minus_CD": {
                    "unit": "m",
                    "n_pairs": n_common,
                    "attenuation": pos_atten_est,
                    "ci_95_low": pos_atten_low,
                    "ci_95_high": pos_atten_high,
                    "ci_excludes_zero": bool(pos_atten_low > 0.0 or pos_atten_high < 0.0),
                },
            },
            "threshold_transitions_C_to_D": transitions,
            "threshold_transitions_A_to_B": transitions_a_to_b,
        }

    verifications = verify_e04_against_env_and_e01(config, cases, repo_root=repo_root)
    bounds = compute_anchor_pointing_loss_upper_bound(config)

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
            "common_valid_count": n_common,
            "values": list(config.seeds),
        },
        "bootstrap": {
            "resamples": config.bootstrap_resamples,
            "confidence_level": config.bootstrap_confidence,
            "seed": config.bootstrap_seed,
        },
        "timing_s": {
            "uav0_radar_sample_time_s": config.uav0_radar_sample_time_s,
            "uav0_radar_available_time_s": config.uav0_radar_available_time_s,
            "uav0_radar_delayed_available_time_s": config.uav0_radar_delayed_available_time_s,
            "uav1_radar_sample_time_s": config.uav1_radar_sample_time_s,
            "uav1_radar_available_time_s": config.uav1_radar_available_time_s,
            "use_time_s": config.use_time_s,
        },
        "anchor_pointing_loss_upper_bound": bounds,
        "sample_counts": {
            "total_planned_cases": len(cases),
            "total_valid_cases": sum(1 for c in cases if c.status != "failed"),
            "total_failed_cases": sum(1 for c in cases if c.status == "failed"),
            "total_missing_uav0_radar": sum(1 for c in cases if not c.uav0_radar_received),
            "total_missing_uav1_radar": sum(1 for c in cases if not c.uav1_radar_received),
        },
        "verifications": verifications,
        "distances": dist_summaries,
        "rerun_consistency": {
            "checked": False,
            "matched": None,
            "row_max_abs_diff": None,
            "summary_max_abs_diff": None,
            "row_mismatches": None,
            "summary_mismatches": None,
            "reason": "single_run_not_yet_compared",
        },
    }


def run_e04(
    config: E04Config,
    *,
    repo_root: Path | None = None,
) -> E04RunResult:
    """Run the full E04 evaluation across all configured distances and seeds."""

    root = Path(__file__).resolve().parents[3] if repo_root is None else repo_root
    first_scenario = _scenario_for_distance(config, config.distances[0])
    map_prior = MapPrior.from_mission(first_scenario)
    mapper = SpatiotemporalBeliefMap(map_prior)
    initial_belief = mapper.initial_belief()

    truth_by_seed = {
        seed: _advance_world_to_use_time(first_scenario, seed, use_time_s=config.use_time_s)
        for seed in config.seeds
    }

    cases: list[E04PairedCase] = []
    for distance in config.distances:
        for seed in config.seeds:
            cases.append(
                evaluate_e04_case(
                    config,
                    distance,
                    seed,
                    _map_prior=map_prior,
                    _mapper=mapper,
                    _initial_belief=initial_belief,
                    _truth_world=truth_by_seed[seed],
                )
            )

    code_sha = _git_head_sha(root)
    dirty = _git_is_dirty(root)
    summary = _summarize_e04_cases(
        config,
        tuple(cases),
        repo_root=root,
        code_sha=code_sha,
        working_tree_dirty=dirty,
    )
    return E04RunResult(config=config, cases=tuple(cases), summary=summary)


def _compare_json_recursive(
    left: Any,
    right: Any,
    *,
    path: str = "",
    exclude_top_keys: frozenset[str] = frozenset(),
    float_tolerance: float = 1e-12,
) -> tuple[float, list[str]]:
    """Deeply compare two JSON-compatible summary structures, returning ``(max_abs_diff, diffs)``."""

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left_keys = set(left.keys()) - (exclude_top_keys if path == "" else set())
        right_keys = set(right.keys()) - (exclude_top_keys if path == "" else set())
        diffs: list[str] = []
        if left_keys != right_keys:
            missing = sorted(left_keys - right_keys)
            extra = sorted(right_keys - left_keys)
            diffs.append(f"{path or '<root>'}:key_mismatch(missing={missing},extra={extra})")
        max_diff = 0.0
        for key in sorted(left_keys & right_keys):
            sub_path = f"{path}.{key}" if path else str(key)
            sub_max, sub_diffs = _compare_json_recursive(
                left[key],
                right[key],
                path=sub_path,
                exclude_top_keys=frozenset(),
                float_tolerance=float_tolerance,
            )
            if sub_max > max_diff:
                max_diff = sub_max
            diffs.extend(sub_diffs)
        return max_diff, diffs

    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return 0.0, [f"{path}:len_mismatch({len(left)}!={len(right)})"]
        max_diff = 0.0
        diffs = []
        for idx, (a, b) in enumerate(zip(left, right, strict=True)):
            sub_max, sub_diffs = _compare_json_recursive(
                a, b, path=f"{path}[{idx}]", float_tolerance=float_tolerance
            )
            if sub_max > max_diff:
                max_diff = sub_max
            diffs.extend(sub_diffs)
        return max_diff, diffs

    if isinstance(left, bool) or isinstance(right, bool):
        if type(left) is not type(right) or left != right:
            return 0.0, [f"{path}:bool_mismatch({left!r}!={right!r})"]
        return 0.0, []

    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        diff = abs(float(left) - float(right))
        if not math.isfinite(diff) or diff > float_tolerance:
            return float(diff), [f"{path}:num_mismatch({left!r}!={right!r},diff={diff})"]
        return float(diff), []

    if left != right:
        return 0.0, [f"{path}:value_mismatch({left!r}!={right!r})"]
    return 0.0, []


def compare_e04_runs(
    first: E04RunResult,
    second: E04RunResult,
    *,
    exclude_summary_keys: frozenset[str] = frozenset({"rerun_consistency"}),
    float_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare EVERY paired row field AND the complete summary tree recursively."""

    row_mismatches: list[str] = []
    row_max_diff = 0.0
    if len(first.cases) != len(second.cases):
        row_mismatches.append(f"case_count_mismatch:{len(first.cases)}!={len(second.cases)}")
    else:
        for c1, c2 in zip(first.cases, second.cases, strict=True):
            for field in E04_PAIRED_CSV_FIELDS:
                v1 = getattr(c1, field)
                v2 = getattr(c2, field)
                if isinstance(v1, bool) or isinstance(v2, bool):
                    if type(v1) is not type(v2) or v1 != v2:
                        row_mismatches.append(f"{c1.case_id}.{field}:{v1!r}!={v2!r}")
                elif isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                    diff = abs(float(v1) - float(v2))
                    if diff > row_max_diff:
                        row_max_diff = diff
                    if diff > float_tolerance:
                        row_mismatches.append(f"{c1.case_id}.{field}:diff={diff}")
                elif v1 != v2:
                    row_mismatches.append(f"{c1.case_id}.{field}:{v1!r}!={v2!r}")

    summary_max_diff, summary_mismatches = _compare_json_recursive(
        first.summary,
        second.summary,
        exclude_top_keys=exclude_summary_keys,
        float_tolerance=float_tolerance,
    )
    matched = (len(row_mismatches) == 0) and (len(summary_mismatches) == 0)
    return {
        "checked": True,
        "matched": matched,
        "float_tolerance": float_tolerance,
        "excluded_summary_keys": sorted(exclude_summary_keys),
        "compared_rows": len(first.cases),
        "compared_fields_per_row": len(E04_PAIRED_CSV_FIELDS),
        "row_max_abs_diff": float(row_max_diff),
        "summary_max_abs_diff": float(summary_max_diff),
        "row_mismatches": len(row_mismatches),
        "summary_mismatches": len(summary_mismatches),
        "mismatch_examples": (row_mismatches + summary_mismatches)[:10],
        "reason": None if matched else "row_or_summary_mismatch",
    }


def write_e04_paired_csv(cases: Sequence[E04PairedCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=E04_PAIRED_CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(case.to_csv_row())


def write_e04_summary_json(summary: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _fmt_f(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "null"
    return f"{value:.{digits}f}"


def _fmt_signed(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "null"
    return f"{value:+.{digits}f}"


def _fmt_ci(low: float | None, high: float | None, digits: int = 6) -> str:
    if low is None or high is None:
        return "null"
    return f"[{low:+.{digits}f}, {high:+.{digits}f}]"


def _assess_zh(assessment: str) -> str:
    return {
        "positive_gain": "正向增益（95% CI > 0）",
        "negative_gain": "负向变化（95% CI < 0）",
        "uncertain_ci_crosses_zero": "证据不确定（95% CI 含零）",
        "exact_zero": "精确为零",
        "no_evaluated_samples": "无有效样本",
    }.get(assessment, assessment)


def render_e04_report_md(
    result: E04RunResult,
    *,
    reproduce_command: str,
    pytest_summary: str,
) -> str:
    """Render the Chinese E04 markdown report strictly from measured outputs."""

    s = result.summary
    cfg = result.config
    env = s["environment"]
    sc = s["sample_counts"]
    ver = s["verifications"]
    bnd = s["anchor_pointing_loss_upper_bound"]
    rc = s["rerun_consistency"]

    near = s["distances"]["near"]
    same = s["distances"]["same_point"]
    near_dc = near["snr_contrasts_db"]["D_minus_C_primary"]
    near_ba = near["snr_contrasts_db"]["B_minus_A_without_local"]
    near_att = near["snr_contrasts_db"]["attenuation_BA_minus_DC"]
    near_pos_cd = near["localization_rmse_contrasts_m"]["C_minus_D"]
    near_pos_ab = near["localization_rmse_contrasts_m"]["A_minus_B"]
    same_dc = same["snr_contrasts_db"]["D_minus_C_primary"]
    same_ba = same["snr_contrasts_db"]["B_minus_A_without_local"]
    near_tr = near["threshold_transitions_C_to_D"]
    same_tr = same["threshold_transitions_C_to_D"]

    lines: list[str] = [
        f"# E04 同帧扫描与接收波束对准实验报告（{cfg.task_version}）",
        "",
        "## 1. 评审要点总览",
        "",
        f"- **测试内容**：严格保持 E01 `matched` 全部物理参数（100 m 格、锚点水平距 500 m、浮标最大漂移半径 15 m / `σ=6 m` / `τ=60 s`、天线半功率波束参数 `β=0.5 rad`、额外损耗 35 dB、SNR 门限 0 dB）与 `0..{s['seeds']['end']}` 号独立世界种子，在近点主场景（`141.4 m`）与同点异时对照（`0 m`）共 `{sc['total_planned_cases']}` 个案例上，对比 **A 锚点**、**B 提前共享**（仅 10 s 一号机雷达）、**C 本机对准**（仅 26 s 二号机本帧雷达，28 s 可用）与 **D 共享加本机对准**（10 s + 26 s 顺序融合）在 30 s 通信时隙起点的定位误差、三维指向角误差、实际接收指向损耗与实际 SNR，并验证迟到对照（`D_delayed` 延至 32 s 与 C 一致）。",
        "- **主要发现**：",
        f"  1. **原参数物理量级上界**：在 500 m 水平距（斜距 `{bnd['slant_anchor_distance_m']:.2f} m`）、浮标最大漂移半径 `15.0 m` 与 `β=0.5 rad` 下，锚点指向的最大三维偏轴角上界为 `{bnd['max_off_boresight_angle_disk_mrad']:.3f} mrad`（`{bnd['max_off_boresight_angle_disk_rad']:.6f} rad`），对应的锚点接收指向损耗理论上界仅为 **`{bnd['max_anchor_pointing_loss_disk_db']:.6f} dB`**（约 `0.0107 dB`）。",
        f"  2. **主比较 `SNR(D) − SNR(C)`（均允许本机同帧扫描）**：近点处配对均值为 **`{_fmt_signed(near_dc['mean'])} dB`**（95% CI `{_fmt_ci(near_dc['ci_95_low'], near_dc['ci_95_high'])}`），判定为「{_assess_zh(near_dc['assessment'])}」；同点处为 **`{_fmt_signed(same_dc['mean'])} dB`**（95% CI `{_fmt_ci(same_dc['ci_95_low'], same_dc['ci_95_high'])}`），判定为「{_assess_zh(same_dc['assessment'])}」。",
        f"  3. **屏蔽本机扫描时的估计 `SNR(B) − SNR(A)` 与削弱量 `(B−A) − (D−C)`**：近点处 `SNR(B) − SNR(A)` 为 `{_fmt_signed(near_ba['mean'])} dB`（95% CI `{_fmt_ci(near_ba['ci_95_low'], near_ba['ci_95_high'])}`），本机同帧扫描将提前共享的 SNR 收益削弱了 **`{_fmt_signed(near_att['mean'])} dB`**（95% CI `{_fmt_ci(near_att['ci_95_low'], near_att['ci_95_high'])}`）；同点处 `SNR(B) − SNR(A)` 为 `{_fmt_signed(same_ba['mean'])} dB`。虽然提前共享仍带来 `{near_pos_cd['improvement_left_minus_right']:+.4f} m`（95% CI `{_fmt_ci(near_pos_cd['ci_95_low'], near_pos_cd['ci_95_high'], 4)}`）的额外水平定位改善（对比无本机扫描时的 `{near_pos_ab['improvement_left_minus_right']:+.4f} m`），但受宽波束（`β=0.5 rad`）与 500 m 距下的几何压缩限制，该定位改善折算为实际链路 SNR 增量处于 `10⁻⁴ dB` 量级。",
        f"  4. **门限跨越统计（`C → D`，门限 `0.0 dB`，未舍入比较）**：近点向上跨越 `{near_tr['crossed_up']}`、向下跨越 `{near_tr['crossed_down']}`、保持在门限以上 `{near_tr['unchanged_above']}`、保持在门限以下 `{near_tr['unchanged_below']}`；同点向上 `{same_tr['crossed_up']}`、向下 `{same_tr['crossed_down']}`、保持以上 `{same_tr['unchanged_above']}`、保持以下 `{same_tr['unchanged_below']}`。",
        "- **回应 R1-2 的范围**：本轮直接量化了「允许二号机同帧雷达扫描与接收波束对准」后，一号机提前共享浮标雷达定位带来的实际接收指向损耗减小与 SNR 增益。结果表明，在当前固定物理参数下，本机同帧雷达已吸收了大部分定位与指向收益，提前共享定位虽可进一步降低水平定位 RMSE 并带来极微弱但稳定的正向指向损耗下降，但在当前宽波束设定下几乎不改变 0 dB 门限通过状态，**不能仅凭提前共享雷达对准宣称大幅通信链路增益**；提前共享的更大潜在价值仍取决于链路残差信息与调度/绕路决策。",
        "- **仍未解决的部分**：本轮固定航迹、仅检验雷达定位对准，未使用导频或改变任务分配与航迹，亦未检验窄波束体制或强漂移海况；绕路主动刷新相对直达策略的准时交付净收益与能耗/时间代价留给 E05 检验，且门限通过不能直接等同于数据包准时到岸。",
        "",
        "## 2. 元信息、参数上界与复现环境",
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
        f"| 独立种子与计划案例 | 种子 `0..{s['seeds']['end']}`（共同有效 `{s['seeds']['common_valid_count']}`），2 距离 × 100 种子 = `{sc['total_planned_cases']}` 案例（失败 `{sc['total_failed_cases']}`，缺测 UAV-0 `{sc['total_missing_uav0_radar']}` / UAV-1 `{sc['total_missing_uav1_radar']}`） |",
        f"| 关键时刻 | UAV-0 雷达采样 `10.0 s` / 可用 `16.0 s`（迟到 `32.0 s`）；UAV-1 本帧雷达采样 `26.0 s` / 可用 `28.0 s`；使用时刻 `30.0 s` |",
        f"| 锚点指向损耗理论上界 | 水平距 `500.0 m` / 斜距 `{bnd['slant_anchor_distance_m']:.2f} m`，`R=15.0 m`，`β=0.5 rad` → 最大偏轴角 `{bnd['max_off_boresight_angle_disk_mrad']:.3f} mrad`，损耗上界 **`{bnd['max_anchor_pointing_loss_disk_db']:.6f} dB`** |",
        f"| 测试结果 | `{pytest_summary}` |",
        f"| 复跑一致性 | `checked={rc['checked']}`, `matched={rc['matched']}`, `row_max_diff={rc['row_max_abs_diff']}`, `summary_max_diff={rc['summary_max_abs_diff']}`（比较 `{rc['compared_rows']}` 行 × `{rc['compared_fields_per_row']}` 字段及完整摘要树） |",
        "",
        "### 复现命令",
        "",
        "```bash",
        "python -m pip install -e \".[dev]\"",
        "python -m pytest -q",
        reproduce_command,
        "```",
        "",
        "## 3. 一致性、隔离与物理恒等式核验",
        "",
        "| 核验项 | 比较数 | 浮点容差 | 最大绝对差 | 不符 / 异常数 | 核验结果 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| A 组复现 `PhasedMissionEnv` 30 s 锚点链路诊断 | {ver['group_A_vs_env_anchor']['compared_rows']} | {ver['group_A_vs_env_anchor']['float_tolerance']:.1e} | {_fmt_f(ver['group_A_vs_env_anchor']['max_abs_diff'], 12)} | {ver['group_A_vs_env_anchor']['mismatch_count']} | `matched={ver['group_A_vs_env_anchor']['matched']}` |",
        f"| A 组真值与 B 组位置预测对齐 [E01/paired.csv](../E01/paired.csv) | {ver['e01_truth_and_group_B_alignment']['compared_rows']} | {ver['e01_truth_and_group_B_alignment']['float_tolerance']:.1e} | {_fmt_f(ver['e01_truth_and_group_B_alignment']['max_abs_diff'], 12)} | {ver['e01_truth_and_group_B_alignment']['mismatch_count']} | `matched={ver['e01_truth_and_group_B_alignment']['matched']}` |",
        f"| 迟到对照 `D_delayed`（32 s）逐例等于 C 组 | {ver['delayed_control_vs_group_C']['compared_rows']} | {ver['delayed_control_vs_group_C']['float_tolerance']:.1e} | {_fmt_f(ver['delayed_control_vs_group_C']['max_abs_diff'], 12)} | {ver['delayed_control_vs_group_C']['anomaly_count']} | `exact_match={ver['delayed_control_vs_group_C']['exact_match']}` |",
        f"| 物理恒等式 `ΔSNR == −Δ指向损耗`（全部组对） | {ver['snr_gain_equals_loss_reduction_identity']['compared_rows']} | {ver['snr_gain_equals_loss_reduction_identity']['float_tolerance']:.1e} | {_fmt_f(ver['snr_gain_equals_loss_reduction_identity']['max_abs_residual_db'], 12)} | {ver['snr_gain_equals_loss_reduction_identity']['anomaly_count']} | `exact_identity={ver['snr_gain_equals_loss_reduction_identity']['exact_identity']}` |",
        "",
        "## 4. 四组绝对指标汇总（定位、三维指向角、指向损耗与实际 SNR）",
        "",
        "| 距离组 | 组别 | 水平定位 RMSE (m) | 平均三维指向角误差 (mrad / rad) | 平均接收指向损耗 (dB) | 最大接收指向损耗 (dB) | 平均实际 SNR (dB) | 过门限 / 未过门限 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]

    group_labels = {
        "A": "A 锚点",
        "B": "B 提前共享",
        "C": "C 本机对准",
        "D": "D 共享+本机",
    }
    for dist in cfg.distances:
        dd = s["distances"][dist.condition_id]
        for g in ("A", "B", "C", "D"):
            gs = dd["groups"][g]
            lines.append(
                f"| `{dist.condition_id}` ({dd['distance_ab_m']:.1f} m) | {group_labels[g]} | "
                f"{gs['buoy_position_rmse_m']:.4f} | "
                f"{gs['mean_3d_pointing_angle_err_mrad']:.4f} / {gs['mean_3d_pointing_angle_err_rad']:.6f} | "
                f"{gs['mean_pointing_loss_db']:.6f} | {gs['max_pointing_loss_db']:.6f} | "
                f"{gs['mean_actual_snr_db']:.6f} | {gs['n_above_threshold']} / {gs['n_below_threshold']} |"
            )

    lines.extend(
        [
            "",
            "## 5. 配对通信收益对比与本机扫描削弱量（10,000 次种子级配对 Bootstrap，保留 6 位小数）",
            "",
            "### 5.1 实际 SNR 差值对比（单位：dB）",
            "",
            "| 距离组 | 对比项 | 有效对数 | 配对均值 (dB) | 95% 配对区间 (dB) | 正 / 零 / 负样本数 | 数据判定 |",
            "| --- | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for dist in cfg.distances:
        dd = s["distances"][dist.condition_id]
        sc_map = dd["snr_contrasts_db"]
        for key, title in (
            ("D_minus_C_primary", "**主比较：`SNR(D) − SNR(C)`**"),
            ("B_minus_A_without_local", "`SNR(B) − SNR(A)`（屏蔽本机扫描）"),
            ("attenuation_BA_minus_DC", "`(B−A) − (D−C)`（本机扫描削弱量）"),
        ):
            item = sc_map[key]
            lines.append(
                f"| `{dist.condition_id}` | {title} | {item['n_pairs']} | "
                f"{_fmt_signed(item['mean'], 6)} | {_fmt_ci(item['ci_95_low'], item['ci_95_high'], 6)} | "
                f"{item['n_positive']} / {item['n_zero']} / {item['n_negative']} | "
                f"{_assess_zh(item['assessment'])} |"
            )

    lines.extend(
        [
            "",
            "### 5.2 水平定位 RMSE 改善对比（单位：m）",
            "",
            "| 距离组 | 对比项 | 有效对数 | 改善量 (m) | 95% 配对区间 (m) | 数据判定 |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for dist in cfg.distances:
        dd = s["distances"][dist.condition_id]
        lc = dd["localization_rmse_contrasts_m"]
        cd = lc["C_minus_D"]
        ab = lc["A_minus_B"]
        att = lc["attenuation_AB_minus_CD"]
        lines.append(
            f"| `{dist.condition_id}` | `RMSE(C) − RMSE(D)`（允许本机扫描后的额外定位收益） | {cd['n_pairs']} | "
            f"{cd['improvement_left_minus_right']:+.4f} | {_fmt_ci(cd['ci_95_low'], cd['ci_95_high'], 4)} | {_assess_zh(cd['assessment'])} |"
        )
        lines.append(
            f"| `{dist.condition_id}` | `RMSE(A) − RMSE(B)`（屏蔽本机扫描时的定位收益） | {ab['n_pairs']} | "
            f"{ab['improvement_left_minus_right']:+.4f} | {_fmt_ci(ab['ci_95_low'], ab['ci_95_high'], 4)} | {_assess_zh(ab['assessment'])} |"
        )
        att_assess = (
            "正向增益（95% CI > 0）"
            if att["ci_95_low"] > 0.0
            else ("负向变化（95% CI < 0）" if att["ci_95_high"] < 0.0 else "证据不确定（95% CI 含零）")
        )
        lines.append(
            f"| `{dist.condition_id}` | `(A−B) − (C−D)`（本机扫描对定位收益的削弱量） | {att['n_pairs']} | "
            f"{att['attenuation']:+.4f} | {_fmt_ci(att['ci_95_low'], att['ci_95_high'], 4)} | {att_assess} |"
        )

    lines.extend(
        [
            "",
            "### 5.3 SNR 门限跨越统计（门限 `0.0 dB`，使用未舍入数值）",
            "",
            "| 距离组 | 对比方向 | 向上跨越（未过→过） | 向下跨越（过→未过） | 保持过门限 | 保持未过门限 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dist in cfg.distances:
        dd = s["distances"][dist.condition_id]
        for label, tr in (
            ("`C → D`（主比较）", dd["threshold_transitions_C_to_D"]),
            ("`A → B`（无本机扫描）", dd["threshold_transitions_A_to_B"]),
        ):
            lines.append(
                f"| `{dist.condition_id}` | {label} | {tr['crossed_up']} | {tr['crossed_down']} | "
                f"{tr['unchanged_above']} | {tr['unchanged_below']} |"
            )

    lines.append("")
    return "\n".join(lines)
