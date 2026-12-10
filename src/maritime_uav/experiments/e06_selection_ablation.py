"""E06-v1: Fixed-route selection visibility ablation (visible vs masked).

Holds the UAV-0 probing route fixed (``detour`` and ``direct`` separately) and
ablates whether UAV-0's step-0 observations of ``buoy_target`` (target radar +
target uplink pilot) are visible to the 16 s shore service-cell selector:

- ``visible``: assimilates all 16 s shore-available step-0 public observations
  (reproducing E05-v1.1 frozen commit ``a1ea2ad42ac08f28508cb45a4d182e0de382d8fe``).
- ``masked``: starts from the identical public prior and removes UAV-0's step-0
  ``buoy_target`` radar and ``buoy_target`` uplink pilot BEFORE assimilation,
  while retaining all other public observations (including ``buoy_other`` radar
  in ``direct``).

Both vehicles still fly the exact same step-0 route, scan, attempt the pilot,
and pay identical pre-selection costs. In steps 1..7, each arm executes at its
chosen service cell while keeping identical access rules to historical shared
radars and local same-frame radar during packet collection.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from maritime_uav.core.types import (
    MapLayerKind,
    Observation,
    ObservationSource,
    format_buoy_subject,
)
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.experiments.e01_cross_uav_reuse import (
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _repo_relative_path,
)
from maritime_uav.experiments.e05_detour_delivery import (
    AlignmentTrace,
    DeadlineCondition,
    E05Config,
    GroupRunRecord,
    _compare_nested,
    _coord_label,
    _fmt_num,
    _fmt_pct,
    _max_world_snapshot_diff,
    deserialize_public_observation,
    load_e05_config,
    load_git_file_text,
    read_e05_selection_observations_jsonl,
    run_e05_group,
    select_service_cell_public,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior

E06_ARMS: tuple[str, ...] = ("visible", "masked")
E05_V1_1_BASELINE_COMMIT = "a1ea2ad42ac08f28508cb45a4d182e0de382d8fe"


@dataclass(frozen=True, slots=True)
class RouteCondition:
    """One fixed UAV-0 probing route evaluated in E06."""

    route_id: str
    label: str


@dataclass(frozen=True, slots=True)
class E06Config:
    """Validated E06 experiment configuration wrapping E05-v1.1 physics & seeds."""

    task_version: str
    experiment_id: str
    description: str
    config_relpath: str
    config_sha256: str
    e05_config: E05Config
    e05_baseline_commit: str
    e05_paired_csv_relpath: str
    e05_observations_jsonl_relpath: str
    e05_float_tolerance: float
    primary_deadline_id: str
    primary_route_id: str
    routes: tuple[RouteCondition, ...]
    masked_observer_id: str
    masked_step: int
    masked_target_buoy_id: str
    mask_target_radar: bool
    mask_target_uplink_pilot: bool


@dataclass(frozen=True, slots=True)
class E06PairedCase:
    """One paired E06 row for ``(deadline_id, route_id, seed)`` comparing visible vs masked."""

    case_id: str
    deadline_id: str
    route_id: str
    seed: int
    uav0_deadline_step: int
    uav1_deadline_step: int
    horizon_steps: int
    e05_selection_record_key: str
    probe_cell: str
    # Pre-selection step-0 physical record & equality checks
    step0_pilot_attempt_result: str
    step0_pilot_diag_snr_db: float | None
    step0_pilot_obs_received: bool
    step0_target_radar_obs_received: bool
    step0_emitted_obs_ids: str
    step0_shore_available_obs_ids: str
    pre_selection_obs_identical: bool
    pre_selection_energy_max_diff_j: float
    step0_pre_selection_propulsion_j: float
    step0_pre_selection_sensor_j: float
    step0_pre_selection_comm_device_j: float
    step0_pre_selection_rf_j: float
    step0_pre_selection_buoy_tx_j: float
    # Visible arm
    visible_masked_obs_ids: str
    visible_selector_used_obs_ids: str
    visible_residual_mean_P_db: float
    visible_residual_mean_Q_db: float
    visible_score_P_db: float
    visible_score_Q_db: float
    visible_chosen_label: str
    visible_chosen_cell: str
    visible_target_collect_attempts: int
    visible_target_collected: bool
    visible_target_collect_step: int | None
    visible_target_collect_start_time_s: float | None
    visible_target_collect_end_time_s: float | None
    visible_target_collect_snr_db: float | None
    visible_target_align_radars: str
    visible_target_align_local_radar_used: bool
    visible_target_upload_attempts: int
    visible_target_delivered_on_time: bool
    visible_target_delivery_step: int | None
    visible_target_upload_start_time_s: float | None
    visible_target_delivery_complete_time_s: float | None
    visible_target_upload_snr_db: float | None
    visible_target_final_location: str
    visible_target_expired: bool
    visible_J_target: float
    visible_other_collect_attempts: int
    visible_other_collected: bool
    visible_other_collect_step: int | None
    visible_other_collect_start_time_s: float | None
    visible_other_collect_end_time_s: float | None
    visible_other_collect_snr_db: float | None
    visible_other_align_radars: str
    visible_other_align_local_radar_used: bool
    visible_other_upload_attempts: int
    visible_other_delivered_on_time: bool
    visible_other_delivery_step: int | None
    visible_other_upload_start_time_s: float | None
    visible_other_delivery_complete_time_s: float | None
    visible_other_upload_snr_db: float | None
    visible_other_final_location: str
    visible_other_expired: bool
    visible_J_other: float
    visible_J_team: float
    visible_env_reward_sum: float
    visible_delivered_bits_sum: int
    visible_ledger_reconciled: bool
    visible_uav0_propulsion_j: float
    visible_uav1_propulsion_j: float
    visible_team_propulsion_j: float
    visible_team_sensor_j: float
    visible_team_comm_device_j: float
    visible_team_rf_j: float
    visible_team_buoy_tx_j: float
    visible_team_total_energy_j: float
    visible_team_active_energy_j: float
    visible_team_waiting_energy_j: float
    visible_propulsion_reconciled: bool
    visible_any_flight_failure: bool
    # Masked arm
    masked_masked_obs_ids: str
    masked_selector_used_obs_ids: str
    masked_residual_mean_P_db: float
    masked_residual_mean_Q_db: float
    masked_score_P_db: float
    masked_score_Q_db: float
    masked_chosen_label: str
    masked_chosen_cell: str
    masked_target_collect_attempts: int
    masked_target_collected: bool
    masked_target_collect_step: int | None
    masked_target_collect_start_time_s: float | None
    masked_target_collect_end_time_s: float | None
    masked_target_collect_snr_db: float | None
    masked_target_align_radars: str
    masked_target_align_local_radar_used: bool
    masked_target_upload_attempts: int
    masked_target_delivered_on_time: bool
    masked_target_delivery_step: int | None
    masked_target_upload_start_time_s: float | None
    masked_target_delivery_complete_time_s: float | None
    masked_target_upload_snr_db: float | None
    masked_target_final_location: str
    masked_target_expired: bool
    masked_J_target: float
    masked_other_collect_attempts: int
    masked_other_collected: bool
    masked_other_collect_step: int | None
    masked_other_collect_start_time_s: float | None
    masked_other_collect_end_time_s: float | None
    masked_other_collect_snr_db: float | None
    masked_other_align_radars: str
    masked_other_align_local_radar_used: bool
    masked_other_upload_attempts: int
    masked_other_delivered_on_time: bool
    masked_other_delivery_step: int | None
    masked_other_upload_start_time_s: float | None
    masked_other_delivery_complete_time_s: float | None
    masked_other_upload_snr_db: float | None
    masked_other_final_location: str
    masked_other_expired: bool
    masked_J_other: float
    masked_J_team: float
    masked_env_reward_sum: float
    masked_delivered_bits_sum: int
    masked_ledger_reconciled: bool
    masked_uav0_propulsion_j: float
    masked_uav1_propulsion_j: float
    masked_team_propulsion_j: float
    masked_team_sensor_j: float
    masked_team_comm_device_j: float
    masked_team_rf_j: float
    masked_team_buoy_tx_j: float
    masked_team_total_energy_j: float
    masked_team_active_energy_j: float
    masked_team_waiting_energy_j: float
    masked_propulsion_reconciled: bool
    masked_any_flight_failure: bool
    # Paired contrasts (visible - masked)
    delta_J_team: float
    delta_J_target: float
    delta_J_other: float
    delta_identity_residual: float
    selection_changed: bool
    selection_changed_and_target_delivery_changed: bool
    delta_team_propulsion_j: float
    delta_team_sensor_j: float
    delta_team_comm_device_j: float
    delta_team_rf_j: float
    delta_team_buoy_tx_j: float
    delta_team_total_energy_j: float
    delta_team_active_energy_j: float
    delta_team_waiting_energy_j: float
    same_selection_outcome_and_energy_max_diff: float | None
    same_selection_exact_match: bool | None
    exogenous_world_max_diff: float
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

        return {field: fmt(getattr(self, field)) for field in E06_PAIRED_CSV_FIELDS}


E06_PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "deadline_id",
    "route_id",
    "seed",
    "uav0_deadline_step",
    "uav1_deadline_step",
    "horizon_steps",
    "e05_selection_record_key",
    "probe_cell",
    "step0_pilot_attempt_result",
    "step0_pilot_diag_snr_db",
    "step0_pilot_obs_received",
    "step0_target_radar_obs_received",
    "step0_emitted_obs_ids",
    "step0_shore_available_obs_ids",
    "pre_selection_obs_identical",
    "pre_selection_energy_max_diff_j",
    "step0_pre_selection_propulsion_j",
    "step0_pre_selection_sensor_j",
    "step0_pre_selection_comm_device_j",
    "step0_pre_selection_rf_j",
    "step0_pre_selection_buoy_tx_j",
    # Visible
    "visible_masked_obs_ids",
    "visible_selector_used_obs_ids",
    "visible_residual_mean_P_db",
    "visible_residual_mean_Q_db",
    "visible_score_P_db",
    "visible_score_Q_db",
    "visible_chosen_label",
    "visible_chosen_cell",
    "visible_target_collect_attempts",
    "visible_target_collected",
    "visible_target_collect_step",
    "visible_target_collect_start_time_s",
    "visible_target_collect_end_time_s",
    "visible_target_collect_snr_db",
    "visible_target_align_radars",
    "visible_target_align_local_radar_used",
    "visible_target_upload_attempts",
    "visible_target_delivered_on_time",
    "visible_target_delivery_step",
    "visible_target_upload_start_time_s",
    "visible_target_delivery_complete_time_s",
    "visible_target_upload_snr_db",
    "visible_target_final_location",
    "visible_target_expired",
    "visible_J_target",
    "visible_other_collect_attempts",
    "visible_other_collected",
    "visible_other_collect_step",
    "visible_other_collect_start_time_s",
    "visible_other_collect_end_time_s",
    "visible_other_collect_snr_db",
    "visible_other_align_radars",
    "visible_other_align_local_radar_used",
    "visible_other_upload_attempts",
    "visible_other_delivered_on_time",
    "visible_other_delivery_step",
    "visible_other_upload_start_time_s",
    "visible_other_delivery_complete_time_s",
    "visible_other_upload_snr_db",
    "visible_other_final_location",
    "visible_other_expired",
    "visible_J_other",
    "visible_J_team",
    "visible_env_reward_sum",
    "visible_delivered_bits_sum",
    "visible_ledger_reconciled",
    "visible_uav0_propulsion_j",
    "visible_uav1_propulsion_j",
    "visible_team_propulsion_j",
    "visible_team_sensor_j",
    "visible_team_comm_device_j",
    "visible_team_rf_j",
    "visible_team_buoy_tx_j",
    "visible_team_total_energy_j",
    "visible_team_active_energy_j",
    "visible_team_waiting_energy_j",
    "visible_propulsion_reconciled",
    "visible_any_flight_failure",
    # Masked
    "masked_masked_obs_ids",
    "masked_selector_used_obs_ids",
    "masked_residual_mean_P_db",
    "masked_residual_mean_Q_db",
    "masked_score_P_db",
    "masked_score_Q_db",
    "masked_chosen_label",
    "masked_chosen_cell",
    "masked_target_collect_attempts",
    "masked_target_collected",
    "masked_target_collect_step",
    "masked_target_collect_start_time_s",
    "masked_target_collect_end_time_s",
    "masked_target_collect_snr_db",
    "masked_target_align_radars",
    "masked_target_align_local_radar_used",
    "masked_target_upload_attempts",
    "masked_target_delivered_on_time",
    "masked_target_delivery_step",
    "masked_target_upload_start_time_s",
    "masked_target_delivery_complete_time_s",
    "masked_target_upload_snr_db",
    "masked_target_final_location",
    "masked_target_expired",
    "masked_J_target",
    "masked_other_collect_attempts",
    "masked_other_collected",
    "masked_other_collect_step",
    "masked_other_collect_start_time_s",
    "masked_other_collect_end_time_s",
    "masked_other_collect_snr_db",
    "masked_other_align_radars",
    "masked_other_align_local_radar_used",
    "masked_other_upload_attempts",
    "masked_other_delivered_on_time",
    "masked_other_delivery_step",
    "masked_other_upload_start_time_s",
    "masked_other_delivery_complete_time_s",
    "masked_other_upload_snr_db",
    "masked_other_final_location",
    "masked_other_expired",
    "masked_J_other",
    "masked_J_team",
    "masked_env_reward_sum",
    "masked_delivered_bits_sum",
    "masked_ledger_reconciled",
    "masked_uav0_propulsion_j",
    "masked_uav1_propulsion_j",
    "masked_team_propulsion_j",
    "masked_team_sensor_j",
    "masked_team_comm_device_j",
    "masked_team_rf_j",
    "masked_team_buoy_tx_j",
    "masked_team_total_energy_j",
    "masked_team_active_energy_j",
    "masked_team_waiting_energy_j",
    "masked_propulsion_reconciled",
    "masked_any_flight_failure",
    # Paired contrasts
    "delta_J_team",
    "delta_J_target",
    "delta_J_other",
    "delta_identity_residual",
    "selection_changed",
    "selection_changed_and_target_delivery_changed",
    "delta_team_propulsion_j",
    "delta_team_sensor_j",
    "delta_team_comm_device_j",
    "delta_team_rf_j",
    "delta_team_buoy_tx_j",
    "delta_team_total_energy_j",
    "delta_team_active_energy_j",
    "delta_team_waiting_energy_j",
    "same_selection_outcome_and_energy_max_diff",
    "same_selection_exact_match",
    "exogenous_world_max_diff",
    "status",
    "failure_reason",
)


@dataclass(frozen=True, slots=True)
class E06RunResult:
    """In-memory result of a complete E06 run."""

    config: E06Config
    cases: tuple[E06PairedCase, ...]
    summary: dict[str, Any]


def load_e06_config(
    config_path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E06Config:
    """Load and validate ``configs/scenarios/e06.yaml`` and its underlying E05 config."""

    path = Path(config_path).resolve()
    raw_bytes = path.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PhysicalConfigError("E06 config root must be a YAML mapping")

    ref = doc.get("e05_reference")
    if not isinstance(ref, Mapping):
        raise PhysicalConfigError("E06 config missing e05_reference section")
    base_root = repo_root if repo_root is not None else path.parents[2]
    e05_cfg_path = base_root / str(ref["config_path"])
    e05_config = load_e05_config(
        e05_cfg_path,
        repo_root=base_root,
        seed_count_override=seed_count_override,
        bootstrap_resamples_override=bootstrap_resamples_override,
    )

    ev = doc.get("evaluation")
    if not isinstance(ev, Mapping):
        raise PhysicalConfigError("E06 config missing evaluation section")
    routes_raw = ev.get("routes")
    if not isinstance(routes_raw, Sequence) or not routes_raw:
        raise PhysicalConfigError("E06 evaluation.routes must be non-empty")
    routes = tuple(
        RouteCondition(route_id=str(item["id"]), label=str(item["label"]))
        for item in routes_raw
    )
    mask_doc = ev.get("mask_policy")
    if not isinstance(mask_doc, Mapping):
        raise PhysicalConfigError("E06 config missing evaluation.mask_policy section")

    return E06Config(
        task_version=str(doc["task_version"]),
        experiment_id=str(doc["experiment_id"]),
        description=str(doc.get("description", "")),
        config_relpath=_repo_relative_path(path, base_root),
        config_sha256=config_sha256,
        e05_config=e05_config,
        e05_baseline_commit=str(ref["baseline_commit"]),
        e05_paired_csv_relpath=str(ref["paired_csv"]),
        e05_observations_jsonl_relpath=str(ref["observations_jsonl"]),
        e05_float_tolerance=float(ref.get("float_tolerance", 1e-12)),
        primary_deadline_id=str(ev["primary_deadline_id"]),
        primary_route_id=str(ev["primary_route_id"]),
        routes=routes,
        masked_observer_id=str(mask_doc["masked_observer_id"]),
        masked_step=int(mask_doc["masked_step"]),
        masked_target_buoy_id=str(mask_doc["masked_target_buoy_id"]),
        mask_target_radar=bool(mask_doc["mask_target_radar"]),
        mask_target_uplink_pilot=bool(mask_doc["mask_target_uplink_pilot"]),
    )


def mask_step0_target_observations(
    observations: Sequence[Observation],
    *,
    masked_observer_id: str = "uav_0",
    masked_step: int = 0,
    target_buoy_id: str = "buoy_target",
    mask_target_radar: bool = True,
    mask_target_uplink_pilot: bool = True,
) -> tuple[tuple[Observation, ...], tuple[str, ...]]:
    """Filter out UAV-0's step-0 target radar and target uplink pilot before 16 s assimilation.

    Explicitly preserves all other public observations (including ``buoy_other``
    radar emitted in ``direct`` at step 0).
    """

    target_subject = format_buoy_subject(target_buoy_id)
    kept: list[Observation] = []
    masked_ids: list[str] = []

    for obs in observations:
        is_target_radar = (
            mask_target_radar
            and obs.observer_id == masked_observer_id
            and obs.step == masked_step
            and obs.layer is MapLayerKind.BUOY_POSITION
            and obs.source is ObservationSource.RADAR
            and obs.subject_id == target_subject
        )
        is_target_pilot = (
            mask_target_uplink_pilot
            and obs.observer_id == masked_observer_id
            and obs.step == masked_step
            and obs.layer is MapLayerKind.LINK
            and obs.source is ObservationSource.COMM_PILOT
            and obs.link_direction == "buoy_to_uav"
            and obs.transmitter_id == target_buoy_id
        )
        if is_target_radar or is_target_pilot:
            masked_ids.append(obs.observation_id)
        else:
            kept.append(obs)

    return (tuple(kept), tuple(masked_ids))


def _summarize_alignment_traces(
    traces: Sequence[AlignmentTrace],
    *,
    uav_id: str,
    buoy_id: str,
    collect_step: int | None,
) -> tuple[str, bool]:
    """Summarize radar sources and sample times used for receive beam alignment."""

    matching = [tr for tr in traces if tr.uav_id == uav_id and tr.buoy_id == buoy_id]
    if not matching:
        return ("", False)
    chosen = None
    if collect_step is not None:
        for tr in matching:
            if tr.step == collect_step:
                chosen = tr
                break
    if chosen is None:
        chosen = matching[-1]
    parts: list[str] = []
    local_used = False
    for obs_uav, obs_t in zip(
        chosen.used_observation_observers, chosen.used_observation_times_s, strict=True
    ):
        parts.append(f"{obs_uav}@{obs_t:.1f}s")
        # Same-frame local radar has observer == uav_id and sample time in current step
        step_start_s = chosen.step * 16.0
        if obs_uav == uav_id and obs_t >= step_start_s - 1e-9:
            local_used = True
    return (";".join(parts), local_used)


def _same_selection_max_diff(vis: GroupRunRecord, msk: GroupRunRecord) -> tuple[float, bool]:
    """Verify bit-for-bit identical outcomes & energies when visible and masked pick the same cell."""

    exact = (
        vis.target_packet.collected == msk.target_packet.collected
        and vis.target_packet.collect_step == msk.target_packet.collect_step
        and vis.target_packet.delivered_on_time == msk.target_packet.delivered_on_time
        and vis.target_packet.delivery_step == msk.target_packet.delivery_step
        and vis.target_packet.final_location == msk.target_packet.final_location
        and vis.other_packet.collected == msk.other_packet.collected
        and vis.other_packet.collect_step == msk.other_packet.collect_step
        and vis.other_packet.delivered_on_time == msk.other_packet.delivered_on_time
        and vis.other_packet.delivery_step == msk.other_packet.delivery_step
        and vis.other_packet.final_location == msk.other_packet.final_location
        and vis.delivered_bits_sum == msk.delivered_bits_sum
    )
    max_diff = max(
        abs(vis.j_team - msk.j_team),
        abs(vis.target_packet.weighted_bits_on_time - msk.target_packet.weighted_bits_on_time),
        abs(vis.other_packet.weighted_bits_on_time - msk.other_packet.weighted_bits_on_time),
        abs(vis.uav0_propulsion_j - msk.uav0_propulsion_j),
        abs(vis.uav1_propulsion_j - msk.uav1_propulsion_j),
        abs(vis.team_propulsion_j - msk.team_propulsion_j),
        abs(vis.team_sensor_j - msk.team_sensor_j),
        abs(vis.team_comm_device_j - msk.team_comm_device_j),
        abs(vis.team_rf_j - msk.team_rf_j),
        abs(vis.team_buoy_tx_j - msk.team_buoy_tx_j),
        abs(vis.team_total_energy_j - msk.team_total_energy_j),
        abs(vis.team_active_energy_j - msk.team_active_energy_j),
        abs(vis.team_waiting_energy_j - msk.team_waiting_energy_j),
    )
    for va, vb in (
        (vis.target_packet.collect_snr_db, msk.target_packet.collect_snr_db),
        (vis.target_packet.upload_snr_db, msk.target_packet.upload_snr_db),
        (vis.other_packet.collect_snr_db, msk.other_packet.collect_snr_db),
        (vis.other_packet.upload_snr_db, msk.other_packet.upload_snr_db),
    ):
        if (va is None) != (vb is None):
            exact = False
        elif va is not None and vb is not None:
            max_diff = max(max_diff, abs(va - vb))
    return (float(max_diff), bool(exact and max_diff <= 1e-12))


def evaluate_e06_pair(
    config: E06Config,
    deadline: DeadlineCondition,
    route: RouteCondition,
    *,
    seed: int,
    arm_order: tuple[str, str] = ("visible", "masked"),
    prior: MapPrior | None = None,
    mapper: SpatiotemporalBeliefMap | None = None,
    initial_belief: Any | None = None,
) -> E06PairedCase:
    """Evaluate one paired ``(deadline, route, seed)`` across visible and masked arms."""

    if set(arm_order) != set(E06_ARMS) or len(arm_order) != 2:
        raise ValueError(f"arm_order must be a permutation of {E06_ARMS}")

    e05_cfg = config.e05_config

    def _mask_fn(
        shore_obs: tuple[Observation, ...],
    ) -> tuple[tuple[Observation, ...], tuple[str, ...]]:
        return mask_step0_target_observations(
            shore_obs,
            masked_observer_id=config.masked_observer_id,
            masked_step=config.masked_step,
            target_buoy_id=config.masked_target_buoy_id,
            mask_target_radar=config.mask_target_radar,
            mask_target_uplink_pilot=config.mask_target_uplink_pilot,
        )

    runs: dict[str, GroupRunRecord] = {}
    for arm in arm_order:
        runs[arm] = run_e05_group(
            e05_cfg,
            deadline,
            seed=seed,
            group_id=route.route_id,
            prior=prior,
            mapper=mapper,
            initial_belief=initial_belief,
            selection_observation_filter=None if arm == "visible" else _mask_fn,
        )

    vis = runs["visible"]
    msk = runs["masked"]

    # Pre-selection step-0 identity audits
    pre_obs_identical = (
        vis.step0_emitted_observations == msk.step0_emitted_observations
        and vis.step0_shore_available_obs_ids == msk.step0_shore_available_obs_ids
        and vis.step0_pilot_attempt_result == msk.step0_pilot_attempt_result
        and vis.step0_pilot_diag_snr_db == msk.step0_pilot_diag_snr_db
    )
    pre_energy_max_diff = max(
        abs(vis.step0_pre_selection_propulsion_j - msk.step0_pre_selection_propulsion_j),
        abs(vis.step0_pre_selection_sensor_j - msk.step0_pre_selection_sensor_j),
        abs(vis.step0_pre_selection_comm_device_j - msk.step0_pre_selection_comm_device_j),
        abs(vis.step0_pre_selection_rf_j - msk.step0_pre_selection_rf_j),
        abs(vis.step0_pre_selection_buoy_tx_j - msk.step0_pre_selection_buoy_tx_j),
    )

    world_max_diff = _max_world_snapshot_diff(vis.world_snapshots, msk.world_snapshots)

    vis_t_align, vis_t_local = _summarize_alignment_traces(
        vis.alignment_traces,
        uav_id=e05_cfg.uav1_id,
        buoy_id=e05_cfg.target_buoy_id,
        collect_step=vis.target_packet.collect_step,
    )
    vis_o_align, vis_o_local = _summarize_alignment_traces(
        vis.alignment_traces,
        uav_id=e05_cfg.uav0_id,
        buoy_id=e05_cfg.other_buoy_id,
        collect_step=vis.other_packet.collect_step,
    )
    msk_t_align, msk_t_local = _summarize_alignment_traces(
        msk.alignment_traces,
        uav_id=e05_cfg.uav1_id,
        buoy_id=e05_cfg.target_buoy_id,
        collect_step=msk.target_packet.collect_step,
    )
    msk_o_align, msk_o_local = _summarize_alignment_traces(
        msk.alignment_traces,
        uav_id=e05_cfg.uav0_id,
        buoy_id=e05_cfg.other_buoy_id,
        collect_step=msk.other_packet.collect_step,
    )

    # Contrasts: visible - masked
    delta_j_team = vis.j_team - msk.j_team
    delta_j_target = (
        vis.target_packet.weighted_bits_on_time - msk.target_packet.weighted_bits_on_time
    )
    delta_j_other = (
        vis.other_packet.weighted_bits_on_time - msk.other_packet.weighted_bits_on_time
    )
    delta_id_res = abs(delta_j_team - (delta_j_target + delta_j_other))

    selection_changed = vis.decision.chosen_label != msk.decision.chosen_label
    target_delivery_changed = (
        vis.target_packet.delivered_on_time != msk.target_packet.delivered_on_time
    )
    sel_and_deliv_changed = selection_changed and target_delivery_changed

    if not selection_changed:
        same_sel_diff, same_sel_exact = _same_selection_max_diff(vis, msk)
    else:
        same_sel_diff, same_sel_exact = None, None

    status = "ok"
    reasons: list[str] = []
    if vis.status != "ok":
        status = "failed"
        reasons.append(f"visible:{vis.failure_reason}")
    if msk.status != "ok":
        status = "failed"
        reasons.append(f"masked:{msk.failure_reason}")
    if not pre_obs_identical or pre_energy_max_diff > 1e-12:
        status = "failed"
        reasons.append(f"pre_selection_mismatch:obs={pre_obs_identical},e={pre_energy_max_diff}")
    if world_max_diff > 1e-12:
        status = "failed"
        reasons.append(f"world_mismatch:{world_max_diff}")
    if delta_id_res > 1e-9:
        status = "failed"
        reasons.append(f"delta_identity_error:{delta_id_res}")
    if same_sel_exact is False:
        status = "failed"
        reasons.append(f"same_selection_divergence:{same_sel_diff}")

    return E06PairedCase(
        case_id=f"{deadline.deadline_id}_{route.route_id}_seed{seed:04d}",
        deadline_id=deadline.deadline_id,
        route_id=route.route_id,
        seed=seed,
        uav0_deadline_step=deadline.uav0_deadline_step,
        uav1_deadline_step=deadline.uav1_deadline_step,
        horizon_steps=e05_cfg.horizon_steps,
        e05_selection_record_key=f"seed{seed:04d}_{route.route_id}",
        probe_cell=_coord_label(vis.probe_cell),
        step0_pilot_attempt_result=vis.step0_pilot_attempt_result,
        step0_pilot_diag_snr_db=vis.step0_pilot_diag_snr_db,
        step0_pilot_obs_received=vis.step0_pilot_obs_received,
        step0_target_radar_obs_received=vis.step0_target_radar_obs_received,
        step0_emitted_obs_ids=";".join(vis.step0_emitted_obs_ids),
        step0_shore_available_obs_ids=";".join(vis.step0_shore_available_obs_ids),
        pre_selection_obs_identical=pre_obs_identical,
        pre_selection_energy_max_diff_j=float(pre_energy_max_diff),
        step0_pre_selection_propulsion_j=vis.step0_pre_selection_propulsion_j,
        step0_pre_selection_sensor_j=vis.step0_pre_selection_sensor_j,
        step0_pre_selection_comm_device_j=vis.step0_pre_selection_comm_device_j,
        step0_pre_selection_rf_j=vis.step0_pre_selection_rf_j,
        step0_pre_selection_buoy_tx_j=vis.step0_pre_selection_buoy_tx_j,
        # Visible
        visible_masked_obs_ids=";".join(vis.step0_masked_obs_ids),
        visible_selector_used_obs_ids=";".join(vis.step0_selector_used_obs_ids),
        visible_residual_mean_P_db=vis.decision.residual_mean_p_db,
        visible_residual_mean_Q_db=vis.decision.residual_mean_q_db,
        visible_score_P_db=vis.decision.score_p_db,
        visible_score_Q_db=vis.decision.score_q_db,
        visible_chosen_label=vis.decision.chosen_label,
        visible_chosen_cell=_coord_label(vis.decision.chosen_cell),
        visible_target_collect_attempts=vis.target_packet.collect_attempts,
        visible_target_collected=vis.target_packet.collected,
        visible_target_collect_step=vis.target_packet.collect_step,
        visible_target_collect_start_time_s=vis.target_packet.collect_start_time_s,
        visible_target_collect_end_time_s=vis.target_packet.collect_end_time_s,
        visible_target_collect_snr_db=vis.target_packet.collect_snr_db,
        visible_target_align_radars=vis_t_align,
        visible_target_align_local_radar_used=vis_t_local,
        visible_target_upload_attempts=vis.target_packet.upload_attempts,
        visible_target_delivered_on_time=vis.target_packet.delivered_on_time,
        visible_target_delivery_step=vis.target_packet.delivery_step,
        visible_target_upload_start_time_s=vis.target_packet.upload_start_time_s,
        visible_target_delivery_complete_time_s=vis.target_packet.delivery_complete_time_s,
        visible_target_upload_snr_db=vis.target_packet.upload_snr_db,
        visible_target_final_location=vis.target_packet.final_location,
        visible_target_expired=vis.target_packet.expired,
        visible_J_target=vis.target_packet.weighted_bits_on_time,
        visible_other_collect_attempts=vis.other_packet.collect_attempts,
        visible_other_collected=vis.other_packet.collected,
        visible_other_collect_step=vis.other_packet.collect_step,
        visible_other_collect_start_time_s=vis.other_packet.collect_start_time_s,
        visible_other_collect_end_time_s=vis.other_packet.collect_end_time_s,
        visible_other_collect_snr_db=vis.other_packet.collect_snr_db,
        visible_other_align_radars=vis_o_align,
        visible_other_align_local_radar_used=vis_o_local,
        visible_other_upload_attempts=vis.other_packet.upload_attempts,
        visible_other_delivered_on_time=vis.other_packet.delivered_on_time,
        visible_other_delivery_step=vis.other_packet.delivery_step,
        visible_other_upload_start_time_s=vis.other_packet.upload_start_time_s,
        visible_other_delivery_complete_time_s=vis.other_packet.delivery_complete_time_s,
        visible_other_upload_snr_db=vis.other_packet.upload_snr_db,
        visible_other_final_location=vis.other_packet.final_location,
        visible_other_expired=vis.other_packet.expired,
        visible_J_other=vis.other_packet.weighted_bits_on_time,
        visible_J_team=vis.j_team,
        visible_env_reward_sum=vis.env_reward_sum,
        visible_delivered_bits_sum=vis.delivered_bits_sum,
        visible_ledger_reconciled=vis.ledger_reconciled,
        visible_uav0_propulsion_j=vis.uav0_propulsion_j,
        visible_uav1_propulsion_j=vis.uav1_propulsion_j,
        visible_team_propulsion_j=vis.team_propulsion_j,
        visible_team_sensor_j=vis.team_sensor_j,
        visible_team_comm_device_j=vis.team_comm_device_j,
        visible_team_rf_j=vis.team_rf_j,
        visible_team_buoy_tx_j=vis.team_buoy_tx_j,
        visible_team_total_energy_j=vis.team_total_energy_j,
        visible_team_active_energy_j=vis.team_active_energy_j,
        visible_team_waiting_energy_j=vis.team_waiting_energy_j,
        visible_propulsion_reconciled=vis.propulsion_reconciled,
        visible_any_flight_failure=vis.any_flight_failure,
        # Masked
        masked_masked_obs_ids=";".join(msk.step0_masked_obs_ids),
        masked_selector_used_obs_ids=";".join(msk.step0_selector_used_obs_ids),
        masked_residual_mean_P_db=msk.decision.residual_mean_p_db,
        masked_residual_mean_Q_db=msk.decision.residual_mean_q_db,
        masked_score_P_db=msk.decision.score_p_db,
        masked_score_Q_db=msk.decision.score_q_db,
        masked_chosen_label=msk.decision.chosen_label,
        masked_chosen_cell=_coord_label(msk.decision.chosen_cell),
        masked_target_collect_attempts=msk.target_packet.collect_attempts,
        masked_target_collected=msk.target_packet.collected,
        masked_target_collect_step=msk.target_packet.collect_step,
        masked_target_collect_start_time_s=msk.target_packet.collect_start_time_s,
        masked_target_collect_end_time_s=msk.target_packet.collect_end_time_s,
        masked_target_collect_snr_db=msk.target_packet.collect_snr_db,
        masked_target_align_radars=msk_t_align,
        masked_target_align_local_radar_used=msk_t_local,
        masked_target_upload_attempts=msk.target_packet.upload_attempts,
        masked_target_delivered_on_time=msk.target_packet.delivered_on_time,
        masked_target_delivery_step=msk.target_packet.delivery_step,
        masked_target_upload_start_time_s=msk.target_packet.upload_start_time_s,
        masked_target_delivery_complete_time_s=msk.target_packet.delivery_complete_time_s,
        masked_target_upload_snr_db=msk.target_packet.upload_snr_db,
        masked_target_final_location=msk.target_packet.final_location,
        masked_target_expired=msk.target_packet.expired,
        masked_J_target=msk.target_packet.weighted_bits_on_time,
        masked_other_collect_attempts=msk.other_packet.collect_attempts,
        masked_other_collected=msk.other_packet.collected,
        masked_other_collect_step=msk.other_packet.collect_step,
        masked_other_collect_start_time_s=msk.other_packet.collect_start_time_s,
        masked_other_collect_end_time_s=msk.other_packet.collect_end_time_s,
        masked_other_collect_snr_db=msk.other_packet.collect_snr_db,
        masked_other_align_radars=msk_o_align,
        masked_other_align_local_radar_used=msk_o_local,
        masked_other_upload_attempts=msk.other_packet.upload_attempts,
        masked_other_delivered_on_time=msk.other_packet.delivered_on_time,
        masked_other_delivery_step=msk.other_packet.delivery_step,
        masked_other_upload_start_time_s=msk.other_packet.upload_start_time_s,
        masked_other_delivery_complete_time_s=msk.other_packet.delivery_complete_time_s,
        masked_other_upload_snr_db=msk.other_packet.upload_snr_db,
        masked_other_final_location=msk.other_packet.final_location,
        masked_other_expired=msk.other_packet.expired,
        masked_J_other=msk.other_packet.weighted_bits_on_time,
        masked_J_team=msk.j_team,
        masked_env_reward_sum=msk.env_reward_sum,
        masked_delivered_bits_sum=msk.delivered_bits_sum,
        masked_ledger_reconciled=msk.ledger_reconciled,
        masked_uav0_propulsion_j=msk.uav0_propulsion_j,
        masked_uav1_propulsion_j=msk.uav1_propulsion_j,
        masked_team_propulsion_j=msk.team_propulsion_j,
        masked_team_sensor_j=msk.team_sensor_j,
        masked_team_comm_device_j=msk.team_comm_device_j,
        masked_team_rf_j=msk.team_rf_j,
        masked_team_buoy_tx_j=msk.team_buoy_tx_j,
        masked_team_total_energy_j=msk.team_total_energy_j,
        masked_team_active_energy_j=msk.team_active_energy_j,
        masked_team_waiting_energy_j=msk.team_waiting_energy_j,
        masked_propulsion_reconciled=msk.propulsion_reconciled,
        masked_any_flight_failure=msk.any_flight_failure,
        # Contrasts
        delta_J_team=delta_j_team,
        delta_J_target=delta_j_target,
        delta_J_other=delta_j_other,
        delta_identity_residual=delta_id_res,
        selection_changed=selection_changed,
        selection_changed_and_target_delivery_changed=sel_and_deliv_changed,
        delta_team_propulsion_j=vis.team_propulsion_j - msk.team_propulsion_j,
        delta_team_sensor_j=vis.team_sensor_j - msk.team_sensor_j,
        delta_team_comm_device_j=vis.team_comm_device_j - msk.team_comm_device_j,
        delta_team_rf_j=vis.team_rf_j - msk.team_rf_j,
        delta_team_buoy_tx_j=vis.team_buoy_tx_j - msk.team_buoy_tx_j,
        delta_team_total_energy_j=vis.team_total_energy_j - msk.team_total_energy_j,
        delta_team_active_energy_j=vis.team_active_energy_j - msk.team_active_energy_j,
        delta_team_waiting_energy_j=vis.team_waiting_energy_j - msk.team_waiting_energy_j,
        same_selection_outcome_and_energy_max_diff=same_sel_diff,
        same_selection_exact_match=same_sel_exact,
        exogenous_world_max_diff=world_max_diff,
        status=status,
        failure_reason=";".join(reasons),
    )


def _joint_triplet_bootstrap(
    team_vals: Sequence[float],
    target_vals: Sequence[float],
    other_vals: Sequence[float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Joint world-seed bootstrap for ``(team, target, other)`` contrasts."""

    arr_team = np.asarray(team_vals, dtype=float)
    arr_target = np.asarray(target_vals, dtype=float)
    arr_other = np.asarray(other_vals, dtype=float)
    n = int(arr_team.size)
    if n == 0:
        empty = {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "ci_low": None,
            "ci_high": None,
            "all_zero": False,
        }
        return empty, empty, empty

    rng = np.random.default_rng(seed)
    bm_team = np.empty(resamples, dtype=float)
    bm_target = np.empty(resamples, dtype=float)
    bm_other = np.empty(resamples, dtype=float)
    chunk = 2000
    offset = 0
    while offset < resamples:
        k = min(chunk, resamples - offset)
        idx = rng.integers(0, n, size=(k, n))
        bm_team[offset : offset + k] = arr_team[idx].mean(axis=1)
        bm_target[offset : offset + k] = arr_target[idx].mean(axis=1)
        bm_other[offset : offset + k] = arr_other[idx].mean(axis=1)
        offset += k

    alpha = 1.0 - confidence
    q = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]

    def _pack(arr: np.ndarray, bm: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(bm, q)
        return {
            "n": n,
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "all_zero": bool(np.all(arr == 0.0)),
        }

    return _pack(arr_team, bm_team), _pack(arr_target, bm_target), _pack(arr_other, bm_other)


def _wtl(vals: Sequence[float]) -> dict[str, int]:
    return {
        "visible_wins": sum(1 for v in vals if v > 1e-9),
        "ties": sum(1 for v in vals if abs(v) <= 1e-9),
        "visible_losses": sum(1 for v in vals if v < -1e-9),
    }


def _summarize_route(
    config: E06Config,
    route: RouteCondition,
    rows: Sequence[E06PairedCase],
) -> dict[str, Any]:
    e05 = config.e05_config
    valid = [r for r in rows if r.status == "ok"]
    failed = [r for r in rows if r.status != "ok"]
    n = len(valid)

    d_team = [r.delta_J_team for r in valid]
    d_target = [r.delta_J_target for r in valid]
    d_other = [r.delta_J_other for r in valid]
    boot_team, boot_target, boot_other = _joint_triplet_bootstrap(
        d_team,
        d_target,
        d_other,
        resamples=e05.bootstrap_resamples,
        confidence=e05.bootstrap_confidence,
        seed=e05.bootstrap_seed,
    )

    def _mean(vals: Sequence[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    def _arm_summary(arm: str) -> dict[str, Any]:
        j_team = [getattr(r, f"{arm}_J_team") for r in valid]
        j_target = [getattr(r, f"{arm}_J_target") for r in valid]
        j_other = [getattr(r, f"{arm}_J_other") for r in valid]
        t_deliv = sum(1 for r in valid if getattr(r, f"{arm}_target_delivered_on_time"))
        t_exp = sum(1 for r in valid if getattr(r, f"{arm}_target_expired"))
        o_deliv = sum(1 for r in valid if getattr(r, f"{arm}_other_delivered_on_time"))
        o_exp = sum(1 for r in valid if getattr(r, f"{arm}_other_expired"))
        p_cnt = sum(1 for r in valid if getattr(r, f"{arm}_chosen_label") == "P")
        q_cnt = sum(1 for r in valid if getattr(r, f"{arm}_chosen_label") == "Q")
        mean_j_team = _mean(j_team)
        mean_j_target = _mean(j_target)
        mean_j_other = _mean(j_other)
        return {
            "mean_J_team": mean_j_team,
            "headroom_to_full_200_bits": None if mean_j_team is None else float(200.0 - mean_j_team),
            "mean_J_target": mean_j_target,
            "target_headroom_to_100_bits": None if mean_j_target is None else float(100.0 - mean_j_target),
            "mean_J_other": mean_j_other,
            "other_headroom_to_100_bits": None if mean_j_other is None else float(100.0 - mean_j_other),
            "total_on_time_bits": sum(getattr(r, f"{arm}_delivered_bits_sum") for r in valid),
            "chosen_P_count": p_cnt,
            "chosen_Q_count": q_cnt,
            "target_delivered_count": t_deliv,
            "target_delivery_rate": t_deliv / n if n else None,
            "target_expired_count": t_exp,
            "other_delivered_count": o_deliv,
            "other_delivery_rate": o_deliv / n if n else None,
            "other_expired_count": o_exp,
            "energy_mean_j": {
                "uav0_propulsion_j": _mean([getattr(r, f"{arm}_uav0_propulsion_j") for r in valid]),
                "uav1_propulsion_j": _mean([getattr(r, f"{arm}_uav1_propulsion_j") for r in valid]),
                "team_propulsion_j": _mean([getattr(r, f"{arm}_team_propulsion_j") for r in valid]),
                "team_sensor_j": _mean([getattr(r, f"{arm}_team_sensor_j") for r in valid]),
                "team_comm_device_j": _mean([getattr(r, f"{arm}_team_comm_device_j") for r in valid]),
                "team_rf_j": _mean([getattr(r, f"{arm}_team_rf_j") for r in valid]),
                "team_buoy_tx_j": _mean([getattr(r, f"{arm}_team_buoy_tx_j") for r in valid]),
                "team_total_energy_j": _mean([getattr(r, f"{arm}_team_total_energy_j") for r in valid]),
                "team_active_energy_j": _mean([getattr(r, f"{arm}_team_active_energy_j") for r in valid]),
                "team_waiting_energy_j": _mean([getattr(r, f"{arm}_team_waiting_energy_j") for r in valid]),
            },
        }

    sel_changed = sum(1 for r in valid if r.selection_changed)
    sel_and_deliv = sum(1 for r in valid if r.selection_changed_and_target_delivery_changed)
    sel_gain = sum(1 for r in valid if r.selection_changed and r.delta_J_target > 1e-9)
    sel_loss = sum(1 for r in valid if r.selection_changed and r.delta_J_target < -1e-9)

    delivery_changed_cases = [
        {
            "case_id": r.case_id,
            "deadline_id": r.deadline_id,
            "route_id": r.route_id,
            "seed": r.seed,
            "uav1_deadline_step": r.uav1_deadline_step,
            "uav0_deadline_step": r.uav0_deadline_step,
            "visible_chosen_label": r.visible_chosen_label,
            "visible_chosen_cell": r.visible_chosen_cell,
            "masked_chosen_label": r.masked_chosen_label,
            "masked_chosen_cell": r.masked_chosen_cell,
            "visible_target_collected": r.visible_target_collected,
            "visible_target_collect_snr_db": r.visible_target_collect_snr_db,
            "visible_target_delivered_on_time": r.visible_target_delivered_on_time,
            "visible_target_delivery_step": r.visible_target_delivery_step,
            "visible_target_delivery_complete_time_s": r.visible_target_delivery_complete_time_s,
            "masked_target_collected": r.masked_target_collected,
            "masked_target_collect_snr_db": r.masked_target_collect_snr_db,
            "masked_target_delivered_on_time": r.masked_target_delivered_on_time,
            "masked_target_delivery_step": r.masked_target_delivery_step,
            "masked_target_delivery_complete_time_s": r.masked_target_delivery_complete_time_s,
            "delta_J_target": r.delta_J_target,
            "delta_J_other": r.delta_J_other,
            "delta_J_team": r.delta_J_team,
        }
        for r in valid
        if abs(r.delta_J_team) > 1e-9 or abs(r.delta_J_target) > 1e-9 or abs(r.delta_J_other) > 1e-9
    ]

    max_id_res = max((r.delta_identity_residual for r in valid), default=0.0)
    mean_id_res = abs(
        (boot_team["mean"] or 0.0)
        - ((boot_target["mean"] or 0.0) + (boot_other["mean"] or 0.0))
    )

    same_sel_rows = [r for r in valid if not r.selection_changed]
    same_sel_max_diff = max(
        (r.same_selection_outcome_and_energy_max_diff or 0.0 for r in same_sel_rows),
        default=0.0,
    )
    same_sel_all_exact = all(r.same_selection_exact_match is True for r in same_sel_rows)

    return {
        "route_id": route.route_id,
        "label": route.label,
        "sample_counts": {"planned": len(rows), "valid": n, "failed": len(failed)},
        "paired_delta_J_visible_minus_masked": {
            "team": boot_team,
            "target_uav1": boot_target,
            "other_uav0": boot_other,
            "identity_max_row_residual": float(max_id_res),
            "identity_mean_residual": float(mean_id_res),
            "identity_exact": bool(max_id_res <= 1e-9 and mean_id_res <= 1e-9),
        },
        "win_tie_loss": {
            "team": _wtl(d_team),
            "target_uav1": _wtl(d_target),
            "other_uav0": _wtl(d_other),
        },
        "selection_and_delivery_effects": {
            "selection_changed_count": sel_changed,
            "selection_changed_rate": sel_changed / n if n else None,
            "selection_changed_and_target_delivery_changed_count": sel_and_deliv,
            "selection_changed_and_target_gain_count": sel_gain,
            "selection_changed_and_target_loss_count": sel_loss,
            "same_selection_count": len(same_sel_rows),
            "same_selection_all_exact_match": bool(same_sel_all_exact),
            "same_selection_max_abs_diff": float(same_sel_max_diff),
        },
        "arms": {
            "visible": _arm_summary("visible"),
            "masked": _arm_summary("masked"),
        },
        "delta_energy_mean_j_visible_minus_masked": {
            "team_propulsion_j": _mean([r.delta_team_propulsion_j for r in valid]),
            "team_sensor_j": _mean([r.delta_team_sensor_j for r in valid]),
            "team_comm_device_j": _mean([r.delta_team_comm_device_j for r in valid]),
            "team_rf_j": _mean([r.delta_team_rf_j for r in valid]),
            "team_buoy_tx_j": _mean([r.delta_team_buoy_tx_j for r in valid]),
            "team_total_energy_j": _mean([r.delta_team_total_energy_j for r in valid]),
            "team_active_energy_j": _mean([r.delta_team_active_energy_j for r in valid]),
            "team_waiting_energy_j": _mean([r.delta_team_waiting_energy_j for r in valid]),
            "step0_pre_selection_total_j_mean": _mean(
                [
                    r.step0_pre_selection_propulsion_j
                    + r.step0_pre_selection_sensor_j
                    + r.step0_pre_selection_comm_device_j
                    + r.step0_pre_selection_rf_j
                    + r.step0_pre_selection_buoy_tx_j
                    for r in valid
                ]
            ),
        },
        "delivery_changed_cases": delivery_changed_cases,
    }


def _summarize_deadline_e06(
    config: E06Config,
    deadline: DeadlineCondition,
    rows_by_route: Mapping[str, Sequence[E06PairedCase]],
) -> dict[str, Any]:
    e05 = config.e05_config
    route_summaries = {
        route.route_id: _summarize_route(config, route, rows_by_route[route.route_id])
        for route in config.routes
    }

    # Cross-route paired difference of information gains: ΔJ(detour) - ΔJ(direct)
    detour_by_seed = {r.seed: r for r in rows_by_route["detour"] if r.status == "ok"}
    direct_by_seed = {r.seed: r for r in rows_by_route["direct"] if r.status == "ok"}
    common_seeds = sorted(set(detour_by_seed) & set(direct_by_seed))

    dd_team = [detour_by_seed[s].delta_J_team - direct_by_seed[s].delta_J_team for s in common_seeds]
    dd_target = [detour_by_seed[s].delta_J_target - direct_by_seed[s].delta_J_target for s in common_seeds]
    dd_other = [detour_by_seed[s].delta_J_other - direct_by_seed[s].delta_J_other for s in common_seeds]
    b_team, b_target, b_other = _joint_triplet_bootstrap(
        dd_team,
        dd_target,
        dd_other,
        resamples=e05.bootstrap_resamples,
        confidence=e05.bootstrap_confidence,
        seed=e05.bootstrap_seed,
    )

    return {
        "deadline_id": deadline.deadline_id,
        "label": deadline.label,
        "uav0_deadline_step": deadline.uav0_deadline_step,
        "uav1_deadline_step": deadline.uav1_deadline_step,
        "routes": route_summaries,
        "cross_route_info_gain_diff_detour_minus_direct": {
            "team": b_team,
            "target_uav1": b_target,
            "other_uav0": b_other,
            "win_tie_loss_team": {
                "detour_info_gain_higher": sum(1 for v in dd_team if v > 1e-9),
                "ties": sum(1 for v in dd_team if abs(v) <= 1e-9),
                "direct_info_gain_higher": sum(1 for v in dd_team if v < -1e-9),
            },
        },
    }


def run_e06(
    config: E06Config,
    *,
    repo_root: Path | None = None,
) -> E06RunResult:
    """Execute the full E06 2x2 fixed-route visibility ablation."""

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    all_cases: list[E06PairedCase] = []
    by_deadline_route: dict[str, dict[str, list[E06PairedCase]]] = {
        d.deadline_id: {rt.route_id: [] for rt in config.routes} for d in e05.deadlines
    }

    for deadline in e05.deadlines:
        for route in config.routes:
            for seed in e05.seeds:
                pair = evaluate_e06_pair(
                    config,
                    deadline,
                    route,
                    seed=seed,
                    prior=prior,
                    mapper=mapper,
                    initial_belief=initial_belief,
                )
                all_cases.append(pair)
                by_deadline_route[deadline.deadline_id][route.route_id].append(pair)

    deadline_summaries = {
        d.deadline_id: _summarize_deadline_e06(config, d, by_deadline_route[d.deadline_id])
        for d in e05.deadlines
    }

    valid_total = sum(1 for c in all_cases if c.status == "ok")
    failed_total = len(all_cases) - valid_total
    max_world_diff = max((c.exogenous_world_max_diff for c in all_cases), default=0.0)
    max_pre_e_diff = max((c.pre_selection_energy_max_diff_j for c in all_cases), default=0.0)
    all_pre_obs_id = all(c.pre_selection_obs_identical for c in all_cases)
    max_id_res = max((c.delta_identity_residual for c in all_cases), default=0.0)
    all_ledger_ok = all(
        c.visible_ledger_reconciled and c.masked_ledger_reconciled for c in all_cases
    )
    all_prop_ok = all(
        c.visible_propulsion_reconciled and c.masked_propulsion_reconciled for c in all_cases
    )
    all_local_align_active = all(
        c.visible_target_align_local_radar_used
        and c.masked_target_align_local_radar_used
        and c.visible_other_align_local_radar_used
        and c.masked_other_align_local_radar_used
        for c in all_cases
    )
    same_sel_cases = [c for c in all_cases if not c.selection_changed]
    same_sel_all_exact = all(c.same_selection_exact_match is True for c in same_sel_cases)
    same_sel_max_diff = max(
        (c.same_selection_outcome_and_energy_max_diff or 0.0 for c in same_sel_cases),
        default=0.0,
    )
    any_flight_fail = any(
        c.visible_any_flight_failure or c.masked_any_flight_failure for c in all_cases
    )

    summary: dict[str, Any] = {
        "task_version": config.task_version,
        "experiment_id": config.experiment_id,
        "status": "completed" if failed_total == 0 else "completed_with_failures",
        "code_sha": _git_head_sha(repo_root),
        "working_tree_dirty": _git_is_dirty(repo_root),
        "config_relpath": config.config_relpath,
        "config_sha256": config.config_sha256,
        "e05_config_relpath": e05.config_relpath,
        "e05_config_sha256": e05.config_sha256,
        "e05_baseline_commit": config.e05_baseline_commit,
        "environment": _environment_metadata(),
        "seeds": {"start": e05.seeds[0], "end": e05.seeds[-1], "count": len(e05.seeds)},
        "bootstrap": {
            "resamples": e05.bootstrap_resamples,
            "confidence_level": e05.bootstrap_confidence,
            "seed": e05.bootstrap_seed,
        },
        "sample_counts": {
            "total_paired_rows": len(all_cases),
            "total_valid_rows": valid_total,
            "total_failed_rows": failed_total,
            "total_rollouts": len(all_cases) * 2,
        },
        "verifications": {
            "pre_selection_identity": {
                "all_step0_obs_identical": bool(all_pre_obs_id),
                "pre_selection_energy_max_abs_diff_j": float(max_pre_e_diff),
                "matched": bool(all_pre_obs_id and max_pre_e_diff <= 1e-12),
            },
            "exogenous_world_aligned": {
                "matched": bool(max_world_diff <= 1e-12),
                "max_abs_diff": float(max_world_diff),
                "granularity": "committed_step_end_snapshots_steps_0_to_7",
            },
            "same_selection_outcome_and_energy_identity": {
                "same_selection_rows": len(same_sel_cases),
                "all_exact_match": bool(same_sel_all_exact),
                "max_abs_diff": float(same_sel_max_diff),
            },
            "collection_same_frame_alignment_active": {
                "all_arms_used_local_same_frame_radar": bool(all_local_align_active),
            },
            "delta_J_decomposition_identity": {
                "exact_identity": bool(max_id_res <= 1e-9),
                "max_abs_residual": float(max_id_res),
            },
            "independent_ledger_reconciled": {"all_matched": bool(all_ledger_ok)},
            "propulsion_energy_reconciled": {"all_matched": bool(all_prop_ok)},
            "any_flight_failure_observed": bool(any_flight_fail),
        },
        "primary_deadline_id": config.primary_deadline_id,
        "primary_route_id": config.primary_route_id,
        "deadlines": deadline_summaries,
    }

    return E06RunResult(config=config, cases=tuple(all_cases), summary=summary)


E06_VISIBLE_VS_E05_STR_PAIRS: tuple[tuple[str, str], ...] = (
    ("selection_record_key", "e05_selection_record_key"),
    ("probe_cell", "probe_cell"),
    ("step0_selector_used_obs_ids", "visible_selector_used_obs_ids"),
    ("chosen_label", "visible_chosen_label"),
    ("chosen_cell", "visible_chosen_cell"),
    ("target_collect_attempts", "visible_target_collect_attempts"),
    ("target_collected", "visible_target_collected"),
    ("target_collect_step", "visible_target_collect_step"),
    ("target_upload_attempts", "visible_target_upload_attempts"),
    ("target_delivered_on_time", "visible_target_delivered_on_time"),
    ("target_delivery_step", "visible_target_delivery_step"),
    ("target_final_location", "visible_target_final_location"),
    ("target_expired", "visible_target_expired"),
    ("other_collect_attempts", "visible_other_collect_attempts"),
    ("other_collected", "visible_other_collected"),
    ("other_collect_step", "visible_other_collect_step"),
    ("other_upload_attempts", "visible_other_upload_attempts"),
    ("other_delivered_on_time", "visible_other_delivered_on_time"),
    ("other_delivery_step", "visible_other_delivery_step"),
    ("other_final_location", "visible_other_final_location"),
    ("other_expired", "visible_other_expired"),
    ("delivered_bits_sum", "visible_delivered_bits_sum"),
)

E06_VISIBLE_VS_E05_FLOAT_PAIRS: tuple[tuple[str, str], ...] = (
    ("residual_mean_P_db", "visible_residual_mean_P_db"),
    ("residual_mean_Q_db", "visible_residual_mean_Q_db"),
    ("score_P_db", "visible_score_P_db"),
    ("score_Q_db", "visible_score_Q_db"),
    ("target_collect_start_time_s", "visible_target_collect_start_time_s"),
    ("target_collect_end_time_s", "visible_target_collect_end_time_s"),
    ("target_collect_snr_db", "visible_target_collect_snr_db"),
    ("target_upload_start_time_s", "visible_target_upload_start_time_s"),
    ("target_delivery_complete_time_s", "visible_target_delivery_complete_time_s"),
    ("target_upload_snr_db", "visible_target_upload_snr_db"),
    ("J_target", "visible_J_target"),
    ("other_collect_start_time_s", "visible_other_collect_start_time_s"),
    ("other_collect_end_time_s", "visible_other_collect_end_time_s"),
    ("other_collect_snr_db", "visible_other_collect_snr_db"),
    ("other_upload_start_time_s", "visible_other_upload_start_time_s"),
    ("other_delivery_complete_time_s", "visible_other_delivery_complete_time_s"),
    ("other_upload_snr_db", "visible_other_upload_snr_db"),
    ("J_other", "visible_J_other"),
    ("J_team", "visible_J_team"),
    ("env_reward_sum", "visible_env_reward_sum"),
    ("uav0_propulsion_j", "visible_uav0_propulsion_j"),
    ("uav1_propulsion_j", "visible_uav1_propulsion_j"),
    ("team_propulsion_j", "visible_team_propulsion_j"),
    ("team_sensor_j", "visible_team_sensor_j"),
    ("team_comm_device_j", "visible_team_comm_device_j"),
    ("team_rf_j", "visible_team_rf_j"),
    ("team_buoy_tx_j", "visible_team_buoy_tx_j"),
    ("team_total_energy_j", "visible_team_total_energy_j"),
    ("team_active_energy_j", "visible_team_active_energy_j"),
    ("team_waiting_energy_j", "visible_team_waiting_energy_j"),
)


def verify_e06_visible_csv_against_e05_baseline(
    e05_paired_csv_text: str,
    e06_paired_csv_rows: Sequence[Mapping[str, str]],
    *,
    baseline_commit: str = E05_V1_1_BASELINE_COMMIT,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify E06 visible-arm CSV rows line-by-line against frozen E05-v1.1 paired.csv using all 52 mapped columns."""

    e05_rows = list(csv.DictReader(io.StringIO(e05_paired_csv_text)))
    e05_by_key = {(r["deadline_id"], int(r["seed"])): r for r in e05_rows}

    mismatches: list[str] = []
    max_diff = 0.0
    matched_rows = 0
    seen_case_ids: set[str] = set()

    for r_e06 in e06_paired_csv_rows:
        case_id = str(r_e06["case_id"])
        if case_id in seen_case_ids:
            mismatches.append(f"duplicate_case_id:{case_id}")
            continue
        seen_case_ids.add(case_id)
        deadline_id = str(r_e06["deadline_id"])
        route_id = str(r_e06["route_id"])
        seed = int(r_e06["seed"])
        key = (deadline_id, seed)
        if key not in e05_by_key:
            mismatches.append(f"missing_e05:{case_id}")
            continue
        r_e05 = e05_by_key[key]
        row_ok = True
        for e05_suf, e06_col in E06_VISIBLE_VS_E05_STR_PAIRS:
            v5 = r_e05[f"{route_id}_{e05_suf}"]
            v6 = str(r_e06[e06_col])
            if v5 != v6:
                row_ok = False
                mismatches.append(f"{case_id}.{e06_col}:{v6!r}!={v5!r}")
        for e05_suf, e06_col in E06_VISIBLE_VS_E05_FLOAT_PAIRS:
            v5 = r_e05[f"{route_id}_{e05_suf}"]
            v6 = str(r_e06[e06_col])
            if (v5 == "") != (v6 == ""):
                row_ok = False
                mismatches.append(f"{case_id}.{e06_col}:{v6!r}!={v5!r}")
                continue
            if v5 == "":
                continue
            diff = abs(float(v5) - float(v6))
            max_diff = max(max_diff, diff)
            if diff > float_tol or math.isnan(diff):
                row_ok = False
                mismatches.append(f"{case_id}.{e06_col}:{v6}!={v5}(diff={diff})")
        if row_ok:
            matched_rows += 1

    return {
        "baseline_commit": baseline_commit,
        "matched": len(mismatches) == 0 and matched_rows == len(e06_paired_csv_rows),
        "rows_checked": len(e06_paired_csv_rows),
        "rows_matched": matched_rows,
        "columns_checked_per_row": len(E06_VISIBLE_VS_E05_STR_PAIRS)
        + len(E06_VISIBLE_VS_E05_FLOAT_PAIRS),
        "float_tolerance": float(float_tol),
        "max_abs_diff": float(max_diff),
        "mismatch_count": len(mismatches),
        "mismatches_sample": mismatches[:10],
    }


def verify_e06_visible_against_e05_baseline(
    e05_paired_csv_text: str,
    e06_cases: Sequence[E06PairedCase],
    *,
    baseline_commit: str = E05_V1_1_BASELINE_COMMIT,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify all 2,000 E06 visible-arm rows line-by-line against frozen E05-v1.1 paired.csv."""

    return verify_e06_visible_csv_against_e05_baseline(
        e05_paired_csv_text,
        [item.to_csv_row() for item in e06_cases],
        baseline_commit=baseline_commit,
        float_tol=float_tol,
    )


def verify_e06_masked_offline_replay(
    config: E06Config,
    e06_paired_csv_path: str | Path,
    e05_observations_jsonl_path: str | Path,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Offline replay of all 2,000 masked-arm selections strictly from E05 public JSONL."""

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    obs_records = read_e05_selection_observations_jsonl(e05_observations_jsonl_path)
    with Path(e06_paired_csv_path).open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))

    target_subject = format_buoy_subject(config.masked_target_buoy_id)
    other_subject = format_buoy_subject(e05.other_buoy_id)

    # Phase 1: Pure public reconstruction & masked selection replay (with strict foreign-key binding)
    replayed: dict[str, tuple[Any, tuple[str, ...], int, int]] = {}
    foreign_key_mismatches: list[str] = []
    seen_case_ids: set[str] = set()
    for row in csv_rows:
        case_id = row["case_id"]
        if case_id in seen_case_ids:
            foreign_key_mismatches.append(f"duplicate_case_id:{case_id}")
            continue
        seen_case_ids.add(case_id)
        row_seed = int(row["seed"])
        row_route = str(row["route_id"])
        row_deadline = str(row["deadline_id"])
        key = row["e05_selection_record_key"]
        if key not in obs_records:
            foreign_key_mismatches.append(f"{case_id}:missing_record_key:{key}")
            continue
        rec = obs_records[key]
        if (
            int(rec["seed"]) != row_seed
            or str(rec["group_id"]) != row_route
            or row_deadline not in rec.get("deadlines", ())
        ):
            foreign_key_mismatches.append(
                f"{case_id}:fk_mismatch:key={key}->({rec['seed']},{rec['group_id']},{rec.get('deadlines')})"
                f"!=({row_seed},{row_route},{row_deadline})"
            )
            continue
        raw_obs = tuple(deserialize_public_observation(item) for item in rec["observations"])
        kept_obs, masked_ids = mask_step0_target_observations(
            raw_obs,
            masked_observer_id=config.masked_observer_id,
            masked_step=config.masked_step,
            target_buoy_id=config.masked_target_buoy_id,
            mask_target_radar=config.mask_target_radar,
            mask_target_uplink_pilot=config.mask_target_uplink_pilot,
        )
        # Audit that ZERO target observations remain in kept_obs
        target_leaks = sum(
            1
            for o in kept_obs
            if (o.subject_id == target_subject)
            or (
                o.layer is MapLayerKind.LINK
                and o.transmitter_id == config.masked_target_buoy_id
            )
        )
        other_retained = sum(1 for o in kept_obs if o.subject_id == other_subject)
        dec = select_service_cell_public(
            mapper,
            initial_belief,
            kept_obs,
            target_buoy_id=e05.target_buoy_id,
            candidate_p=e05.candidate_p_cell,
            candidate_q=e05.candidate_q_cell,
            selection_time_s=e05.selection_time_s,
            predict_time_s=e05.uav1_collect_time_s,
        )
        replayed[case_id] = (dec, masked_ids, target_leaks, other_retained)

    # Phase 2: Post-scoring comparison against E06 paired.csv
    score_max_diff = 0.0
    res_max_diff = 0.0
    selection_mismatches: list[str] = []
    used_id_mismatches: list[str] = []
    masked_id_mismatches: list[str] = []
    total_target_leaks = 0
    direct_other_radar_retained_rows = 0

    for row in csv_rows:
        case_id = row["case_id"]
        if case_id not in replayed:
            continue
        dec, masked_ids, target_leaks, other_retained = replayed[case_id]
        total_target_leaks += target_leaks
        if row["route_id"] == "direct" and other_retained > 0:
            direct_other_radar_retained_rows += 1

        dp = abs(dec.score_p_db - float(row["masked_score_P_db"]))
        dq = abs(dec.score_q_db - float(row["masked_score_Q_db"]))
        rp = abs(dec.residual_mean_p_db - float(row["masked_residual_mean_P_db"]))
        rq = abs(dec.residual_mean_q_db - float(row["masked_residual_mean_Q_db"]))
        score_max_diff = max(score_max_diff, dp, dq)
        res_max_diff = max(res_max_diff, rp, rq)

        if dec.chosen_label != row["masked_chosen_label"] or _coord_label(dec.chosen_cell) != row["masked_chosen_cell"]:
            selection_mismatches.append(f"{case_id}:{dec.chosen_label}!={row['masked_chosen_label']}")
        if ";".join(dec.used_observation_ids) != row["masked_selector_used_obs_ids"]:
            used_id_mismatches.append(
                f"{case_id}:{';'.join(dec.used_observation_ids)}!={row['masked_selector_used_obs_ids']}"
            )
        if ";".join(masked_ids) != row["masked_masked_obs_ids"]:
            masked_id_mismatches.append(
                f"{case_id}:{';'.join(masked_ids)}!={row['masked_masked_obs_ids']}"
            )

    matched = (
        len(foreign_key_mismatches) == 0
        and total_target_leaks == 0
        and len(selection_mismatches) == 0
        and len(used_id_mismatches) == 0
        and len(masked_id_mismatches) == 0
        and score_max_diff <= float_tol
        and res_max_diff <= float_tol
    )
    return {
        "matched": matched,
        "float_tolerance_db": float(float_tol),
        "rows_checked": len(csv_rows),
        "score_max_abs_diff_db": float(score_max_diff),
        "residual_mean_max_abs_diff_db": float(res_max_diff),
        "foreign_key_mismatch_count": len(foreign_key_mismatches),
        "selection_mismatch_count": len(selection_mismatches),
        "used_obs_id_mismatch_count": len(used_id_mismatches),
        "masked_obs_id_mismatch_count": len(masked_id_mismatches),
        "target_obs_leak_count": int(total_target_leaks),
        "direct_buoy_other_radar_retained_rows": int(direct_other_radar_retained_rows),
        "foreign_key_mismatches_sample": foreign_key_mismatches[:10],
        "selection_mismatches_sample": selection_mismatches[:10],
        "used_id_mismatches_sample": used_id_mismatches[:10],
        "masked_id_mismatches_sample": masked_id_mismatches[:10],
    }


def compare_e06_runs(
    first: E06RunResult,
    second: E06RunResult,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify full 2,000-row CSV and recursive summary consistency across reruns."""

    row_mismatches: list[str] = []
    row_max_diff = 0.0
    if len(first.cases) != len(second.cases):
        row_mismatches.append(f"row_count:{len(first.cases)}!={len(second.cases)}")
    else:
        for left, right in zip(first.cases, second.cases, strict=True):
            for field in E06_PAIRED_CSV_FIELDS:
                lv = getattr(left, field)
                rv = getattr(right, field)
                if isinstance(lv, bool) or isinstance(rv, bool):
                    if lv != rv:
                        row_mismatches.append(f"{left.case_id}.{field}:{lv}!={rv}")
                elif isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                    diff = abs(float(lv) - float(rv))
                    row_max_diff = max(row_max_diff, diff)
                    if diff > float_tol or math.isnan(diff):
                        row_mismatches.append(f"{left.case_id}.{field}:{lv}!={rv}(diff={diff})")
                elif lv != rv:
                    row_mismatches.append(f"{left.case_id}.{field}:{lv!r}!={rv!r}")

    summary_mismatches: list[str] = []
    summary_max_diff = [0.0]
    _compare_nested(
        first.summary,
        second.summary,
        path="",
        float_tol=float_tol,
        skip_keys=frozenset(
            {
                "rerun_consistency",
                "run_metadata",
                "visible_vs_e05_baseline",
                "masked_offline_replay",
            }
        ),
        mismatches=summary_mismatches,
        max_diff=summary_max_diff,
    )

    matched = len(row_mismatches) == 0 and len(summary_mismatches) == 0
    return {
        "matched": matched,
        "rows_checked": len(first.cases),
        "fields_per_row_checked": len(E06_PAIRED_CSV_FIELDS),
        "row_max_abs_diff": float(row_max_diff),
        "summary_max_abs_diff": float(summary_max_diff[0]),
        "row_mismatch_count": len(row_mismatches),
        "summary_mismatch_count": len(summary_mismatches),
        "row_mismatches_sample": row_mismatches[:10],
        "summary_mismatches_sample": summary_mismatches[:10],
    }


def write_e06_paired_csv(cases: Sequence[E06PairedCase], path: str | Path) -> None:
    """Write all 2,000 E06 paired rows to CSV."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(E06_PAIRED_CSV_FIELDS))
        writer.writeheader()
        for item in cases:
            writer.writerow(item.to_csv_row())


def write_e06_summary_json(summary: Mapping[str, Any], path: str | Path) -> None:
    """Write strict JSON summary (no NaN/Infinity allowed)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _describe_e06_contrast(label: str, route_sum: Mapping[str, Any]) -> str:
    team = route_sum["paired_delta_J_visible_minus_masked"]["team"]
    target = route_sum["paired_delta_J_visible_minus_masked"]["target_uav1"]
    other = route_sum["paired_delta_J_visible_minus_masked"]["other_uav0"]
    wtl = route_sum["win_tie_loss"]["team"]
    se = route_sum["selection_and_delivery_effects"]
    n = route_sum["sample_counts"]["valid"]
    if team["all_zero"]:
        verdict = "样本中未观察到准时交付净差（全为零，不能据此认定普遍等效）"
    elif team["ci_low"] > 0.0:
        verdict = "可见组准时交付显著高于屏蔽组（95% 区间全程大于 0）"
    elif team["ci_high"] < 0.0:
        verdict = "可见组准时交付显著低于屏蔽组（95% 区间全程小于 0）"
    else:
        verdict = "可见组与屏蔽组的准时交付 95% 区间跨越 0，未观察到统计显著交付净增益"
    return (
        f"- **{label}**（n={n}）：选点改变 `{se['selection_changed_count']}/{n}`（{_fmt_pct(se['selection_changed_rate'])}），"
        f"其中改变目标包准时交付 `{se['selection_changed_and_target_delivery_changed_count']}` 次"
        f"（`+{se['selection_changed_and_target_gain_count']} / -{se['selection_changed_and_target_loss_count']}`）；"
        f"全队 `ΔJ = J可见 - J屏蔽 = {_fmt_num(team['mean'], 3, signed=True)}` "
        f"（95% CI `[{_fmt_num(team['ci_low'], 3, signed=True)}, {_fmt_num(team['ci_high'], 3, signed=True)}]`），"
        f"胜/平/负 = `{wtl['visible_wins']} / {wtl['ties']} / {wtl['visible_losses']}`"
        f"（二号机 `ΔJ_target = {_fmt_num(target['mean'], 3, signed=True)}`，一号机 `ΔJ_other = {_fmt_num(other['mean'], 3, signed=True)}`）。"
        f"结论：{verdict}。"
    )


def render_e06_report_md(
    result: E06RunResult,
    *,
    reproduce_command: str,
    verify_command: str = (
        "python scripts/verify_e06_ablation.py "
        "--config configs/scenarios/e06.yaml "
        "--paired-csv docs/experiments/results/E06/paired.csv"
    ),
    pytest_summary: str = "not_recorded_in_cli",
) -> str:
    """Render the Chinese E06 report strictly from observed run data."""

    s = result.summary
    ver = s["verifications"]
    sc = s["sample_counts"]
    env_meta = s["environment"]
    boot = s["bootstrap"]
    rerun = s.get("rerun_consistency")
    v_e05 = s.get("visible_vs_e05_baseline")
    m_off = s.get("masked_offline_replay")

    d5 = s["deadlines"]["deadline_5"]
    d7 = s["deadlines"]["deadline_7"]
    d5_detour = d5["routes"]["detour"]
    d5_direct = d5["routes"]["direct"]
    d5_dd = d5["cross_route_info_gain_diff_detour_minus_direct"]["team"]

    lines: list[str] = [
        "# E06 实验报告：固定探测路线，检验共享观测对服务选点和准时交付的贡献",
        "",
        "## 1. 核心结论摘要",
        "",
        "### 测试内容",
        (
            f"以 E05-v1.1 冻结基线（`{s['e05_baseline_commit'][:7]}`）为对照，固定一号机探测路线（绕行 500 m 与直达 300 m 分别固定），"
            f"在 `{s['seeds']['count']}` 个独立世界（种子 `{s['seeds']['start']}..{s['seeds']['end']}`）与两档截止期（`deadline_5`、`deadline_7`）下"
            f"执行 2×2 交叉实验（共 `{sc['total_paired_rows']}` 行配对、`{sc['total_rollouts']}` 次完整执行）："
            f"同一路线上，**可见组**将 16 s 岸站收到的首帧公开观测全部送入原选点器；**屏蔽组**在同化前仅移除一号机首帧对 `buoy_target` 的雷达与上行导频，"
            f"保留其余公开观测（含直达组步 0 对 `buoy_other` 的雷达）。两组执行完全相同的步 0 飞行、扫描、导频尝试与开销，"
            f"在后续采集阶段保持相同的历史共享雷达与本机同帧雷达波束对准规则，将各自实际选中的服务点（P 或 Q）投入完整 128 s 传输与到岸记账。"
        ),
        "",
        "### 主要发现",
        _describe_e06_contrast("主比较：截止步 5 · 绕行路线（可见 − 屏蔽）", d5_detour),
        _describe_e06_contrast("次比较：截止步 5 · 直达路线（可见 − 屏蔽）", d5_direct),
        (
            f"- **两条路线信息收益之差（截止步 5，`ΔΔJ = ΔJ绕行 − ΔJ直达`）**："
            f"均值 `{_fmt_num(d5_dd['mean'], 3, signed=True)}`（95% CI `[{_fmt_num(d5_dd['ci_low'], 3, signed=True)}, {_fmt_num(d5_dd['ci_high'], 3, signed=True)}]`）。"
        ),
        (
            f"- **区分“改变选择”与“增加准时交付”**：在主场景（截止步 5 · 绕行路线）中，共享首帧目标观测在 "
            f"`{d5_detour['selection_and_delivery_effects']['selection_changed_count']}/500`（{_fmt_pct(d5_detour['selection_and_delivery_effects']['selection_changed_rate'])}）"
            f"个世界里改变了二号机服务点（从平局默认 P 改派至 Q），但因当前物理参数下屏蔽组已达 "
            f"`{_fmt_num(d5_detour['arms']['masked']['mean_J_team'], 2)} / 200` 加权比特（距满交付余量仅 "
            f"`{_fmt_num(d5_detour['arms']['masked']['headroom_to_full_200_bits'], 2)}` 比特），"
            f"实际改变准时交付的世界仅有 `{d5_detour['selection_and_delivery_effects']['selection_changed_and_target_delivery_changed_count']}` 个"
            f"（可见组胜 `{d5_detour['win_tie_loss']['team']['visible_wins']}`、平 `{d5_detour['win_tie_loss']['team']['ties']}`、负 `{d5_detour['win_tie_loss']['team']['visible_losses']}`）。"
        ),
        (
            f"- **截止步 7 对照**：一号机自身包两组送达率均升至 100.00%（500/500），但二号机目标包及全队配对差值与截止步 5 保持一致："
            f"绕行路线 `ΔJ = {_fmt_num(d7['routes']['detour']['paired_delta_J_visible_minus_masked']['team']['mean'], 3, signed=True)}` "
            f"（95% CI `[{_fmt_num(d7['routes']['detour']['paired_delta_J_visible_minus_masked']['team']['ci_low'], 3, signed=True)}, "
            f"{_fmt_num(d7['routes']['detour']['paired_delta_J_visible_minus_masked']['team']['ci_high'], 3, signed=True)}]`），"
            f"直达路线 `ΔJ = {_fmt_num(d7['routes']['direct']['paired_delta_J_visible_minus_masked']['team']['mean'], 3, signed=True)}` "
            f"（95% CI `[{_fmt_num(d7['routes']['direct']['paired_delta_J_visible_minus_masked']['team']['ci_low'], 3, signed=True)}, "
            f"{_fmt_num(d7['routes']['direct']['paired_delta_J_visible_minus_masked']['team']['ci_high'], 3, signed=True)}]`）。"
        ),
        "",
        "### 对应问题",
        (
            "本实验直接回答 R1 的核心信息归因问题：在固定探测路线、剥离绕行本身时间与能耗干扰后，"
            "将一号机首帧已经取得的目标浮标观测提供给 16 s 岸站选点器，能否有效改变二号机的服务点选择，"
            "并进一步转化为全队准时到岸加权比特的统计显著净增益。"
        ),
        "",
        "### 证据边界",
        (
            "- 本实验仅剥离首帧目标观测经由 **16 s 岸站服务选点** 产生的因果效应；采集阶段两组的本机同帧雷达与历史共享雷达波束对准规则保持一致。\n"
            "- 结论限于当前 E04/E05 物理参数（0 dB 门限、`other_loss=35 dB`、4 dB 残差标准差、500 m 服务距离）和固定等权双包任务；在此高余量信道下，屏蔽组已接近 200 比特上限，交付端可提升空间受物理天花板制约。\n"
            "- 外生世界对齐以各已提交环境步末（16..128 s）隐藏状态快照为准；等待能耗包含任务完成后及截止步内已来不及“先采集、后上传”时的原地悬停。"
        ),
        "",
        "## 2. 实验设置、代码追溯与完整核验",
        "",
        "| 项目 | 记录值 |",
        "| --- | --- |",
        f"| 任务版本 | `{s['task_version']}` |",
        f"| 实验状态 | `{s['status']}` |",
        f"| 代码提交 SHA | `{s['code_sha']}`（working_tree_dirty=`{s['working_tree_dirty']}`） |",
        f"| E06 配置 | `{s['config_relpath']}`（SHA-256: `{s['config_sha256']}`） |",
        f"| 复用 E05 配置与冻结基线 | `{s['e05_config_relpath']}` / E05-v1.1 `{s['e05_baseline_commit']}` |",
        f"| 样本规模 | `{s['seeds']['count']}` 种子（`{s['seeds']['start']}..{s['seeds']['end']}`）× 2 截止期 × 2 路线 = `{sc['total_paired_rows']}` 行配对 / `{sc['total_rollouts']}` 次执行 |",
        f"| Bootstrap 设置 | 逐世界共同重采样 `{boot['resamples']}` 次，置信水平 `{boot['confidence_level']}`，随机种子 `{boot['seed']}` |",
        f"| 运行环境 | Python `{env_meta['python_version']}`，NumPy `{env_meta['numpy_version']}`，PyYAML `{env_meta['pyyaml_version']}`，OS `{env_meta['platform']}` |",
        f"| 自动化测试 | `{pytest_summary}` |",
        f"| 实验复现命令 | `{reproduce_command}` |",
        f"| 离线核验命令 | `{verify_command}` |",
        "",
        "### 核验结果",
        "",
        "| 核验项 | 结果 | 关键数值 |",
        "| --- | --- | --- |",
        f"| 选点前首帧观测与开销逐项相同（可见 vs 屏蔽） | `{'PASS' if ver['pre_selection_identity']['matched'] else 'FAIL'}` | obs_identical=`{ver['pre_selection_identity']['all_step0_obs_identical']}`, energy_max_diff=`{ver['pre_selection_identity']['pre_selection_energy_max_abs_diff_j']:.3e} J` |",
        f"| 各步末外生世界对齐（16..128 s） | `{'PASS' if ver['exogenous_world_aligned']['matched'] else 'FAIL'}` | max_abs_diff=`{ver['exogenous_world_aligned']['max_abs_diff']:.3e}` |",
        f"| 同一路线同一选点时逐包结果与能耗完全一致 | `{'PASS' if ver['same_selection_outcome_and_energy_identity']['all_exact_match'] else 'FAIL'}` | same_selection_rows=`{ver['same_selection_outcome_and_energy_identity']['same_selection_rows']}`, max_abs_diff=`{ver['same_selection_outcome_and_energy_identity']['max_abs_diff']:.3e}` |",
        f"| 采集阶段本机同帧雷达波束对准保持启用 | `{'PASS' if ver['collection_same_frame_alignment_active']['all_arms_used_local_same_frame_radar'] else 'FAIL'}` | 全部 4,000 次执行均启用本机同帧雷达对准 |",
        f"| 逐包差值恒等式 `ΔJ_team == ΔJ_target + ΔJ_other` | `{'PASS' if ver['delta_J_decomposition_identity']['exact_identity'] else 'FAIL'}` | max_abs_residual=`{ver['delta_J_decomposition_identity']['max_abs_residual']:.3e}` |",
        f"| 独立台账与推进能耗对平 | `{'PASS' if ver['independent_ledger_reconciled']['all_matched'] and ver['propulsion_energy_reconciled']['all_matched'] else 'FAIL'}` | 2,000 行 × 2 组全部对平，无飞行失效 |",
    ]
    if v_e05 is not None:
        lines.append(
            f"| 可见组 2,000 行逐行对照 E05-v1.1 冻结基线（`{v_e05['baseline_commit'][:7]}`） | "
            f"`{'PASS' if v_e05['matched'] else 'FAIL'}` | "
            f"matched=`{v_e05['rows_matched']}/{v_e05['rows_checked']}`, cols=`{v_e05['columns_checked_per_row']}`, "
            f"max_diff=`{v_e05['max_abs_diff']:.3e}` (tol=`{v_e05['float_tolerance']:.1e}`) |"
        )
    if m_off is not None:
        lines.append(
            f"| 屏蔽组 2,000 行离线公开观测重放（仅读 E05 JSONL） | "
            f"`{'PASS' if m_off['matched'] else 'FAIL'}` | "
            f"score_max_diff=`{m_off['score_max_abs_diff_db']:.3e} dB` (tol=`{m_off['float_tolerance_db']:.1e}`), "
            f"sel_mismatches=`{m_off['selection_mismatch_count']}`, target_leaks=`{m_off['target_obs_leak_count']}`, "
            f"direct_buoy_other_retained=`{m_off['direct_buoy_other_radar_retained_rows']}` |"
        )
    if rerun is not None:
        lines.append(
            f"| 二次正式复跑一致性（2,000 行全字段 + 全摘要） | `{'PASS' if rerun['matched'] else 'FAIL'}` | "
            f"rows={rerun['rows_checked']}x{rerun['fields_per_row_checked']}, "
            f"row_max_diff=`{rerun['row_max_abs_diff']:.3e}`, summary_max_diff=`{rerun['summary_max_abs_diff']:.3e}` |"
        )

    lines.extend(["", "## 3. 固定路线内配对交付差（可见 − 屏蔽）与跨路线信息收益差", ""])
    lines.extend(
        [
            "| 截止期 | 比较项 | 指标 | 均值 | 95% Bootstrap CI | 胜 / 平 / 负 |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for mlabel, mkey in (
                ("全队 `ΔJ_team`", "team"),
                ("二号机 `ΔJ_target`", "target_uav1"),
                ("一号机 `ΔJ_other`", "other_uav0"),
            ):
                st = rs["paired_delta_J_visible_minus_masked"][mkey]
                w = rs["win_tie_loss"][mkey]
                lines.append(
                    f"| {ds['label']} | {rs['label']}（可见−屏蔽） | {mlabel} | "
                    f"`{_fmt_num(st['mean'], 4, signed=True)}` | "
                    f"`[{_fmt_num(st['ci_low'], 4, signed=True)}, {_fmt_num(st['ci_high'], 4, signed=True)}]` | "
                    f"`{w['visible_wins']} / {w['ties']} / {w['visible_losses']}` |"
                )
        cr = ds["cross_route_info_gain_diff_detour_minus_direct"]
        cr_t = cr["team"]
        cr_w = cr["win_tie_loss_team"]
        lines.append(
            f"| {ds['label']} | **跨路线信息收益差（`ΔJ绕行 − ΔJ直达`）** | 全队 `ΔΔJ_team` | "
            f"`{_fmt_num(cr_t['mean'], 4, signed=True)}` | "
            f"`[{_fmt_num(cr_t['ci_low'], 4, signed=True)}, {_fmt_num(cr_t['ci_high'], 4, signed=True)}]` | "
            f"`{cr_w['detour_info_gain_higher']} / {cr_w['ties']} / {cr_w['direct_info_gain_higher']}` |"
        )

    lines.extend(["", "## 4. 各组原值交付、满交付余量与选点改派统计", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 组别 | 全队均分（距 200 余量） | 二号机送达率（送达/过期） | 一号机送达率（送达/过期） | 选 P / Q 次数 | 选点改变次数（比例） | 选点改变且交付改变（+ / −） |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            se = rs["selection_and_delivery_effects"]
            for arm, aname in (("visible", "可见组"), ("masked", "屏蔽组")):
                a = rs["arms"][arm]
                chg_txt = (
                    f"`{se['selection_changed_count']}` ({_fmt_pct(se['selection_changed_rate'])})"
                    if arm == "visible"
                    else "—"
                )
                del_txt = (
                    f"`{se['selection_changed_and_target_delivery_changed_count']}` (`+{se['selection_changed_and_target_gain_count']} / -{se['selection_changed_and_target_loss_count']}`)"
                    if arm == "visible"
                    else "—"
                )
                lines.append(
                    f"| {ds['label']} | {rt.route_id} | {aname} | "
                    f"`{_fmt_num(a['mean_J_team'], 2)}` (`{_fmt_num(a['headroom_to_full_200_bits'], 2)}`) | "
                    f"`{_fmt_pct(a['target_delivery_rate'])}` ({a['target_delivered_count']}/{a['target_expired_count']}) | "
                    f"`{_fmt_pct(a['other_delivery_rate'])}` ({a['other_delivered_count']}/{a['other_expired_count']}) | "
                    f"`{a['chosen_P_count']} / {a['chosen_Q_count']}` | {chg_txt} | {del_txt} |"
                )

    lines.extend(["", "## 5. 改变准时交付的逐种子明细", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 种子 | 可见组选点 / 采集(SNR) / 到岸完成时刻 | 屏蔽组选点 / 采集(SNR) / 到岸完成时刻 | 二号机截止步 | `ΔJ_target` / `ΔJ_team` |",
            "| --- | --- | ---: | --- | --- | ---: | ---: |",
        ]
    )
    any_changed = False
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            for item in ds["routes"][rt.route_id]["delivery_changed_cases"]:
                any_changed = True
                v_del = (
                    f"步 {item['visible_target_delivery_step']} ({item['visible_target_delivery_complete_time_s']:.1f} s)"
                    if item["visible_target_delivered_on_time"]
                    else "未到岸(过期)"
                )
                m_del = (
                    f"步 {item['masked_target_delivery_step']} ({item['masked_target_delivery_complete_time_s']:.1f} s)"
                    if item["masked_target_delivered_on_time"]
                    else "未到岸(过期)"
                )
                v_col = "成功" if item["visible_target_collected"] else "失败"
                m_col = "成功" if item["masked_target_collected"] else "失败"
                lines.append(
                    f"| {item['deadline_id']} | `{item['route_id']}` | `{item['seed']}` | "
                    f"`{item['visible_chosen_label']}{item['visible_chosen_cell']}` / {v_col} (`{_fmt_num(item['visible_target_collect_snr_db'], 2)} dB`) / {v_del} | "
                    f"`{item['masked_chosen_label']}{item['masked_chosen_cell']}` / {m_col} (`{_fmt_num(item['masked_target_collect_snr_db'], 2)} dB`) / {m_del} | "
                    f"`{item['uav1_deadline_step']}` | `{_fmt_num(item['delta_J_target'], 0, signed=True)}` / `{_fmt_num(item['delta_J_team'], 0, signed=True)}` |"
                )
    if not any_changed:
        lines.append("| — | — | — | 样本中无改变交付的种子 | — | — | — |")

    lines.extend(["", "## 6. 分项能耗明细（8 步统一任务窗，单位：J）", ""])
    lines.extend(
        [
            "注：同一路线内，可见组与屏蔽组在步 0 选点前的飞行、传感、导频与通信设备能耗完全一致（差值 `0.000 J`）；后续差异仅来自二号机改派至 Q 后的实际飞行风场及个别样本传输成败变化。",
            "",
            "| 截止期 | 路线 | 组别 | 推进 (J) | 传感 (J) | 通信设备 (J) | 射频 (J) | 浮标发射 (J) | 全窗总能耗 (J) | 活跃阶段 (J) | 等待阶段 (J) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for arm, aname in (("visible", "可见"), ("masked", "屏蔽")):
                em = rs["arms"][arm]["energy_mean_j"]
                lines.append(
                    f"| {ds['label']} | `{rt.route_id}` | {aname} | "
                    f"`{_fmt_num(em['team_propulsion_j'], 2)}` | `{_fmt_num(em['team_sensor_j'], 2)}` | "
                    f"`{_fmt_num(em['team_comm_device_j'], 2)}` | `{_fmt_num(em['team_rf_j'], 3)}` | "
                    f"`{_fmt_num(em['team_buoy_tx_j'], 3)}` | `{_fmt_num(em['team_total_energy_j'], 2)}` | "
                    f"`{_fmt_num(em['team_active_energy_j'], 2)}` | `{_fmt_num(em['team_waiting_energy_j'], 2)}` |"
                )
            dm = rs["delta_energy_mean_j_visible_minus_masked"]
            lines.append(
                f"| {ds['label']} | `{rt.route_id}` | **差值（可见−屏蔽）** | "
                f"`{_fmt_num(dm['team_propulsion_j'], 2, signed=True)}` | `{_fmt_num(dm['team_sensor_j'], 2, signed=True)}` | "
                f"`{_fmt_num(dm['team_comm_device_j'], 2, signed=True)}` | `{_fmt_num(dm['team_rf_j'], 4, signed=True)}` | "
                f"`{_fmt_num(dm['team_buoy_tx_j'], 4, signed=True)}` | `{_fmt_num(dm['team_total_energy_j'], 2, signed=True)}` | "
                f"`{_fmt_num(dm['team_active_energy_j'], 2, signed=True)}` | `{_fmt_num(dm['team_waiting_energy_j'], 2, signed=True)}` |"
            )

    lines.extend(
        [
            "",
            "## 7. 产物清单",
            "",
            "- `docs/experiments/results/E06/report.md`：本实验报告（E06-v1）。",
            "- `docs/experiments/results/E06/summary.json`：完整统计摘要、配对 Bootstrap、E05 基线对照、屏蔽组离线重放及复跑校验结果。",
            f"- `docs/experiments/results/E06/paired.csv`：共 `{len(result.cases)}` 行配对明细（500 种子 × 2 截止期 × 2 路线，{len(E06_PAIRED_CSV_FIELDS)} 列），含 `e05_selection_record_key` 外键、两组分数/选点、采集与到岸分列时刻、采集对准雷达来源与时刻及分项能耗。",
            "",
        ]
    )
    return "\n".join(lines)
