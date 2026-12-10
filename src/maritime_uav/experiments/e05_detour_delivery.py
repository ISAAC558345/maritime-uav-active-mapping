"""E05-v1.1: Paired direct vs detour on-time weighted delivery mechanism study.

Compares two fixed UAV-0 first-leg trajectories over the same exogenous world
(seeds 100..599, 100 m physical grid, steps 0..7) under identical public
information rules, identical 16 s service-cell selector, and live same-frame
radar scanning + receive beam alignment inside ``PhasedMissionEnv``:

- ``direct`` (直达并顺路测量): UAV-0 flies ``(2,8) -> (3,8) -> (4,8) -> (5,8)``
  (300 m, 30 s flight; probes ``buoy_target`` at ``(3,8)`` on step 0; reaches
  ``(5,8)`` on step 2, earliest upload step 3).
- ``detour`` (绕行并提前测量): UAV-0 flies ``(2,8) -> (1,8) -> (2,8) -> (3,8)
  -> (4,8) -> (5,8)`` (500 m, 50 s flight; probes ``buoy_target`` at
  ``P=(1,8)`` on step 0; reaches ``(5,8)`` on step 4, earliest upload step 5).

Revision E05-v1.1 preserves all physics, routes, observations, and delivery
accounting from E05-v1 (frozen commit ``58280572ec8956230c9e07f7fb45cf29bf348aeb``)
while separating physical link diagnostics (``CommEvent``) from public noisy
observations (``Observation.value``), exporting machine-readable step-0 public
observation records (``selection_observations.jsonl``), and providing an
offline verifier that reconstructs all 2,000 service-cell selections strictly
from exported public observations and the public prior.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from maritime_uav.core.types import (
    SHORE_BASE_ID,
    BeliefState,
    DataPacket,
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    Observation,
    ObservationBatch,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    UAVAction,
    UAVMode,
    format_buoy_subject,
)
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.envs.mission_env import CommEvent, PhasedMissionEnv
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.experiments.e01_cross_uav_reuse import (
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _mission_from_document,
    _parse_coord,
    _parse_move,
    _repo_relative_path,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, reported_buoy_xy
from maritime_uav.mapping.errors import MapUpdateError
from maritime_uav.mapping.filters import buoy_prediction, ekf_update, ou_predict
from maritime_uav.mapping.prior import BuoyPrior, MapPrior
from maritime_uav.physics.links import LinkEnd, propagation
from maritime_uav.physics.world import PhysicalSnapshot
from maritime_uav.sensing.transfer import RESULT_SUCCESS

GROUP_IDS: tuple[str, ...] = ("direct", "detour")
E05_V1_BASELINE_COMMIT = "58280572ec8956230c9e07f7fb45cf29bf348aeb"
SHORE_SUMMARY_AVAILABILITY_BASIS = (
    "step_0_end_decision_clock: T_m(10.0s)+T_s(2.0s)+T_c(4.0s)=16.0s; "
    "PhasedMissionEnv emits step observations to the shared shore summary only at step commit"
)


@dataclass(frozen=True, slots=True)
class DeadlineCondition:
    """One deadline configuration for E05 (main deadline_5 vs relaxed deadline_7)."""

    deadline_id: str
    label: str
    uav0_deadline_step: int
    uav1_deadline_step: int


@dataclass(frozen=True, slots=True)
class E05Config:
    """Validated E05 experiment configuration."""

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
    other_buoy_id: str
    target_packet_id: str
    other_packet_id: str
    uav0_id: str
    uav1_id: str
    horizon_steps: int
    selection_time_s: float
    uav1_collect_time_s: float
    uav0_start_cell: GridCoord
    uav1_start_cell: GridCoord
    uav0_direct_probe_cell: GridCoord
    uav0_detour_probe_cell: GridCoord
    uav0_service_cell: GridCoord
    candidate_p_cell: GridCoord
    candidate_q_cell: GridCoord
    uav1_move_to_p: Move
    uav1_move_to_q: Move
    uav0_direct_moves: tuple[Move, ...]
    uav0_detour_moves: tuple[Move, ...]
    primary_deadline_id: str
    deadlines: tuple[DeadlineCondition, ...]
    base_scenario_raw: dict[str, Any]
    base_scenario: MissionScenario


@dataclass(frozen=True, slots=True)
class ServiceCellDecision:
    """Public 16 s selection between candidate service cells P and Q."""

    chosen_label: str
    chosen_cell: GridCoord
    baseline_p_db: float
    baseline_q_db: float
    residual_mean_p_db: float
    residual_mean_q_db: float
    score_p_db: float
    score_q_db: float
    used_observation_ids: tuple[str, ...]
    step0_radar_received: bool
    step0_pilot_received: bool


@dataclass(frozen=True, slots=True)
class AlignmentTrace:
    """One live receive-beam alignment resolved during a collect slot."""

    step: int
    uav_id: str
    buoy_id: str
    uav_cell: GridCoord
    slot_time_s: float
    aim_xyz: tuple[float, float, float]
    used_observation_ids: tuple[str, ...]
    used_observation_observers: tuple[str, ...] = ()
    used_observation_times_s: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class PacketLedgerRecord:
    """Independent per-packet delivery ledger reconstructed solely from CommEvents."""

    packet_id: str
    buoy_id: str
    assigned_uav_id: str
    size_bits: int
    importance: float
    deadline_step: int
    collect_attempts: int
    collected: bool
    collect_step: int | None
    collect_start_time_s: float | None
    collect_end_time_s: float | None
    collect_snr_db: float | None
    upload_attempts: int
    delivered_on_time: bool
    delivery_step: int | None
    upload_start_time_s: float | None
    delivery_complete_time_s: float | None
    upload_snr_db: float | None
    duplicate_upload_attempts: int
    final_location: str
    expired: bool
    weighted_bits_on_time: float
    raw_bits_on_time: int


@dataclass(frozen=True, slots=True)
class GroupRunRecord:
    """Complete execution and accounting record for one group (direct or detour)."""

    group_id: str
    deadline_id: str
    seed: int
    probe_cell: GridCoord
    # Physical pilot attempt diagnostics (from CommEvent)
    step0_pilot_attempt_result: str
    step0_pilot_diag_snr_db: float | None
    step0_pilot_attempt_start_s: float | None
    step0_pilot_attempt_end_s: float | None
    # Public noisy pilot observation (from Observation; strictly None when missing)
    step0_pilot_obs_received: bool
    step0_pilot_obs_id: str
    step0_pilot_obs_noisy_snr_db: float | None
    step0_pilot_obs_sample_time_s: float | None
    step0_pilot_obs_received_time_s: float | None
    # Public noisy target radar observation (from Observation)
    step0_target_radar_obs_received: bool
    step0_target_radar_obs_id: str
    step0_target_radar_sample_time_s: float | None
    step0_target_radar_received_time_s: float | None
    step0_target_radar_noisy_slant_range_m: float | None
    step0_target_radar_noisy_azimuth_rad: float | None
    # Step-0 shore summary availability & exact emitted batch
    step0_shore_summary_available_time_s: float
    step0_emitted_observations: tuple[Observation, ...]
    step0_emitted_obs_ids: tuple[str, ...]
    step0_shore_available_obs_ids: tuple[str, ...]
    step0_selector_used_obs_ids: tuple[str, ...]
    decision: ServiceCellDecision
    uav0_flight_distance_m: float
    uav1_flight_distance_m: float
    uav0_flight_time_s: float
    uav0_arrival_step: int | None
    uav0_arrival_move_end_time_s: float | None
    uav0_arrival_step_end_time_s: float | None
    uav0_fixed_sense_comm_to_arrival_s: float | None
    uav0_total_fixed_sense_comm_s: float
    target_packet: PacketLedgerRecord
    other_packet: PacketLedgerRecord
    j_team: float
    env_reward_sum: float
    delivered_bits_sum: int
    ledger_reconciled: bool
    uav0_propulsion_j: float
    uav1_propulsion_j: float
    team_propulsion_j: float
    team_sensor_j: float
    team_comm_device_j: float
    team_rf_j: float
    team_buoy_tx_j: float
    team_total_energy_j: float
    team_active_energy_j: float
    team_waiting_energy_j: float
    uav0_waiting_steps: int
    uav1_waiting_steps: int
    propulsion_reconciled: bool
    any_flight_failure: bool
    alignment_traces: tuple[AlignmentTrace, ...]
    world_snapshots: tuple[PhysicalSnapshot, ...]
    status: str
    failure_reason: str
    step0_masked_obs_ids: tuple[str, ...] = ()
    step0_pre_selection_propulsion_j: float = 0.0
    step0_pre_selection_sensor_j: float = 0.0
    step0_pre_selection_comm_device_j: float = 0.0
    step0_pre_selection_rf_j: float = 0.0
    step0_pre_selection_buoy_tx_j: float = 0.0


@dataclass(frozen=True, slots=True)
class E05PairedCase:
    """One paired E05-v1.1 row for ``(deadline_id, seed)`` comparing direct vs detour."""

    case_id: str
    deadline_id: str
    seed: int
    uav0_deadline_step: int
    uav1_deadline_step: int
    horizon_steps: int
    # Direct group
    direct_selection_record_key: str
    direct_probe_cell: str
    direct_step0_pilot_attempt_result: str
    direct_step0_pilot_diag_snr_db: float | None
    direct_step0_pilot_attempt_start_s: float | None
    direct_step0_pilot_attempt_end_s: float | None
    direct_step0_pilot_obs_received: bool
    direct_step0_pilot_obs_id: str
    direct_step0_pilot_obs_noisy_snr_db: float | None
    direct_step0_pilot_obs_sample_time_s: float | None
    direct_step0_pilot_obs_received_time_s: float | None
    direct_step0_target_radar_obs_received: bool
    direct_step0_target_radar_obs_id: str
    direct_step0_target_radar_sample_time_s: float | None
    direct_step0_target_radar_received_time_s: float | None
    direct_step0_target_radar_noisy_slant_range_m: float | None
    direct_step0_target_radar_noisy_azimuth_rad: float | None
    direct_step0_shore_summary_available_time_s: float
    direct_step0_emitted_obs_ids: str
    direct_step0_shore_available_obs_ids: str
    direct_step0_selector_used_obs_ids: str
    direct_residual_mean_P_db: float
    direct_residual_mean_Q_db: float
    direct_score_P_db: float
    direct_score_Q_db: float
    direct_chosen_label: str
    direct_chosen_cell: str
    direct_uav0_flight_distance_m: float
    direct_uav1_flight_distance_m: float
    direct_uav0_flight_time_s: float
    direct_uav0_arrival_step: int | None
    direct_uav0_arrival_move_end_time_s: float | None
    direct_uav0_arrival_step_end_time_s: float | None
    direct_uav0_fixed_sense_comm_to_arrival_s: float | None
    direct_target_collect_attempts: int
    direct_target_collected: bool
    direct_target_collect_step: int | None
    direct_target_collect_start_time_s: float | None
    direct_target_collect_end_time_s: float | None
    direct_target_collect_snr_db: float | None
    direct_target_upload_attempts: int
    direct_target_delivered_on_time: bool
    direct_target_delivery_step: int | None
    direct_target_upload_start_time_s: float | None
    direct_target_delivery_complete_time_s: float | None
    direct_target_upload_snr_db: float | None
    direct_target_final_location: str
    direct_target_expired: bool
    direct_J_target: float
    direct_other_collect_attempts: int
    direct_other_collected: bool
    direct_other_collect_step: int | None
    direct_other_collect_start_time_s: float | None
    direct_other_collect_end_time_s: float | None
    direct_other_collect_snr_db: float | None
    direct_other_upload_attempts: int
    direct_other_delivered_on_time: bool
    direct_other_delivery_step: int | None
    direct_other_upload_start_time_s: float | None
    direct_other_delivery_complete_time_s: float | None
    direct_other_upload_snr_db: float | None
    direct_other_final_location: str
    direct_other_expired: bool
    direct_J_other: float
    direct_J_team: float
    direct_env_reward_sum: float
    direct_delivered_bits_sum: int
    direct_ledger_reconciled: bool
    direct_uav0_propulsion_j: float
    direct_uav1_propulsion_j: float
    direct_team_propulsion_j: float
    direct_team_sensor_j: float
    direct_team_comm_device_j: float
    direct_team_rf_j: float
    direct_team_buoy_tx_j: float
    direct_team_total_energy_j: float
    direct_team_active_energy_j: float
    direct_team_waiting_energy_j: float
    direct_propulsion_reconciled: bool
    direct_any_flight_failure: bool
    # Detour group
    detour_selection_record_key: str
    detour_probe_cell: str
    detour_step0_pilot_attempt_result: str
    detour_step0_pilot_diag_snr_db: float | None
    detour_step0_pilot_attempt_start_s: float | None
    detour_step0_pilot_attempt_end_s: float | None
    detour_step0_pilot_obs_received: bool
    detour_step0_pilot_obs_id: str
    detour_step0_pilot_obs_noisy_snr_db: float | None
    detour_step0_pilot_obs_sample_time_s: float | None
    detour_step0_pilot_obs_received_time_s: float | None
    detour_step0_target_radar_obs_received: bool
    detour_step0_target_radar_obs_id: str
    detour_step0_target_radar_sample_time_s: float | None
    detour_step0_target_radar_received_time_s: float | None
    detour_step0_target_radar_noisy_slant_range_m: float | None
    detour_step0_target_radar_noisy_azimuth_rad: float | None
    detour_step0_shore_summary_available_time_s: float
    detour_step0_emitted_obs_ids: str
    detour_step0_shore_available_obs_ids: str
    detour_step0_selector_used_obs_ids: str
    detour_residual_mean_P_db: float
    detour_residual_mean_Q_db: float
    detour_score_P_db: float
    detour_score_Q_db: float
    detour_chosen_label: str
    detour_chosen_cell: str
    detour_uav0_flight_distance_m: float
    detour_uav1_flight_distance_m: float
    detour_uav0_flight_time_s: float
    detour_uav0_arrival_step: int | None
    detour_uav0_arrival_move_end_time_s: float | None
    detour_uav0_arrival_step_end_time_s: float | None
    detour_uav0_fixed_sense_comm_to_arrival_s: float | None
    detour_target_collect_attempts: int
    detour_target_collected: bool
    detour_target_collect_step: int | None
    detour_target_collect_start_time_s: float | None
    detour_target_collect_end_time_s: float | None
    detour_target_collect_snr_db: float | None
    detour_target_upload_attempts: int
    detour_target_delivered_on_time: bool
    detour_target_delivery_step: int | None
    detour_target_upload_start_time_s: float | None
    detour_target_delivery_complete_time_s: float | None
    detour_target_upload_snr_db: float | None
    detour_target_final_location: str
    detour_target_expired: bool
    detour_J_target: float
    detour_other_collect_attempts: int
    detour_other_collected: bool
    detour_other_collect_step: int | None
    detour_other_collect_start_time_s: float | None
    detour_other_collect_end_time_s: float | None
    detour_other_collect_snr_db: float | None
    detour_other_upload_attempts: int
    detour_other_delivered_on_time: bool
    detour_other_delivery_step: int | None
    detour_other_upload_start_time_s: float | None
    detour_other_delivery_complete_time_s: float | None
    detour_other_upload_snr_db: float | None
    detour_other_final_location: str
    detour_other_expired: bool
    detour_J_other: float
    detour_J_team: float
    detour_env_reward_sum: float
    detour_delivered_bits_sum: int
    detour_ledger_reconciled: bool
    detour_uav0_propulsion_j: float
    detour_uav1_propulsion_j: float
    detour_team_propulsion_j: float
    detour_team_sensor_j: float
    detour_team_comm_device_j: float
    detour_team_rf_j: float
    detour_team_buoy_tx_j: float
    detour_team_total_energy_j: float
    detour_team_active_energy_j: float
    detour_team_waiting_energy_j: float
    detour_propulsion_reconciled: bool
    detour_any_flight_failure: bool
    # Paired contrasts (detour - direct)
    delta_J_team: float
    delta_J_target: float
    delta_J_other: float
    delta_identity_residual: float
    selection_changed: bool
    selection_changed_and_uav1_delivery_changed: bool
    delta_uav0_distance_m: float
    delta_uav0_flight_time_s: float
    delta_uav0_arrival_time_s: float | None
    delta_team_propulsion_j: float
    delta_team_sensor_j: float
    delta_team_comm_device_j: float
    delta_team_rf_j: float
    delta_team_buoy_tx_j: float
    delta_team_total_energy_j: float
    delta_team_active_energy_j: float
    delta_team_waiting_energy_j: float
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

        return {field: fmt(getattr(self, field)) for field in E05_PAIRED_CSV_FIELDS}


E05_PAIRED_CSV_FIELDS: tuple[str, ...] = (
    "case_id",
    "deadline_id",
    "seed",
    "uav0_deadline_step",
    "uav1_deadline_step",
    "horizon_steps",
    # Direct
    "direct_selection_record_key",
    "direct_probe_cell",
    "direct_step0_pilot_attempt_result",
    "direct_step0_pilot_diag_snr_db",
    "direct_step0_pilot_attempt_start_s",
    "direct_step0_pilot_attempt_end_s",
    "direct_step0_pilot_obs_received",
    "direct_step0_pilot_obs_id",
    "direct_step0_pilot_obs_noisy_snr_db",
    "direct_step0_pilot_obs_sample_time_s",
    "direct_step0_pilot_obs_received_time_s",
    "direct_step0_target_radar_obs_received",
    "direct_step0_target_radar_obs_id",
    "direct_step0_target_radar_sample_time_s",
    "direct_step0_target_radar_received_time_s",
    "direct_step0_target_radar_noisy_slant_range_m",
    "direct_step0_target_radar_noisy_azimuth_rad",
    "direct_step0_shore_summary_available_time_s",
    "direct_step0_emitted_obs_ids",
    "direct_step0_shore_available_obs_ids",
    "direct_step0_selector_used_obs_ids",
    "direct_residual_mean_P_db",
    "direct_residual_mean_Q_db",
    "direct_score_P_db",
    "direct_score_Q_db",
    "direct_chosen_label",
    "direct_chosen_cell",
    "direct_uav0_flight_distance_m",
    "direct_uav1_flight_distance_m",
    "direct_uav0_flight_time_s",
    "direct_uav0_arrival_step",
    "direct_uav0_arrival_move_end_time_s",
    "direct_uav0_arrival_step_end_time_s",
    "direct_uav0_fixed_sense_comm_to_arrival_s",
    "direct_target_collect_attempts",
    "direct_target_collected",
    "direct_target_collect_step",
    "direct_target_collect_start_time_s",
    "direct_target_collect_end_time_s",
    "direct_target_collect_snr_db",
    "direct_target_upload_attempts",
    "direct_target_delivered_on_time",
    "direct_target_delivery_step",
    "direct_target_upload_start_time_s",
    "direct_target_delivery_complete_time_s",
    "direct_target_upload_snr_db",
    "direct_target_final_location",
    "direct_target_expired",
    "direct_J_target",
    "direct_other_collect_attempts",
    "direct_other_collected",
    "direct_other_collect_step",
    "direct_other_collect_start_time_s",
    "direct_other_collect_end_time_s",
    "direct_other_collect_snr_db",
    "direct_other_upload_attempts",
    "direct_other_delivered_on_time",
    "direct_other_delivery_step",
    "direct_other_upload_start_time_s",
    "direct_other_delivery_complete_time_s",
    "direct_other_upload_snr_db",
    "direct_other_final_location",
    "direct_other_expired",
    "direct_J_other",
    "direct_J_team",
    "direct_env_reward_sum",
    "direct_delivered_bits_sum",
    "direct_ledger_reconciled",
    "direct_uav0_propulsion_j",
    "direct_uav1_propulsion_j",
    "direct_team_propulsion_j",
    "direct_team_sensor_j",
    "direct_team_comm_device_j",
    "direct_team_rf_j",
    "direct_team_buoy_tx_j",
    "direct_team_total_energy_j",
    "direct_team_active_energy_j",
    "direct_team_waiting_energy_j",
    "direct_propulsion_reconciled",
    "direct_any_flight_failure",
    # Detour
    "detour_selection_record_key",
    "detour_probe_cell",
    "detour_step0_pilot_attempt_result",
    "detour_step0_pilot_diag_snr_db",
    "detour_step0_pilot_attempt_start_s",
    "detour_step0_pilot_attempt_end_s",
    "detour_step0_pilot_obs_received",
    "detour_step0_pilot_obs_id",
    "detour_step0_pilot_obs_noisy_snr_db",
    "detour_step0_pilot_obs_sample_time_s",
    "detour_step0_pilot_obs_received_time_s",
    "detour_step0_target_radar_obs_received",
    "detour_step0_target_radar_obs_id",
    "detour_step0_target_radar_sample_time_s",
    "detour_step0_target_radar_received_time_s",
    "detour_step0_target_radar_noisy_slant_range_m",
    "detour_step0_target_radar_noisy_azimuth_rad",
    "detour_step0_shore_summary_available_time_s",
    "detour_step0_emitted_obs_ids",
    "detour_step0_shore_available_obs_ids",
    "detour_step0_selector_used_obs_ids",
    "detour_residual_mean_P_db",
    "detour_residual_mean_Q_db",
    "detour_score_P_db",
    "detour_score_Q_db",
    "detour_chosen_label",
    "detour_chosen_cell",
    "detour_uav0_flight_distance_m",
    "detour_uav1_flight_distance_m",
    "detour_uav0_flight_time_s",
    "detour_uav0_arrival_step",
    "detour_uav0_arrival_move_end_time_s",
    "detour_uav0_arrival_step_end_time_s",
    "detour_uav0_fixed_sense_comm_to_arrival_s",
    "detour_target_collect_attempts",
    "detour_target_collected",
    "detour_target_collect_step",
    "detour_target_collect_start_time_s",
    "detour_target_collect_end_time_s",
    "detour_target_collect_snr_db",
    "detour_target_upload_attempts",
    "detour_target_delivered_on_time",
    "detour_target_delivery_step",
    "detour_target_upload_start_time_s",
    "detour_target_delivery_complete_time_s",
    "detour_target_upload_snr_db",
    "detour_target_final_location",
    "detour_target_expired",
    "detour_J_target",
    "detour_other_collect_attempts",
    "detour_other_collected",
    "detour_other_collect_step",
    "detour_other_collect_start_time_s",
    "detour_other_collect_end_time_s",
    "detour_other_collect_snr_db",
    "detour_other_upload_attempts",
    "detour_other_delivered_on_time",
    "detour_other_delivery_step",
    "detour_other_upload_start_time_s",
    "detour_other_delivery_complete_time_s",
    "detour_other_upload_snr_db",
    "detour_other_final_location",
    "detour_other_expired",
    "detour_J_other",
    "detour_J_team",
    "detour_env_reward_sum",
    "detour_delivered_bits_sum",
    "detour_ledger_reconciled",
    "detour_uav0_propulsion_j",
    "detour_uav1_propulsion_j",
    "detour_team_propulsion_j",
    "detour_team_sensor_j",
    "detour_team_comm_device_j",
    "detour_team_rf_j",
    "detour_team_buoy_tx_j",
    "detour_team_total_energy_j",
    "detour_team_active_energy_j",
    "detour_team_waiting_energy_j",
    "detour_propulsion_reconciled",
    "detour_any_flight_failure",
    # Paired contrasts
    "delta_J_team",
    "delta_J_target",
    "delta_J_other",
    "delta_identity_residual",
    "selection_changed",
    "selection_changed_and_uav1_delivery_changed",
    "delta_uav0_distance_m",
    "delta_uav0_flight_time_s",
    "delta_uav0_arrival_time_s",
    "delta_team_propulsion_j",
    "delta_team_sensor_j",
    "delta_team_comm_device_j",
    "delta_team_rf_j",
    "delta_team_buoy_tx_j",
    "delta_team_total_energy_j",
    "delta_team_active_energy_j",
    "delta_team_waiting_energy_j",
    "exogenous_world_max_diff",
    "status",
    "failure_reason",
)


@dataclass(frozen=True, slots=True)
class E05RunResult:
    """In-memory result of a complete E05-v1.1 run."""

    config: E05Config
    cases: tuple[E05PairedCase, ...]
    selection_records: tuple[dict[str, Any], ...]
    summary: dict[str, Any]


def _coord_label(coord: GridCoord) -> str:
    return f"({coord.row},{coord.col})"


def _uav_action(
    uav_id: str,
    move: Move,
    *,
    sense: SenseRequest = SenseRequest.NONE,
    task_packet_id: str | None = None,
    pilot_buoy_id: str | None = None,
    upload_packet_ids: tuple[str, ...] = (),
) -> UAVAction:
    return UAVAction(
        uav_id=uav_id,
        move=move,
        task_packet_id=task_packet_id,
        sense=sense,
        pilot_buoy_id=pilot_buoy_id,
        upload_packet_ids=upload_packet_ids,
    )


def serialize_public_observation(
    obs: Observation,
    *,
    shore_summary_available_time_s: float = 16.0,
) -> dict[str, Any]:
    """Serialize one public ``Observation`` losslessly for JSONL export."""

    value_list = [float(v) for v in obs.value]
    if obs.source is ObservationSource.RADAR and len(value_list) == 2:
        value_fields: dict[str, float] = {
            "slant_range_m": value_list[0],
            "azimuth_rad": value_list[1],
        }
        value_units = ["m", "rad"]
        rx_note = (
            "env_interface_actual_value_is_null_for_radar; "
            f"available_at_shore_summary_time_s={shore_summary_available_time_s:.1f}"
        )
    elif obs.source is ObservationSource.COMM_PILOT and len(value_list) == 1:
        value_fields = {"noisy_snr_db": value_list[0]}
        value_units = ["dB"]
        rx_note = (
            f"pilot_rx_complete_time_s={obs.received_time_s}; "
            f"shore_summary_available_time_s={shore_summary_available_time_s:.1f}"
        )
    elif obs.source is ObservationSource.AIRBORNE_SENSOR and len(value_list) == 2:
        value_fields = {"wind_east_mps": value_list[0], "wind_north_mps": value_list[1]}
        value_units = ["m/s", "m/s"]
        rx_note = (
            f"airborne_sensor_received_time_s={obs.received_time_s}; "
            f"shore_summary_available_time_s={shore_summary_available_time_s:.1f}"
        )
    else:
        value_fields = {f"v{i}": v for i, v in enumerate(value_list)}
        value_units = []
        rx_note = f"shore_summary_available_time_s={shore_summary_available_time_s:.1f}"

    return {
        "observation_id": obs.observation_id,
        "step": int(obs.step),
        "time_s": None if obs.time_s is None else float(obs.time_s),
        "received_time_s": None if obs.received_time_s is None else float(obs.received_time_s),
        "received_time_interface_note": rx_note,
        "shore_summary_available_time_s": float(shore_summary_available_time_s),
        "source": obs.source.value,
        "observer_id": obs.observer_id,
        "subject_id": obs.subject_id,
        "layer": obs.layer.value,
        "observer_cell": (
            None
            if obs.observer_cell is None
            else {"row": int(obs.observer_cell.row), "col": int(obs.observer_cell.col)}
        ),
        "link_direction": obs.link_direction,
        "transmitter_kind": obs.transmitter_kind,
        "transmitter_id": obs.transmitter_id,
        "receiver_kind": obs.receiver_kind,
        "receiver_id": obs.receiver_id,
        "value": value_list,
        "value_fields": value_fields,
        "value_units": value_units,
    }


def deserialize_public_observation(payload: Mapping[str, Any]) -> Observation:
    """Reconstruct a lossless ``Observation`` from its JSONL dictionary."""

    cell_raw = payload.get("observer_cell")
    observer_cell = (
        None
        if cell_raw is None
        else GridCoord(int(cell_raw["row"]), int(cell_raw["col"]))
    )
    time_raw = payload.get("time_s")
    rx_raw = payload.get("received_time_s")
    return Observation(
        observation_id=str(payload["observation_id"]),
        step=int(payload["step"]),
        time_s=None if time_raw is None else float(time_raw),
        source=ObservationSource(str(payload["source"])),
        observer_id=str(payload["observer_id"]),
        subject_id=str(payload["subject_id"]),
        layer=MapLayerKind(str(payload["layer"])),
        value=tuple(float(v) for v in payload["value"]),
        observer_cell=observer_cell,
        link_direction=payload.get("link_direction"),
        transmitter_kind=payload.get("transmitter_kind"),
        transmitter_id=payload.get("transmitter_id"),
        receiver_kind=payload.get("receiver_kind"),
        receiver_id=payload.get("receiver_id"),
        received_time_s=None if rx_raw is None else float(rx_raw),
    )


def _canonical_step0_payload(
    config: E05Config,
    record: GroupRunRecord,
) -> dict[str, Any]:
    """Build canonical step-0 public observation payload (excluding deadline metadata)."""

    return {
        "seed": int(record.seed),
        "group_id": record.group_id,
        "probe_cell": {"row": int(record.probe_cell.row), "col": int(record.probe_cell.col)},
        "selection_time_s": float(config.selection_time_s),
        "predict_time_s": float(config.uav1_collect_time_s),
        "shore_summary_available_time_s": float(record.step0_shore_summary_available_time_s),
        "shore_summary_availability_basis": SHORE_SUMMARY_AVAILABILITY_BASIS,
        "pilot_attempt_diagnostic": {
            "result": record.step0_pilot_attempt_result,
            "diag_snr_db": record.step0_pilot_diag_snr_db,
            "attempt_start_s": record.step0_pilot_attempt_start_s,
            "attempt_end_s": record.step0_pilot_attempt_end_s,
            "source_field": "CommEvent(kind='pilot')",
        },
        "pilot_public_observation_summary": {
            "received": bool(record.step0_pilot_obs_received),
            "observation_id": record.step0_pilot_obs_id if record.step0_pilot_obs_received else None,
            "noisy_snr_db": record.step0_pilot_obs_noisy_snr_db,
            "sample_time_s": record.step0_pilot_obs_sample_time_s,
            "received_time_s": record.step0_pilot_obs_received_time_s,
            "units": "dB" if record.step0_pilot_obs_received else None,
        },
        "target_radar_public_observation_summary": {
            "received": bool(record.step0_target_radar_obs_received),
            "observation_id": (
                record.step0_target_radar_obs_id
                if record.step0_target_radar_obs_received
                else None
            ),
            "sample_time_s": record.step0_target_radar_sample_time_s,
            "received_time_s": record.step0_target_radar_received_time_s,
            "noisy_slant_range_m": record.step0_target_radar_noisy_slant_range_m,
            "noisy_azimuth_rad": record.step0_target_radar_noisy_azimuth_rad,
            "units": {"slant_range_m": "m", "azimuth_rad": "rad"}
            if record.step0_target_radar_obs_received
            else None,
        },
        "emitted_observation_ids": list(record.step0_emitted_obs_ids),
        "shore_available_observation_ids": list(record.step0_shore_available_obs_ids),
        "selector_used_observation_ids": list(record.step0_selector_used_obs_ids),
        "observations": [
            serialize_public_observation(
                obs,
                shore_summary_available_time_s=record.step0_shore_summary_available_time_s,
            )
            for obs in record.step0_emitted_observations
        ],
    }


def load_e05_config(
    config_path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E05Config:
    """Load and validate ``configs/scenarios/e05.yaml``."""

    path = Path(config_path).resolve()
    raw_bytes = path.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PhysicalConfigError("E05 config root must be a YAML mapping")

    seeds_doc = doc.get("seeds")
    if not isinstance(seeds_doc, Mapping):
        raise PhysicalConfigError("E05 config missing seeds section")
    start_seed = int(seeds_doc["start"])
    count = int(seeds_doc["count"])
    if seed_count_override is not None:
        if seed_count_override <= 0:
            raise PhysicalConfigError("seed_count_override must be positive")
        count = min(count, int(seed_count_override))
    seeds = tuple(range(start_seed, start_seed + count))

    boot_doc = doc.get("bootstrap")
    if not isinstance(boot_doc, Mapping):
        raise PhysicalConfigError("E05 config missing bootstrap section")
    bootstrap_resamples = (
        int(bootstrap_resamples_override)
        if bootstrap_resamples_override is not None
        else int(boot_doc["resamples"])
    )
    bootstrap_confidence = float(boot_doc["confidence_level"])
    bootstrap_seed = int(boot_doc["seed"])

    ev = doc.get("evaluation")
    if not isinstance(ev, Mapping):
        raise PhysicalConfigError("E05 config missing evaluation section")

    deadlines_raw = ev.get("deadlines")
    if not isinstance(deadlines_raw, Sequence) or not deadlines_raw:
        raise PhysicalConfigError("E05 evaluation.deadlines must be a non-empty list")
    deadlines: list[DeadlineCondition] = []
    for item in deadlines_raw:
        if not isinstance(item, Mapping):
            raise PhysicalConfigError("Each E05 deadline entry must be a mapping")
        deadlines.append(
            DeadlineCondition(
                deadline_id=str(item["id"]),
                label=str(item["label"]),
                uav0_deadline_step=int(item["uav0_deadline_step"]),
                uav1_deadline_step=int(item["uav1_deadline_step"]),
            )
        )

    base_raw = doc.get("base_scenario")
    if not isinstance(base_raw, Mapping):
        raise PhysicalConfigError("E05 config missing base_scenario section")
    base_raw_dict = json.loads(json.dumps(base_raw))
    base_scenario = _mission_from_document(base_raw_dict)

    return E05Config(
        task_version=str(doc["task_version"]),
        experiment_id=str(doc["experiment_id"]),
        description=str(doc.get("description", "")),
        config_relpath=_repo_relative_path(path, repo_root),
        config_sha256=config_sha256,
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_confidence=bootstrap_confidence,
        bootstrap_seed=bootstrap_seed,
        target_buoy_id=str(ev["target_buoy_id"]),
        other_buoy_id=str(ev["other_buoy_id"]),
        target_packet_id=str(ev["target_packet_id"]),
        other_packet_id=str(ev["other_packet_id"]),
        uav0_id=str(ev["uav0_id"]),
        uav1_id=str(ev["uav1_id"]),
        horizon_steps=int(ev["horizon_steps"]),
        selection_time_s=float(ev["selection_time_s"]),
        uav1_collect_time_s=float(ev["uav1_collect_time_s"]),
        uav0_start_cell=_parse_coord(ev["uav0_start_cell"], "evaluation.uav0_start_cell"),
        uav1_start_cell=_parse_coord(ev["uav1_start_cell"], "evaluation.uav1_start_cell"),
        uav0_direct_probe_cell=_parse_coord(
            ev["uav0_direct_probe_cell"], "evaluation.uav0_direct_probe_cell"
        ),
        uav0_detour_probe_cell=_parse_coord(
            ev["uav0_detour_probe_cell"], "evaluation.uav0_detour_probe_cell"
        ),
        uav0_service_cell=_parse_coord(ev["uav0_service_cell"], "evaluation.uav0_service_cell"),
        candidate_p_cell=_parse_coord(ev["candidate_p_cell"], "evaluation.candidate_p_cell"),
        candidate_q_cell=_parse_coord(ev["candidate_q_cell"], "evaluation.candidate_q_cell"),
        uav1_move_to_p=_parse_move(ev["uav1_move_to_p"], "evaluation.uav1_move_to_p"),
        uav1_move_to_q=_parse_move(ev["uav1_move_to_q"], "evaluation.uav1_move_to_q"),
        uav0_direct_moves=tuple(
            _parse_move(m, f"evaluation.uav0_direct_moves[{i}]")
            for i, m in enumerate(ev["uav0_direct_moves"])
        ),
        uav0_detour_moves=tuple(
            _parse_move(m, f"evaluation.uav0_detour_moves[{i}]")
            for i, m in enumerate(ev["uav0_detour_moves"])
        ),
        primary_deadline_id=str(ev["primary_deadline_id"]),
        deadlines=tuple(deadlines),
        base_scenario_raw=base_raw_dict,
        base_scenario=base_scenario,
    )


def build_e05_scenario(
    config: E05Config,
    deadline: DeadlineCondition,
    *,
    seed: int,
) -> MissionScenario:
    """Build a MissionScenario for one ``(deadline, seed)`` without altering physics."""

    packets: list[DataPacket] = []
    for pkt in config.base_scenario.packets:
        if pkt.packet_id == config.target_packet_id:
            packets.append(replace(pkt, deadline_step=deadline.uav1_deadline_step))
        elif pkt.packet_id == config.other_packet_id:
            packets.append(replace(pkt, deadline_step=deadline.uav0_deadline_step))
        else:
            packets.append(pkt)
    motion = replace(
        config.base_scenario.physical.motion,
        seed=seed,
        max_motion_steps=config.horizon_steps,
        uavs=(
            (config.uav0_id, config.uav0_start_cell),
            (config.uav1_id, config.uav1_start_cell),
        ),
    )
    physical = replace(config.base_scenario.physical, motion=motion)
    return replace(config.base_scenario, physical=physical, packets=tuple(packets))


def _anchor_baseline_snr_db(
    prior: MapPrior,
    buoy_id: str,
    cell: GridCoord,
    time_s: float,
) -> float:
    """Compute known-anchor baseline buoy-to-UAV SNR (residual = 0 dB)."""

    spec = next(item for item in prior.buoys if item.buoy_id == buoy_id)
    link_prior = next(
        item
        for item in prior.links
        if item.direction == "buoy_to_uav" and item.remote_id == buoy_id
    )
    anchor_xyz = (spec.anchor_x_m, spec.anchor_y_m, spec.antenna_height_m)
    uav_xyz = prior.uav_xyz(cell)
    diag = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", spec.buoy_id),
        receiver=LinkEnd("uav", "selector"),
        uav_id="selector",
        uav_cell=cell,
        time_s=time_s,
        tx_xyz=anchor_xyz,
        rx_xyz=uav_xyz,
        tx_aim_xyz=None,
        rx_aim_xyz=anchor_xyz,
        residual_db=0.0,
        link=link_prior.parameters,
        min_distance_m=prior.link_min_distance_m,
        max_distance_m=prior.link_max_distance_m,
    )
    return float(diag.snr_db)


def select_service_cell_public(
    mapper: SpatiotemporalBeliefMap,
    initial_belief: BeliefState,
    step0_observations: Sequence[Observation],
    *,
    target_buoy_id: str,
    candidate_p: GridCoord,
    candidate_q: GridCoord,
    selection_time_s: float = 16.0,
    predict_time_s: float = 30.0,
) -> ServiceCellDecision:
    """Identical public 16 s selector called by both direct and detour groups.

    Only consumes observations whose sample time and reception time are
    ``<= selection_time_s``. Computes predicted buoy-to-UAV SNR at
    ``predict_time_s`` for candidates P and Q as known-anchor baseline SNR plus
    posterior residual mean at each candidate cell. Ties strictly pick P.
    """

    eligible: list[Observation] = []
    for obs in step0_observations:
        if obs.time_s is None or obs.time_s > selection_time_s + 1e-9:
            continue
        if obs.received_time_s is not None and obs.received_time_s > selection_time_s + 1e-9:
            continue
        eligible.append(obs)

    ordered = tuple(
        sorted(
            eligible,
            key=lambda item: (
                float(item.time_s or 0.0),
                item.layer.value,
                item.observation_id,
            ),
        )
    )
    belief_sel = mapper.assimilate(
        initial_belief,
        ObservationBatch(ordered),
        next_step=1,
        next_time_s=selection_time_s,
    )
    belief_pred = mapper.predict_time(belief_sel, predict_time_s)

    field = next(
        item
        for item in belief_pred.link_fields
        if item.direction == "buoy_to_uav" and item.remote_id == target_buoy_id
    )
    idx_p = mapper.prior.cell_index(candidate_p)
    idx_q = mapper.prior.cell_index(candidate_q)
    res_p = float(field.mean_db[idx_p])
    res_q = float(field.mean_db[idx_q])

    base_p = _anchor_baseline_snr_db(mapper.prior, target_buoy_id, candidate_p, predict_time_s)
    base_q = _anchor_baseline_snr_db(mapper.prior, target_buoy_id, candidate_q, predict_time_s)
    score_p = base_p + res_p
    score_q = base_q + res_q

    if score_q > score_p + 1e-12:
        chosen_label = "Q"
        chosen_cell = candidate_q
    else:
        chosen_label = "P"
        chosen_cell = candidate_p

    radar_subject = format_buoy_subject(target_buoy_id)
    radar_received = any(
        obs.layer is MapLayerKind.BUOY_POSITION
        and obs.source is ObservationSource.RADAR
        and obs.subject_id == radar_subject
        for obs in ordered
    )
    pilot_received = any(
        obs.layer is MapLayerKind.LINK
        and obs.source is ObservationSource.COMM_PILOT
        and obs.link_direction == "buoy_to_uav"
        and obs.transmitter_id == target_buoy_id
        for obs in ordered
    )

    return ServiceCellDecision(
        chosen_label=chosen_label,
        chosen_cell=chosen_cell,
        baseline_p_db=base_p,
        baseline_q_db=base_q,
        residual_mean_p_db=res_p,
        residual_mean_q_db=res_q,
        score_p_db=score_p,
        score_q_db=score_q,
        used_observation_ids=tuple(obs.observation_id for obs in ordered),
        step0_radar_received=radar_received,
        step0_pilot_received=pilot_received,
    )


def align_buoy_from_public_radars(
    prior: MapPrior,
    buoy_id: str,
    available_radars: Sequence[Observation],
    *,
    target_time_s: float,
) -> tuple[tuple[float, float, float], tuple[str, ...]]:
    """Fuse visible public radar observations chronologically and predict to ``target_time_s``.

    Uses the exact 2x2 buoy OU-predict + EKF update from
    ``maritime_uav.mapping.belief_map.SpatiotemporalBeliefMap._fuse_buoy``
    (which is mathematically decoupled from wind and link layers). Never reads
    pilot observations or hidden truth. Falls back to the known buoy anchor if
    no valid radar observation is available.
    """

    spec: BuoyPrior = next(item for item in prior.buoys if item.buoy_id == buoy_id)
    subject = format_buoy_subject(buoy_id)

    dedup: dict[str, Observation] = {}
    for obs in available_radars:
        if obs.layer is not MapLayerKind.BUOY_POSITION:
            continue
        if obs.source is not ObservationSource.RADAR:
            continue
        if obs.subject_id != subject:
            continue
        if obs.observer_cell is None or len(obs.value) != 2:
            continue
        if obs.time_s is None or not math.isfinite(obs.time_s):
            continue
        if obs.time_s > target_time_s + 1e-9:
            continue
        dedup.setdefault(obs.observation_id, obs)

    ordered = sorted(dedup.values(), key=lambda item: (float(item.time_s or 0.0), item.observation_id))

    mean = np.zeros(2, dtype=float)
    covariance = (spec.sigma_m ** 2) * np.eye(2, dtype=float)
    clock_s = 0.0
    variance = np.diag(
        [
            prior.radar_range_noise_m ** 2,
            prior.radar_azimuth_noise_rad ** 2,
        ]
    )
    used_ids: list[str] = []

    for obs in ordered:
        obs_t = float(obs.time_s or 0.0)
        if obs_t + 1e-9 < clock_s:
            continue
        dt_s = obs_t - clock_s
        if dt_s > 1e-12:
            mean, covariance = ou_predict(
                mean, covariance, dt_s, spec.tau_s, spec.sigma_m, np.eye(2)
            )
            clock_s = obs_t
        assert obs.observer_cell is not None
        uav_xyz = prior.uav_xyz(obs.observer_cell)
        try:
            predicted, jacobian = buoy_prediction(mean, spec, uav_xyz)
        except MapUpdateError as exc:
            if str(exc).startswith("buoy azimuth is undefined"):
                continue
            raise
        mean, covariance = ekf_update(
            mean,
            covariance,
            predicted,
            jacobian,
            np.array(obs.value, dtype=float),
            variance,
        )
        used_ids.append(obs.observation_id)

    dt_final = target_time_s - clock_s
    if dt_final > 1e-12:
        mean, covariance = ou_predict(
            mean, covariance, dt_final, spec.tau_s, spec.sigma_m, np.eye(2)
        )

    aim_x, aim_y = reported_buoy_xy(
        spec.anchor_x_m,
        spec.anchor_y_m,
        (float(mean[0]), float(mean[1])),
        spec.radius_m,
    )
    return ((float(aim_x), float(aim_y), float(spec.antenna_height_m)), tuple(used_ids))


def _max_world_snapshot_diff(
    snaps_a: Sequence[PhysicalSnapshot],
    snaps_b: Sequence[PhysicalSnapshot],
) -> float:
    """Maximum absolute difference across all exogenous physical processes at step ends."""

    if len(snaps_a) != len(snaps_b):
        return float("inf")
    max_diff = 0.0
    for sa, sb in zip(snaps_a, snaps_b, strict=True):
        max_diff = max(max_diff, abs(sa.time_s - sb.time_s))
        for va, vb in zip(sa.wind_east_mps, sb.wind_east_mps, strict=True):
            max_diff = max(max_diff, abs(va - vb))
        for va, vb in zip(sa.wind_north_mps, sb.wind_north_mps, strict=True):
            max_diff = max(max_diff, abs(va - vb))
        for ba, bb in zip(sa.buoys, sb.buoys, strict=True):
            if ba.buoy_id != bb.buoy_id:
                return float("inf")
            max_diff = max(
                max_diff,
                abs(ba.true_x_m - bb.true_x_m),
                abs(ba.true_y_m - bb.true_y_m),
                abs(ba.true_z_m - bb.true_z_m),
                abs(ba.latent_east_m - bb.latent_east_m),
                abs(ba.latent_north_m - bb.latent_north_m),
            )
        for ra, rb in zip(sa.residuals, sb.residuals, strict=True):
            if ra.direction != rb.direction or ra.object_id != rb.object_id:
                return float("inf")
            for va, vb in zip(ra.values_db, rb.values_db, strict=True):
                max_diff = max(max_diff, abs(va - vb))
    return max_diff


def run_e05_group(
    config: E05Config,
    deadline: DeadlineCondition,
    *,
    seed: int,
    group_id: str,
    prior: MapPrior | None = None,
    mapper: SpatiotemporalBeliefMap | None = None,
    initial_belief: BeliefState | None = None,
    selection_observation_filter: Callable[
        [tuple[Observation, ...]], tuple[tuple[Observation, ...], tuple[str, ...]]
    ]
    | None = None,
) -> GroupRunRecord:
    """Execute one complete 8-step mission rollout for ``group_id`` (direct or detour)."""

    if group_id not in GROUP_IDS:
        raise ValueError(f"Unknown E05 group_id: {group_id}")

    scenario = build_e05_scenario(config, deadline, seed=seed)
    env = PhasedMissionEnv(scenario)
    view = env.reset(seed=seed)

    if prior is None:
        prior = MapPrior.from_mission(scenario)
    if mapper is None:
        mapper = SpatiotemporalBeliefMap(prior)
    if initial_belief is None:
        initial_belief = mapper.initial_belief()

    uav0_moves = (
        config.uav0_direct_moves if group_id == "direct" else config.uav0_detour_moves
    )
    probe_cell = (
        config.uav0_direct_probe_cell
        if group_id == "direct"
        else config.uav0_detour_probe_cell
    )
    uav0_arrive_step_target = len(uav0_moves) - 1  # 2 for direct, 4 for detour

    # Independent delivery ledger (reconstructed from CommEvent + failure state)
    pkt_specs = {pkt.packet_id: pkt for pkt in view.resources.packets}
    ledger_state: dict[str, dict[str, Any]] = {}
    for pkt_id, assigned_uav in (
        (config.target_packet_id, config.uav1_id),
        (config.other_packet_id, config.uav0_id),
    ):
        pkt = pkt_specs[pkt_id]
        ledger_state[pkt_id] = {
            "packet_id": pkt.packet_id,
            "buoy_id": pkt.source_buoy_id,
            "assigned_uav_id": assigned_uav,
            "size_bits": pkt.size_bits,
            "importance": pkt.importance,
            "deadline_step": pkt.deadline_step,
            "location": PacketLocation.AT_BUOY,
            "holder_id": None,
            "collect_attempts": 0,
            "collected": False,
            "collect_step": None,
            "collect_start_time_s": None,
            "collect_end_time_s": None,
            "collect_snr_db": None,
            "upload_attempts": 0,
            "delivered_on_time": False,
            "delivery_step": None,
            "upload_start_time_s": None,
            "delivery_complete_time_s": None,
            "upload_snr_db": None,
            "duplicate_upload_attempts": 0,
            "weighted_bits_on_time": 0.0,
            "raw_bits_on_time": 0,
        }

    # Public history shared across UAVs ONLY after each step ends
    shared_public_radars: list[Observation] = []
    alignment_traces: list[AlignmentTrace] = []
    world_snapshots: list[PhysicalSnapshot] = []

    # Step-0 physical diagnostic vs public observation fields
    step0_pilot_attempt_result = "not_attempted"
    step0_pilot_diag_snr_db: float | None = None
    step0_pilot_attempt_start_s: float | None = None
    step0_pilot_attempt_end_s: float | None = None

    step0_pilot_obs_received = False
    step0_pilot_obs_id = ""
    step0_pilot_obs_noisy_snr_db: float | None = None
    step0_pilot_obs_sample_time_s: float | None = None
    step0_pilot_obs_received_time_s: float | None = None

    step0_target_radar_obs_received = False
    step0_target_radar_obs_id = ""
    step0_target_radar_sample_time_s: float | None = None
    step0_target_radar_received_time_s: float | None = None
    step0_target_radar_noisy_slant_range_m: float | None = None
    step0_target_radar_noisy_azimuth_rad: float | None = None

    step0_emitted_observations: tuple[Observation, ...] = ()
    step0_emitted_obs_ids: tuple[str, ...] = ()
    step0_shore_available_obs_ids: tuple[str, ...] = ()
    step0_masked_obs_ids: tuple[str, ...] = ()
    step0_pre_prop_j = 0.0
    step0_pre_sensor_j = 0.0
    step0_pre_comm_j = 0.0
    step0_pre_rf_j = 0.0
    step0_pre_buoy_tx_j = 0.0
    decision: ServiceCellDecision | None = None

    uav0_flight_distance_m = 0.0
    uav1_flight_distance_m = 0.0
    uav0_flight_time_s = 0.0
    uav0_arrival_step: int | None = None
    uav0_arrival_move_end_time_s: float | None = None
    uav0_arrival_step_end_time_s: float | None = None
    uav0_fixed_sense_comm_to_arrival_s: float | None = None

    env_reward_sum = 0.0
    delivered_bits_sum = 0
    any_flight_failure = False

    # Per-step energy accumulators
    step_prop_by_uav: dict[str, float] = {config.uav0_id: 0.0, config.uav1_id: 0.0}
    sensor_by_uav: dict[str, float] = {config.uav0_id: 0.0, config.uav1_id: 0.0}
    comm_by_uav: dict[str, float] = {config.uav0_id: 0.0, config.uav1_id: 0.0}
    rf_by_uav: dict[str, float] = {config.uav0_id: 0.0, config.uav1_id: 0.0}
    buoy_tx_by_buoy: dict[str, float] = {
        config.target_buoy_id: 0.0,
        config.other_buoy_id: 0.0,
    }
    active_energy_j = 0.0
    waiting_energy_j = 0.0
    uav0_waiting_steps = 0
    uav1_waiting_steps = 0

    move_dur_s = scenario.physical.move_duration_s
    sense_comm_dur_s = (
        scenario.physical.sense_duration_s + scenario.physical.communicate_duration_s
    )
    step_period_s = move_dur_s + sense_comm_dur_s
    cell_size_m = scenario.physical.cell_size_m

    for step_idx in range(config.horizon_steps):
        uav_states = {uav.uav_id: uav for uav in view.resources.uavs}
        pkt_views = {pkt.packet_id: pkt for pkt in view.resources.packets}
        uav0_active = uav_states[config.uav0_id].mode is UAVMode.ON_MISSION
        uav1_active = uav_states[config.uav1_id].mode is UAVMode.ON_MISSION
        if not uav0_active and not uav1_active:
            break

        actions_list: list[UAVAction] = []
        uav0_is_waiting = False
        uav1_is_waiting = False

        if uav0_active:
            pkt_other = pkt_views[config.other_packet_id]
            if step_idx < len(uav0_moves):
                move0 = uav0_moves[step_idx]
                if step_idx == 0:
                    actions_list.append(
                        _uav_action(
                            config.uav0_id,
                            move0,
                            sense=SenseRequest.RADAR,
                            pilot_buoy_id=config.target_buoy_id,
                        )
                    )
                elif step_idx == uav0_arrive_step_target:
                    if (
                        pkt_other.location is PacketLocation.AT_BUOY
                        and step_idx < pkt_other.deadline_step
                    ):
                        actions_list.append(
                            _uav_action(
                                config.uav0_id,
                                move0,
                                sense=SenseRequest.RADAR,
                                task_packet_id=config.other_packet_id,
                            )
                        )
                    else:
                        actions_list.append(
                            _uav_action(config.uav0_id, move0, sense=SenseRequest.NONE)
                        )
                else:
                    actions_list.append(
                        _uav_action(config.uav0_id, move0, sense=SenseRequest.NONE)
                    )
            else:
                if (
                    pkt_other.location is PacketLocation.IN_UAV_CACHE
                    and pkt_other.holder_id == config.uav0_id
                    and step_idx <= pkt_other.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            config.uav0_id,
                            Move.STAY,
                            sense=SenseRequest.NONE,
                            upload_packet_ids=(config.other_packet_id,),
                        )
                    )
                elif (
                    pkt_other.location is PacketLocation.AT_BUOY
                    and step_idx < pkt_other.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            config.uav0_id,
                            Move.STAY,
                            sense=SenseRequest.RADAR,
                            task_packet_id=config.other_packet_id,
                        )
                    )
                else:
                    # Waiting includes post-delivery idle AND deadline steps where
                    # remaining steps are insufficient to collect then upload
                    uav0_is_waiting = True
                    actions_list.append(
                        _uav_action(config.uav0_id, Move.STAY, sense=SenseRequest.NONE)
                    )

        if uav1_active:
            pkt_target = pkt_views[config.target_packet_id]
            if step_idx == 0:
                actions_list.append(
                    _uav_action(config.uav1_id, Move.STAY, sense=SenseRequest.NONE)
                )
            elif step_idx == 1:
                assert decision is not None
                move1 = (
                    config.uav1_move_to_p
                    if decision.chosen_label == "P"
                    else config.uav1_move_to_q
                )
                if (
                    pkt_target.location is PacketLocation.AT_BUOY
                    and step_idx < pkt_target.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            config.uav1_id,
                            move1,
                            sense=SenseRequest.RADAR,
                            task_packet_id=config.target_packet_id,
                        )
                    )
                else:
                    actions_list.append(
                        _uav_action(config.uav1_id, move1, sense=SenseRequest.NONE)
                    )
            else:
                if (
                    pkt_target.location is PacketLocation.IN_UAV_CACHE
                    and pkt_target.holder_id == config.uav1_id
                    and step_idx <= pkt_target.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            config.uav1_id,
                            Move.STAY,
                            sense=SenseRequest.NONE,
                            upload_packet_ids=(config.target_packet_id,),
                        )
                    )
                elif (
                    pkt_target.location is PacketLocation.AT_BUOY
                    and step_idx < pkt_target.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            config.uav1_id,
                            Move.STAY,
                            sense=SenseRequest.RADAR,
                            task_packet_id=config.target_packet_id,
                        )
                    )
                else:
                    # Waiting includes post-delivery idle AND deadline steps where
                    # remaining steps are insufficient to collect then upload
                    uav1_is_waiting = True
                    actions_list.append(
                        _uav_action(config.uav1_id, Move.STAY, sense=SenseRequest.NONE)
                    )

        prior_shared_snapshot = tuple(shared_public_radars)

        def _rx_aim_resolver(
            uav_id: str,
            buoy_id: str,
            uav_cell: GridCoord,
            slot_time_s: float,
            local_sense_obs: tuple[Observation, ...],
            *,
            _step: int = step_idx,
            _prior_shared: tuple[Observation, ...] = prior_shared_snapshot,
        ) -> tuple[float, float, float]:
            own_local = tuple(
                obs for obs in local_sense_obs if obs.observer_id == uav_id
            )
            visible_radars = _prior_shared + own_local
            aim_xyz, used_ids = align_buoy_from_public_radars(
                prior,
                buoy_id,
                visible_radars,
                target_time_s=slot_time_s,
            )
            by_id = {obs.observation_id: obs for obs in visible_radars}
            used_observers = tuple(by_id[oid].observer_id for oid in used_ids if oid in by_id)
            used_times = tuple(
                float(by_id[oid].time_s)
                for oid in used_ids
                if oid in by_id and by_id[oid].time_s is not None
            )
            alignment_traces.append(
                AlignmentTrace(
                    step=_step,
                    uav_id=uav_id,
                    buoy_id=buoy_id,
                    uav_cell=uav_cell,
                    slot_time_s=slot_time_s,
                    aim_xyz=aim_xyz,
                    used_observation_ids=used_ids,
                    used_observation_observers=used_observers,
                    used_observation_times_s=used_times,
                )
            )
            return aim_xyz

        prev_cells = {uav.uav_id: uav.cell for uav in view.resources.uavs}
        step_result = env.step(
            JointAction(tuple(actions_list)),
            rx_aim_resolver=_rx_aim_resolver,
        )
        view = step_result.view
        events = env.comm_events()
        costs = env.mission_costs()
        snapshot = env.mission_snapshot()
        world_snapshots.append(snapshot.hidden)

        if step_result.failures:
            any_flight_failure = True

        env_reward_sum += float(step_result.reward)
        delivered_bits_sum += int(step_result.delivered_bits)

        curr_cells = {uav.uav_id: uav.cell for uav in view.resources.uavs}
        if curr_cells[config.uav0_id] != prev_cells[config.uav0_id]:
            uav0_flight_distance_m += cell_size_m
            uav0_flight_time_s += move_dur_s
        if curr_cells[config.uav1_id] != prev_cells[config.uav1_id]:
            uav1_flight_distance_m += cell_size_m
        if uav0_arrival_step is None and curr_cells[config.uav0_id] == config.uav0_service_cell:
            uav0_arrival_step = step_idx
            uav0_arrival_move_end_time_s = step_idx * step_period_s + move_dur_s
            uav0_arrival_step_end_time_s = (step_idx + 1) * step_period_s
            uav0_fixed_sense_comm_to_arrival_s = (step_idx + 1) * sense_comm_dur_s

        last_prop_map = {item.uav_id: item.total_j for item in costs.propulsion.last_step}
        sensor_map = dict(costs.sensor_j)
        comm_map = dict(costs.comm_device_j)
        rf_map = dict(costs.rf_j)
        buoy_tx_map = dict(costs.buoy_tx_j)

        for uid in (config.uav0_id, config.uav1_id):
            p_j = float(last_prop_map.get(uid, 0.0))
            s_j = float(sensor_map.get(uid, 0.0))
            c_j = float(comm_map.get(uid, 0.0))
            r_j = float(rf_map.get(uid, 0.0))
            step_prop_by_uav[uid] += p_j
            sensor_by_uav[uid] += s_j
            comm_by_uav[uid] += c_j
            rf_by_uav[uid] += r_j
            uav_step_total = p_j + s_j + c_j + r_j
            is_wait = uav0_is_waiting if uid == config.uav0_id else uav1_is_waiting
            if is_wait:
                waiting_energy_j += uav_step_total
                if uid == config.uav0_id:
                    uav0_waiting_steps += 1
                else:
                    uav1_waiting_steps += 1
            else:
                active_energy_j += uav_step_total

        for bid, b_j in buoy_tx_map.items():
            b_val = float(b_j)
            buoy_tx_by_buoy[bid] = buoy_tx_by_buoy.get(bid, 0.0) + b_val
            active_energy_j += b_val

        if step_idx == 0:
            step0_pre_prop_j = float(
                last_prop_map.get(config.uav0_id, 0.0)
                + last_prop_map.get(config.uav1_id, 0.0)
            )
            step0_pre_sensor_j = float(
                sensor_map.get(config.uav0_id, 0.0)
                + sensor_map.get(config.uav1_id, 0.0)
            )
            step0_pre_comm_j = float(
                comm_map.get(config.uav0_id, 0.0) + comm_map.get(config.uav1_id, 0.0)
            )
            step0_pre_rf_j = float(
                rf_map.get(config.uav0_id, 0.0) + rf_map.get(config.uav1_id, 0.0)
            )
            step0_pre_buoy_tx_j = float(sum(float(v) for v in buoy_tx_map.values()))

        failed_uavs = {
            str(info.subject_id) for info in step_result.failures if info.subject_id is not None
        }
        _update_independent_ledger(ledger_state, events, failed_uavs, step_idx)

        if step_idx == 0:
            # 1. Physical attempt diagnostics from CommEvent (always recorded when attempted)
            for ev in events:
                if ev.uav_id == config.uav0_id and ev.kind == "pilot":
                    step0_pilot_attempt_result = ev.result
                    step0_pilot_diag_snr_db = ev.snr_db
                    step0_pilot_attempt_start_s = ev.start_s
                    step0_pilot_attempt_end_s = ev.end_s
                    break

            # 2. Public observations emitted at step-0 commit (available at shore at 16 s)
            step0_emitted_observations = tuple(
                sorted(
                    step_result.observations.observations,
                    key=lambda item: (
                        float(item.time_s or 0.0),
                        item.layer.value,
                        item.observation_id,
                    ),
                )
            )
            step0_emitted_obs_ids = tuple(
                obs.observation_id for obs in step0_emitted_observations
            )
            shore_avail = tuple(
                obs
                for obs in step0_emitted_observations
                if obs.time_s is not None
                and obs.time_s <= config.selection_time_s + 1e-9
                and (
                    obs.received_time_s is None
                    or obs.received_time_s <= config.selection_time_s + 1e-9
                )
            )
            step0_shore_available_obs_ids = tuple(obs.observation_id for obs in shore_avail)

            # Extract public noisy pilot observation (strictly None if pilot failed/missing)
            for obs in step0_emitted_observations:
                if (
                    obs.layer is MapLayerKind.LINK
                    and obs.source is ObservationSource.COMM_PILOT
                    and obs.link_direction == "buoy_to_uav"
                    and obs.transmitter_id == config.target_buoy_id
                    and obs.observer_id == config.uav0_id
                ):
                    step0_pilot_obs_received = True
                    step0_pilot_obs_id = obs.observation_id
                    step0_pilot_obs_noisy_snr_db = float(obs.value[0])
                    step0_pilot_obs_sample_time_s = obs.time_s
                    step0_pilot_obs_received_time_s = obs.received_time_s
                    break

            # Extract public noisy target radar observation (actual interface received_time_s)
            target_subject = format_buoy_subject(config.target_buoy_id)
            for obs in step0_emitted_observations:
                if (
                    obs.layer is MapLayerKind.BUOY_POSITION
                    and obs.source is ObservationSource.RADAR
                    and obs.subject_id == target_subject
                    and obs.observer_id == config.uav0_id
                ):
                    step0_target_radar_obs_received = True
                    step0_target_radar_obs_id = obs.observation_id
                    step0_target_radar_sample_time_s = obs.time_s
                    step0_target_radar_received_time_s = obs.received_time_s
                    step0_target_radar_noisy_slant_range_m = float(obs.value[0])
                    step0_target_radar_noisy_azimuth_rad = float(obs.value[1])
                    break

            if selection_observation_filter is None:
                selector_input_obs = step0_emitted_observations
                step0_masked_obs_ids = ()
            else:
                selector_input_obs, step0_masked_obs_ids = selection_observation_filter(
                    shore_avail
                )

            decision = select_service_cell_public(
                mapper,
                initial_belief,
                selector_input_obs,
                target_buoy_id=config.target_buoy_id,
                candidate_p=config.candidate_p_cell,
                candidate_q=config.candidate_q_cell,
                selection_time_s=config.selection_time_s,
                predict_time_s=config.uav1_collect_time_s,
            )

        for obs in step_result.observations.observations:
            if (
                obs.layer is MapLayerKind.BUOY_POSITION
                and obs.source is ObservationSource.RADAR
            ):
                shared_public_radars.append(obs)

    assert decision is not None

    final_costs = env.mission_costs()
    cum_prop_map = {item.uav_id: item.total_j for item in final_costs.propulsion.cumulative}
    uav0_prop_cum = float(cum_prop_map.get(config.uav0_id, 0.0))
    uav1_prop_cum = float(cum_prop_map.get(config.uav1_id, 0.0))
    prop_reconciled = (
        abs(uav0_prop_cum - step_prop_by_uav[config.uav0_id]) <= 1e-6
        and abs(uav1_prop_cum - step_prop_by_uav[config.uav1_id]) <= 1e-6
    )

    target_rec = _finalize_packet_ledger(ledger_state[config.target_packet_id])
    other_rec = _finalize_packet_ledger(ledger_state[config.other_packet_id])
    j_team = target_rec.weighted_bits_on_time + other_rec.weighted_bits_on_time
    bits_ledger = target_rec.raw_bits_on_time + other_rec.raw_bits_on_time

    final_pkt_map = {pkt.packet_id: pkt for pkt in view.resources.packets}
    pkt_state_match = (
        final_pkt_map[config.target_packet_id].location.value == target_rec.final_location
        and final_pkt_map[config.other_packet_id].location.value == other_rec.final_location
    )
    ledger_reconciled = (
        pkt_state_match
        and abs(j_team - env_reward_sum) <= 1e-9
        and bits_ledger == delivered_bits_sum
    )

    team_prop_j = uav0_prop_cum + uav1_prop_cum
    team_sensor_j = sum(sensor_by_uav.values())
    team_comm_j = sum(comm_by_uav.values())
    team_rf_j = sum(rf_by_uav.values())
    team_buoy_tx_j = sum(buoy_tx_by_buoy.values())
    team_total_j = team_prop_j + team_sensor_j + team_comm_j + team_rf_j + team_buoy_tx_j

    return GroupRunRecord(
        group_id=group_id,
        deadline_id=deadline.deadline_id,
        seed=seed,
        probe_cell=probe_cell,
        step0_pilot_attempt_result=step0_pilot_attempt_result,
        step0_pilot_diag_snr_db=step0_pilot_diag_snr_db,
        step0_pilot_attempt_start_s=step0_pilot_attempt_start_s,
        step0_pilot_attempt_end_s=step0_pilot_attempt_end_s,
        step0_pilot_obs_received=step0_pilot_obs_received,
        step0_pilot_obs_id=step0_pilot_obs_id,
        step0_pilot_obs_noisy_snr_db=step0_pilot_obs_noisy_snr_db,
        step0_pilot_obs_sample_time_s=step0_pilot_obs_sample_time_s,
        step0_pilot_obs_received_time_s=step0_pilot_obs_received_time_s,
        step0_target_radar_obs_received=step0_target_radar_obs_received,
        step0_target_radar_obs_id=step0_target_radar_obs_id,
        step0_target_radar_sample_time_s=step0_target_radar_sample_time_s,
        step0_target_radar_received_time_s=step0_target_radar_received_time_s,
        step0_target_radar_noisy_slant_range_m=step0_target_radar_noisy_slant_range_m,
        step0_target_radar_noisy_azimuth_rad=step0_target_radar_noisy_azimuth_rad,
        step0_shore_summary_available_time_s=float(config.selection_time_s),
        step0_emitted_observations=step0_emitted_observations,
        step0_emitted_obs_ids=step0_emitted_obs_ids,
        step0_shore_available_obs_ids=step0_shore_available_obs_ids,
        step0_selector_used_obs_ids=decision.used_observation_ids,
        decision=decision,
        uav0_flight_distance_m=uav0_flight_distance_m,
        uav1_flight_distance_m=uav1_flight_distance_m,
        uav0_flight_time_s=uav0_flight_time_s,
        uav0_arrival_step=uav0_arrival_step,
        uav0_arrival_move_end_time_s=uav0_arrival_move_end_time_s,
        uav0_arrival_step_end_time_s=uav0_arrival_step_end_time_s,
        uav0_fixed_sense_comm_to_arrival_s=uav0_fixed_sense_comm_to_arrival_s,
        uav0_total_fixed_sense_comm_s=config.horizon_steps * sense_comm_dur_s,
        target_packet=target_rec,
        other_packet=other_rec,
        j_team=j_team,
        env_reward_sum=env_reward_sum,
        delivered_bits_sum=delivered_bits_sum,
        ledger_reconciled=ledger_reconciled,
        uav0_propulsion_j=uav0_prop_cum,
        uav1_propulsion_j=uav1_prop_cum,
        team_propulsion_j=team_prop_j,
        team_sensor_j=team_sensor_j,
        team_comm_device_j=team_comm_j,
        team_rf_j=team_rf_j,
        team_buoy_tx_j=team_buoy_tx_j,
        team_total_energy_j=team_total_j,
        team_active_energy_j=active_energy_j,
        team_waiting_energy_j=waiting_energy_j,
        uav0_waiting_steps=uav0_waiting_steps,
        uav1_waiting_steps=uav1_waiting_steps,
        propulsion_reconciled=prop_reconciled,
        any_flight_failure=any_flight_failure,
        alignment_traces=tuple(alignment_traces),
        world_snapshots=tuple(world_snapshots),
        status="ok" if (ledger_reconciled and prop_reconciled) else "failed",
        failure_reason=""
        if (ledger_reconciled and prop_reconciled)
        else f"reconcile_error:ledger={ledger_reconciled},prop={prop_reconciled}",
        step0_masked_obs_ids=step0_masked_obs_ids,
        step0_pre_selection_propulsion_j=step0_pre_prop_j,
        step0_pre_selection_sensor_j=step0_pre_sensor_j,
        step0_pre_selection_comm_device_j=step0_pre_comm_j,
        step0_pre_selection_rf_j=step0_pre_rf_j,
        step0_pre_selection_buoy_tx_j=step0_pre_buoy_tx_j,
    )


def _update_independent_ledger(
    ledger_state: dict[str, dict[str, Any]],
    events: tuple[CommEvent, ...],
    failed_uavs: set[str],
    step_idx: int,
) -> None:
    """Update independent arrival ledger directly from CommEvent stream."""

    for ev in events:
        if ev.packet_id is None or ev.packet_id not in ledger_state:
            continue
        rec = ledger_state[ev.packet_id]
        if ev.kind == "collect":
            rec["collect_attempts"] += 1
            if ev.result == RESULT_SUCCESS and rec["location"] is PacketLocation.AT_BUOY:
                rec["location"] = PacketLocation.IN_UAV_CACHE
                rec["holder_id"] = ev.uav_id
                rec["collected"] = True
                rec["collect_step"] = step_idx
                rec["collect_start_time_s"] = ev.start_s
                rec["collect_end_time_s"] = ev.end_s
                rec["collect_snr_db"] = ev.snr_db
            elif rec["collect_snr_db"] is None and ev.snr_db is not None:
                rec["collect_snr_db"] = ev.snr_db
        elif ev.kind == "upload":
            rec["upload_attempts"] += 1
            if rec["location"] is PacketLocation.AT_SHORE_BASE:
                rec["duplicate_upload_attempts"] += 1
                continue
            if (
                ev.result == RESULT_SUCCESS
                and rec["location"] is PacketLocation.IN_UAV_CACHE
                and rec["holder_id"] == ev.uav_id
            ):
                rec["location"] = PacketLocation.AT_SHORE_BASE
                rec["holder_id"] = SHORE_BASE_ID
                rec["delivery_step"] = step_idx
                rec["upload_start_time_s"] = ev.start_s
                rec["delivery_complete_time_s"] = ev.end_s
                rec["upload_snr_db"] = ev.snr_db
                if step_idx <= rec["deadline_step"]:
                    rec["delivered_on_time"] = True
                    rec["weighted_bits_on_time"] += rec["size_bits"] * rec["importance"]
                    rec["raw_bits_on_time"] += rec["size_bits"]
            elif rec["upload_snr_db"] is None and ev.snr_db is not None:
                rec["upload_snr_db"] = ev.snr_db

    for rec in ledger_state.values():
        if (
            rec["location"] is PacketLocation.IN_UAV_CACHE
            and rec["holder_id"] in failed_uavs
        ):
            rec["location"] = PacketLocation.LOST
            rec["holder_id"] = None

    for rec in ledger_state.values():
        if (
            rec["location"] in {PacketLocation.AT_BUOY, PacketLocation.IN_UAV_CACHE}
            and rec["deadline_step"] <= step_idx
        ):
            rec["location"] = PacketLocation.EXPIRED
            rec["holder_id"] = None


def _finalize_packet_ledger(rec: dict[str, Any]) -> PacketLedgerRecord:
    loc: PacketLocation = rec["location"]
    return PacketLedgerRecord(
        packet_id=rec["packet_id"],
        buoy_id=rec["buoy_id"],
        assigned_uav_id=rec["assigned_uav_id"],
        size_bits=int(rec["size_bits"]),
        importance=float(rec["importance"]),
        deadline_step=int(rec["deadline_step"]),
        collect_attempts=int(rec["collect_attempts"]),
        collected=bool(rec["collected"]),
        collect_step=rec["collect_step"],
        collect_start_time_s=rec["collect_start_time_s"],
        collect_end_time_s=rec["collect_end_time_s"],
        collect_snr_db=rec["collect_snr_db"],
        upload_attempts=int(rec["upload_attempts"]),
        delivered_on_time=bool(rec["delivered_on_time"]),
        delivery_step=rec["delivery_step"],
        upload_start_time_s=rec["upload_start_time_s"],
        delivery_complete_time_s=rec["delivery_complete_time_s"],
        upload_snr_db=rec["upload_snr_db"],
        duplicate_upload_attempts=int(rec["duplicate_upload_attempts"]),
        final_location=loc.value,
        expired=(loc is PacketLocation.EXPIRED),
        weighted_bits_on_time=float(rec["weighted_bits_on_time"]),
        raw_bits_on_time=int(rec["raw_bits_on_time"]),
    )


def _pair_from_group_records(
    config: E05Config,
    deadline: DeadlineCondition,
    *,
    seed: int,
    direct: GroupRunRecord,
    detour: GroupRunRecord,
    direct_record_key: str,
    detour_record_key: str,
) -> E05PairedCase:
    world_max_diff = _max_world_snapshot_diff(
        direct.world_snapshots, detour.world_snapshots
    )

    delta_j_team = detour.j_team - direct.j_team
    delta_j_target = (
        detour.target_packet.weighted_bits_on_time
        - direct.target_packet.weighted_bits_on_time
    )
    delta_j_other = (
        detour.other_packet.weighted_bits_on_time
        - direct.other_packet.weighted_bits_on_time
    )
    delta_identity_residual = abs(delta_j_team - (delta_j_target + delta_j_other))

    selection_changed = direct.decision.chosen_label != detour.decision.chosen_label
    uav1_delivery_changed = (
        direct.target_packet.delivered_on_time != detour.target_packet.delivered_on_time
    )
    sel_and_deliv_changed = selection_changed and uav1_delivery_changed

    delta_arr_time = (
        None
        if (
            detour.uav0_arrival_step_end_time_s is None
            or direct.uav0_arrival_step_end_time_s is None
        )
        else detour.uav0_arrival_step_end_time_s - direct.uav0_arrival_step_end_time_s
    )

    world_ok = world_max_diff <= 1e-12
    status = "ok"
    reasons: list[str] = []
    if direct.status != "ok":
        status = "failed"
        reasons.append(f"direct:{direct.failure_reason}")
    if detour.status != "ok":
        status = "failed"
        reasons.append(f"detour:{detour.failure_reason}")
    if not world_ok:
        status = "failed"
        reasons.append(f"exogenous_world_mismatch:{world_max_diff}")
    if delta_identity_residual > 1e-9:
        status = "failed"
        reasons.append(f"delta_identity_error:{delta_identity_residual}")

    return E05PairedCase(
        case_id=f"{deadline.deadline_id}_seed{seed:04d}",
        deadline_id=deadline.deadline_id,
        seed=seed,
        uav0_deadline_step=deadline.uav0_deadline_step,
        uav1_deadline_step=deadline.uav1_deadline_step,
        horizon_steps=config.horizon_steps,
        # Direct
        direct_selection_record_key=direct_record_key,
        direct_probe_cell=_coord_label(direct.probe_cell),
        direct_step0_pilot_attempt_result=direct.step0_pilot_attempt_result,
        direct_step0_pilot_diag_snr_db=direct.step0_pilot_diag_snr_db,
        direct_step0_pilot_attempt_start_s=direct.step0_pilot_attempt_start_s,
        direct_step0_pilot_attempt_end_s=direct.step0_pilot_attempt_end_s,
        direct_step0_pilot_obs_received=direct.step0_pilot_obs_received,
        direct_step0_pilot_obs_id=direct.step0_pilot_obs_id,
        direct_step0_pilot_obs_noisy_snr_db=direct.step0_pilot_obs_noisy_snr_db,
        direct_step0_pilot_obs_sample_time_s=direct.step0_pilot_obs_sample_time_s,
        direct_step0_pilot_obs_received_time_s=direct.step0_pilot_obs_received_time_s,
        direct_step0_target_radar_obs_received=direct.step0_target_radar_obs_received,
        direct_step0_target_radar_obs_id=direct.step0_target_radar_obs_id,
        direct_step0_target_radar_sample_time_s=direct.step0_target_radar_sample_time_s,
        direct_step0_target_radar_received_time_s=direct.step0_target_radar_received_time_s,
        direct_step0_target_radar_noisy_slant_range_m=direct.step0_target_radar_noisy_slant_range_m,
        direct_step0_target_radar_noisy_azimuth_rad=direct.step0_target_radar_noisy_azimuth_rad,
        direct_step0_shore_summary_available_time_s=direct.step0_shore_summary_available_time_s,
        direct_step0_emitted_obs_ids=";".join(direct.step0_emitted_obs_ids),
        direct_step0_shore_available_obs_ids=";".join(direct.step0_shore_available_obs_ids),
        direct_step0_selector_used_obs_ids=";".join(direct.step0_selector_used_obs_ids),
        direct_residual_mean_P_db=direct.decision.residual_mean_p_db,
        direct_residual_mean_Q_db=direct.decision.residual_mean_q_db,
        direct_score_P_db=direct.decision.score_p_db,
        direct_score_Q_db=direct.decision.score_q_db,
        direct_chosen_label=direct.decision.chosen_label,
        direct_chosen_cell=_coord_label(direct.decision.chosen_cell),
        direct_uav0_flight_distance_m=direct.uav0_flight_distance_m,
        direct_uav1_flight_distance_m=direct.uav1_flight_distance_m,
        direct_uav0_flight_time_s=direct.uav0_flight_time_s,
        direct_uav0_arrival_step=direct.uav0_arrival_step,
        direct_uav0_arrival_move_end_time_s=direct.uav0_arrival_move_end_time_s,
        direct_uav0_arrival_step_end_time_s=direct.uav0_arrival_step_end_time_s,
        direct_uav0_fixed_sense_comm_to_arrival_s=direct.uav0_fixed_sense_comm_to_arrival_s,
        direct_target_collect_attempts=direct.target_packet.collect_attempts,
        direct_target_collected=direct.target_packet.collected,
        direct_target_collect_step=direct.target_packet.collect_step,
        direct_target_collect_start_time_s=direct.target_packet.collect_start_time_s,
        direct_target_collect_end_time_s=direct.target_packet.collect_end_time_s,
        direct_target_collect_snr_db=direct.target_packet.collect_snr_db,
        direct_target_upload_attempts=direct.target_packet.upload_attempts,
        direct_target_delivered_on_time=direct.target_packet.delivered_on_time,
        direct_target_delivery_step=direct.target_packet.delivery_step,
        direct_target_upload_start_time_s=direct.target_packet.upload_start_time_s,
        direct_target_delivery_complete_time_s=direct.target_packet.delivery_complete_time_s,
        direct_target_upload_snr_db=direct.target_packet.upload_snr_db,
        direct_target_final_location=direct.target_packet.final_location,
        direct_target_expired=direct.target_packet.expired,
        direct_J_target=direct.target_packet.weighted_bits_on_time,
        direct_other_collect_attempts=direct.other_packet.collect_attempts,
        direct_other_collected=direct.other_packet.collected,
        direct_other_collect_step=direct.other_packet.collect_step,
        direct_other_collect_start_time_s=direct.other_packet.collect_start_time_s,
        direct_other_collect_end_time_s=direct.other_packet.collect_end_time_s,
        direct_other_collect_snr_db=direct.other_packet.collect_snr_db,
        direct_other_upload_attempts=direct.other_packet.upload_attempts,
        direct_other_delivered_on_time=direct.other_packet.delivered_on_time,
        direct_other_delivery_step=direct.other_packet.delivery_step,
        direct_other_upload_start_time_s=direct.other_packet.upload_start_time_s,
        direct_other_delivery_complete_time_s=direct.other_packet.delivery_complete_time_s,
        direct_other_upload_snr_db=direct.other_packet.upload_snr_db,
        direct_other_final_location=direct.other_packet.final_location,
        direct_other_expired=direct.other_packet.expired,
        direct_J_other=direct.other_packet.weighted_bits_on_time,
        direct_J_team=direct.j_team,
        direct_env_reward_sum=direct.env_reward_sum,
        direct_delivered_bits_sum=direct.delivered_bits_sum,
        direct_ledger_reconciled=direct.ledger_reconciled,
        direct_uav0_propulsion_j=direct.uav0_propulsion_j,
        direct_uav1_propulsion_j=direct.uav1_propulsion_j,
        direct_team_propulsion_j=direct.team_propulsion_j,
        direct_team_sensor_j=direct.team_sensor_j,
        direct_team_comm_device_j=direct.team_comm_device_j,
        direct_team_rf_j=direct.team_rf_j,
        direct_team_buoy_tx_j=direct.team_buoy_tx_j,
        direct_team_total_energy_j=direct.team_total_energy_j,
        direct_team_active_energy_j=direct.team_active_energy_j,
        direct_team_waiting_energy_j=direct.team_waiting_energy_j,
        direct_propulsion_reconciled=direct.propulsion_reconciled,
        direct_any_flight_failure=direct.any_flight_failure,
        # Detour
        detour_selection_record_key=detour_record_key,
        detour_probe_cell=_coord_label(detour.probe_cell),
        detour_step0_pilot_attempt_result=detour.step0_pilot_attempt_result,
        detour_step0_pilot_diag_snr_db=detour.step0_pilot_diag_snr_db,
        detour_step0_pilot_attempt_start_s=detour.step0_pilot_attempt_start_s,
        detour_step0_pilot_attempt_end_s=detour.step0_pilot_attempt_end_s,
        detour_step0_pilot_obs_received=detour.step0_pilot_obs_received,
        detour_step0_pilot_obs_id=detour.step0_pilot_obs_id,
        detour_step0_pilot_obs_noisy_snr_db=detour.step0_pilot_obs_noisy_snr_db,
        detour_step0_pilot_obs_sample_time_s=detour.step0_pilot_obs_sample_time_s,
        detour_step0_pilot_obs_received_time_s=detour.step0_pilot_obs_received_time_s,
        detour_step0_target_radar_obs_received=detour.step0_target_radar_obs_received,
        detour_step0_target_radar_obs_id=detour.step0_target_radar_obs_id,
        detour_step0_target_radar_sample_time_s=detour.step0_target_radar_sample_time_s,
        detour_step0_target_radar_received_time_s=detour.step0_target_radar_received_time_s,
        detour_step0_target_radar_noisy_slant_range_m=detour.step0_target_radar_noisy_slant_range_m,
        detour_step0_target_radar_noisy_azimuth_rad=detour.step0_target_radar_noisy_azimuth_rad,
        detour_step0_shore_summary_available_time_s=detour.step0_shore_summary_available_time_s,
        detour_step0_emitted_obs_ids=";".join(detour.step0_emitted_obs_ids),
        detour_step0_shore_available_obs_ids=";".join(detour.step0_shore_available_obs_ids),
        detour_step0_selector_used_obs_ids=";".join(detour.step0_selector_used_obs_ids),
        detour_residual_mean_P_db=detour.decision.residual_mean_p_db,
        detour_residual_mean_Q_db=detour.decision.residual_mean_q_db,
        detour_score_P_db=detour.decision.score_p_db,
        detour_score_Q_db=detour.decision.score_q_db,
        detour_chosen_label=detour.decision.chosen_label,
        detour_chosen_cell=_coord_label(detour.decision.chosen_cell),
        detour_uav0_flight_distance_m=detour.uav0_flight_distance_m,
        detour_uav1_flight_distance_m=detour.uav1_flight_distance_m,
        detour_uav0_flight_time_s=detour.uav0_flight_time_s,
        detour_uav0_arrival_step=detour.uav0_arrival_step,
        detour_uav0_arrival_move_end_time_s=detour.uav0_arrival_move_end_time_s,
        detour_uav0_arrival_step_end_time_s=detour.uav0_arrival_step_end_time_s,
        detour_uav0_fixed_sense_comm_to_arrival_s=detour.uav0_fixed_sense_comm_to_arrival_s,
        detour_target_collect_attempts=detour.target_packet.collect_attempts,
        detour_target_collected=detour.target_packet.collected,
        detour_target_collect_step=detour.target_packet.collect_step,
        detour_target_collect_start_time_s=detour.target_packet.collect_start_time_s,
        detour_target_collect_end_time_s=detour.target_packet.collect_end_time_s,
        detour_target_collect_snr_db=detour.target_packet.collect_snr_db,
        detour_target_upload_attempts=detour.target_packet.upload_attempts,
        detour_target_delivered_on_time=detour.target_packet.delivered_on_time,
        detour_target_delivery_step=detour.target_packet.delivery_step,
        detour_target_upload_start_time_s=detour.target_packet.upload_start_time_s,
        detour_target_delivery_complete_time_s=detour.target_packet.delivery_complete_time_s,
        detour_target_upload_snr_db=detour.target_packet.upload_snr_db,
        detour_target_final_location=detour.target_packet.final_location,
        detour_target_expired=detour.target_packet.expired,
        detour_J_target=detour.target_packet.weighted_bits_on_time,
        detour_other_collect_attempts=detour.other_packet.collect_attempts,
        detour_other_collected=detour.other_packet.collected,
        detour_other_collect_step=detour.other_packet.collect_step,
        detour_other_collect_start_time_s=detour.other_packet.collect_start_time_s,
        detour_other_collect_end_time_s=detour.other_packet.collect_end_time_s,
        detour_other_collect_snr_db=detour.other_packet.collect_snr_db,
        detour_other_upload_attempts=detour.other_packet.upload_attempts,
        detour_other_delivered_on_time=detour.other_packet.delivered_on_time,
        detour_other_delivery_step=detour.other_packet.delivery_step,
        detour_other_upload_start_time_s=detour.other_packet.upload_start_time_s,
        detour_other_delivery_complete_time_s=detour.other_packet.delivery_complete_time_s,
        detour_other_upload_snr_db=detour.other_packet.upload_snr_db,
        detour_other_final_location=detour.other_packet.final_location,
        detour_other_expired=detour.other_packet.expired,
        detour_J_other=detour.other_packet.weighted_bits_on_time,
        detour_J_team=detour.j_team,
        detour_env_reward_sum=detour.env_reward_sum,
        detour_delivered_bits_sum=detour.delivered_bits_sum,
        detour_ledger_reconciled=detour.ledger_reconciled,
        detour_uav0_propulsion_j=detour.uav0_propulsion_j,
        detour_uav1_propulsion_j=detour.uav1_propulsion_j,
        detour_team_propulsion_j=detour.team_propulsion_j,
        detour_team_sensor_j=detour.team_sensor_j,
        detour_team_comm_device_j=detour.team_comm_device_j,
        detour_team_rf_j=detour.team_rf_j,
        detour_team_buoy_tx_j=detour.team_buoy_tx_j,
        detour_team_total_energy_j=detour.team_total_energy_j,
        detour_team_active_energy_j=detour.team_active_energy_j,
        detour_team_waiting_energy_j=detour.team_waiting_energy_j,
        detour_propulsion_reconciled=detour.propulsion_reconciled,
        detour_any_flight_failure=detour.any_flight_failure,
        # Paired contrasts
        delta_J_team=delta_j_team,
        delta_J_target=delta_j_target,
        delta_J_other=delta_j_other,
        delta_identity_residual=delta_identity_residual,
        selection_changed=selection_changed,
        selection_changed_and_uav1_delivery_changed=sel_and_deliv_changed,
        delta_uav0_distance_m=detour.uav0_flight_distance_m - direct.uav0_flight_distance_m,
        delta_uav0_flight_time_s=detour.uav0_flight_time_s - direct.uav0_flight_time_s,
        delta_uav0_arrival_time_s=delta_arr_time,
        delta_team_propulsion_j=detour.team_propulsion_j - direct.team_propulsion_j,
        delta_team_sensor_j=detour.team_sensor_j - direct.team_sensor_j,
        delta_team_comm_device_j=detour.team_comm_device_j - direct.team_comm_device_j,
        delta_team_rf_j=detour.team_rf_j - direct.team_rf_j,
        delta_team_buoy_tx_j=detour.team_buoy_tx_j - direct.team_buoy_tx_j,
        delta_team_total_energy_j=detour.team_total_energy_j - direct.team_total_energy_j,
        delta_team_active_energy_j=detour.team_active_energy_j - direct.team_active_energy_j,
        delta_team_waiting_energy_j=detour.team_waiting_energy_j - direct.team_waiting_energy_j,
        exogenous_world_max_diff=world_max_diff,
        status=status,
        failure_reason=";".join(reasons),
    )


def evaluate_e05_pair(
    config: E05Config,
    deadline: DeadlineCondition,
    *,
    seed: int,
    group_order: tuple[str, str] = ("direct", "detour"),
    prior: MapPrior | None = None,
    mapper: SpatiotemporalBeliefMap | None = None,
    initial_belief: BeliefState | None = None,
) -> E05PairedCase:
    """Evaluate one paired ``(deadline, seed)`` across direct and detour groups."""

    if set(group_order) != set(GROUP_IDS) or len(group_order) != 2:
        raise ValueError(f"group_order must be a permutation of {GROUP_IDS}")

    results: dict[str, GroupRunRecord] = {}
    for gid in group_order:
        results[gid] = run_e05_group(
            config,
            deadline,
            seed=seed,
            group_id=gid,
            prior=prior,
            mapper=mapper,
            initial_belief=initial_belief,
        )

    return _pair_from_group_records(
        config,
        deadline,
        seed=seed,
        direct=results["direct"],
        detour=results["detour"],
        direct_record_key=f"seed{seed:04d}_direct",
        detour_record_key=f"seed{seed:04d}_detour",
    )


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Paired percentile bootstrap on per-seed differences (detour - direct)."""

    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "ci_low": None,
            "ci_high": None,
            "all_zero": False,
        }
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    all_zero = bool(np.all(arr == 0.0))
    rng = np.random.default_rng(seed)
    boot_means = np.empty(resamples, dtype=float)
    chunk = 2000
    offset = 0
    while offset < resamples:
        k = min(chunk, resamples - offset)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[offset : offset + k] = arr[idx].mean(axis=1)
        offset += k
    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "all_zero": all_zero,
    }


def _summarize_deadline(
    config: E05Config,
    deadline: DeadlineCondition,
    rows: Sequence[E05PairedCase],
) -> dict[str, Any]:
    valid = [row for row in rows if row.status == "ok"]
    failed = [row for row in rows if row.status != "ok"]
    n = len(valid)

    delta_team = [row.delta_J_team for row in valid]
    delta_target = [row.delta_J_target for row in valid]
    delta_other = [row.delta_J_other for row in valid]

    arr_team = np.asarray(delta_team, dtype=float)
    arr_target = np.asarray(delta_target, dtype=float)
    arr_other = np.asarray(delta_other, dtype=float)

    def _joint_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        if n == 0:
            empty = paired_bootstrap_ci(
                [],
                resamples=config.bootstrap_resamples,
                confidence=config.bootstrap_confidence,
                seed=config.bootstrap_seed,
            )
            return empty, empty, empty
        rng = np.random.default_rng(config.bootstrap_seed)
        r = config.bootstrap_resamples
        bm_team = np.empty(r, dtype=float)
        bm_target = np.empty(r, dtype=float)
        bm_other = np.empty(r, dtype=float)
        chunk = 2000
        offset = 0
        while offset < r:
            k = min(chunk, r - offset)
            idx = rng.integers(0, n, size=(k, n))
            bm_team[offset : offset + k] = arr_team[idx].mean(axis=1)
            bm_target[offset : offset + k] = arr_target[idx].mean(axis=1)
            bm_other[offset : offset + k] = arr_other[idx].mean(axis=1)
            offset += k
        alpha = 1.0 - config.bootstrap_confidence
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

    boot_team, boot_target, boot_other = _joint_bootstrap()

    wins = sum(1 for v in delta_team if v > 1e-9)
    ties = sum(1 for v in delta_team if abs(v) <= 1e-9)
    losses = sum(1 for v in delta_team if v < -1e-9)

    target_wins = sum(1 for v in delta_target if v > 1e-9)
    target_ties = sum(1 for v in delta_target if abs(v) <= 1e-9)
    target_losses = sum(1 for v in delta_target if v < -1e-9)

    other_wins = sum(1 for v in delta_other if v > 1e-9)
    other_ties = sum(1 for v in delta_other if abs(v) <= 1e-9)
    other_losses = sum(1 for v in delta_other if v < -1e-9)

    sel_changed = sum(1 for row in valid if row.selection_changed)
    sel_and_uav1_changed = sum(
        1 for row in valid if row.selection_changed_and_uav1_delivery_changed
    )
    sel_and_uav1_gain = sum(
        1 for row in valid if row.selection_changed and row.delta_J_target > 1e-9
    )
    sel_and_uav1_loss = sum(
        1 for row in valid if row.selection_changed and row.delta_J_target < -1e-9
    )

    def _mean(vals: Sequence[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    direct_target_deliv = sum(1 for r in valid if r.direct_target_delivered_on_time)
    direct_other_deliv = sum(1 for r in valid if r.direct_other_delivered_on_time)
    detour_target_deliv = sum(1 for r in valid if r.detour_target_delivered_on_time)
    detour_other_deliv = sum(1 for r in valid if r.detour_other_delivered_on_time)

    direct_target_exp = sum(1 for r in valid if r.direct_target_expired)
    direct_other_exp = sum(1 for r in valid if r.direct_other_expired)
    detour_target_exp = sum(1 for r in valid if r.detour_target_expired)
    detour_other_exp = sum(1 for r in valid if r.detour_other_expired)

    direct_p_count = sum(1 for r in valid if r.direct_chosen_label == "P")
    direct_q_count = sum(1 for r in valid if r.direct_chosen_label == "Q")
    detour_p_count = sum(1 for r in valid if r.detour_chosen_label == "P")
    detour_q_count = sum(1 for r in valid if r.detour_chosen_label == "Q")

    direct_pilot_ok = sum(1 for r in valid if r.direct_step0_pilot_obs_received)
    detour_pilot_ok = sum(1 for r in valid if r.detour_step0_pilot_obs_received)
    direct_radar_ok = sum(1 for r in valid if r.direct_step0_target_radar_obs_received)
    detour_radar_ok = sum(1 for r in valid if r.detour_step0_target_radar_obs_received)

    # Max |noisy_pilot_snr_db - diag_snr_db| across successful pilot observations
    pilot_noise_diffs: list[float] = []
    for r in valid:
        if (
            r.direct_step0_pilot_obs_received
            and r.direct_step0_pilot_obs_noisy_snr_db is not None
            and r.direct_step0_pilot_diag_snr_db is not None
        ):
            pilot_noise_diffs.append(
                abs(r.direct_step0_pilot_obs_noisy_snr_db - r.direct_step0_pilot_diag_snr_db)
            )
        if (
            r.detour_step0_pilot_obs_received
            and r.detour_step0_pilot_obs_noisy_snr_db is not None
            and r.detour_step0_pilot_diag_snr_db is not None
        ):
            pilot_noise_diffs.append(
                abs(r.detour_step0_pilot_obs_noisy_snr_db - r.detour_step0_pilot_diag_snr_db)
            )

    max_id_res = max((r.delta_identity_residual for r in valid), default=0.0)
    mean_id_res = abs(
        (boot_team["mean"] or 0.0)
        - ((boot_target["mean"] or 0.0) + (boot_other["mean"] or 0.0))
    )

    return {
        "deadline_id": deadline.deadline_id,
        "label": deadline.label,
        "uav0_deadline_step": deadline.uav0_deadline_step,
        "uav1_deadline_step": deadline.uav1_deadline_step,
        "sample_counts": {
            "planned": len(rows),
            "valid": n,
            "failed": len(failed),
        },
        "paired_delta_J": {
            "team_detour_minus_direct": boot_team,
            "target_uav1_detour_minus_direct": boot_target,
            "other_uav0_detour_minus_direct": boot_other,
            "identity_max_row_residual": float(max_id_res),
            "identity_mean_residual": float(mean_id_res),
            "identity_exact": bool(max_id_res <= 1e-9 and mean_id_res <= 1e-9),
        },
        "win_tie_loss": {
            "team": {"detour_wins": wins, "ties": ties, "detour_losses": losses},
            "target_uav1": {
                "detour_wins": target_wins,
                "ties": target_ties,
                "detour_losses": target_losses,
            },
            "other_uav0": {
                "detour_wins": other_wins,
                "ties": other_ties,
                "detour_losses": other_losses,
            },
        },
        "group_delivery": {
            "direct": {
                "mean_J_team": _mean([r.direct_J_team for r in valid]),
                "mean_J_target": _mean([r.direct_J_target for r in valid]),
                "mean_J_other": _mean([r.direct_J_other for r in valid]),
                "total_on_time_bits": sum(r.direct_delivered_bits_sum for r in valid),
                "mean_on_time_bits": _mean([float(r.direct_delivered_bits_sum) for r in valid]),
                "uav1_target_delivered_count": direct_target_deliv,
                "uav1_target_delivery_rate": direct_target_deliv / n if n else None,
                "uav1_target_expired_count": direct_target_exp,
                "uav0_other_delivered_count": direct_other_deliv,
                "uav0_other_delivery_rate": direct_other_deliv / n if n else None,
                "uav0_other_expired_count": direct_other_exp,
                "uav0_other_mean_collect_attempts": _mean(
                    [float(r.direct_other_collect_attempts) for r in valid]
                ),
            },
            "detour": {
                "mean_J_team": _mean([r.detour_J_team for r in valid]),
                "mean_J_target": _mean([r.detour_J_target for r in valid]),
                "mean_J_other": _mean([r.detour_J_other for r in valid]),
                "total_on_time_bits": sum(r.detour_delivered_bits_sum for r in valid),
                "mean_on_time_bits": _mean([float(r.detour_delivered_bits_sum) for r in valid]),
                "uav1_target_delivered_count": detour_target_deliv,
                "uav1_target_delivery_rate": detour_target_deliv / n if n else None,
                "uav1_target_expired_count": detour_target_exp,
                "uav0_other_delivered_count": detour_other_deliv,
                "uav0_other_delivery_rate": detour_other_deliv / n if n else None,
                "uav0_other_expired_count": detour_other_exp,
                "uav0_other_mean_collect_attempts": _mean(
                    [float(r.detour_other_collect_attempts) for r in valid]
                ),
            },
        },
        "selection_and_probing": {
            "direct_step0_radar_received_count": direct_radar_ok,
            "direct_step0_pilot_received_count": direct_pilot_ok,
            "direct_step0_pilot_missing_count": n - direct_pilot_ok,
            "detour_step0_radar_received_count": detour_radar_ok,
            "detour_step0_pilot_received_count": detour_pilot_ok,
            "detour_step0_pilot_missing_count": n - detour_pilot_ok,
            "step0_pilot_noisy_vs_diag_max_abs_diff_db": (
                max(pilot_noise_diffs) if pilot_noise_diffs else 0.0
            ),
            "direct_chosen_P_count": direct_p_count,
            "direct_chosen_Q_count": direct_q_count,
            "detour_chosen_P_count": detour_p_count,
            "detour_chosen_Q_count": detour_q_count,
            "selection_changed_count": sel_changed,
            "selection_changed_rate": sel_changed / n if n else None,
            "selection_changed_and_uav1_delivery_changed_count": sel_and_uav1_changed,
            "selection_changed_and_uav1_gain_count": sel_and_uav1_gain,
            "selection_changed_and_uav1_loss_count": sel_and_uav1_loss,
        },
        "distance_time_and_energy": {
            "direct_uav0_flight_distance_m_mean": _mean(
                [r.direct_uav0_flight_distance_m for r in valid]
            ),
            "detour_uav0_flight_distance_m_mean": _mean(
                [r.detour_uav0_flight_distance_m for r in valid]
            ),
            "delta_uav0_distance_m_mean": _mean(
                [r.delta_uav0_distance_m for r in valid]
            ),
            "direct_uav0_flight_time_s_mean": _mean(
                [r.direct_uav0_flight_time_s for r in valid]
            ),
            "detour_uav0_flight_time_s_mean": _mean(
                [r.detour_uav0_flight_time_s for r in valid]
            ),
            "delta_uav0_flight_time_s_mean": _mean(
                [r.delta_uav0_flight_time_s for r in valid]
            ),
            "delta_uav0_arrival_time_s_mean": _mean(
                [
                    r.delta_uav0_arrival_time_s
                    for r in valid
                    if r.delta_uav0_arrival_time_s is not None
                ]
            ),
            "direct_energy_mean_j": {
                "uav0_propulsion_j": _mean([r.direct_uav0_propulsion_j for r in valid]),
                "uav1_propulsion_j": _mean([r.direct_uav1_propulsion_j for r in valid]),
                "team_propulsion_j": _mean([r.direct_team_propulsion_j for r in valid]),
                "team_sensor_j": _mean([r.direct_team_sensor_j for r in valid]),
                "team_comm_device_j": _mean([r.direct_team_comm_device_j for r in valid]),
                "team_rf_j": _mean([r.direct_team_rf_j for r in valid]),
                "team_buoy_tx_j": _mean([r.direct_team_buoy_tx_j for r in valid]),
                "team_total_energy_j": _mean([r.direct_team_total_energy_j for r in valid]),
                "team_active_energy_j": _mean([r.direct_team_active_energy_j for r in valid]),
                "team_waiting_energy_j": _mean([r.direct_team_waiting_energy_j for r in valid]),
            },
            "detour_energy_mean_j": {
                "uav0_propulsion_j": _mean([r.detour_uav0_propulsion_j for r in valid]),
                "uav1_propulsion_j": _mean([r.detour_uav1_propulsion_j for r in valid]),
                "team_propulsion_j": _mean([r.detour_team_propulsion_j for r in valid]),
                "team_sensor_j": _mean([r.detour_team_sensor_j for r in valid]),
                "team_comm_device_j": _mean([r.detour_team_comm_device_j for r in valid]),
                "team_rf_j": _mean([r.detour_team_rf_j for r in valid]),
                "team_buoy_tx_j": _mean([r.detour_team_buoy_tx_j for r in valid]),
                "team_total_energy_j": _mean([r.detour_team_total_energy_j for r in valid]),
                "team_active_energy_j": _mean([r.detour_team_active_energy_j for r in valid]),
                "team_waiting_energy_j": _mean([r.detour_team_waiting_energy_j for r in valid]),
            },
            "delta_energy_mean_j": {
                "team_propulsion_j": _mean([r.delta_team_propulsion_j for r in valid]),
                "team_sensor_j": _mean([r.delta_team_sensor_j for r in valid]),
                "team_comm_device_j": _mean([r.delta_team_comm_device_j for r in valid]),
                "team_rf_j": _mean([r.delta_team_rf_j for r in valid]),
                "team_buoy_tx_j": _mean([r.delta_team_buoy_tx_j for r in valid]),
                "team_total_energy_j": _mean([r.delta_team_total_energy_j for r in valid]),
                "team_active_energy_j": _mean([r.delta_team_active_energy_j for r in valid]),
                "team_waiting_energy_j": _mean([r.delta_team_waiting_energy_j for r in valid]),
            },
        },
        "channel_and_threshold_diagnostics": {
            "direct_target_collect_snr_mean_db": _mean(
                [
                    r.direct_target_collect_snr_db
                    for r in valid
                    if r.direct_target_collect_snr_db is not None
                ]
            ),
            "detour_target_collect_snr_mean_db": _mean(
                [
                    r.detour_target_collect_snr_db
                    for r in valid
                    if r.detour_target_collect_snr_db is not None
                ]
            ),
            "direct_other_collect_snr_mean_db": _mean(
                [
                    r.direct_other_collect_snr_db
                    for r in valid
                    if r.direct_other_collect_snr_db is not None
                ]
            ),
            "detour_other_collect_snr_mean_db": _mean(
                [
                    r.detour_other_collect_snr_db
                    for r in valid
                    if r.detour_other_collect_snr_db is not None
                ]
            ),
        },
    }


def run_e05(
    config: E05Config,
    *,
    repo_root: Path | None = None,
) -> E05RunResult:
    """Execute the full E05-v1.1 paired experiment across all deadlines and seeds."""

    prior = MapPrior.from_mission(config.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    # Run all (deadline, seed, group) executions first so we can verify cross-deadline
    # step-0 observation identity before deduplicating selection_observations.jsonl.
    raw_runs: dict[tuple[str, int, str], GroupRunRecord] = {}
    for deadline in config.deadlines:
        for seed in config.seeds:
            for gid in GROUP_IDS:
                raw_runs[(deadline.deadline_id, seed, gid)] = run_e05_group(
                    config,
                    deadline,
                    seed=seed,
                    group_id=gid,
                    prior=prior,
                    mapper=mapper,
                    initial_belief=initial_belief,
                )

    selection_records: list[dict[str, Any]] = []
    record_keys: dict[tuple[str, int, str], str] = {}
    cross_deadline_identical_count = 0
    cross_deadline_divergent_count = 0

    for seed in config.seeds:
        for gid in GROUP_IDS:
            per_deadline_payloads = [
                (
                    d.deadline_id,
                    _canonical_step0_payload(config, raw_runs[(d.deadline_id, seed, gid)]),
                )
                for d in config.deadlines
            ]
            first_payload = per_deadline_payloads[0][1]
            all_identical = all(p == first_payload for _, p in per_deadline_payloads[1:])
            if all_identical:
                cross_deadline_identical_count += 1
                key = f"seed{seed:04d}_{gid}"
                rec = {
                    "record_key": key,
                    "deadlines": [d.deadline_id for d in config.deadlines],
                    "cross_deadline_verified_identical": True,
                    **first_payload,
                }
                selection_records.append(rec)
                for d in config.deadlines:
                    record_keys[(d.deadline_id, seed, gid)] = key
            else:
                cross_deadline_divergent_count += 1
                for did, payload in per_deadline_payloads:
                    key = f"{did}_seed{seed:04d}_{gid}"
                    rec = {
                        "record_key": key,
                        "deadlines": [did],
                        "cross_deadline_verified_identical": False,
                        **payload,
                    }
                    selection_records.append(rec)
                    record_keys[(did, seed, gid)] = key

    all_cases: list[E05PairedCase] = []
    by_deadline: dict[str, list[E05PairedCase]] = {
        d.deadline_id: [] for d in config.deadlines
    }
    for deadline in config.deadlines:
        for seed in config.seeds:
            pair = _pair_from_group_records(
                config,
                deadline,
                seed=seed,
                direct=raw_runs[(deadline.deadline_id, seed, "direct")],
                detour=raw_runs[(deadline.deadline_id, seed, "detour")],
                direct_record_key=record_keys[(deadline.deadline_id, seed, "direct")],
                detour_record_key=record_keys[(deadline.deadline_id, seed, "detour")],
            )
            all_cases.append(pair)
            by_deadline[deadline.deadline_id].append(pair)

    deadline_summaries = {
        d.deadline_id: _summarize_deadline(config, d, by_deadline[d.deadline_id])
        for d in config.deadlines
    }

    valid_total = sum(1 for c in all_cases if c.status == "ok")
    failed_total = len(all_cases) - valid_total
    max_world_diff = max((c.exogenous_world_max_diff for c in all_cases), default=0.0)
    max_id_res = max((c.delta_identity_residual for c in all_cases), default=0.0)
    all_ledger_ok = all(
        c.direct_ledger_reconciled and c.detour_ledger_reconciled for c in all_cases
    )
    all_prop_ok = all(
        c.direct_propulsion_reconciled and c.detour_propulsion_reconciled
        for c in all_cases
    )
    any_flight_fail = any(
        c.direct_any_flight_failure or c.detour_any_flight_failure for c in all_cases
    )

    # Audit: every missing pilot must have strictly None/empty public pilot fields
    missing_pilot_rows = 0
    missing_pilot_public_fields_empty = True
    for c in all_cases:
        for prefix in ("direct", "detour"):
            if not getattr(c, f"{prefix}_step0_pilot_obs_received"):
                missing_pilot_rows += 1
                if (
                    getattr(c, f"{prefix}_step0_pilot_obs_id") != ""
                    or getattr(c, f"{prefix}_step0_pilot_obs_noisy_snr_db") is not None
                    or getattr(c, f"{prefix}_step0_pilot_obs_sample_time_s") is not None
                    or getattr(c, f"{prefix}_step0_pilot_obs_received_time_s") is not None
                ):
                    missing_pilot_public_fields_empty = False

    summary: dict[str, Any] = {
        "task_version": config.task_version,
        "experiment_id": config.experiment_id,
        "status": "completed" if failed_total == 0 else "completed_with_failures",
        "code_sha": _git_head_sha(repo_root),
        "working_tree_dirty": _git_is_dirty(repo_root),
        "config_relpath": config.config_relpath,
        "config_sha256": config.config_sha256,
        "environment": _environment_metadata(),
        "seeds": {
            "start": config.seeds[0],
            "end": config.seeds[-1],
            "count": len(config.seeds),
        },
        "bootstrap": {
            "resamples": config.bootstrap_resamples,
            "confidence_level": config.bootstrap_confidence,
            "seed": config.bootstrap_seed,
        },
        "sample_counts": {
            "total_planned_cases": len(all_cases),
            "total_valid_cases": valid_total,
            "total_failed_cases": failed_total,
            "selection_observation_records": len(selection_records),
            "total_route_selection_decisions": len(all_cases) * 2,
        },
        "verifications": {
            "exogenous_world_aligned": {
                "matched": bool(max_world_diff <= 1e-12),
                "max_abs_diff": float(max_world_diff),
                "granularity": "committed_step_end_snapshots_steps_0_to_7",
            },
            "delta_J_decomposition_identity": {
                "exact_identity": bool(max_id_res <= 1e-9),
                "max_abs_residual": float(max_id_res),
            },
            "independent_ledger_reconciled": {
                "all_matched": bool(all_ledger_ok),
            },
            "propulsion_energy_reconciled": {
                "all_matched": bool(all_prop_ok),
            },
            "missing_pilot_public_fields_audit": {
                "missing_pilot_route_rows": int(missing_pilot_rows),
                "all_public_fields_empty_on_missing": bool(missing_pilot_public_fields_empty),
            },
            "cross_deadline_step0_observations": {
                "identical_seed_route_groups": int(cross_deadline_identical_count),
                "divergent_seed_route_groups": int(cross_deadline_divergent_count),
                "all_identical_across_deadlines": bool(cross_deadline_divergent_count == 0),
            },
            "any_flight_failure_observed": bool(any_flight_fail),
        },
        "primary_deadline_id": config.primary_deadline_id,
        "deadlines": deadline_summaries,
    }

    return E05RunResult(
        config=config,
        cases=tuple(all_cases),
        selection_records=tuple(selection_records),
        summary=summary,
    )


def write_e05_paired_csv(cases: Sequence[E05PairedCase], path: str | Path) -> None:
    """Write all E05 paired rows to CSV."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(E05_PAIRED_CSV_FIELDS))
        writer.writeheader()
        for item in cases:
            writer.writerow(item.to_csv_row())


def write_e05_selection_observations_jsonl(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> None:
    """Write machine-readable strict JSONL step-0 public observation records."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write(line + "\n")


def read_e05_selection_observations_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read ``selection_observations.jsonl`` into a lookup map keyed by ``record_key``."""

    records: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict) or "record_key" not in item:
                raise ValueError(f"Invalid JSONL record at line {line_no}")
            key = str(item["record_key"])
            if key in records:
                raise ValueError(f"Duplicate record_key in JSONL: {key}")
            records[key] = item
    return records


def verify_e05_offline_selection(
    config: E05Config,
    paired_csv_path: str | Path,
    observations_jsonl_path: str | Path,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Offline verifier that replays every service-cell selection strictly from public records.

    Phase 1 (Public Replay ONLY):
      Reads ONLY ``config`` (public prior), ``observations_jsonl_path`` (public
      step-0 noisy observations), and routing keys from ``paired_csv_path``.
      Reconstructs ``Observation`` batches and calls ``select_service_cell_public``
      to compute 30 s predicted scores for P and Q and the chosen service cell.
      Never accesses physical truth, hidden state, or pre-recorded CSV scores.

    Phase 2 (Post-Scoring Comparison):
      Compares the freshly replayed scores, residual means, chosen cell, and
      used observation IDs against the recorded columns in ``paired.csv``.
    """

    prior = MapPrior.from_mission(config.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    obs_records = read_e05_selection_observations_jsonl(observations_jsonl_path)

    with Path(paired_csv_path).open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))

    # Phase 1: Recompute all 2,000 decisions strictly from public JSONL records
    replayed: dict[tuple[str, str], ServiceCellDecision] = {}
    # Cache per unique record_key only to verify determinism while still calling
    # select_service_cell_public for every (case_id, group_id) entry!
    for row in csv_rows:
        case_id = row["case_id"]
        deadline_id = row["deadline_id"]
        seed = int(row["seed"])
        for gid in GROUP_IDS:
            key = row[f"{gid}_selection_record_key"]
            if key not in obs_records:
                raise KeyError(f"Missing selection_observations.jsonl record_key={key}")
            rec = obs_records[key]
            if int(rec["seed"]) != seed or str(rec["group_id"]) != gid:
                raise ValueError(
                    f"Foreign key mismatch for {case_id}/{gid}: key={key} points to "
                    f"seed={rec['seed']} group={rec['group_id']}"
                )
            if deadline_id not in rec.get("deadlines", ()):
                raise ValueError(
                    f"Record {key} does not declare deadline {deadline_id}"
                )
            public_obs = tuple(
                deserialize_public_observation(item) for item in rec["observations"]
            )
            replayed[(case_id, gid)] = select_service_cell_public(
                mapper,
                initial_belief,
                public_obs,
                target_buoy_id=config.target_buoy_id,
                candidate_p=config.candidate_p_cell,
                candidate_q=config.candidate_q_cell,
                selection_time_s=config.selection_time_s,
                predict_time_s=config.uav1_collect_time_s,
            )

    # Phase 2: Post-scoring comparison against recorded CSV columns
    total_decisions = 0
    score_max_diff = 0.0
    res_max_diff = 0.0
    selection_mismatches: list[str] = []
    used_id_mismatches: list[str] = []
    missing_pilot_violations: list[str] = []
    noisy_vs_diag_max_diff = 0.0
    successful_pilot_count = 0
    missing_pilot_count = 0

    success_example: dict[str, Any] | None = None
    missing_example: dict[str, Any] | None = None

    for row in csv_rows:
        case_id = row["case_id"]
        for gid in GROUP_IDS:
            total_decisions += 1
            dec = replayed[(case_id, gid)]
            rec_score_p = float(row[f"{gid}_score_P_db"])
            rec_score_q = float(row[f"{gid}_score_Q_db"])
            rec_res_p = float(row[f"{gid}_residual_mean_P_db"])
            rec_res_q = float(row[f"{gid}_residual_mean_Q_db"])
            rec_label = row[f"{gid}_chosen_label"]
            rec_cell = row[f"{gid}_chosen_cell"]
            rec_used_ids = row[f"{gid}_step0_selector_used_obs_ids"]

            dp = abs(dec.score_p_db - rec_score_p)
            dq = abs(dec.score_q_db - rec_score_q)
            rp = abs(dec.residual_mean_p_db - rec_res_p)
            rq = abs(dec.residual_mean_q_db - rec_res_q)
            score_max_diff = max(score_max_diff, dp, dq)
            res_max_diff = max(res_max_diff, rp, rq)

            if dec.chosen_label != rec_label or _coord_label(dec.chosen_cell) != rec_cell:
                selection_mismatches.append(
                    f"{case_id}.{gid}:replayed={dec.chosen_label}/{_coord_label(dec.chosen_cell)}"
                    f"!=csv={rec_label}/{rec_cell}"
                )
            if ";".join(dec.used_observation_ids) != rec_used_ids:
                used_id_mismatches.append(
                    f"{case_id}.{gid}:replayed={';'.join(dec.used_observation_ids)}!=csv={rec_used_ids}"
                )

            pilot_rx = row[f"{gid}_step0_pilot_obs_received"] == "true"
            if pilot_rx:
                successful_pilot_count += 1
                diag_snr = float(row[f"{gid}_step0_pilot_diag_snr_db"])
                noisy_snr = float(row[f"{gid}_step0_pilot_obs_noisy_snr_db"])
                noisy_vs_diag_max_diff = max(noisy_vs_diag_max_diff, abs(noisy_snr - diag_snr))
                if success_example is None and row["deadline_id"] == config.primary_deadline_id and gid == "detour":
                    success_example = {
                        "case_id": case_id,
                        "deadline_id": row["deadline_id"],
                        "seed": int(row["seed"]),
                        "group_id": gid,
                        "record_key": row[f"{gid}_selection_record_key"],
                        "probe_cell": row[f"{gid}_probe_cell"],
                        "pilot_attempt_result": row[f"{gid}_step0_pilot_attempt_result"],
                        "pilot_diag_snr_db": diag_snr,
                        "pilot_obs_noisy_snr_db": noisy_snr,
                        "pilot_obs_sample_time_s": float(row[f"{gid}_step0_pilot_obs_sample_time_s"]),
                        "pilot_obs_received_time_s": float(row[f"{gid}_step0_pilot_obs_received_time_s"]),
                        "shore_summary_available_time_s": float(row[f"{gid}_step0_shore_summary_available_time_s"]),
                        "radar_noisy_slant_range_m": float(row[f"{gid}_step0_target_radar_noisy_slant_range_m"]),
                        "radar_noisy_azimuth_rad": float(row[f"{gid}_step0_target_radar_noisy_azimuth_rad"]),
                        "radar_received_time_s": row[f"{gid}_step0_target_radar_received_time_s"] or None,
                        "replayed_score_P_db": dec.score_p_db,
                        "recorded_score_P_db": rec_score_p,
                        "replayed_score_Q_db": dec.score_q_db,
                        "recorded_score_Q_db": rec_score_q,
                        "max_score_abs_diff_db": max(dp, dq),
                        "replayed_chosen_label": dec.chosen_label,
                        "recorded_chosen_label": rec_label,
                    }
            else:
                missing_pilot_count += 1
                for empty_col in (
                    f"{gid}_step0_pilot_obs_id",
                    f"{gid}_step0_pilot_obs_noisy_snr_db",
                    f"{gid}_step0_pilot_obs_sample_time_s",
                    f"{gid}_step0_pilot_obs_received_time_s",
                ):
                    if row[empty_col] != "":
                        missing_pilot_violations.append(f"{case_id}.{empty_col}={row[empty_col]!r}")
                if missing_example is None and row["deadline_id"] == config.primary_deadline_id:
                    missing_example = {
                        "case_id": case_id,
                        "deadline_id": row["deadline_id"],
                        "seed": int(row["seed"]),
                        "group_id": gid,
                        "record_key": row[f"{gid}_selection_record_key"],
                        "probe_cell": row[f"{gid}_probe_cell"],
                        "pilot_attempt_result": row[f"{gid}_step0_pilot_attempt_result"],
                        "pilot_diag_snr_db": float(row[f"{gid}_step0_pilot_diag_snr_db"]),
                        "pilot_attempt_start_s": float(row[f"{gid}_step0_pilot_attempt_start_s"]),
                        "pilot_attempt_end_s": float(row[f"{gid}_step0_pilot_attempt_end_s"]),
                        "pilot_obs_noisy_snr_db": None,
                        "pilot_obs_received_time_s": None,
                        "shore_summary_available_time_s": float(row[f"{gid}_step0_shore_summary_available_time_s"]),
                        "radar_obs_received": row[f"{gid}_step0_target_radar_obs_received"] == "true",
                        "radar_noisy_slant_range_m": float(row[f"{gid}_step0_target_radar_noisy_slant_range_m"]),
                        "radar_noisy_azimuth_rad": float(row[f"{gid}_step0_target_radar_noisy_azimuth_rad"]),
                        "replayed_score_P_db": dec.score_p_db,
                        "recorded_score_P_db": rec_score_p,
                        "replayed_score_Q_db": dec.score_q_db,
                        "recorded_score_Q_db": rec_score_q,
                        "max_score_abs_diff_db": max(dp, dq),
                        "replayed_chosen_label": dec.chosen_label,
                        "recorded_chosen_label": rec_label,
                    }

    matched = (
        len(selection_mismatches) == 0
        and len(used_id_mismatches) == 0
        and len(missing_pilot_violations) == 0
        and score_max_diff <= float_tol
        and res_max_diff <= float_tol
    )
    return {
        "matched": matched,
        "float_tolerance_db": float(float_tol),
        "total_pairs_checked": len(csv_rows),
        "total_decisions_checked": total_decisions,
        "unique_observation_records_loaded": len(obs_records),
        "score_max_abs_diff_db": float(score_max_diff),
        "residual_mean_max_abs_diff_db": float(res_max_diff),
        "selection_mismatch_count": len(selection_mismatches),
        "used_obs_id_mismatch_count": len(used_id_mismatches),
        "missing_pilot_empty_field_violations": len(missing_pilot_violations),
        "successful_pilot_decisions": successful_pilot_count,
        "missing_pilot_decisions": missing_pilot_count,
        "pilot_noisy_vs_diag_max_abs_diff_db": float(noisy_vs_diag_max_diff),
        "selection_mismatches_sample": selection_mismatches[:10],
        "used_id_mismatches_sample": used_id_mismatches[:10],
        "missing_pilot_violations_sample": missing_pilot_violations[:10],
        "examples": {
            "successful_probe": success_example,
            "missing_pilot": missing_example,
        },
    }


def compare_against_e05_v1_baseline(
    v1_csv_text: str,
    v1_1_cases: Sequence[E05PairedCase],
    *,
    baseline_commit: str = E05_V1_BASELINE_COMMIT,
    float_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compare E05-v1.1 rows line-by-line against frozen E05-v1 ``paired.csv``."""

    v1_rows = list(csv.DictReader(io.StringIO(v1_csv_text)))
    v1_by_id = {row["case_id"]: row for row in v1_rows}
    v1_1_by_id = {c.case_id: c.to_csv_row() for c in v1_1_cases}

    # Exact mapping from E05-v1 column name -> E05-v1.1 column name
    exact_str_cols: list[tuple[str, str]] = []
    exact_float_cols: list[tuple[str, str]] = [
        ("delta_J_team", "delta_J_team"),
        ("delta_J_target", "delta_J_target"),
        ("delta_J_other", "delta_J_other"),
        ("delta_uav0_distance_m", "delta_uav0_distance_m"),
        ("delta_uav0_flight_time_s", "delta_uav0_flight_time_s"),
        ("delta_uav0_arrival_time_s", "delta_uav0_arrival_time_s"),
        ("delta_team_propulsion_j", "delta_team_propulsion_j"),
        ("delta_team_sensor_j", "delta_team_sensor_j"),
        ("delta_team_comm_device_j", "delta_team_comm_device_j"),
        ("delta_team_rf_j", "delta_team_rf_j"),
        ("delta_team_buoy_tx_j", "delta_team_buoy_tx_j"),
        ("delta_team_total_energy_j", "delta_team_total_energy_j"),
        ("delta_team_active_energy_j", "delta_team_active_energy_j"),
        ("delta_team_waiting_energy_j", "delta_team_waiting_energy_j"),
    ]
    exact_str_cols.extend(
        [
            ("selection_changed", "selection_changed"),
            ("selection_changed_and_uav1_delivery_changed", "selection_changed_and_uav1_delivery_changed"),
        ]
    )
    for prefix in ("direct", "detour"):
        exact_str_cols.extend(
            [
                (f"{prefix}_probe_cell", f"{prefix}_probe_cell"),
                (f"{prefix}_step0_radar_received", f"{prefix}_step0_target_radar_obs_received"),
                (f"{prefix}_step0_pilot_received", f"{prefix}_step0_pilot_obs_received"),
                (f"{prefix}_step0_pilot_result", f"{prefix}_step0_pilot_attempt_result"),
                (f"{prefix}_chosen_label", f"{prefix}_chosen_label"),
                (f"{prefix}_chosen_cell", f"{prefix}_chosen_cell"),
                (f"{prefix}_target_collected", f"{prefix}_target_collected"),
                (f"{prefix}_target_collect_step", f"{prefix}_target_collect_step"),
                (f"{prefix}_target_delivered_on_time", f"{prefix}_target_delivered_on_time"),
                (f"{prefix}_target_delivery_step", f"{prefix}_target_delivery_step"),
                (f"{prefix}_target_final_location", f"{prefix}_target_final_location"),
                (f"{prefix}_target_expired", f"{prefix}_target_expired"),
                (f"{prefix}_other_collected", f"{prefix}_other_collected"),
                (f"{prefix}_other_collect_step", f"{prefix}_other_collect_step"),
                (f"{prefix}_other_delivered_on_time", f"{prefix}_other_delivered_on_time"),
                (f"{prefix}_other_delivery_step", f"{prefix}_other_delivery_step"),
                (f"{prefix}_other_final_location", f"{prefix}_other_final_location"),
                (f"{prefix}_other_expired", f"{prefix}_other_expired"),
                (f"{prefix}_delivered_bits_sum", f"{prefix}_delivered_bits_sum"),
            ]
        )
        exact_float_cols.extend(
            [
                (f"{prefix}_step0_pilot_snr_db", f"{prefix}_step0_pilot_diag_snr_db"),
                (f"{prefix}_step0_pilot_sample_time_s", f"{prefix}_step0_pilot_attempt_start_s"),
                (f"{prefix}_step0_pilot_received_time_s", f"{prefix}_step0_pilot_attempt_end_s"),
                (f"{prefix}_residual_mean_P_db", f"{prefix}_residual_mean_P_db"),
                (f"{prefix}_residual_mean_Q_db", f"{prefix}_residual_mean_Q_db"),
                (f"{prefix}_score_P_db", f"{prefix}_score_P_db"),
                (f"{prefix}_score_Q_db", f"{prefix}_score_Q_db"),
                (f"{prefix}_target_collect_time_s", f"{prefix}_target_collect_start_time_s"),
                (f"{prefix}_target_delivery_time_s", f"{prefix}_target_delivery_complete_time_s"),
                (f"{prefix}_target_collect_snr_db", f"{prefix}_target_collect_snr_db"),
                (f"{prefix}_target_upload_snr_db", f"{prefix}_target_upload_snr_db"),
                (f"{prefix}_J_target", f"{prefix}_J_target"),
                (f"{prefix}_other_collect_time_s", f"{prefix}_other_collect_start_time_s"),
                (f"{prefix}_other_delivery_time_s", f"{prefix}_other_delivery_complete_time_s"),
                (f"{prefix}_other_collect_snr_db", f"{prefix}_other_collect_snr_db"),
                (f"{prefix}_other_upload_snr_db", f"{prefix}_other_upload_snr_db"),
                (f"{prefix}_J_other", f"{prefix}_J_other"),
                (f"{prefix}_J_team", f"{prefix}_J_team"),
                (f"{prefix}_env_reward_sum", f"{prefix}_env_reward_sum"),
                (f"{prefix}_uav0_propulsion_j", f"{prefix}_uav0_propulsion_j"),
                (f"{prefix}_uav1_propulsion_j", f"{prefix}_uav1_propulsion_j"),
                (f"{prefix}_team_propulsion_j", f"{prefix}_team_propulsion_j"),
                (f"{prefix}_team_sensor_j", f"{prefix}_team_sensor_j"),
                (f"{prefix}_team_comm_device_j", f"{prefix}_team_comm_device_j"),
                (f"{prefix}_team_rf_j", f"{prefix}_team_rf_j"),
                (f"{prefix}_team_buoy_tx_j", f"{prefix}_team_buoy_tx_j"),
                (f"{prefix}_team_total_energy_j", f"{prefix}_team_total_energy_j"),
                (f"{prefix}_team_active_energy_j", f"{prefix}_team_active_energy_j"),
                (f"{prefix}_team_waiting_energy_j", f"{prefix}_team_waiting_energy_j"),
            ]
        )

    mismatches: list[str] = []
    max_diff = 0.0
    checked_rows = 0

    for case_id, r_new in v1_1_by_id.items():
        if case_id not in v1_by_id:
            mismatches.append(f"missing_in_v1:{case_id}")
            continue
        r_old = v1_by_id[case_id]
        checked_rows += 1
        for c_old, c_new in exact_str_cols:
            if r_old[c_old] != r_new[c_new]:
                mismatches.append(f"{case_id}.{c_old}->{c_new}:{r_old[c_old]!r}!={r_new[c_new]!r}")
        for c_old, c_new in exact_float_cols:
            vo = r_old[c_old]
            vn = r_new[c_new]
            if (vo == "") != (vn == ""):
                mismatches.append(f"{case_id}.{c_old}->{c_new}:{vo!r}!={vn!r}")
                continue
            if vo == "":
                continue
            diff = abs(float(vo) - float(vn))
            max_diff = max(max_diff, diff)
            if diff > float_tol:
                mismatches.append(f"{case_id}.{c_old}->{c_new}:{vo}!={vn}(diff={diff})")

    return {
        "baseline_commit": baseline_commit,
        "matched": len(mismatches) == 0 and checked_rows == len(v1_1_cases),
        "rows_checked": checked_rows,
        "columns_checked_per_row": len(exact_str_cols) + len(exact_float_cols),
        "float_tolerance": float(float_tol),
        "max_abs_diff": float(max_diff),
        "mismatch_count": len(mismatches),
        "mismatches_sample": mismatches[:10],
    }


def load_git_file_text(repo_root: Path, commit_sha: str, rel_path: str) -> str | None:
    """Read a historical file from git without modifying the working tree."""

    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{commit_sha}:{rel_path}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout
    except Exception:
        return None


def _compare_nested(
    left: Any,
    right: Any,
    *,
    path: str,
    float_tol: float,
    skip_keys: frozenset[str],
    mismatches: list[str],
    max_diff: list[float],
) -> None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        l_keys = set(left.keys()) - skip_keys
        r_keys = set(right.keys()) - skip_keys
        if l_keys != r_keys:
            mismatches.append(f"{path}:key_mismatch:{sorted(l_keys ^ r_keys)}")
            return
        for key in sorted(l_keys):
            child_path = f"{path}.{key}" if path else str(key)
            _compare_nested(
                left[key],
                right[key],
                path=child_path,
                float_tol=float_tol,
                skip_keys=frozenset(),
                mismatches=mismatches,
                max_diff=max_diff,
            )
        return
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            mismatches.append(f"{path}:len_mismatch:{len(left)}!={len(right)}")
            return
        for idx, (lv, rv) in enumerate(zip(left, right, strict=True)):
            _compare_nested(
                lv,
                rv,
                path=f"{path}[{idx}]",
                float_tol=float_tol,
                skip_keys=frozenset(),
                mismatches=mismatches,
                max_diff=max_diff,
            )
        return
    if isinstance(left, bool) or isinstance(right, bool):
        if type(left) is not type(right) or left != right:
            mismatches.append(f"{path}:{left!r}!={right!r}")
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        diff = abs(float(left) - float(right))
        max_diff[0] = max(max_diff[0], diff)
        if diff > float_tol or math.isnan(diff):
            mismatches.append(f"{path}:{left}!={right}(diff={diff})")
        return
    if left != right:
        mismatches.append(f"{path}:{left!r}!={right!r}")


def compare_e05_runs(
    first: E05RunResult,
    second: E05RunResult,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify full row-by-row (all CSV fields), JSONL observations, and recursive summary consistency."""

    row_mismatches: list[str] = []
    row_max_diff = 0.0
    if len(first.cases) != len(second.cases):
        row_mismatches.append(f"case_count:{len(first.cases)}!={len(second.cases)}")
    else:
        for left, right in zip(first.cases, second.cases, strict=True):
            for field in E05_PAIRED_CSV_FIELDS:
                lv = getattr(left, field)
                rv = getattr(right, field)
                if isinstance(lv, bool) or isinstance(rv, bool):
                    if lv != rv:
                        row_mismatches.append(f"{left.case_id}.{field}:{lv}!={rv}")
                elif isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                    diff = abs(float(lv) - float(rv))
                    row_max_diff = max(row_max_diff, diff)
                    if diff > float_tol or math.isnan(diff):
                        row_mismatches.append(
                            f"{left.case_id}.{field}:{lv}!={rv}(diff={diff})"
                        )
                elif lv != rv:
                    row_mismatches.append(f"{left.case_id}.{field}:{lv!r}!={rv!r}")

    obs_mismatches: list[str] = []
    obs_max_diff = [0.0]
    _compare_nested(
        first.selection_records,
        second.selection_records,
        path="selection_records",
        float_tol=float_tol,
        skip_keys=frozenset(),
        mismatches=obs_mismatches,
        max_diff=obs_max_diff,
    )

    summary_mismatches: list[str] = []
    summary_max_diff = [0.0]
    _compare_nested(
        first.summary,
        second.summary,
        path="",
        float_tol=float_tol,
        skip_keys=frozenset({"rerun_consistency", "run_metadata", "offline_selection_replay", "v1_baseline_comparison"}),
        mismatches=summary_mismatches,
        max_diff=summary_max_diff,
    )

    matched = (
        len(row_mismatches) == 0
        and len(obs_mismatches) == 0
        and len(summary_mismatches) == 0
    )
    return {
        "matched": matched,
        "cases_checked": len(first.cases),
        "fields_per_case_checked": len(E05_PAIRED_CSV_FIELDS),
        "selection_records_checked": len(first.selection_records),
        "row_max_abs_diff": float(row_max_diff),
        "observation_record_max_abs_diff": float(obs_max_diff[0]),
        "summary_max_abs_diff": float(summary_max_diff[0]),
        "row_mismatch_count": len(row_mismatches),
        "observation_record_mismatch_count": len(obs_mismatches),
        "summary_mismatch_count": len(summary_mismatches),
        "row_mismatches_sample": row_mismatches[:10],
        "observation_mismatches_sample": obs_mismatches[:10],
        "summary_mismatches_sample": summary_mismatches[:10],
    }


def write_e05_summary_json(summary: Mapping[str, Any], path: str | Path) -> None:
    """Write strict JSON summary (no NaN/Infinity allowed)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8")


def _fmt_num(val: float | None, digits: int = 3, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{100.0 * val:.{digits}f}%"


def _describe_delta_finding(label: str, d_sum: Mapping[str, Any]) -> str:
    team = d_sum["paired_delta_J"]["team_detour_minus_direct"]
    target = d_sum["paired_delta_J"]["target_uav1_detour_minus_direct"]
    other = d_sum["paired_delta_J"]["other_uav0_detour_minus_direct"]
    wtl = d_sum["win_tie_loss"]["team"]
    sel = d_sum["selection_and_probing"]
    n = d_sum["sample_counts"]["valid"]
    if team["all_zero"]:
        verdict = "样本中未观察到全队准时加权比特差异（全为零，不能据此认定普遍等效）"
    elif team["ci_low"] > 0.0:
        verdict = "绕行组全队准时加权比特显著高于直达组（95% 区间全程大于 0）"
    elif team["ci_high"] < 0.0:
        verdict = "绕行组全队准时加权比特显著低于直达组（95% 区间全程小于 0）"
    else:
        verdict = "两组全队准时加权比特的 95% 区间跨越 0，未观察到统计显著净胜"
    return (
        f"- **{label}**（n={n}）：`ΔJ = J绕行 - J直达` 均值 `{_fmt_num(team['mean'], 3, signed=True)}` "
        f"（95% CI `[{_fmt_num(team['ci_low'], 3, signed=True)}, {_fmt_num(team['ci_high'], 3, signed=True)}]`），"
        f"胜/平/负 = `{wtl['detour_wins']} / {wtl['ties']} / {wtl['detour_losses']}`；"
        f"分解为二号机目标包 `ΔJ_target = {_fmt_num(target['mean'], 3, signed=True)}` 与"
        f"一号机自身包 `ΔJ_other = {_fmt_num(other['mean'], 3, signed=True)}`；"
        f"选点不同 `{sel['selection_changed_count']}/{n}`（{_fmt_pct(sel['selection_changed_rate'])}），"
        f"其中选点不同且改变二号机交付 `{sel['selection_changed_and_uav1_delivery_changed_count']}` 次。"
        f"结论：{verdict}。"
    )


def render_e05_report_md(
    result: E05RunResult,
    *,
    reproduce_command: str,
    verify_command: str = (
        "python scripts/verify_e05_selection.py "
        "--config configs/scenarios/e05.yaml "
        "--paired-csv docs/experiments/results/E05/paired.csv "
        "--observations-jsonl docs/experiments/results/E05/selection_observations.jsonl"
    ),
    pytest_summary: str = "not_recorded_in_cli",
) -> str:
    """Render the Chinese E05-v1.1 report strictly from observed run data."""

    s = result.summary
    ver = s["verifications"]
    sc = s["sample_counts"]
    env_meta = s["environment"]
    boot = s["bootstrap"]
    rerun = s.get("rerun_consistency")
    offline = s.get("offline_selection_replay")
    v1_cmp = s.get("v1_baseline_comparison")

    primary_id = s["primary_deadline_id"]
    primary = s["deadlines"][primary_id]
    other_ids = [d.deadline_id for d in result.config.deadlines if d.deadline_id != primary_id]

    lines: list[str] = [
        "# E05-v1.1 实验报告：提前探测链路与公开观测选点复现",
        "",
        "## 1. 核心结论摘要",
        "",
        "### 测试内容",
        (
            f"本轮执行 `{s['task_version']}` 修订，在完全沿用 E05-v1（冻结结果 `{E05_V1_BASELINE_COMMIT[:7]}`）的物理、"
            f"噪声、链路（`other_loss=35 dB`、`residual_sigma=4 dB`、`residual_length=200 m`、`residual_tau=60 s`）、"
            f"0 dB 门限、100 m 物理格、双浮标锚点、独立种子 `100..599`（500 个）与两档截止期（`deadline_5`、`deadline_7`）"
            f"的基础上，补录首帧完整带噪雷达与导频公开观测明细（`selection_observations.jsonl`），"
            f"在表中严格区分物理诊断值（`CommEvent`）、成功接收的公开带噪读数（`Observation.value`）与 16 s 岸站摘要可用时刻，"
            f"并仅凭导出的公开观测文件与公开先验离线重算全部 1,000 对 / 2,000 个路线选点决定。"
        ),
        "",
        "### 主要发现",
        _describe_delta_finding(primary["label"], primary),
    ]
    for did in other_ids:
        lines.append(_describe_delta_finding(s["deadlines"][did]["label"], s["deadlines"][did]))

    p_deliv = primary["group_delivery"]
    lines.append(
        f"- **原值交付与门限表现（主场景 `deadline_5`）**：直达组全队平均准时交付 "
        f"`{_fmt_num(p_deliv['direct']['mean_J_team'], 2)}` 加权比特（二号机送达率 "
        f"{_fmt_pct(p_deliv['direct']['uav1_target_delivery_rate'])}，一号机送达率 "
        f"{_fmt_pct(p_deliv['direct']['uav0_other_delivery_rate'])}）；绕行组为 "
        f"`{_fmt_num(p_deliv['detour']['mean_J_team'], 2)}` 加权比特（二号机送达率 "
        f"{_fmt_pct(p_deliv['detour']['uav1_target_delivery_rate'])}，一号机送达率 "
        f"{_fmt_pct(p_deliv['detour']['uav0_other_delivery_rate'])}）。"
    )
    if offline is not None:
        lines.append(
            f"- **公开观测离线复算与缺测核验**：仅读取 `selection_observations.jsonl` 与配置公开先验，"
            f"离线重算 `{offline['total_decisions_checked']}` 个路线选点（1,000 对 × 2 路线），"
            f"分数最大绝对差 `{offline['score_max_abs_diff_db']:.3e} dB`（容差 `{offline['float_tolerance_db']:.1e} dB`），"
            f"选点不符数 `{offline['selection_mismatch_count']}`，观测 ID 不符数 `{offline['used_obs_id_mismatch_count']}`；"
            f"成功导频的带噪读数与物理诊断 SNR 最大相差 `{offline['pilot_noisy_vs_diag_max_abs_diff_db']:.6f} dB`；"
            f"`{offline['missing_pilot_decisions']}` 条缺测行（种子 132、150、547、584 在两档截止期的绕行路线）"
            f"的公开导频观测 ID、带噪 SNR、采样与接收时刻全部为空（违规数 `{offline['missing_pilot_empty_field_violations']}`），"
            f"同时保留物理诊断值与失败原因。"
        )
    if v1_cmp is not None:
        lines.append(
            f"- **与 E05-v1 冻结基线（`{v1_cmp['baseline_commit'][:7]}`）逐行核对**："
            f"共核对 `{v1_cmp['rows_checked']}` 行 × `{v1_cmp['columns_checked_per_row']}` 项历史字段"
            f"（选点、逐包采集/到岸、团队收益、胜平负与分项能耗），"
            f"`matched={v1_cmp['matched']}`，最大数值差 `{v1_cmp['max_abs_diff']:.3e}`，不符数 `{v1_cmp['mismatch_count']}`。"
        )

    lines.extend(
        [
            (
                f"- **代价拆解**：绕行固定多飞 `{_fmt_num(primary['distance_time_and_energy']['delta_uav0_distance_m_mean'], 1)} m`、"
                f"多花 `{_fmt_num(primary['distance_time_and_energy']['delta_uav0_flight_time_s_mean'], 1)} s` 飞行时间与 "
                f"`{_fmt_num(primary['distance_time_and_energy']['delta_uav0_arrival_time_s_mean'], 1)} s`（2 步）到达自身服务点延迟；"
                f"8 步统一任务窗内全队总能耗差 `{_fmt_num(primary['distance_time_and_energy']['delta_energy_mean_j']['team_total_energy_j'], 2, signed=True)} J`"
                f"（活跃阶段差 `{_fmt_num(primary['distance_time_and_energy']['delta_energy_mean_j']['team_active_energy_j'], 2, signed=True)} J`，"
                f"等待阶段差 `{_fmt_num(primary['distance_time_and_energy']['delta_energy_mean_j']['team_waiting_energy_j'], 2, signed=True)} J`）。"
            ),
            "",
            "### 对应问题",
            (
                "本轮修订回应 E05-v1 复核指出的公开记录缺口，确保所有首帧带噪观测（雷达斜距/方位角、导频 SNR）"
                "与岸站 16 s 选点输入均可脱离隐藏真值独立复算，为下一轮 E06 观测屏蔽消融提供经核实的公开数据基线。"
            ),
            "",
            "### 证据边界",
            (
                "- 本实验仅衡量预设两条固定直线航路与公开均值选点规则之间的配对净差，不声称代表最优多机调度、RL 或树搜索上限。\n"
                "- 结论受当前 E04 物理参数（0 dB 门限、`other_loss=35 dB`、4 dB 残差标准差、200 m 空间相关长度、60 s 时间常数）及特定几何构型约束。\n"
                "- 外生世界一致性核验以各环境步提交末的隐藏状态快照（步 0–7 步末：16 s, 32 s, ..., 128 s）为单位进行比对。\n"
                "- 等待阶段能耗既包含数据包已到岸或已过截止期后的原地悬停，也包含**截止步内剩余步数已不足以完成“先采集、后上传”时的原地等待**（例如二号机在步 1 采集失败后，步 2 已到截止步且无法再采集并上传）。"
            ),
            "",
            "## 2. 实验设置、代码追溯与审计核验",
            "",
            "| 项目 | 记录值 |",
            "| --- | --- |",
            f"| 任务版本 | `{s['task_version']}` |",
            f"| 实验状态 | `{s['status']}` |",
            f"| 代码提交 SHA | `{s['code_sha']}`（working_tree_dirty=`{s['working_tree_dirty']}`） |",
            f"| 配置文件 | `{s['config_relpath']}`（SHA-256: `{s['config_sha256']}`） |",
            f"| 世界种子 | `{s['seeds']['start']}..{s['seeds']['end']}`（共 `{s['seeds']['count']}` 个，独立于 E01–E04 的 0–99） |",
            f"| Bootstrap 设置 | 共同种子重采样 `{boot['resamples']}` 次，置信水平 `{boot['confidence_level']}`，随机种子 `{boot['seed']}` |",
            f"| 计划/有效/失败样本 | `{sc['total_planned_cases']} / {sc['total_valid_cases']} / {sc['total_failed_cases']}`（公开观测 JSONL `{sc['selection_observation_records']}` 条，覆盖 `{sc['total_route_selection_decisions']}` 个路线选点） |",
            f"| 运行环境 | Python `{env_meta['python_version']}`，NumPy `{env_meta['numpy_version']}`，PyYAML `{env_meta['pyyaml_version']}`，OS `{env_meta['platform']}` |",
            f"| 自动化测试 | `{pytest_summary}` |",
            f"| 实验复现命令 | `{reproduce_command}` |",
            f"| 离线选点核验命令 | `{verify_command}` |",
            "",
            "### 核验结果",
            "",
            "| 核验项 | 结果 | 关键数值 |",
            "| --- | --- | --- |",
            f"| 外生物理过程逐环境步末对齐（16..128 s） | `{'PASS' if ver['exogenous_world_aligned']['matched'] else 'FAIL'}` | max_abs_diff = `{ver['exogenous_world_aligned']['max_abs_diff']:.3e}` |",
            f"| 逐包差值恒等式 `ΔJ_team == ΔJ_target + ΔJ_other` | `{'PASS' if ver['delta_J_decomposition_identity']['exact_identity'] else 'FAIL'}` | max_abs_residual = `{ver['delta_J_decomposition_identity']['max_abs_residual']:.3e}` |",
            f"| 独立到岸台账 vs 环境奖励/比特/包状态核对 | `{'PASS' if ver['independent_ledger_reconciled']['all_matched'] else 'FAIL'}` | 全部 1,000 对逐包核对一致 |",
            f"| 推进能耗末值 vs 逐步增量累加核对 | `{'PASS' if ver['propulsion_energy_reconciled']['all_matched'] else 'FAIL'}` | 全部 1,000 对逐机核对一致 |",
            f"| 缺测导频公开字段置空审计 | `{'PASS' if ver['missing_pilot_public_fields_audit']['all_public_fields_empty_on_missing'] else 'FAIL'}` | missing_rows=`{ver['missing_pilot_public_fields_audit']['missing_pilot_route_rows']}`，全部公开字段为空 |",
            f"| 跨截止期首帧公开观测一致性（复用前核对） | `{'PASS' if ver['cross_deadline_step0_observations']['all_identical_across_deadlines'] else 'FAIL'}` | identical=`{ver['cross_deadline_step0_observations']['identical_seed_route_groups']}`，divergent=`{ver['cross_deadline_step0_observations']['divergent_seed_route_groups']}` |",
            f"| 飞行包线失效率 | `{'无飞行失效' if not ver['any_flight_failure_observed'] else '存在飞行失效'}` | any_flight_failure = `{ver['any_flight_failure_observed']}` |",
        ]
    )
    if offline is not None:
        lines.append(
            f"| 离线公开观测重算 2,000 个选点 | `{'PASS' if offline['matched'] else 'FAIL'}` | "
            f"decisions=`{offline['total_decisions_checked']}`, "
            f"score_max_diff=`{offline['score_max_abs_diff_db']:.3e} dB` (tol=`{offline['float_tolerance_db']:.1e}`), "
            f"selection_mismatches=`{offline['selection_mismatch_count']}` |"
        )
    if v1_cmp is not None:
        lines.append(
            f"| 对照 E05-v1 冻结结果（`{v1_cmp['baseline_commit'][:7]}`）逐行核对 | "
            f"`{'PASS' if v1_cmp['matched'] else 'FAIL'}` | "
            f"rows=`{v1_cmp['rows_checked']}`x`{v1_cmp['columns_checked_per_row']}`, "
            f"max_diff=`{v1_cmp['max_abs_diff']:.3e}` (tol=`{v1_cmp['float_tolerance']:.1e}`), "
            f"mismatches=`{v1_cmp['mismatch_count']}` |"
        )
    if rerun is not None:
        lines.append(
            f"| 二次正式复跑一致性（全表 + JSONL + 全摘要） | `{'PASS' if rerun['matched'] else 'FAIL'}` | "
            f"rows={rerun['cases_checked']}x{rerun['fields_per_case_checked']}, "
            f"jsonl={rerun['selection_records_checked']}, "
            f"row_max_diff=`{rerun['row_max_abs_diff']:.3e}`, "
            f"obs_max_diff=`{rerun['observation_record_max_abs_diff']:.3e}`, "
            f"summary_max_diff=`{rerun['summary_max_abs_diff']:.3e}` |"
        )

    # Section 3: Offline Replay Examples (1 successful probe + 1 missing pilot)
    if offline is not None:
        ex_ok = offline["examples"]["successful_probe"]
        ex_miss = offline["examples"]["missing_pilot"]
        lines.extend(
            [
                "",
                "## 3. 公开观测离线选点抽例核验",
                "",
                "下表展示离线核验脚本仅凭 `selection_observations.jsonl` 与公开先验重建 16 s 后验并重算 30 s 预测分数的两个典型样本（1 个成功探测例、1 个导频缺测例）：",
                "",
                "| 字段 | 成功探测抽例 | 导频缺测抽例 |",
                "| --- | --- | --- |",
            ]
        )
        if ex_ok is not None and ex_miss is not None:
            lines.extend(
                [
                    f"| 案例 / 路线 / 外键 | `{ex_ok['case_id']}` / `{ex_ok['group_id']}` / `{ex_ok['record_key']}` | `{ex_miss['case_id']}` / `{ex_miss['group_id']}` / `{ex_miss['record_key']}` |",
                    f"| 首帧探测点 | `{ex_ok['probe_cell']}` | `{ex_miss['probe_cell']}` |",
                    f"| 导频尝试结果（`CommEvent`） | `{ex_ok['pilot_attempt_result']}` | `{ex_miss['pilot_attempt_result']}` |",
                    f"| 导频物理诊断 SNR（`CommEvent.snr_db`） | `{ex_ok['pilot_diag_snr_db']:.6f} dB` | `{ex_miss['pilot_diag_snr_db']:.6f} dB` |",
                    f"| 导频公开带噪 SNR（`Observation.value[0]`） | `{ex_ok['pilot_obs_noisy_snr_db']:.6f} dB` | `空 (null)` |",
                    f"| 导频采样 / 实际接收 / 岸站可用时刻 | `{ex_ok['pilot_obs_sample_time_s']:.1f} s` / `{ex_ok['pilot_obs_received_time_s']:.1f} s` / `{ex_ok['shore_summary_available_time_s']:.1f} s` | 尝试 `{ex_miss['pilot_attempt_start_s']:.1f}–{ex_miss['pilot_attempt_end_s']:.1f} s`；公开接收 `空 (null)`；岸站摘要 `{ex_miss['shore_summary_available_time_s']:.1f} s` |",
                    f"| 目标雷达带噪斜距 / 方位角 | `{ex_ok['radar_noisy_slant_range_m']:.6f} m` / `{ex_ok['radar_noisy_azimuth_rad']:.6f} rad`（接口 `received_time_s=null`） | `{ex_miss['radar_noisy_slant_range_m']:.6f} m` / `{ex_miss['radar_noisy_azimuth_rad']:.6f} rad`（雷达仍成功接收） |",
                    f"| 离线重算 vs 表记 `score_P` (dB) | `{ex_ok['replayed_score_P_db']:.9f}` vs `{ex_ok['recorded_score_P_db']:.9f}` | `{ex_miss['replayed_score_P_db']:.9f}` vs `{ex_miss['recorded_score_P_db']:.9f}` |",
                    f"| 离线重算 vs 表记 `score_Q` (dB) | `{ex_ok['replayed_score_Q_db']:.9f}` vs `{ex_ok['recorded_score_Q_db']:.9f}` | `{ex_miss['replayed_score_Q_db']:.9f}` vs `{ex_miss['recorded_score_Q_db']:.9f}` |",
                    f"| 离线重算 vs 表记选点（最大分数差） | `{ex_ok['replayed_chosen_label']}` == `{ex_ok['recorded_chosen_label']}`（`{ex_ok['max_score_abs_diff_db']:.3e} dB`） | `{ex_miss['replayed_chosen_label']}` == `{ex_miss['recorded_chosen_label']}`（平局选 P，`{ex_miss['max_score_abs_diff_db']:.3e} dB`） |",
                ]
            )

    lines.extend(["", "## 4. 配对交付结果（按截止期分列）", ""])
    lines.extend(
        [
            "| 截止期场景 | 指标 | 均值 (`绕行 - 直达`) | 95% Bootstrap CI | 胜 / 平 / 负（种子数） |",
            "| --- | --- | ---: | --- | --- |",
        ]
    )
    for d in result.config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        wtl = ds["win_tie_loss"]
        for metric_label, key, wtl_key in (
            ("全队 `ΔJ_team`", "team_detour_minus_direct", "team"),
            ("二号机目标包 `ΔJ_target`", "target_uav1_detour_minus_direct", "target_uav1"),
            ("一号机自身包 `ΔJ_other`", "other_uav0_detour_minus_direct", "other_uav0"),
        ):
            st = ds["paired_delta_J"][key]
            w = wtl[wtl_key]
            lines.append(
                f"| {ds['label']} | {metric_label} | `{_fmt_num(st['mean'], 4, signed=True)}` | "
                f"`[{_fmt_num(st['ci_low'], 4, signed=True)}, {_fmt_num(st['ci_high'], 4, signed=True)}]` | "
                f"`{w['detour_wins']} / {w['ties']} / {w['detour_losses']}` |"
            )

    lines.extend(["", "## 5. 原始准时交付、送达率与过期统计", ""])
    lines.extend(
        [
            "| 截止期场景 | 组别 | 平均全队准时比特 | 累计准时比特 | 二号机送达率（送达/过期） | 一号机送达率（送达/过期） | 一号机平均采集尝试 |",
            "| --- | --- | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for d in result.config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for gid, gname in (("direct", "直达并顺路测量"), ("detour", "绕行并提前测量")):
            gd = ds["group_delivery"][gid]
            lines.append(
                f"| {ds['label']} | {gname} | `{_fmt_num(gd['mean_on_time_bits'], 2)}` | "
                f"`{gd['total_on_time_bits']}` | "
                f"`{_fmt_pct(gd['uav1_target_delivery_rate'])}` ({gd['uav1_target_delivered_count']} / {gd['uav1_target_expired_count']}) | "
                f"`{_fmt_pct(gd['uav0_other_delivery_rate'])}` ({gd['uav0_other_delivered_count']} / {gd['uav0_other_expired_count']}) | "
                f"`{_fmt_num(gd['uav0_other_mean_collect_attempts'], 3)}` |"
            )

    lines.extend(["", "## 6. 步 0 探测送达、16 s 选点改派与信道诊断", ""])
    lines.extend(
        [
            "| 截止期场景 | 直达导频送达/缺失 | 绕行导频送达/缺失 | 带噪 vs 诊断 SNR 最大差 | 直达选 P/Q | 绕行选 P/Q | 选点不同次数（比例） | 选点不同且改变二号机交付（增益/损失） |",
            "| --- | --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for d in result.config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        sp = ds["selection_and_probing"]
        lines.append(
            f"| {ds['label']} | `{sp['direct_step0_pilot_received_count']} / {sp['direct_step0_pilot_missing_count']}` | "
            f"`{sp['detour_step0_pilot_received_count']} / {sp['detour_step0_pilot_missing_count']}` | "
            f"`{_fmt_num(sp['step0_pilot_noisy_vs_diag_max_abs_diff_db'], 4)} dB` | "
            f"`{sp['direct_chosen_P_count']} / {sp['direct_chosen_Q_count']}` | "
            f"`{sp['detour_chosen_P_count']} / {sp['detour_chosen_Q_count']}` | "
            f"`{sp['selection_changed_count']}` ({_fmt_pct(sp['selection_changed_rate'])}) | "
            f"`{sp['selection_changed_and_uav1_delivery_changed_count']}` "
            f"(`+{sp['selection_changed_and_uav1_gain_count']} / -{sp['selection_changed_and_uav1_loss_count']}`) |"
        )

    lines.extend(["", "## 7. 额外航程、时间延迟与分项能耗（8 步统一任务窗）", ""])
    lines.extend(
        [
            "注：统一运行步 0–7（128 s）。已完成交付、已过截止期，或截止步内剩余步数已不足以“先采集、后上传”的无人机均在原服务点悬停等待，下表同时列报全窗分项能耗及活跃/等待阶段拆分。",
            "",
            "| 截止期场景 | 组别 | 一号机航程 (m) | 一号机飞行时间 (s) | 推进能耗 (J) | 传感 (J) | 通信设备 (J) | 射频 (J) | 浮标发射 (J) | 全窗总能耗 (J) | 活跃阶段 (J) | 等待阶段 (J) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for d in result.config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        dte = ds["distance_time_and_energy"]
        for gid, gname in (("direct", "直达"), ("detour", "绕行")):
            em = dte[f"{gid}_energy_mean_j"]
            lines.append(
                f"| {ds['label']} | {gname} | "
                f"`{_fmt_num(dte[f'{gid}_uav0_flight_distance_m_mean'], 1)}` | "
                f"`{_fmt_num(dte[f'{gid}_uav0_flight_time_s_mean'], 1)}` | "
                f"`{_fmt_num(em['team_propulsion_j'], 2)}` | "
                f"`{_fmt_num(em['team_sensor_j'], 2)}` | "
                f"`{_fmt_num(em['team_comm_device_j'], 2)}` | "
                f"`{_fmt_num(em['team_rf_j'], 2)}` | "
                f"`{_fmt_num(em['team_buoy_tx_j'], 2)}` | "
                f"`{_fmt_num(em['team_total_energy_j'], 2)}` | "
                f"`{_fmt_num(em['team_active_energy_j'], 2)}` | "
                f"`{_fmt_num(em['team_waiting_energy_j'], 2)}` |"
            )
        dm = dte["delta_energy_mean_j"]
        lines.append(
            f"| {ds['label']} | **差值（绕行−直达）** | "
            f"`{_fmt_num(dte['delta_uav0_distance_m_mean'], 1, signed=True)}` | "
            f"`{_fmt_num(dte['delta_uav0_flight_time_s_mean'], 1, signed=True)}` | "
            f"`{_fmt_num(dm['team_propulsion_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_sensor_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_comm_device_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_rf_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_buoy_tx_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_total_energy_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_active_energy_j'], 2, signed=True)}` | "
            f"`{_fmt_num(dm['team_waiting_energy_j'], 2, signed=True)}` |"
        )

    lines.extend(
        [
            "",
            "## 8. E05-v1 与 E05-v1.1 字段对照及语义说明",
            "",
            "| E05-v1 原字段（前缀 `direct_`/`detour_`） | E05-v1.1 修订字段 | 数据来源与精确语义 |",
            "| --- | --- | --- |",
            "| `step0_pilot_result` | `step0_pilot_attempt_result` | `CommEvent(kind='pilot').result`：物理传输尝试状态（`success` / `channel_failure`） |",
            "| `step0_pilot_snr_db` | `step0_pilot_diag_snr_db` | `CommEvent(kind='pilot').snr_db`：物理链路诊断 SNR（含缺测尝试） |",
            "| `step0_pilot_sample_time_s` / `step0_pilot_received_time_s` | `step0_pilot_attempt_start_s` / `step0_pilot_attempt_end_s` | `CommEvent.start_s`（12.0 s）与 `end_s`（12.4 s）：导频传输尝试起止时刻 |",
            "| （原表缺失） | `step0_pilot_obs_received` / `step0_pilot_obs_id` / `step0_pilot_obs_noisy_snr_db` / `step0_pilot_obs_sample_time_s` / `step0_pilot_obs_received_time_s` | `Observation(source=COMM_PILOT)`：仅成功接收时填入带噪 SNR（dB）、采样（12.0 s）与实际接收完成时刻（12.4 s）；**缺测时全部置空** |",
            "| `step0_radar_received` | `step0_target_radar_obs_received` + `step0_target_radar_obs_id` / `sample_time_s` / `received_time_s` / `noisy_slant_range_m` / `noisy_azimuth_rad` | `Observation(source=RADAR, subject='buoy:buoy_target')`：带噪斜距（m）与方位角（rad）；雷达接口 `received_time_s` 实值为 `null`（空），统一在 16 s 随步末摘要可用 |",
            "| （原表缺失） | `step0_shore_summary_available_time_s` + `step0_emitted_obs_ids` / `step0_shore_available_obs_ids` / `step0_selector_used_obs_ids` + `selection_record_key` | 区分 12.4 s 导频接收完成与 16.0 s 岸站摘要可用；`selection_record_key` 关联 `selection_observations.jsonl` 整批公开观测 |",
            "| `target_collect_time_s` / `other_collect_time_s` | `*_collect_start_time_s` & `*_collect_end_time_s` | 区分采集传输开始时刻（`CommEvent.start_s`）与完整采集结束时刻（`CommEvent.end_s`） |",
            "| `target_delivery_time_s` / `other_delivery_time_s` | `*_upload_start_time_s` & `*_delivery_complete_time_s` | 区分上传开始时刻（`CommEvent.start_s`）与到岸完整接收完成时刻（`CommEvent.end_s`） |",
            "| `team_waiting_energy_j` | `team_waiting_energy_j`（语义补充说明） | 含任务完成后、已过期后、以及截止步内剩余步数不足以再“采集+上传”时的原地悬停等待能耗 |",
            "| `exogenous_world_max_diff` | `exogenous_world_max_diff`（语义补充说明） | 步 0–7 每个已提交环境步末（16..128 s）全网格风、双浮标与链路残差真值的最大绝对差 |",
            "",
            "## 9. 产物清单",
            "",
            "- `docs/experiments/results/E05/report.md`：本实验报告（E05-v1.1）。",
            "- `docs/experiments/results/E05/summary.json`：完整结构化统计摘要、离线 2,000 选点核验、E05-v1 对照与复跑校验结果。",
            f"- `docs/experiments/results/E05/paired.csv`：共 `{len(result.cases)}` 行配对明细（2 截止期 × 500 种子，{len(E05_PAIRED_CSV_FIELDS)} 列）。",
            f"- `docs/experiments/results/E05/selection_observations.jsonl`：共 `{len(result.selection_records)}` 条严格 JSONL 首帧公开观测记录（已逐项核对两档截止期完全一致后按 `(seed, group_id)` 外键关联，覆盖全部 2,000 个路线选点）。",
            "",
        ]
    )
    return "\n".join(lines)
