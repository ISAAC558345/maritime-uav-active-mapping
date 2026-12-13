"""E08-v1: Control message timing study (uplink summary late vs downlink command late).

Evaluates three control-timing arms over the exact E05–E07 physical worlds
(seeds 100..599, 2 fixed UAV-0 routes ``detour`` and ``direct``, 2 deadlines
``deadline_5`` and ``deadline_7``, totaling 2,000 paired units / 6,000 rollouts):

- ``both_timely``: step-0 summary arrives at shore at 16.0 s; shore command
  arrives at UAV-1 at 16.0 s (regresses frozen E07 ``both_visible``).
- ``uplink_late``: entire step-0 UAV-0 summary (including ``buoy_other`` radar
  in ``direct``) arrives at shore at 17.0 s (> 16.0 s); shore selects without
  step-0 observations (tie -> P) and sends command arriving at 16.0 s.
- ``downlink_late``: step-0 summary arrives at shore at 16.0 s; shore computes
  the exact timely selection (P or Q) and sends command at 16.0 s, which arrives
  at UAV-1 at 17.0 s (> 16.0 s); UAV-1 locks its preloaded fallback P at 16.0 s
  while recording onboard receipt of the late command at 17.0 s.

Historical radar forwarding follows explicit message causality: shore forwards
actual step-0 radar(s) only after receiving UAV-0's summary, subject to the
arm's downlink delay, and UAV-1 only uses radars available on board by sense end
(28.0 s on step 1).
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
    GridCoord,
    JointAction,
    MapLayerKind,
    Move,
    Observation,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    UAVAction,
    UAVMode,
    format_buoy_subject,
)
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.envs.mission_env import PhasedMissionEnv
from maritime_uav.experiments.e01_cross_uav_reuse import (
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _repo_relative_path,
)
from maritime_uav.experiments.e05_detour_delivery import (
    DeadlineCondition,
    E05Config,
    PacketLedgerRecord,
    ServiceCellDecision,
    _compare_nested,
    _coord_label,
    _finalize_packet_ledger,
    _fmt_num,
    _fmt_pct,
    _max_world_snapshot_diff,
    _uav_action,
    _update_independent_ledger,
    align_buoy_from_public_radars,
    build_e05_scenario,
    deserialize_public_observation,
    load_e05_config,
    load_git_file_text,
    read_e05_selection_observations_jsonl,
    select_service_cell_public,
)
from maritime_uav.experiments.e06_selection_ablation import RouteCondition
from maritime_uav.experiments.e07_layer_ablation import _bootstrap_vector_bundle
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.world import PhysicalSnapshot

E08_ARM_IDS: tuple[str, ...] = ("both_timely", "uplink_late", "downlink_late")
E07_BASELINE_COMMIT = "3a1700db18bf29bc75e0db5ffe302ced8cbfb344"
E05_V1_1_BASELINE_COMMIT = "a1ea2ad42ac08f28508cb45a4d182e0de382d8fe"


@dataclass(frozen=True, slots=True)
class ControlTimingArmSpec:
    """Timing specification for one E08 control-link arm."""

    arm_id: str
    label: str
    uplink_delay_s: float
    downlink_delay_s: float


@dataclass(frozen=True, slots=True)
class E08Config:
    """Validated E08 experiment configuration."""

    task_version: str
    experiment_id: str
    description: str
    config_relpath: str
    config_sha256: str
    e05_config: E05Config
    e05_baseline_commit: str
    e07_baseline_commit: str
    e05_observations_jsonl_relpath: str
    e07_paired_csv_relpath: str
    float_tolerance: float
    primary_deadline_id: str
    primary_route_id: str
    decision_time_s: float
    fallback_service_cell_label: str
    routes: tuple[RouteCondition, ...]
    arms: dict[str, ControlTimingArmSpec]


@dataclass(frozen=True, slots=True)
class ForwardedRadarMessage:
    """Explicit message record for one radar observation delivered to a receiver UAV."""

    observation: Observation
    source_uav_id: str
    sample_time_s: float
    shore_arrival_time_s: float | None
    forward_sent_time_s: float | None
    uav_available_time_s: float


@dataclass(frozen=True, slots=True)
class E08AlignmentRecord:
    """Live beam-alignment record capturing radar IDs, sources, sample times, and onboard availability."""

    step: int
    uav_id: str
    buoy_id: str
    slot_time_s: float
    sense_end_cutoff_s: float
    used_obs_ids: tuple[str, ...]
    used_sources: tuple[str, ...]
    used_sample_times_s: tuple[float, ...]
    used_avail_times_s: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class E08ArmRunRecord:
    """Complete execution, control-message timeline, and delivery record for one E08 arm."""

    arm_id: str
    deadline_id: str
    route_id: str
    seed: int
    probe_cell: GridCoord
    # Step-0 physical observations & timing
    step0_pilot_attempt_result: str
    step0_pilot_diag_snr_db: float | None
    step0_pilot_obs_received: bool
    step0_target_radar_obs_received: bool
    step0_radar_sample_time_s: float | None
    step0_pilot_sample_time_s: float | None
    step0_pilot_uav_rx_time_s: float | None
    step0_emitted_obs_ids: tuple[str, ...]
    # Control-message timeline
    summary_generated_time_s: float
    summary_shore_arrival_time_s: float
    summary_received_by_16s: bool
    shore_received_at_16s_obs_ids: tuple[str, ...]
    shore_used_obs_ids: tuple[str, ...]
    shore_decision: ServiceCellDecision
    cmd_sent_time_s: float
    cmd_uav1_arrival_time_s: float
    cmd_received_onboard: bool
    cmd_applied_at_16s: bool
    exec_source: str
    fallback_reason: str
    flown_label: str
    flown_cell: GridCoord
    # Historical shared radar forwarding timeline
    shared_radar_forward_sent_time_s: float | None
    shared_radar_uav1_avail_time_s: float | None
    # Collection alignment & packets
    target_align_obs_ids: tuple[str, ...]
    target_align_details: str
    target_align_used_shared_radar: bool
    target_align_used_local_radar: bool
    other_align_details: str
    other_align_used_local_radar: bool
    target_packet: PacketLedgerRecord
    other_packet: PacketLedgerRecord
    j_team: float
    env_reward_sum: float
    delivered_bits_sum: int
    ledger_reconciled: bool
    # Energies
    step0_pre_selection_total_energy_j: float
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
    propulsion_reconciled: bool
    any_flight_failure: bool
    world_snapshots: tuple[PhysicalSnapshot, ...]
    status: str
    failure_reason: str


@dataclass(frozen=True, slots=True)
class E08PairedCase:
    """One three-arm E08 row for ``(deadline_id, route_id, seed)``."""

    case_id: str
    deadline_id: str
    route_id: str
    seed: int
    uav0_deadline_step: int
    uav1_deadline_step: int
    e05_selection_record_key: str
    probe_cell: str
    step0_pilot_attempt_result: str
    step0_pilot_obs_received: bool
    step0_target_radar_obs_received: bool
    step0_radar_sample_time_s: float | None
    step0_pilot_sample_time_s: float | None
    step0_pilot_uav_rx_time_s: float | None
    step0_emitted_obs_ids: str
    step0_pre_selection_total_energy_j: float
    pre_selection_all_arms_identical: bool
    pre_selection_energy_max_diff_j: float
    # both_timely
    both_timely_summary_shore_arrival_s: float
    both_timely_shore_used_obs_ids: str
    both_timely_score_P_db: float
    both_timely_score_Q_db: float
    both_timely_shore_chosen_label: str
    both_timely_cmd_uav1_arrival_s: float
    both_timely_cmd_applied: bool
    both_timely_exec_source: str
    both_timely_fallback_reason: str
    both_timely_flown_label: str
    both_timely_flown_cell: str
    both_timely_shared_radar_uav1_avail_s: float | None
    both_timely_target_align_obs_ids: str
    both_timely_target_align_details: str
    both_timely_target_collected: bool
    both_timely_target_collect_snr_db: float | None
    both_timely_target_delivered_on_time: bool
    both_timely_target_delivery_step: int | None
    both_timely_target_delivery_complete_time_s: float | None
    both_timely_J_target: float
    both_timely_other_delivered_on_time: bool
    both_timely_other_delivery_complete_time_s: float | None
    both_timely_J_other: float
    both_timely_J_team: float
    both_timely_team_propulsion_j: float
    both_timely_team_sensor_j: float
    both_timely_team_comm_device_j: float
    both_timely_team_rf_j: float
    both_timely_team_buoy_tx_j: float
    both_timely_team_total_energy_j: float
    both_timely_team_active_energy_j: float
    both_timely_team_waiting_energy_j: float
    # uplink_late
    uplink_late_summary_shore_arrival_s: float
    uplink_late_shore_used_obs_ids: str
    uplink_late_score_P_db: float
    uplink_late_score_Q_db: float
    uplink_late_shore_chosen_label: str
    uplink_late_cmd_uav1_arrival_s: float
    uplink_late_cmd_applied: bool
    uplink_late_exec_source: str
    uplink_late_fallback_reason: str
    uplink_late_flown_label: str
    uplink_late_flown_cell: str
    uplink_late_shared_radar_uav1_avail_s: float | None
    uplink_late_target_align_obs_ids: str
    uplink_late_target_align_details: str
    uplink_late_target_collected: bool
    uplink_late_target_collect_snr_db: float | None
    uplink_late_target_delivered_on_time: bool
    uplink_late_target_delivery_step: int | None
    uplink_late_target_delivery_complete_time_s: float | None
    uplink_late_J_target: float
    uplink_late_other_delivered_on_time: bool
    uplink_late_other_delivery_complete_time_s: float | None
    uplink_late_J_other: float
    uplink_late_J_team: float
    uplink_late_team_propulsion_j: float
    uplink_late_team_sensor_j: float
    uplink_late_team_comm_device_j: float
    uplink_late_team_rf_j: float
    uplink_late_team_buoy_tx_j: float
    uplink_late_team_total_energy_j: float
    uplink_late_team_active_energy_j: float
    uplink_late_team_waiting_energy_j: float
    # downlink_late
    downlink_late_summary_shore_arrival_s: float
    downlink_late_shore_used_obs_ids: str
    downlink_late_score_P_db: float
    downlink_late_score_Q_db: float
    downlink_late_shore_chosen_label: str
    downlink_late_cmd_uav1_arrival_s: float
    downlink_late_cmd_applied: bool
    downlink_late_exec_source: str
    downlink_late_fallback_reason: str
    downlink_late_flown_label: str
    downlink_late_flown_cell: str
    downlink_late_shared_radar_uav1_avail_s: float | None
    downlink_late_target_align_obs_ids: str
    downlink_late_target_align_details: str
    downlink_late_target_collected: bool
    downlink_late_target_collect_snr_db: float | None
    downlink_late_target_delivered_on_time: bool
    downlink_late_target_delivery_step: int | None
    downlink_late_target_delivery_complete_time_s: float | None
    downlink_late_J_target: float
    downlink_late_other_delivered_on_time: bool
    downlink_late_other_delivery_complete_time_s: float | None
    downlink_late_J_other: float
    downlink_late_J_team: float
    downlink_late_team_propulsion_j: float
    downlink_late_team_sensor_j: float
    downlink_late_team_comm_device_j: float
    downlink_late_team_rf_j: float
    downlink_late_team_buoy_tx_j: float
    downlink_late_team_total_energy_j: float
    downlink_late_team_active_energy_j: float
    downlink_late_team_waiting_energy_j: float
    # Paired contrasts (late - both_timely) & structural audits
    delta_J_team_uplink_late_minus_timely: float
    delta_J_target_uplink_late_minus_timely: float
    delta_J_other_uplink_late_minus_timely: float
    delta_J_team_downlink_late_minus_timely: float
    delta_J_target_downlink_late_minus_timely: float
    delta_J_other_downlink_late_minus_timely: float
    uplink_late_shore_differs_from_timely: bool
    uplink_late_flown_differs_from_timely: bool
    downlink_late_shore_matches_timely: bool
    downlink_late_shore_vs_flown_mismatch: bool
    downlink_late_flown_differs_from_timely: bool
    late_arms_same_flown_outcome_and_energy_exact: bool
    late_arms_same_flown_max_diff: float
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

        return {field: fmt(getattr(self, field)) for field in E08_PAIRED_CSV_FIELDS}


E08_PAIRED_CSV_FIELDS: tuple[str, ...] = tuple(E08PairedCase.__dataclass_fields__.keys())


@dataclass(frozen=True, slots=True)
class E08RunResult:
    """In-memory result of a complete E08 run."""

    config: E08Config
    cases: tuple[E08PairedCase, ...]
    summary: dict[str, Any]


def load_e08_config(
    config_path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E08Config:
    """Load and validate ``configs/scenarios/e08.yaml``."""

    path = Path(config_path).resolve()
    raw_bytes = path.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PhysicalConfigError("E08 config root must be a YAML mapping")

    refs = doc.get("references")
    if not isinstance(refs, Mapping):
        raise PhysicalConfigError("E08 config missing references section")
    base_root = repo_root if repo_root is not None else path.parents[2]
    e05_config = load_e05_config(
        base_root / str(refs["e05_config_path"]),
        repo_root=base_root,
        seed_count_override=seed_count_override,
        bootstrap_resamples_override=bootstrap_resamples_override,
    )

    ev = doc.get("evaluation")
    if not isinstance(ev, Mapping):
        raise PhysicalConfigError("E08 config missing evaluation section")
    routes = tuple(
        RouteCondition(route_id=str(item["id"]), label=str(item["label"]))
        for item in ev["routes"]
    )
    arms_raw = ev.get("arms")
    if not isinstance(arms_raw, Mapping):
        raise PhysicalConfigError("E08 config missing evaluation.arms")
    arms: dict[str, ControlTimingArmSpec] = {}
    for arm_id in E08_ARM_IDS:
        item = arms_raw[arm_id]
        arms[arm_id] = ControlTimingArmSpec(
            arm_id=arm_id,
            label=str(item["label"]),
            uplink_delay_s=float(item["uplink_delay_s"]),
            downlink_delay_s=float(item["downlink_delay_s"]),
        )

    return E08Config(
        task_version=str(doc["task_version"]),
        experiment_id=str(doc["experiment_id"]),
        description=str(doc.get("description", "")),
        config_relpath=_repo_relative_path(path, base_root),
        config_sha256=config_sha256,
        e05_config=e05_config,
        e05_baseline_commit=str(refs["e05_baseline_commit"]),
        e07_baseline_commit=str(refs["e07_baseline_commit"]),
        e05_observations_jsonl_relpath=str(refs["e05_observations_jsonl"]),
        e07_paired_csv_relpath=str(refs["e07_paired_csv"]),
        float_tolerance=float(refs.get("float_tolerance", 1e-12)),
        primary_deadline_id=str(ev["primary_deadline_id"]),
        primary_route_id=str(ev["primary_route_id"]),
        decision_time_s=float(ev["decision_time_s"]),
        fallback_service_cell_label=str(ev["fallback_service_cell_label"]),
        routes=routes,
        arms=arms,
    )


def expected_e08_keys(config: E08Config) -> set[tuple[str, str, int]]:
    """Generate the complete expected ``(deadline_id, route_id, seed)`` key set from config."""

    return {
        (d.deadline_id, rt.route_id, seed)
        for d in config.e05_config.deadlines
        for rt in config.routes
        for seed in config.e05_config.seeds
    }


def _format_align_details(rec: E08AlignmentRecord | None) -> str:
    if rec is None:
        return ""
    return ";".join(
        f"{src}@sample={ts:.1f}s,avail={ta:.1f}s"
        for src, ts, ta in zip(
            rec.used_sources, rec.used_sample_times_s, rec.used_avail_times_s, strict=True
        )
    )


def run_e08_arm(
    config: E08Config,
    deadline: DeadlineCondition,
    route: RouteCondition,
    arm: ControlTimingArmSpec,
    *,
    seed: int,
    prior: MapPrior | None = None,
    mapper: SpatiotemporalBeliefMap | None = None,
    initial_belief: Any | None = None,
) -> E08ArmRunRecord:
    """Execute one complete 8-step mission rollout with explicit uplink/downlink control timing."""

    e05 = config.e05_config
    scenario = build_e05_scenario(e05, deadline, seed=seed)
    env = PhasedMissionEnv(scenario)
    view = env.reset(seed=seed)

    if prior is None:
        prior = MapPrior.from_mission(scenario)
    if mapper is None:
        mapper = SpatiotemporalBeliefMap(prior)
    if initial_belief is None:
        initial_belief = mapper.initial_belief()

    uav0_moves = (
        e05.uav0_direct_moves if route.route_id == "direct" else e05.uav0_detour_moves
    )
    probe_cell = (
        e05.uav0_direct_probe_cell
        if route.route_id == "direct"
        else e05.uav0_detour_probe_cell
    )
    uav0_arrive_step_target = len(uav0_moves) - 1

    pkt_specs = {pkt.packet_id: pkt for pkt in view.resources.packets}
    ledger_state: dict[str, dict[str, Any]] = {}
    for pkt_id, assigned_uav in (
        (e05.target_packet_id, e05.uav1_id),
        (e05.other_packet_id, e05.uav0_id),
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

    # Explicit per-receiver radar inbox with onboard availability timestamps
    radar_inbox: dict[str, list[ForwardedRadarMessage]] = {
        e05.uav0_id: [],
        e05.uav1_id: [],
    }
    align_records: list[E08AlignmentRecord] = []
    world_snapshots: list[PhysicalSnapshot] = []

    step0_pilot_attempt_result = "not_attempted"
    step0_pilot_diag_snr_db: float | None = None
    step0_pilot_obs_received = False
    step0_target_radar_obs_received = False
    step0_radar_sample_time_s: float | None = None
    step0_pilot_sample_time_s: float | None = None
    step0_pilot_uav_rx_time_s: float | None = None
    step0_emitted_obs_ids: tuple[str, ...] = ()

    summary_gen_s = config.decision_time_s
    summary_shore_arr_s = summary_gen_s + arm.uplink_delay_s
    summary_received_by_16s = summary_shore_arr_s <= config.decision_time_s + 1e-12
    shore_received_at_16s_obs_ids: tuple[str, ...] = ()
    shore_decision: ServiceCellDecision | None = None

    cmd_sent_s = config.decision_time_s
    cmd_uav1_arr_s = cmd_sent_s + arm.downlink_delay_s
    cmd_received_onboard = True
    cmd_applied_at_16s = cmd_uav1_arr_s <= config.decision_time_s + 1e-12
    exec_source = "shore_command"
    fallback_reason = ""
    flown_label = config.fallback_service_cell_label
    flown_cell = e05.candidate_p_cell
    shared_radar_forward_sent_s: float | None = None
    shared_radar_uav1_avail_s: float | None = None

    env_reward_sum = 0.0
    delivered_bits_sum = 0
    any_flight_failure = False

    step_prop_by_uav: dict[str, float] = {e05.uav0_id: 0.0, e05.uav1_id: 0.0}
    sensor_by_uav: dict[str, float] = {e05.uav0_id: 0.0, e05.uav1_id: 0.0}
    comm_by_uav: dict[str, float] = {e05.uav0_id: 0.0, e05.uav1_id: 0.0}
    rf_by_uav: dict[str, float] = {e05.uav0_id: 0.0, e05.uav1_id: 0.0}
    buoy_tx_by_buoy: dict[str, float] = {e05.target_buoy_id: 0.0, e05.other_buoy_id: 0.0}
    active_energy_j = 0.0
    waiting_energy_j = 0.0
    step0_pre_total_e = 0.0

    move_dur_s = scenario.physical.move_duration_s
    sense_dur_s = scenario.physical.sense_duration_s
    comm_dur_s = scenario.physical.communicate_duration_s
    step_period_s = move_dur_s + sense_dur_s + comm_dur_s

    for step_idx in range(e05.horizon_steps):
        uav_states = {uav.uav_id: uav for uav in view.resources.uavs}
        pkt_views = {pkt.packet_id: pkt for pkt in view.resources.packets}
        uav0_active = uav_states[e05.uav0_id].mode is UAVMode.ON_MISSION
        uav1_active = uav_states[e05.uav1_id].mode is UAVMode.ON_MISSION
        if not uav0_active and not uav1_active:
            break

        actions_list: list[UAVAction] = []
        uav0_is_waiting = False
        uav1_is_waiting = False

        if uav0_active:
            pkt_other = pkt_views[e05.other_packet_id]
            if step_idx < len(uav0_moves):
                move0 = uav0_moves[step_idx]
                if step_idx == 0:
                    actions_list.append(
                        _uav_action(
                            e05.uav0_id,
                            move0,
                            sense=SenseRequest.RADAR,
                            pilot_buoy_id=e05.target_buoy_id,
                        )
                    )
                elif step_idx == uav0_arrive_step_target:
                    if pkt_other.location is PacketLocation.AT_BUOY and step_idx < pkt_other.deadline_step:
                        actions_list.append(
                            _uav_action(
                                e05.uav0_id,
                                move0,
                                sense=SenseRequest.RADAR,
                                task_packet_id=e05.other_packet_id,
                            )
                        )
                    else:
                        actions_list.append(_uav_action(e05.uav0_id, move0))
                else:
                    actions_list.append(_uav_action(e05.uav0_id, move0))
            else:
                if (
                    pkt_other.location is PacketLocation.IN_UAV_CACHE
                    and pkt_other.holder_id == e05.uav0_id
                    and step_idx <= pkt_other.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            e05.uav0_id,
                            Move.STAY,
                            upload_packet_ids=(e05.other_packet_id,),
                        )
                    )
                elif pkt_other.location is PacketLocation.AT_BUOY and step_idx < pkt_other.deadline_step:
                    actions_list.append(
                        _uav_action(
                            e05.uav0_id,
                            Move.STAY,
                            sense=SenseRequest.RADAR,
                            task_packet_id=e05.other_packet_id,
                        )
                    )
                else:
                    uav0_is_waiting = True
                    actions_list.append(_uav_action(e05.uav0_id, Move.STAY))

        if uav1_active:
            pkt_target = pkt_views[e05.target_packet_id]
            if step_idx == 0:
                actions_list.append(_uav_action(e05.uav1_id, Move.STAY))
            elif step_idx == 1:
                move1 = e05.uav1_move_to_p if flown_label == "P" else e05.uav1_move_to_q
                if pkt_target.location is PacketLocation.AT_BUOY and step_idx < pkt_target.deadline_step:
                    actions_list.append(
                        _uav_action(
                            e05.uav1_id,
                            move1,
                            sense=SenseRequest.RADAR,
                            task_packet_id=e05.target_packet_id,
                        )
                    )
                else:
                    actions_list.append(_uav_action(e05.uav1_id, move1))
            else:
                if (
                    pkt_target.location is PacketLocation.IN_UAV_CACHE
                    and pkt_target.holder_id == e05.uav1_id
                    and step_idx <= pkt_target.deadline_step
                ):
                    actions_list.append(
                        _uav_action(
                            e05.uav1_id,
                            Move.STAY,
                            upload_packet_ids=(e05.target_packet_id,),
                        )
                    )
                elif pkt_target.location is PacketLocation.AT_BUOY and step_idx < pkt_target.deadline_step:
                    actions_list.append(
                        _uav_action(
                            e05.uav1_id,
                            Move.STAY,
                            sense=SenseRequest.RADAR,
                            task_packet_id=e05.target_packet_id,
                        )
                    )
                else:
                    uav1_is_waiting = True
                    actions_list.append(_uav_action(e05.uav1_id, Move.STAY))

        sense_end_cutoff_s = step_idx * step_period_s + move_dur_s + sense_dur_s
        inbox_snapshot = {uid: tuple(items) for uid, items in radar_inbox.items()}

        def _rx_aim_resolver(
            uav_id: str,
            buoy_id: str,
            uav_cell: GridCoord,
            slot_time_s: float,
            local_sense_obs: tuple[Observation, ...],
            *,
            _step: int = step_idx,
            _cutoff: float = sense_end_cutoff_s,
            _inbox: Mapping[str, tuple[ForwardedRadarMessage, ...]] = inbox_snapshot,
        ) -> tuple[float, float, float]:
            # Only forwarded/prior radars whose onboard availability <= sense_end_cutoff_s!
            avail_msgs = [
                msg for msg in _inbox[uav_id] if msg.uav_available_time_s <= _cutoff + 1e-12
            ]
            # Own same-frame local radar is available on board at sense_end_cutoff_s (e.g. 28.0 s)
            local_msgs = [
                ForwardedRadarMessage(
                    observation=obs,
                    source_uav_id=uav_id,
                    sample_time_s=float(obs.time_s or 0.0),
                    shore_arrival_time_s=None,
                    forward_sent_time_s=None,
                    uav_available_time_s=_cutoff,
                )
                for obs in local_sense_obs
                if obs.observer_id == uav_id
                and obs.layer is MapLayerKind.BUOY_POSITION
                and obs.source is ObservationSource.RADAR
            ]
            combined_msgs = avail_msgs + local_msgs
            msg_by_id = {m.observation.observation_id: m for m in combined_msgs}
            aim_xyz, used_ids = align_buoy_from_public_radars(
                prior,
                buoy_id,
                tuple(m.observation for m in combined_msgs),
                target_time_s=slot_time_s,
            )
            align_records.append(
                E08AlignmentRecord(
                    step=_step,
                    uav_id=uav_id,
                    buoy_id=buoy_id,
                    slot_time_s=slot_time_s,
                    sense_end_cutoff_s=_cutoff,
                    used_obs_ids=used_ids,
                    used_sources=tuple(msg_by_id[oid].source_uav_id for oid in used_ids),
                    used_sample_times_s=tuple(msg_by_id[oid].sample_time_s for oid in used_ids),
                    used_avail_times_s=tuple(msg_by_id[oid].uav_available_time_s for oid in used_ids),
                )
            )
            return aim_xyz

        step_result = env.step(
            JointAction(tuple(actions_list)),
            rx_aim_resolver=_rx_aim_resolver,
        )
        view = step_result.view
        events = env.comm_events()
        costs = env.mission_costs()
        world_snapshots.append(env.mission_snapshot().hidden)

        if step_result.failures:
            any_flight_failure = True
        env_reward_sum += float(step_result.reward)
        delivered_bits_sum += int(step_result.delivered_bits)

        last_prop_map = {item.uav_id: item.total_j for item in costs.propulsion.last_step}
        sensor_map = dict(costs.sensor_j)
        comm_map = dict(costs.comm_device_j)
        rf_map = dict(costs.rf_j)
        buoy_tx_map = dict(costs.buoy_tx_j)

        for uid in (e05.uav0_id, e05.uav1_id):
            p_j = float(last_prop_map.get(uid, 0.0))
            s_j = float(sensor_map.get(uid, 0.0))
            c_j = float(comm_map.get(uid, 0.0))
            r_j = float(rf_map.get(uid, 0.0))
            step_prop_by_uav[uid] += p_j
            sensor_by_uav[uid] += s_j
            comm_by_uav[uid] += c_j
            rf_by_uav[uid] += r_j
            uav_step_total = p_j + s_j + c_j + r_j
            if (uav0_is_waiting if uid == e05.uav0_id else uav1_is_waiting):
                waiting_energy_j += uav_step_total
            else:
                active_energy_j += uav_step_total

        for bid, b_j in buoy_tx_map.items():
            b_val = float(b_j)
            buoy_tx_by_buoy[bid] = buoy_tx_by_buoy.get(bid, 0.0) + b_val
            active_energy_j += b_val

        if step_idx == 0:
            step0_pre_total_e = (
                float(last_prop_map.get(e05.uav0_id, 0.0) + last_prop_map.get(e05.uav1_id, 0.0))
                + float(sensor_map.get(e05.uav0_id, 0.0) + sensor_map.get(e05.uav1_id, 0.0))
                + float(comm_map.get(e05.uav0_id, 0.0) + comm_map.get(e05.uav1_id, 0.0))
                + float(rf_map.get(e05.uav0_id, 0.0) + rf_map.get(e05.uav1_id, 0.0))
                + float(sum(float(v) for v in buoy_tx_map.values()))
            )

        failed_uavs = {
            str(info.subject_id) for info in step_result.failures if info.subject_id is not None
        }
        _update_independent_ledger(ledger_state, events, failed_uavs, step_idx)

        step_end_time_s = (step_idx + 1) * step_period_s
        ordered_obs = tuple(
            sorted(
                step_result.observations.observations,
                key=lambda item: (
                    float(item.time_s or 0.0),
                    item.layer.value,
                    item.observation_id,
                ),
            )
        )

        if step_idx == 0:
            for ev in events:
                if ev.uav_id == e05.uav0_id and ev.kind == "pilot":
                    step0_pilot_attempt_result = ev.result
                    step0_pilot_diag_snr_db = ev.snr_db
                    break
            step0_emitted_obs_ids = tuple(o.observation_id for o in ordered_obs)
            target_subj = format_buoy_subject(e05.target_buoy_id)
            for obs in ordered_obs:
                if obs.source is ObservationSource.RADAR and obs.subject_id == target_subj:
                    step0_target_radar_obs_received = True
                    step0_radar_sample_time_s = obs.time_s
                if (
                    obs.source is ObservationSource.COMM_PILOT
                    and obs.link_direction == "buoy_to_uav"
                    and obs.transmitter_id == e05.target_buoy_id
                ):
                    step0_pilot_obs_received = True
                    step0_pilot_sample_time_s = obs.time_s
                    step0_pilot_uav_rx_time_s = obs.received_time_s

            # Apply uplink arrival time check at t = 16.0 s to UAV-0's ENTIRE step-0 summary
            shore_received = ordered_obs if summary_received_by_16s else ()
            shore_received_at_16s_obs_ids = tuple(o.observation_id for o in shore_received)
            shore_decision = select_service_cell_public(
                mapper,
                initial_belief,
                shore_received,
                target_buoy_id=e05.target_buoy_id,
                candidate_p=e05.candidate_p_cell,
                candidate_q=e05.candidate_q_cell,
                selection_time_s=config.decision_time_s,
                predict_time_s=e05.uav1_collect_time_s,
            )

            # Apply downlink arrival time check at t = 16.0 s on board UAV-1
            if cmd_applied_at_16s:
                flown_label = shore_decision.chosen_label
                flown_cell = shore_decision.chosen_cell
                exec_source = "shore_command"
                fallback_reason = ""
            else:
                flown_label = config.fallback_service_cell_label
                flown_cell = (
                    e05.candidate_p_cell
                    if flown_label == "P"
                    else e05.candidate_q_cell
                )
                exec_source = f"preloaded_fallback_{flown_label}"
                fallback_reason = "downlink_command_late"

            # Deliver step-0 radars to own UAV immediately at sense end and forward to peer
            # ONLY after shore receives UAV-0's summary, subject to downlink delay
            for obs in ordered_obs:
                if obs.layer is MapLayerKind.BUOY_POSITION and obs.source is ObservationSource.RADAR:
                    # Owner already has its own radar locally from step 0 sense end
                    radar_inbox[obs.observer_id].append(
                        ForwardedRadarMessage(
                            observation=obs,
                            source_uav_id=obs.observer_id,
                            sample_time_s=float(obs.time_s or 0.0),
                            shore_arrival_time_s=summary_shore_arr_s,
                            forward_sent_time_s=None,
                            uav_available_time_s=sense_end_cutoff_s,
                        )
                    )
                    # Forward to peer via shore
                    peer_id = e05.uav1_id if obs.observer_id == e05.uav0_id else e05.uav0_id
                    fwd_sent = summary_shore_arr_s
                    peer_avail = fwd_sent + arm.downlink_delay_s
                    if obs.subject_id == target_subj and peer_id == e05.uav1_id:
                        shared_radar_forward_sent_s = fwd_sent
                        shared_radar_uav1_avail_s = peer_avail
                    radar_inbox[peer_id].append(
                        ForwardedRadarMessage(
                            observation=obs,
                            source_uav_id=obs.observer_id,
                            sample_time_s=float(obs.time_s or 0.0),
                            shore_arrival_time_s=summary_shore_arr_s,
                            forward_sent_time_s=fwd_sent,
                            uav_available_time_s=peer_avail,
                        )
                    )
        else:
            # Subsequent steps: record own radars immediately and forward to peer at step end
            for obs in ordered_obs:
                if obs.layer is MapLayerKind.BUOY_POSITION and obs.source is ObservationSource.RADAR:
                    radar_inbox[obs.observer_id].append(
                        ForwardedRadarMessage(
                            observation=obs,
                            source_uav_id=obs.observer_id,
                            sample_time_s=float(obs.time_s or 0.0),
                            shore_arrival_time_s=step_end_time_s,
                            forward_sent_time_s=None,
                            uav_available_time_s=sense_end_cutoff_s,
                        )
                    )
                    peer_id = e05.uav1_id if obs.observer_id == e05.uav0_id else e05.uav0_id
                    radar_inbox[peer_id].append(
                        ForwardedRadarMessage(
                            observation=obs,
                            source_uav_id=obs.observer_id,
                            sample_time_s=float(obs.time_s or 0.0),
                            shore_arrival_time_s=step_end_time_s,
                            forward_sent_time_s=step_end_time_s,
                            uav_available_time_s=step_end_time_s,
                        )
                    )

    assert shore_decision is not None

    final_costs = env.mission_costs()
    cum_prop_map = {item.uav_id: item.total_j for item in final_costs.propulsion.cumulative}
    uav0_prop = float(cum_prop_map.get(e05.uav0_id, 0.0))
    uav1_prop = float(cum_prop_map.get(e05.uav1_id, 0.0))
    prop_reconciled = (
        abs(uav0_prop - step_prop_by_uav[e05.uav0_id]) <= 1e-6
        and abs(uav1_prop - step_prop_by_uav[e05.uav1_id]) <= 1e-6
    )

    target_rec = _finalize_packet_ledger(ledger_state[e05.target_packet_id])
    other_rec = _finalize_packet_ledger(ledger_state[e05.other_packet_id])
    j_team = target_rec.weighted_bits_on_time + other_rec.weighted_bits_on_time
    bits_ledger = target_rec.raw_bits_on_time + other_rec.raw_bits_on_time
    final_pkt_map = {pkt.packet_id: pkt for pkt in view.resources.packets}
    ledger_reconciled = (
        final_pkt_map[e05.target_packet_id].location.value == target_rec.final_location
        and final_pkt_map[e05.other_packet_id].location.value == other_rec.final_location
        and abs(j_team - env_reward_sum) <= 1e-9
        and bits_ledger == delivered_bits_sum
    )

    # Extract final alignment records for target and other packets
    t_align = next(
        (
            r
            for r in reversed(align_records)
            if r.uav_id == e05.uav1_id and r.buoy_id == e05.target_buoy_id
        ),
        None,
    )
    o_align = next(
        (
            r
            for r in reversed(align_records)
            if r.uav_id == e05.uav0_id and r.buoy_id == e05.other_buoy_id
        ),
        None,
    )

    t_used_shared = bool(t_align is not None and e05.uav0_id in t_align.used_sources)
    t_used_local = bool(t_align is not None and e05.uav1_id in t_align.used_sources)
    o_used_local = bool(o_align is not None and e05.uav0_id in o_align.used_sources)

    team_prop = uav0_prop + uav1_prop
    team_sensor = sum(sensor_by_uav.values())
    team_comm = sum(comm_by_uav.values())
    team_rf = sum(rf_by_uav.values())
    team_buoy_tx = sum(buoy_tx_by_buoy.values())
    team_total = team_prop + team_sensor + team_comm + team_rf + team_buoy_tx

    return E08ArmRunRecord(
        arm_id=arm.arm_id,
        deadline_id=deadline.deadline_id,
        route_id=route.route_id,
        seed=seed,
        probe_cell=probe_cell,
        step0_pilot_attempt_result=step0_pilot_attempt_result,
        step0_pilot_diag_snr_db=step0_pilot_diag_snr_db,
        step0_pilot_obs_received=step0_pilot_obs_received,
        step0_target_radar_obs_received=step0_target_radar_obs_received,
        step0_radar_sample_time_s=step0_radar_sample_time_s,
        step0_pilot_sample_time_s=step0_pilot_sample_time_s,
        step0_pilot_uav_rx_time_s=step0_pilot_uav_rx_time_s,
        step0_emitted_obs_ids=step0_emitted_obs_ids,
        summary_generated_time_s=summary_gen_s,
        summary_shore_arrival_time_s=summary_shore_arr_s,
        summary_received_by_16s=summary_received_by_16s,
        shore_received_at_16s_obs_ids=shore_received_at_16s_obs_ids,
        shore_used_obs_ids=shore_decision.used_observation_ids,
        shore_decision=shore_decision,
        cmd_sent_time_s=cmd_sent_s,
        cmd_uav1_arrival_time_s=cmd_uav1_arr_s,
        cmd_received_onboard=cmd_received_onboard,
        cmd_applied_at_16s=cmd_applied_at_16s,
        exec_source=exec_source,
        fallback_reason=fallback_reason,
        flown_label=flown_label,
        flown_cell=flown_cell,
        shared_radar_forward_sent_time_s=shared_radar_forward_sent_s,
        shared_radar_uav1_avail_time_s=shared_radar_uav1_avail_s,
        target_align_obs_ids=() if t_align is None else t_align.used_obs_ids,
        target_align_details=_format_align_details(t_align),
        target_align_used_shared_radar=t_used_shared,
        target_align_used_local_radar=t_used_local,
        other_align_details=_format_align_details(o_align),
        other_align_used_local_radar=o_used_local,
        target_packet=target_rec,
        other_packet=other_rec,
        j_team=j_team,
        env_reward_sum=env_reward_sum,
        delivered_bits_sum=delivered_bits_sum,
        ledger_reconciled=ledger_reconciled,
        step0_pre_selection_total_energy_j=step0_pre_total_e,
        uav0_propulsion_j=uav0_prop,
        uav1_propulsion_j=uav1_prop,
        team_propulsion_j=team_prop,
        team_sensor_j=team_sensor,
        team_comm_device_j=team_comm,
        team_rf_j=team_rf,
        team_buoy_tx_j=team_buoy_tx,
        team_total_energy_j=team_total,
        team_active_energy_j=active_energy_j,
        team_waiting_energy_j=waiting_energy_j,
        propulsion_reconciled=prop_reconciled,
        any_flight_failure=any_flight_failure,
        world_snapshots=tuple(world_snapshots),
        status="ok" if (ledger_reconciled and prop_reconciled) else "failed",
        failure_reason=""
        if (ledger_reconciled and prop_reconciled)
        else f"reconcile_error:ledger={ledger_reconciled},prop={prop_reconciled}",
    )


def _compare_late_arms_same_flown(
    ul: E08ArmRunRecord, dl: E08ArmRunRecord
) -> tuple[float, bool]:
    exact = (
        ul.flown_label == dl.flown_label
        and ul.target_align_obs_ids == dl.target_align_obs_ids
        and ul.target_align_details == dl.target_align_details
        and ul.target_packet.collected == dl.target_packet.collected
        and ul.target_packet.delivered_on_time == dl.target_packet.delivered_on_time
        and ul.target_packet.delivery_step == dl.target_packet.delivery_step
        and ul.other_packet.delivered_on_time == dl.other_packet.delivered_on_time
        and ul.other_packet.delivery_step == dl.other_packet.delivery_step
    )
    max_diff = max(
        abs(ul.j_team - dl.j_team),
        abs(ul.target_packet.weighted_bits_on_time - dl.target_packet.weighted_bits_on_time),
        abs(ul.other_packet.weighted_bits_on_time - dl.other_packet.weighted_bits_on_time),
        abs(ul.team_propulsion_j - dl.team_propulsion_j),
        abs(ul.team_sensor_j - dl.team_sensor_j),
        abs(ul.team_comm_device_j - dl.team_comm_device_j),
        abs(ul.team_rf_j - dl.team_rf_j),
        abs(ul.team_buoy_tx_j - dl.team_buoy_tx_j),
        abs(ul.team_total_energy_j - dl.team_total_energy_j),
        abs(ul.team_active_energy_j - dl.team_active_energy_j),
        abs(ul.team_waiting_energy_j - dl.team_waiting_energy_j),
    )
    for va, vb in (
        (ul.target_packet.collect_snr_db, dl.target_packet.collect_snr_db),
        (ul.target_packet.delivery_complete_time_s, dl.target_packet.delivery_complete_time_s),
        (ul.other_packet.delivery_complete_time_s, dl.other_packet.delivery_complete_time_s),
    ):
        if (va is None) != (vb is None):
            exact = False
        elif va is not None and vb is not None:
            max_diff = max(max_diff, abs(va - vb))
    return (float(max_diff), bool(exact and max_diff <= 1e-12))


def evaluate_e08_unit(
    config: E08Config,
    deadline: DeadlineCondition,
    route: RouteCondition,
    *,
    seed: int,
    prior: MapPrior,
    mapper: SpatiotemporalBeliefMap,
    initial_belief: Any,
) -> E08PairedCase:
    """Execute all three E08 arms for one ``(deadline, route, seed)`` unit."""

    bt = run_e08_arm(
        config,
        deadline,
        route,
        config.arms["both_timely"],
        seed=seed,
        prior=prior,
        mapper=mapper,
        initial_belief=initial_belief,
    )
    ul = run_e08_arm(
        config,
        deadline,
        route,
        config.arms["uplink_late"],
        seed=seed,
        prior=prior,
        mapper=mapper,
        initial_belief=initial_belief,
    )
    dl = run_e08_arm(
        config,
        deadline,
        route,
        config.arms["downlink_late"],
        seed=seed,
        prior=prior,
        mapper=mapper,
        initial_belief=initial_belief,
    )

    pre_obs_id = (
        bt.step0_emitted_obs_ids == ul.step0_emitted_obs_ids == dl.step0_emitted_obs_ids
        and bt.step0_pilot_attempt_result == ul.step0_pilot_attempt_result == dl.step0_pilot_attempt_result
        and bt.step0_pilot_diag_snr_db == ul.step0_pilot_diag_snr_db == dl.step0_pilot_diag_snr_db
    )
    pre_e_diff = max(
        abs(bt.step0_pre_selection_total_energy_j - ul.step0_pre_selection_total_energy_j),
        abs(bt.step0_pre_selection_total_energy_j - dl.step0_pre_selection_total_energy_j),
        abs(ul.step0_pre_selection_total_energy_j - dl.step0_pre_selection_total_energy_j),
    )
    world_diff = max(
        _max_world_snapshot_diff(bt.world_snapshots, ul.world_snapshots),
        _max_world_snapshot_diff(bt.world_snapshots, dl.world_snapshots),
    )

    late_max_diff, late_exact = _compare_late_arms_same_flown(ul, dl)

    dl_shore_matches_bt = (
        dl.shore_decision.chosen_label == bt.shore_decision.chosen_label
        and abs(dl.shore_decision.score_p_db - bt.shore_decision.score_p_db) <= 1e-12
        and abs(dl.shore_decision.score_q_db - bt.shore_decision.score_q_db) <= 1e-12
    )

    reasons: list[str] = []
    for rec in (bt, ul, dl):
        if rec.status != "ok":
            reasons.append(f"{rec.arm_id}:{rec.failure_reason}")
    if not pre_obs_id or pre_e_diff > 1e-12:
        reasons.append(f"pre_sel_mismatch:{pre_obs_id}:{pre_e_diff}")
    if world_diff > 1e-12:
        reasons.append(f"world_diff:{world_diff}")
    if ul.shore_used_obs_ids != ():
        reasons.append(f"uplink_late_consumed_obs:{ul.shore_used_obs_ids}")
    if not dl_shore_matches_bt:
        reasons.append("downlink_late_shore_mismatch")
    if not late_exact:
        reasons.append(f"late_arms_same_flown_diff:{late_max_diff}")

    return E08PairedCase(
        case_id=f"{deadline.deadline_id}_{route.route_id}_seed{seed:04d}",
        deadline_id=deadline.deadline_id,
        route_id=route.route_id,
        seed=seed,
        uav0_deadline_step=deadline.uav0_deadline_step,
        uav1_deadline_step=deadline.uav1_deadline_step,
        e05_selection_record_key=f"seed{seed:04d}_{route.route_id}",
        probe_cell=_coord_label(bt.probe_cell),
        step0_pilot_attempt_result=bt.step0_pilot_attempt_result,
        step0_pilot_obs_received=bt.step0_pilot_obs_received,
        step0_target_radar_obs_received=bt.step0_target_radar_obs_received,
        step0_radar_sample_time_s=bt.step0_radar_sample_time_s,
        step0_pilot_sample_time_s=bt.step0_pilot_sample_time_s,
        step0_pilot_uav_rx_time_s=bt.step0_pilot_uav_rx_time_s,
        step0_emitted_obs_ids=";".join(bt.step0_emitted_obs_ids),
        step0_pre_selection_total_energy_j=bt.step0_pre_selection_total_energy_j,
        pre_selection_all_arms_identical=bool(pre_obs_id and pre_e_diff <= 1e-12),
        pre_selection_energy_max_diff_j=float(pre_e_diff),
        # both_timely
        both_timely_summary_shore_arrival_s=bt.summary_shore_arrival_time_s,
        both_timely_shore_used_obs_ids=";".join(bt.shore_used_obs_ids),
        both_timely_score_P_db=bt.shore_decision.score_p_db,
        both_timely_score_Q_db=bt.shore_decision.score_q_db,
        both_timely_shore_chosen_label=bt.shore_decision.chosen_label,
        both_timely_cmd_uav1_arrival_s=bt.cmd_uav1_arrival_time_s,
        both_timely_cmd_applied=bt.cmd_applied_at_16s,
        both_timely_exec_source=bt.exec_source,
        both_timely_fallback_reason=bt.fallback_reason,
        both_timely_flown_label=bt.flown_label,
        both_timely_flown_cell=_coord_label(bt.flown_cell),
        both_timely_shared_radar_uav1_avail_s=bt.shared_radar_uav1_avail_time_s,
        both_timely_target_align_obs_ids=";".join(bt.target_align_obs_ids),
        both_timely_target_align_details=bt.target_align_details,
        both_timely_target_collected=bt.target_packet.collected,
        both_timely_target_collect_snr_db=bt.target_packet.collect_snr_db,
        both_timely_target_delivered_on_time=bt.target_packet.delivered_on_time,
        both_timely_target_delivery_step=bt.target_packet.delivery_step,
        both_timely_target_delivery_complete_time_s=bt.target_packet.delivery_complete_time_s,
        both_timely_J_target=bt.target_packet.weighted_bits_on_time,
        both_timely_other_delivered_on_time=bt.other_packet.delivered_on_time,
        both_timely_other_delivery_complete_time_s=bt.other_packet.delivery_complete_time_s,
        both_timely_J_other=bt.other_packet.weighted_bits_on_time,
        both_timely_J_team=bt.j_team,
        both_timely_team_propulsion_j=bt.team_propulsion_j,
        both_timely_team_sensor_j=bt.team_sensor_j,
        both_timely_team_comm_device_j=bt.team_comm_device_j,
        both_timely_team_rf_j=bt.team_rf_j,
        both_timely_team_buoy_tx_j=bt.team_buoy_tx_j,
        both_timely_team_total_energy_j=bt.team_total_energy_j,
        both_timely_team_active_energy_j=bt.team_active_energy_j,
        both_timely_team_waiting_energy_j=bt.team_waiting_energy_j,
        # uplink_late
        uplink_late_summary_shore_arrival_s=ul.summary_shore_arrival_time_s,
        uplink_late_shore_used_obs_ids=";".join(ul.shore_used_obs_ids),
        uplink_late_score_P_db=ul.shore_decision.score_p_db,
        uplink_late_score_Q_db=ul.shore_decision.score_q_db,
        uplink_late_shore_chosen_label=ul.shore_decision.chosen_label,
        uplink_late_cmd_uav1_arrival_s=ul.cmd_uav1_arrival_time_s,
        uplink_late_cmd_applied=ul.cmd_applied_at_16s,
        uplink_late_exec_source=ul.exec_source,
        uplink_late_fallback_reason=ul.fallback_reason,
        uplink_late_flown_label=ul.flown_label,
        uplink_late_flown_cell=_coord_label(ul.flown_cell),
        uplink_late_shared_radar_uav1_avail_s=ul.shared_radar_uav1_avail_time_s,
        uplink_late_target_align_obs_ids=";".join(ul.target_align_obs_ids),
        uplink_late_target_align_details=ul.target_align_details,
        uplink_late_target_collected=ul.target_packet.collected,
        uplink_late_target_collect_snr_db=ul.target_packet.collect_snr_db,
        uplink_late_target_delivered_on_time=ul.target_packet.delivered_on_time,
        uplink_late_target_delivery_step=ul.target_packet.delivery_step,
        uplink_late_target_delivery_complete_time_s=ul.target_packet.delivery_complete_time_s,
        uplink_late_J_target=ul.target_packet.weighted_bits_on_time,
        uplink_late_other_delivered_on_time=ul.other_packet.delivered_on_time,
        uplink_late_other_delivery_complete_time_s=ul.other_packet.delivery_complete_time_s,
        uplink_late_J_other=ul.other_packet.weighted_bits_on_time,
        uplink_late_J_team=ul.j_team,
        uplink_late_team_propulsion_j=ul.team_propulsion_j,
        uplink_late_team_sensor_j=ul.team_sensor_j,
        uplink_late_team_comm_device_j=ul.team_comm_device_j,
        uplink_late_team_rf_j=ul.team_rf_j,
        uplink_late_team_buoy_tx_j=ul.team_buoy_tx_j,
        uplink_late_team_total_energy_j=ul.team_total_energy_j,
        uplink_late_team_active_energy_j=ul.team_active_energy_j,
        uplink_late_team_waiting_energy_j=ul.team_waiting_energy_j,
        # downlink_late
        downlink_late_summary_shore_arrival_s=dl.summary_shore_arrival_time_s,
        downlink_late_shore_used_obs_ids=";".join(dl.shore_used_obs_ids),
        downlink_late_score_P_db=dl.shore_decision.score_p_db,
        downlink_late_score_Q_db=dl.shore_decision.score_q_db,
        downlink_late_shore_chosen_label=dl.shore_decision.chosen_label,
        downlink_late_cmd_uav1_arrival_s=dl.cmd_uav1_arrival_time_s,
        downlink_late_cmd_applied=dl.cmd_applied_at_16s,
        downlink_late_exec_source=dl.exec_source,
        downlink_late_fallback_reason=dl.fallback_reason,
        downlink_late_flown_label=dl.flown_label,
        downlink_late_flown_cell=_coord_label(dl.flown_cell),
        downlink_late_shared_radar_uav1_avail_s=dl.shared_radar_uav1_avail_time_s,
        downlink_late_target_align_obs_ids=";".join(dl.target_align_obs_ids),
        downlink_late_target_align_details=dl.target_align_details,
        downlink_late_target_collected=dl.target_packet.collected,
        downlink_late_target_collect_snr_db=dl.target_packet.collect_snr_db,
        downlink_late_target_delivered_on_time=dl.target_packet.delivered_on_time,
        downlink_late_target_delivery_step=dl.target_packet.delivery_step,
        downlink_late_target_delivery_complete_time_s=dl.target_packet.delivery_complete_time_s,
        downlink_late_J_target=dl.target_packet.weighted_bits_on_time,
        downlink_late_other_delivered_on_time=dl.other_packet.delivered_on_time,
        downlink_late_other_delivery_complete_time_s=dl.other_packet.delivery_complete_time_s,
        downlink_late_J_other=dl.other_packet.weighted_bits_on_time,
        downlink_late_J_team=dl.j_team,
        downlink_late_team_propulsion_j=dl.team_propulsion_j,
        downlink_late_team_sensor_j=dl.team_sensor_j,
        downlink_late_team_comm_device_j=dl.team_comm_device_j,
        downlink_late_team_rf_j=dl.team_rf_j,
        downlink_late_team_buoy_tx_j=dl.team_buoy_tx_j,
        downlink_late_team_total_energy_j=dl.team_total_energy_j,
        downlink_late_team_active_energy_j=dl.team_active_energy_j,
        downlink_late_team_waiting_energy_j=dl.team_waiting_energy_j,
        # Paired contrasts (late - both_timely)
        delta_J_team_uplink_late_minus_timely=ul.j_team - bt.j_team,
        delta_J_target_uplink_late_minus_timely=(
            ul.target_packet.weighted_bits_on_time - bt.target_packet.weighted_bits_on_time
        ),
        delta_J_other_uplink_late_minus_timely=(
            ul.other_packet.weighted_bits_on_time - bt.other_packet.weighted_bits_on_time
        ),
        delta_J_team_downlink_late_minus_timely=dl.j_team - bt.j_team,
        delta_J_target_downlink_late_minus_timely=(
            dl.target_packet.weighted_bits_on_time - bt.target_packet.weighted_bits_on_time
        ),
        delta_J_other_downlink_late_minus_timely=(
            dl.other_packet.weighted_bits_on_time - bt.other_packet.weighted_bits_on_time
        ),
        uplink_late_shore_differs_from_timely=(
            ul.shore_decision.chosen_label != bt.shore_decision.chosen_label
        ),
        uplink_late_flown_differs_from_timely=(ul.flown_label != bt.flown_label),
        downlink_late_shore_matches_timely=dl_shore_matches_bt,
        downlink_late_shore_vs_flown_mismatch=(
            dl.shore_decision.chosen_label != dl.flown_label
        ),
        downlink_late_flown_differs_from_timely=(dl.flown_label != bt.flown_label),
        late_arms_same_flown_outcome_and_energy_exact=late_exact,
        late_arms_same_flown_max_diff=late_max_diff,
        exogenous_world_max_diff=float(world_diff),
        status="ok" if not reasons else "failed",
        failure_reason=";".join(reasons),
    )


def _summarize_e08_contrast(
    rows: Sequence[E08PairedCase],
    *,
    late_arm: str,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Summarize ``late_arm - both_timely`` across all 500 worlds."""

    d_team = [getattr(r, f"{late_arm}_J_team") - r.both_timely_J_team for r in rows]
    d_target = [getattr(r, f"{late_arm}_J_target") - r.both_timely_J_target for r in rows]
    d_other = [getattr(r, f"{late_arm}_J_other") - r.both_timely_J_other for r in rows]
    d_snr = [
        (getattr(r, f"{late_arm}_target_collect_snr_db") or 0.0)
        - (r.both_timely_target_collect_snr_db or 0.0)
        for r in rows
    ]
    bundle = _bootstrap_vector_bundle(
        {
            "team": d_team,
            "target_uav1": d_target,
            "other_uav0": d_other,
            "target_collect_snr_db": d_snr,
        },
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )

    shore_changed = sum(
        1
        for r in rows
        if getattr(r, f"{late_arm}_shore_chosen_label") != r.both_timely_shore_chosen_label
    )
    shore_vs_flown_mm = sum(
        1
        for r in rows
        if getattr(r, f"{late_arm}_shore_chosen_label") != getattr(r, f"{late_arm}_flown_label")
    )
    flown_changed = sum(
        1
        for r in rows
        if getattr(r, f"{late_arm}_flown_label") != r.both_timely_flown_label
    )
    deliv_changed = sum(1 for v in d_target if abs(v) > 1e-9)

    fail_to_pass = 0
    pass_to_fail = 0
    both_pass = 0
    both_fail = 0
    for r in rows:
        l_ok = bool(getattr(r, f"{late_arm}_target_collected"))
        t_ok = bool(r.both_timely_target_collected)
        if l_ok and t_ok:
            both_pass += 1
        elif (not l_ok) and (not t_ok):
            both_fail += 1
        elif l_ok and (not t_ok):
            fail_to_pass += 1
        else:
            pass_to_fail += 1

    def _wtl(vals: Sequence[float]) -> dict[str, int]:
        return {
            "late_wins": sum(1 for v in vals if v > 1e-9),
            "ties": sum(1 for v in vals if abs(v) <= 1e-9),
            "late_losses": sum(1 for v in vals if v < -1e-9),
        }

    return {
        "late_arm": late_arm,
        "reference_arm": "both_timely",
        "delta_J_team": bundle["team"],
        "delta_J_target": bundle["target_uav1"],
        "delta_J_other": bundle["other_uav0"],
        "delta_target_collect_snr_db": bundle["target_collect_snr_db"],
        "shore_reassignment_vs_timely_count": shore_changed,
        "shore_vs_flown_mismatch_count": shore_vs_flown_mm,
        "flown_changed_vs_timely_count": flown_changed,
        "flown_changed_vs_timely_rate": flown_changed / len(rows) if rows else None,
        "delivery_changed_count": deliv_changed,
        "win_tie_loss_team": _wtl(d_team),
        "win_tie_loss_target": _wtl(d_target),
        "win_tie_loss_other": _wtl(d_other),
        "threshold_crossings_0db": {
            "fail_to_pass": fail_to_pass,
            "pass_to_fail": pass_to_fail,
            "both_pass": both_pass,
            "both_fail": both_fail,
        },
    }


def _summarize_e08_route(
    config: E08Config,
    route: RouteCondition,
    rows: Sequence[E08PairedCase],
) -> dict[str, Any]:
    e05 = config.e05_config
    valid = [r for r in rows if r.status == "ok"]
    n = len(valid)

    def _mean(vals: Sequence[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    arms_summary: dict[str, Any] = {}
    for arm_id in E08_ARM_IDS:
        j_team = [getattr(r, f"{arm_id}_J_team") for r in valid]
        snrs = [
            getattr(r, f"{arm_id}_target_collect_snr_db")
            for r in valid
            if getattr(r, f"{arm_id}_target_collect_snr_db") is not None
        ]
        m_team = _mean(j_team)
        arms_summary[arm_id] = {
            "mean_J_team": m_team,
            "headroom_to_200_bits": None if m_team is None else float(200.0 - m_team),
            "mean_J_target": _mean([getattr(r, f"{arm_id}_J_target") for r in valid]),
            "mean_J_other": _mean([getattr(r, f"{arm_id}_J_other") for r in valid]),
            "shore_P_count": sum(1 for r in valid if getattr(r, f"{arm_id}_shore_chosen_label") == "P"),
            "shore_Q_count": sum(1 for r in valid if getattr(r, f"{arm_id}_shore_chosen_label") == "Q"),
            "flown_P_count": sum(1 for r in valid if getattr(r, f"{arm_id}_flown_label") == "P"),
            "flown_Q_count": sum(1 for r in valid if getattr(r, f"{arm_id}_flown_label") == "Q"),
            "shore_vs_flown_mismatch_count": sum(
                1
                for r in valid
                if getattr(r, f"{arm_id}_shore_chosen_label") != getattr(r, f"{arm_id}_flown_label")
            ),
            "target_delivered_count": sum(
                1 for r in valid if getattr(r, f"{arm_id}_target_delivered_on_time")
            ),
            "target_delivery_rate": (
                sum(1 for r in valid if getattr(r, f"{arm_id}_target_delivered_on_time")) / n
                if n
                else None
            ),
            "other_delivered_count": sum(
                1 for r in valid if getattr(r, f"{arm_id}_other_delivered_on_time")
            ),
            "target_collect_snr_mean_db": _mean(snrs),
            "energy_mean_j": {
                "team_propulsion_j": _mean([getattr(r, f"{arm_id}_team_propulsion_j") for r in valid]),
                "team_sensor_j": _mean([getattr(r, f"{arm_id}_team_sensor_j") for r in valid]),
                "team_comm_device_j": _mean([getattr(r, f"{arm_id}_team_comm_device_j") for r in valid]),
                "team_rf_j": _mean([getattr(r, f"{arm_id}_team_rf_j") for r in valid]),
                "team_buoy_tx_j": _mean([getattr(r, f"{arm_id}_team_buoy_tx_j") for r in valid]),
                "team_total_energy_j": _mean([getattr(r, f"{arm_id}_team_total_energy_j") for r in valid]),
                "team_active_energy_j": _mean([getattr(r, f"{arm_id}_team_active_energy_j") for r in valid]),
                "team_waiting_energy_j": _mean([getattr(r, f"{arm_id}_team_waiting_energy_j") for r in valid]),
            },
        }

    delivery_changed_cases = [
        {
            "case_id": r.case_id,
            "deadline_id": r.deadline_id,
            "route_id": r.route_id,
            "seed": r.seed,
            "uav1_deadline_step": r.uav1_deadline_step,
            "step0_radar_sample_time_s": r.step0_radar_sample_time_s,
            "step0_pilot_sample_time_s": r.step0_pilot_sample_time_s,
            "step0_pilot_uav_rx_time_s": r.step0_pilot_uav_rx_time_s,
            "arms": {
                arm_id: {
                    "summary_shore_arrival_s": getattr(r, f"{arm_id}_summary_shore_arrival_s"),
                    "cmd_uav1_arrival_s": getattr(r, f"{arm_id}_cmd_uav1_arrival_s"),
                    "shared_radar_uav1_avail_s": getattr(r, f"{arm_id}_shared_radar_uav1_avail_s"),
                    "shore_chosen_label": getattr(r, f"{arm_id}_shore_chosen_label"),
                    "flown_label": getattr(r, f"{arm_id}_flown_label"),
                    "exec_source": getattr(r, f"{arm_id}_exec_source"),
                    "target_collect_snr_db": getattr(r, f"{arm_id}_target_collect_snr_db"),
                    "target_delivered_on_time": getattr(r, f"{arm_id}_target_delivered_on_time"),
                    "target_delivery_step": getattr(r, f"{arm_id}_target_delivery_step"),
                    "target_delivery_complete_time_s": getattr(
                        r, f"{arm_id}_target_delivery_complete_time_s"
                    ),
                    "J_team": getattr(r, f"{arm_id}_J_team"),
                }
                for arm_id in E08_ARM_IDS
            },
        }
        for r in valid
        if len({r.both_timely_J_team, r.uplink_late_J_team, r.downlink_late_J_team}) > 1
    ]

    return {
        "route_id": route.route_id,
        "label": route.label,
        "sample_counts": {"planned": len(rows), "valid": n, "failed": len(rows) - n},
        "arms": arms_summary,
        "contrasts": {
            "uplink_late_minus_both_timely": _summarize_e08_contrast(
                valid,
                late_arm="uplink_late",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
            "downlink_late_minus_both_timely": _summarize_e08_contrast(
                valid,
                late_arm="downlink_late",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
        },
        "delivery_changed_cases": delivery_changed_cases,
    }


def run_e08(
    config: E08Config,
    *,
    repo_root: Path,
) -> E08RunResult:
    """Execute all 6,000 E08 rollouts (2,000 paired three-arm units)."""

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    all_cases: list[E08PairedCase] = []
    by_dl_rt: dict[str, dict[str, list[E08PairedCase]]] = {
        d.deadline_id: {rt.route_id: [] for rt in config.routes} for d in e05.deadlines
    }

    for deadline in e05.deadlines:
        for route in config.routes:
            for seed in e05.seeds:
                unit = evaluate_e08_unit(
                    config,
                    deadline,
                    route,
                    seed=seed,
                    prior=prior,
                    mapper=mapper,
                    initial_belief=initial_belief,
                )
                all_cases.append(unit)
                by_dl_rt[deadline.deadline_id][route.route_id].append(unit)

    deadline_summaries: dict[str, Any] = {}
    for d in e05.deadlines:
        deadline_summaries[d.deadline_id] = {
            "deadline_id": d.deadline_id,
            "label": d.label,
            "uav0_deadline_step": d.uav0_deadline_step,
            "uav1_deadline_step": d.uav1_deadline_step,
            "routes": {
                rt.route_id: _summarize_e08_route(config, rt, by_dl_rt[d.deadline_id][rt.route_id])
                for rt in config.routes
            },
        }

    unique_changed_worlds = sorted(
        {
            (c.route_id, c.seed)
            for c in all_cases
            if len({c.both_timely_J_team, c.uplink_late_J_team, c.downlink_late_J_team}) > 1
        }
    )

    valid_total = sum(1 for c in all_cases if c.status == "ok")
    summary: dict[str, Any] = {
        "task_version": config.task_version,
        "experiment_id": config.experiment_id,
        "status": "completed" if valid_total == len(all_cases) else "completed_with_failures",
        "code_sha": _git_head_sha(repo_root),
        "working_tree_dirty": _git_is_dirty(repo_root),
        "config_relpath": config.config_relpath,
        "config_sha256": config.config_sha256,
        "e05_baseline_commit": config.e05_baseline_commit,
        "e07_baseline_commit": config.e07_baseline_commit,
        "environment": _environment_metadata(),
        "seeds": {"start": e05.seeds[0], "end": e05.seeds[-1], "count": len(e05.seeds)},
        "bootstrap": {
            "resamples": e05.bootstrap_resamples,
            "confidence_level": e05.bootstrap_confidence,
            "seed": e05.bootstrap_seed,
        },
        "sample_counts": {
            "total_paired_units": len(all_cases),
            "valid_units": valid_total,
            "failed_units": len(all_cases) - valid_total,
            "total_rollouts_executed": len(all_cases) * 3,
            "unique_delivery_changed_route_worlds": [
                {"route_id": rid, "seed": s} for rid, s in unique_changed_worlds
            ],
        },
        "verifications": {
            "pre_selection_identity_all_three_arms": {
                "matched": all(c.pre_selection_all_arms_identical for c in all_cases),
                "max_energy_diff_j": float(
                    max((c.pre_selection_energy_max_diff_j for c in all_cases), default=0.0)
                ),
            },
            "exogenous_world_aligned": {
                "matched": all(c.exogenous_world_max_diff <= 1e-12 for c in all_cases),
                "max_abs_diff": float(
                    max((c.exogenous_world_max_diff for c in all_cases), default=0.0)
                ),
            },
            "uplink_late_zero_step0_obs_consumed": {
                "all_zero": all(c.uplink_late_shore_used_obs_ids == "" for c in all_cases),
            },
            "downlink_late_shore_matches_timely": {
                "all_matched": all(c.downlink_late_shore_matches_timely for c in all_cases),
                "shore_vs_flown_mismatches_total": sum(
                    1 for c in all_cases if c.downlink_late_shore_vs_flown_mismatch
                ),
            },
            "late_arms_same_flown_outcome_and_energy": {
                "all_exact": all(c.late_arms_same_flown_outcome_and_energy_exact for c in all_cases),
                "max_abs_diff": float(
                    max((c.late_arms_same_flown_max_diff for c in all_cases), default=0.0)
                ),
            },
        },
        "primary_deadline_id": config.primary_deadline_id,
        "primary_route_id": config.primary_route_id,
        "deadlines": deadline_summaries,
    }

    return E08RunResult(config=config, cases=tuple(all_cases), summary=summary)


def verify_e08_outputs(
    config: E08Config,
    e08_paired_csv_path: str | Path,
    *,
    repo_root: Path,
    e05_observations_jsonl_path: str | Path | None = None,
    e07_paired_csv_text: str | None = None,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Full formal offline verification of E08 paired.csv with strict expected key-set check.

    Checks:
    1. Expected key-set completeness (``(deadline_id, route_id, seed)`` from config)
       against BOTH E08 ``paired.csv`` AND frozen E07 ``paired.csv`` — rejects any
       truncated or missing-row CSV (including a 1-valid-row input).
    2. ``both_timely`` arm line-by-line against frozen E07 ``both_visible`` arm
       (scores, selection, packet delivery/times/SNRs, rewards, all energies).
    3. Offline public observation replay from E05-v1.1 ``selection_observations.jsonl``
       for all 3 arms, checking foreign-key binding, zero obs consumed by ``uplink_late``,
       exact shore match for ``downlink_late``, and fallback ``P`` execution.
    """

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    expected_keys = expected_e08_keys(config)

    with Path(e08_paired_csv_path).open("r", encoding="utf-8", newline="") as handle:
        e08_rows = list(csv.DictReader(handle))

    # 1. Expected key-set completeness for E08
    e08_seen_keys: set[tuple[str, str, int]] = set()
    e08_dup_keys: list[str] = []
    e08_by_key: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in e08_rows:
        key = (row["deadline_id"], row["route_id"], int(row["seed"]))
        if key in e08_seen_keys:
            e08_dup_keys.append(str(key))
        else:
            e08_seen_keys.add(key)
            e08_by_key[key] = row
    e08_missing_keys = sorted(expected_keys - e08_seen_keys)
    e08_extra_keys = sorted(e08_seen_keys - expected_keys)
    e08_keyset_ok = (
        len(e08_rows) == len(expected_keys)
        and len(e08_dup_keys) == 0
        and len(e08_missing_keys) == 0
        and len(e08_extra_keys) == 0
    )

    # 2. Frozen E07 key-set completeness & both_timely vs E07 both_visible comparison
    if e07_paired_csv_text is None:
        e07_paired_csv_text = load_git_file_text(
            repo_root, config.e07_baseline_commit, config.e07_paired_csv_relpath
        )
        if e07_paired_csv_text is None:
            e07_paired_csv_text = (repo_root / config.e07_paired_csv_relpath).read_text(
                encoding="utf-8"
            )
    e07_rows = list(csv.DictReader(io.StringIO(e07_paired_csv_text)))
    e07_by_key = {(r["deadline_id"], r["route_id"], int(r["seed"])): r for r in e07_rows}
    e07_missing = sorted(expected_keys - set(e07_by_key.keys()))

    str_cols = (
        ("both_timely_shore_used_obs_ids", "both_visible_selector_used_obs_ids"),
        ("both_timely_shore_chosen_label", "both_visible_chosen_label"),
        ("both_timely_flown_label", "both_visible_chosen_label"),
        ("both_timely_flown_cell", "both_visible_chosen_cell"),
        ("both_timely_target_collected", "both_visible_target_collected"),
        ("both_timely_target_delivered_on_time", "both_visible_target_delivered_on_time"),
        ("both_timely_target_delivery_step", "both_visible_target_delivery_step"),
        ("both_timely_other_delivered_on_time", "both_visible_other_delivered_on_time"),
    )
    float_cols = (
        ("both_timely_score_P_db", "both_visible_score_P_db", float_tol),
        ("both_timely_score_Q_db", "both_visible_score_Q_db", float_tol),
        ("both_timely_target_collect_snr_db", "both_visible_target_collect_snr_db", float_tol),
        (
            "both_timely_target_delivery_complete_time_s",
            "both_visible_target_delivery_complete_time_s",
            float_tol,
        ),
        (
            "both_timely_other_delivery_complete_time_s",
            "both_visible_other_delivery_complete_time_s",
            float_tol,
        ),
        ("both_timely_J_target", "both_visible_J_target", float_tol),
        ("both_timely_J_other", "both_visible_J_other", float_tol),
        ("both_timely_J_team", "both_visible_J_team", float_tol),
        ("both_timely_team_propulsion_j", "both_visible_team_propulsion_j", 1e-9),
        ("both_timely_team_sensor_j", "both_visible_team_sensor_j", 1e-9),
        ("both_timely_team_comm_device_j", "both_visible_team_comm_device_j", 1e-9),
        ("both_timely_team_rf_j", "both_visible_team_rf_j", 1e-9),
        ("both_timely_team_buoy_tx_j", "both_visible_team_buoy_tx_j", 1e-9),
        ("both_timely_team_total_energy_j", "both_visible_team_total_energy_j", 1e-9),
        ("both_timely_team_active_energy_j", "both_visible_team_active_energy_j", 1e-9),
        ("both_timely_team_waiting_energy_j", "both_visible_team_waiting_energy_j", 1e-9),
    )

    e07_mismatches: list[str] = []
    e07_max_diff = 0.0
    e07_matched_rows = 0
    for key in sorted(expected_keys):
        if key not in e08_by_key or key not in e07_by_key:
            continue
        r8 = e08_by_key[key]
        r7 = e07_by_key[key]
        ok_row = True
        for c8, c7 in str_cols:
            if r8[c8] != r7[c7]:
                ok_row = False
                e07_mismatches.append(f"{r8['case_id']}.{c8}:{r8[c8]!r}!={r7[c7]!r}")
        for c8, c7, tol in float_cols:
            v8, v7 = r8[c8], r7[c7]
            if (v8 == "") != (v7 == ""):
                ok_row = False
                e07_mismatches.append(f"{r8['case_id']}.{c8}:{v8!r}!={v7!r}")
                continue
            if v8 == "":
                continue
            diff = abs(float(v8) - float(v7))
            e07_max_diff = max(e07_max_diff, diff)
            if diff > tol or math.isnan(diff):
                ok_row = False
                e07_mismatches.append(f"{r8['case_id']}.{c8}:{v8}!={v7}(diff={diff})")
        if ok_row:
            e07_matched_rows += 1

    # 3. Offline public observation replay from E05 JSONL for all 3 arms
    jsonl_path = (
        Path(e05_observations_jsonl_path)
        if e05_observations_jsonl_path is not None
        else repo_root / config.e05_observations_jsonl_relpath
    )
    obs_records = read_e05_selection_observations_jsonl(jsonl_path)

    fk_mismatches: list[str] = []
    replay_mismatches: list[str] = []
    replay_score_max_diff = 0.0
    dec_cache: dict[tuple[str, str], ServiceCellDecision] = {}

    for row in e08_rows:
        cid = row["case_id"]
        fk = row["e05_selection_record_key"]
        if fk not in obs_records:
            fk_mismatches.append(f"{cid}:missing_fk:{fk}")
            continue
        rec = obs_records[fk]
        if (
            int(rec["seed"]) != int(row["seed"])
            or str(rec["group_id"]) != str(row["route_id"])
            or row["deadline_id"] not in rec.get("deadlines", ())
        ):
            fk_mismatches.append(f"{cid}:fk_mismatch:{fk}")
            continue

        raw_obs = tuple(deserialize_public_observation(item) for item in rec["observations"])
        for arm_id in E08_ARM_IDS:
            arm_spec = config.arms[arm_id]
            uplink_ok = (config.decision_time_s + arm_spec.uplink_delay_s) <= config.decision_time_s + 1e-12
            downlink_ok = (config.decision_time_s + arm_spec.downlink_delay_s) <= config.decision_time_s + 1e-12
            cache_key = (fk, "timely" if uplink_ok else "empty")
            if cache_key not in dec_cache:
                dec_cache[cache_key] = select_service_cell_public(
                    mapper,
                    initial_belief,
                    raw_obs if uplink_ok else (),
                    target_buoy_id=e05.target_buoy_id,
                    candidate_p=e05.candidate_p_cell,
                    candidate_q=e05.candidate_q_cell,
                    selection_time_s=config.decision_time_s,
                    predict_time_s=e05.uav1_collect_time_s,
                )
            dec = dec_cache[cache_key]
            expected_flown = dec.chosen_label if downlink_ok else config.fallback_service_cell_label

            dp = abs(dec.score_p_db - float(row[f"{arm_id}_score_P_db"]))
            dq = abs(dec.score_q_db - float(row[f"{arm_id}_score_Q_db"]))
            replay_score_max_diff = max(replay_score_max_diff, dp, dq)
            if dp > float_tol or dq > float_tol:
                replay_mismatches.append(f"{cid}.{arm_id}:score_diff={max(dp, dq)}")
            if dec.chosen_label != row[f"{arm_id}_shore_chosen_label"]:
                replay_mismatches.append(f"{cid}.{arm_id}:shore_mismatch")
            if expected_flown != row[f"{arm_id}_flown_label"]:
                replay_mismatches.append(f"{cid}.{arm_id}:flown_mismatch")
            if ";".join(dec.used_observation_ids) != row[f"{arm_id}_shore_used_obs_ids"]:
                replay_mismatches.append(f"{cid}.{arm_id}:used_obs_mismatch")

    e07_ok = len(e07_missing) == 0 and len(e07_mismatches) == 0 and e07_matched_rows == len(expected_keys)
    replay_ok = len(fk_mismatches) == 0 and len(replay_mismatches) == 0 and replay_score_max_diff <= float_tol

    return {
        "matched": bool(e08_keyset_ok and e07_ok and replay_ok),
        "expected_key_count": len(expected_keys),
        "actual_e08_row_count": len(e08_rows),
        "e08_keyset_complete": e08_keyset_ok,
        "e08_missing_key_count": len(e08_missing_keys),
        "e08_extra_key_count": len(e08_extra_keys),
        "e08_duplicate_key_count": len(e08_dup_keys),
        "both_timely_vs_e07_visible": {
            "baseline_commit": config.e07_baseline_commit,
            "matched": e07_ok,
            "e07_missing_key_count": len(e07_missing),
            "rows_matched": e07_matched_rows,
            "columns_checked_per_row": len(str_cols) + len(float_cols),
            "max_abs_diff": float(e07_max_diff),
            "mismatch_count": len(e07_mismatches),
            "mismatches_sample": e07_mismatches[:10],
        },
        "offline_three_arm_replay": {
            "matched": replay_ok,
            "float_tolerance_db": float(float_tol),
            "foreign_key_mismatch_count": len(fk_mismatches),
            "replay_mismatch_count": len(replay_mismatches),
            "score_max_abs_diff_db": float(replay_score_max_diff),
            "mismatches_sample": (fk_mismatches + replay_mismatches)[:10],
        },
    }


def compare_e08_runs(
    first: E08RunResult,
    second: E08RunResult,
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
            for field in E08_PAIRED_CSV_FIELDS:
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

    sum_mismatches: list[str] = []
    sum_max_diff = [0.0]
    _compare_nested(
        first.summary,
        second.summary,
        path="",
        float_tol=float_tol,
        skip_keys=frozenset({"rerun_consistency", "run_metadata", "formal_offline_verification"}),
        mismatches=sum_mismatches,
        max_diff=sum_max_diff,
    )
    return {
        "matched": len(row_mismatches) == 0 and len(sum_mismatches) == 0,
        "rows_checked": len(first.cases),
        "fields_per_row_checked": len(E08_PAIRED_CSV_FIELDS),
        "row_max_abs_diff": float(row_max_diff),
        "summary_max_abs_diff": float(sum_max_diff[0]),
        "row_mismatch_count": len(row_mismatches),
        "summary_mismatch_count": len(sum_mismatches),
        "row_mismatches_sample": row_mismatches[:10],
        "summary_mismatches_sample": sum_mismatches[:10],
    }


def write_e08_paired_csv(cases: Sequence[E08PairedCase], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(E08_PAIRED_CSV_FIELDS))
        writer.writeheader()
        for item in cases:
            writer.writerow(item.to_csv_row())


def write_e08_summary_json(summary: Mapping[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def render_e08_report_md(
    result: E08RunResult,
    *,
    reproduce_command: str,
    verify_command: str = (
        "python scripts/verify_e08_control_timing.py "
        "--config configs/scenarios/e08.yaml "
        "--paired-csv docs/experiments/results/E08/paired.csv"
    ),
    pytest_summary: str = "not_recorded_in_cli",
) -> str:
    """Render the Chinese E08 report strictly from observed run data."""

    s = result.summary
    ver = s["verifications"]
    sc = s["sample_counts"]
    env_meta = s["environment"]
    boot = s["bootstrap"]
    rerun = s.get("rerun_consistency")
    fver = s.get("formal_offline_verification")

    d5_det = s["deadlines"]["deadline_5"]["routes"]["detour"]
    d5_dir = s["deadlines"]["deadline_5"]["routes"]["direct"]
    d7_det = s["deadlines"]["deadline_7"]["routes"]["detour"]
    d7_dir = s["deadlines"]["deadline_7"]["routes"]["direct"]
    c_ul = d5_det["contrasts"]["uplink_late_minus_both_timely"]
    c_dl = d5_det["contrasts"]["downlink_late_minus_both_timely"]
    d_ul = d5_dir["contrasts"]["uplink_late_minus_both_timely"]
    d_dl = d5_dir["contrasts"]["downlink_late_minus_both_timely"]
    n_seeds = int(s["seeds"]["count"])
    seed_start = int(s["seeds"]["start"])
    seed_end = int(s["seeds"]["end"])
    d7_det_ul = d7_det["contrasts"]["uplink_late_minus_both_timely"]
    d7_det_dl = d7_det["contrasts"]["downlink_late_minus_both_timely"]
    d7_dir_ul = d7_dir["contrasts"]["uplink_late_minus_both_timely"]
    d7_dir_dl = d7_dir["contrasts"]["downlink_late_minus_both_timely"]
    d7_other_min = min(
        rs["arms"][arm_id]["other_delivered_count"]
        for rs in (d7_det, d7_dir)
        for arm_id in E08_ARM_IDS
    )
    unique_w = sc["unique_delivery_changed_route_worlds"]
    unique_w_desc = (
        "、".join(f"`{w['route_id']}` 种子 `{w['seed']}`" for w in unique_w)
        if unique_w
        else "无"
    )

    lines: list[str] = [
        "# E08 实验报告：岸站摘要和航路指令迟到怎样影响准时交付",
        "",
        "## 1. 核心结论摘要",
        "",
        "### 测试内容",
        (
            f"沿用 E07 相同物理参数、`{n_seeds}` 个独立世界（种子 `{seed_start}..{seed_end}`）、两条固定一号机路线（绕行 `detour`、直达 `direct`）"
            f"与两档截止期（`deadline_5` 主场景、`deadline_7` 对照），只改变首帧控制消息跨越 16 s 决策边界的到达时刻，"
            f"真实执行三组共 `{sc['total_rollouts_executed']:,}` 次仿真（`{sc['total_paired_units']:,}` 个三组配对单元）："
            f"**双向及时**（摘要 16 s 到岸、指令 16 s 到二号机，回归 E07 冻结 `both_visible`）、"
            f"**仅上行迟到**（一号机整份首帧摘要 17 s 到岸、指令 16 s 到二号机）与"
            f"**仅下行迟到**（摘要 16 s 到岸、指令 17 s 到二号机，16 s 出发时按预装回退航路 `P` 执行并记录 17 s 机上收令）。"
            f"历史共享雷达按岸站收摘要后再加本组下行延迟转发（及时 16 s、两迟到组 17 s 均早于 28 s 感知结束），采集时继续与 26 s 本机同帧雷达融合对准。"
        ),
        "",
        "### 主要发现（分别解释仅上行迟到与仅下行迟到）",
        (
            f"- **仅上行摘要迟到（`uplink_late − both_timely`，主场景截止步 5 · 绕行）**："
            f"因整份步 0 摘要 17 s 才到岸，岸站在 16 s 缺少首帧信息（`shore_used_obs_ids` 为空），平局全部选 `P`，"
            f"导致岸站选点相对及时组改变 **`{c_ul['shore_reassignment_vs_timely_count']}/{n_seeds}`** 次，指令与实飞点不符 **`{c_ul['shore_vs_flown_mismatch_count']}`** 次，"
            f"实飞服务点相对及时组改变 **`{c_ul['flown_changed_vs_timely_count']}/{n_seeds}`**（{_fmt_pct(c_ul['flown_changed_vs_timely_rate'])}）次。"
            f"目标采集 SNR 配对差 `{_fmt_num(c_ul['delta_target_collect_snr_db']['mean'], 4, signed=True)} dB` "
            f"（95% CI `[{_fmt_num(c_ul['delta_target_collect_snr_db']['ci_low'], 4, signed=True)}, {_fmt_num(c_ul['delta_target_collect_snr_db']['ci_high'], 4, signed=True)}]`），"
            f"实际改变准时交付 **`{c_ul['delivery_changed_count']}`** 次（迟到组胜/平/负 = `{c_ul['win_tie_loss_team']['late_wins']} / {c_ul['win_tie_loss_team']['ties']} / {c_ul['win_tie_loss_team']['late_losses']}`），"
            f"全队 `ΔJ_team = {_fmt_num(c_ul['delta_J_team']['mean'], 4, signed=True)}`（95% CI `[{_fmt_num(c_ul['delta_J_team']['ci_low'], 4, signed=True)}, {_fmt_num(c_ul['delta_J_team']['ci_high'], 4, signed=True)}]`）。"
            f"直达路线实飞改点 **`{d_ul['flown_changed_vs_timely_count']}/{n_seeds}`** 次、改变准时交付 **`{d_ul['delivery_changed_count']}`** 次（`ΔJ_team = {_fmt_num(d_ul['delta_J_team']['mean'], 4, signed=True)}`）。"
        ),
        (
            f"- **仅下行指令迟到（`downlink_late − both_timely`，主场景截止步 5 · 绕行）**："
            f"岸站 16 s 已收到完整摘要，岸站选点与及时组完全一致（岸站改派 **`{c_dl['shore_reassignment_vs_timely_count']}/{n_seeds}`**），但 16 s 发出的指令 17 s 才到二号机，"
            f"二号机按预装回退 `P` 出发，导致**指令与实飞点不符达 `{c_dl['shore_vs_flown_mismatch_count']}/{n_seeds}`**（直达 `{d_dl['shore_vs_flown_mismatch_count']}/{n_seeds}`），"
            f"实飞点相对及时组同样改变 **`{c_dl['flown_changed_vs_timely_count']}/{n_seeds}`** 次（直达 **`{d_dl['flown_changed_vs_timely_count']}/{n_seeds}`** 次）。"
            f"因两迟到组实飞点同为 `P` 且转发雷达均在 17 s（早于 28 s）到达，两者逐包采集 SNR、对准来源、到岸结果与能耗完全一致（绕行改变准时交付 **`{c_dl['delivery_changed_count']}`** 次，`ΔJ_team = {_fmt_num(c_dl['delta_J_team']['mean'], 4, signed=True)}`，95% CI `[{_fmt_num(c_dl['delta_J_team']['ci_low'], 4, signed=True)}, {_fmt_num(c_dl['delta_J_team']['ci_high'], 4, signed=True)}]`；直达 **`{d_dl['delivery_changed_count']}`** 次）。"
            f"但两者在**控制闭环内部机制**上完全不同：上行迟到表现为“岸站无观测可决策”，下行迟到表现为“岸站已做出有效改派（绕行 `{c_dl['shore_vs_flown_mismatch_count']}` 次、直达 `{d_dl['shore_vs_flown_mismatch_count']}` 次选 `Q`）却因指令迟到无法在机上执行”。"
        ),
        (
            f"- **宽松对照（截止步 7）**：一号机自身包送达数在三组最低为 `{d7_other_min}/{n_seeds}`（{_fmt_pct(d7_other_min / n_seeds if n_seeds else None)}）；"
            f"绕行路线下仅上行迟到/仅下行迟到分别改变实飞 `{d7_det_ul['flown_changed_vs_timely_count']}`/`{d7_det_dl['flown_changed_vs_timely_count']}` 次、改变准时交付 `{d7_det_ul['delivery_changed_count']}`/`{d7_det_dl['delivery_changed_count']}` 次；"
            f"直达路线分别改变实飞 `{d7_dir_ul['flown_changed_vs_timely_count']}`/`{d7_dir_dl['flown_changed_vs_timely_count']}` 次、改变准时交付 `{d7_dir_ul['delivery_changed_count']}`/`{d7_dir_dl['delivery_changed_count']}` 次"
            f"（全部差异独立路线-世界共 `{len(unique_w)}` 个：{unique_w_desc}）。"
        ),
        "",
        "### 对应问题",
        (
            "本实验直接回应 R6（岸基双向控制数传架构）与 R1（跨机信息时效）：拆解上行摘要迟到与下行航路指令迟到各自如何打断"
            "“机上测量 → 岸站选点 → 机上执行”闭环，并量化单次错过 16 s 决策边界对实飞航路、实际采集 SNR 与准时交付的影响。"
        ),
        "",
        "### 证据边界与设定影响说明",
        (
            "- **固定回退航路 `P`**：本实验在三组统一预装 `P=(1,8)` 作为无有效指令时的回退，恰好与岸站无观测时“同分选 P”的结果重合，因此两迟到组在本次单窗口任务中产生了相同的实飞点与交付结局；若回退策略改为原地悬停或不同候选点，下行迟到的代价将显著不同于上行迟到。\n"
            "- **固定行动时刻与单次控制机会**：二号机固定在 16 s 启航且后续不再重规划，错过该单次窗口即锁定全程；真实任务若支持多步重路由或中途改航，17 s 迟到的指令仍可能在后续步产生补救价值。\n"
            "- **人为边界时延**：16 s 与 17 s 用于精准检验跨越决策边界的机制效应，不代表真实海面电台的时延分布、丢包率或带宽限制。"
        ),
        "",
        "## 2. 代码追溯与完整核验",
        "",
        "| 项目 | 记录值 |",
        "| --- | --- |",
        f"| 任务版本 | `{s['task_version']}` |",
        f"| 代码提交 SHA | `{s['code_sha']}`（working_tree_dirty=`{s['working_tree_dirty']}`） |",
        f"| E08 配置 | `{s['config_relpath']}`（SHA-256: `{s['config_sha256']}`） |",
        f"| 对照基线 | E07 冻结提交 `{s['e07_baseline_commit']}`；E05-v1.1 公开观测 `{s['e05_baseline_commit']}` |",
        f"| 样本规模 | `{n_seeds}` 独立世界（`{seed_start}..{seed_end}`）× 2 路线 × 2 截止期 = `{sc['total_paired_units']}` 三组单元 / `{sc['total_rollouts_executed']}` 次执行 |",
        f"| Bootstrap 设置 | 共同种子重采样 `{boot['resamples']}` 次，置信水平 `{boot['confidence_level']}`，随机种子 `{boot['seed']}` |",
        f"| 运行环境 | Python `{env_meta['python_version']}`，NumPy `{env_meta['numpy_version']}`，PyYAML `{env_meta['pyyaml_version']}`，OS `{env_meta['platform']}` |",
        f"| 自动化测试 | `{pytest_summary}` |",
        f"| 复现命令 | `{reproduce_command}` |",
        f"| 离线核验命令 | `{verify_command}` |",
        "",
        "### 核验结果",
        "",
        "| 核验项 | 结果 | 关键数值 |",
        "| --- | --- | --- |",
        f"| 三组选点前首帧观测与开销全同 | `{'PASS' if ver['pre_selection_identity_all_three_arms']['matched'] else 'FAIL'}` | max_energy_diff=`{ver['pre_selection_identity_all_three_arms']['max_energy_diff_j']:.3e} J` |",
        f"| 各步末外生世界对齐（16..128 s） | `{'PASS' if ver['exogenous_world_aligned']['matched'] else 'FAIL'}` | max_abs_diff=`{ver['exogenous_world_aligned']['max_abs_diff']:.3e}` |",
        f"| 上行迟到组 16 s 岸站零消费审计（含直达 `buoy_other`） | `{'PASS' if ver['uplink_late_zero_step0_obs_consumed']['all_zero'] else 'FAIL'}` | 全部 `{len(result.cases)}` 行 `shore_used_obs_ids == ''` |",
        f"| 下行迟到组岸站选点与及时组一致 + 机上回退审计 | `{'PASS' if ver['downlink_late_shore_matches_timely']['all_matched'] else 'FAIL'}` | 全部 `{len(result.cases)}` 行岸站一致，指令与实飞不符总计 `{ver['downlink_late_shore_matches_timely']['shore_vs_flown_mismatches_total']}` 行 |",
        f"| 两迟到组同实飞点对准来源、逐包结局与能耗一致 | `{'PASS' if ver['late_arms_same_flown_outcome_and_energy']['all_exact'] else 'FAIL'}` | max_abs_diff=`{ver['late_arms_same_flown_outcome_and_energy']['max_abs_diff']:.3e}` |",
    ]
    if fver is not None:
        e7v = fver["both_timely_vs_e07_visible"]
        rep = fver["offline_three_arm_replay"]
        lines.extend(
            [
                f"| 2,000 期望键集完整性核验（无缺行/无重行） | `{'PASS' if fver['e08_keyset_complete'] else 'FAIL'}` | actual=`{fver['actual_e08_row_count']}/{fver['expected_key_count']}`, missing=`{fver['e08_missing_key_count']}` |",
                f"| 双向及时组逐行对照冻结 E07（`{e7v['baseline_commit'][:7]}`）`both_visible` | `{'PASS' if e7v['matched'] else 'FAIL'}` | matched=`{e7v['rows_matched']}/{fver['expected_key_count']}`, cols=`{e7v['columns_checked_per_row']}`, max_diff=`{e7v['max_abs_diff']:.3e}` |",
                f"| 三组离线公开观测重放（仅读 E05 JSONL） | `{'PASS' if rep['matched'] else 'FAIL'}` | score_max_diff=`{rep['score_max_abs_diff_db']:.3e} dB`, fk_mm=`{rep['foreign_key_mismatch_count']}`, replay_mm=`{rep['replay_mismatch_count']}` |",
            ]
        )
    if rerun is not None:
        lines.append(
            f"| 二次正式复跑一致性（2,000 行全字段 + 全摘要） | `{'PASS' if rerun['matched'] else 'FAIL'}` | "
            f"rows={rerun['rows_checked']}x{rerun['fields_per_row_checked']}, "
            f"row_max_diff=`{rerun['row_max_abs_diff']:.3e}`, summary_max_diff=`{rerun['summary_max_abs_diff']:.3e}` |"
        )

    lines.extend(["", "## 3. 两种迟到相对双向及时的配对对比（`迟到 − 双向及时`）", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 对比项 | 岸站改派数 | 指令≠实飞数 | 实飞改点数 | `ΔSNR` 均值 (95% CI, dB) | 0 dB 跨门限 (+/−) | 全队 `ΔJ_team` (95% CI) | `ΔJ_target` / `ΔJ_other` | 交付胜/平/负 |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for ckey, clabel in (
                ("uplink_late_minus_both_timely", "仅上行迟到 − 双向及时"),
                ("downlink_late_minus_both_timely", "仅下行迟到 − 双向及时"),
            ):
                c = rs["contrasts"][ckey]
                jt = c["delta_J_team"]
                snr = c["delta_target_collect_snr_db"]
                tc = c["threshold_crossings_0db"]
                w = c["win_tie_loss_team"]
                lines.append(
                    f"| {d.deadline_id} | `{rt.route_id}` | {clabel} | "
                    f"`{c['shore_reassignment_vs_timely_count']}` | `{c['shore_vs_flown_mismatch_count']}` | "
                    f"`{c['flown_changed_vs_timely_count']}` | "
                    f"`{_fmt_num(snr['mean'], 4, signed=True)}` `[{_fmt_num(snr['ci_low'], 4, signed=True)}, {_fmt_num(snr['ci_high'], 4, signed=True)}]` | "
                    f"`+{tc['fail_to_pass']} / -{tc['pass_to_fail']}` | "
                    f"`{_fmt_num(jt['mean'], 3, signed=True)}` `[{_fmt_num(jt['ci_low'], 3, signed=True)}, {_fmt_num(jt['ci_high'], 3, signed=True)}]` | "
                    f"`{_fmt_num(c['delta_J_target']['mean'], 3, signed=True)}` / `{_fmt_num(c['delta_J_other']['mean'], 3, signed=True)}` | "
                    f"`{w['late_wins']} / {w['ties']} / {w['late_losses']}` |"
                )

    lines.extend(["", "## 4. 三组原值表现、站选/实飞分布与分项能耗", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 组别 | 站选 P/Q | 实飞 P/Q | 站选≠实飞 | 全队均分（余量） | 二号机送达率 | 推进能耗 (J) | 全窗总能耗 (J) | 活跃 / 等待 (J) |",
            "| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
        ]
    )
    arm_cn = {
        "both_timely": "双向及时 (16s/16s)",
        "uplink_late": "仅上行迟到 (17s/16s)",
        "downlink_late": "仅下行迟到 (16s/17s)",
    }
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for arm_id in E08_ARM_IDS:
                a = rs["arms"][arm_id]
                em = a["energy_mean_j"]
                lines.append(
                    f"| {d.deadline_id} | `{rt.route_id}` | {arm_cn[arm_id]} | "
                    f"`{a['shore_P_count']} / {a['shore_Q_count']}` | `{a['flown_P_count']} / {a['flown_Q_count']}` | "
                    f"`{a['shore_vs_flown_mismatch_count']}` | "
                    f"`{_fmt_num(a['mean_J_team'], 2)}` (`{_fmt_num(a['headroom_to_200_bits'], 2)}`) | "
                    f"`{_fmt_pct(a['target_delivery_rate'])}` ({a['target_delivered_count']}/{n_seeds}) | "
                    f"`{_fmt_num(em['team_propulsion_j'], 2)}` | `{_fmt_num(em['team_total_energy_j'], 2)}` | "
                    f"`{_fmt_num(em['team_active_energy_j'], 2)}` / `{_fmt_num(em['team_waiting_energy_j'], 2)}` |"
                )

    lines.extend(["", "## 5. 到岸结局改变的种子消息时间线明细", ""])
    lines.append(
        f"注：两档截止期共用同一批世界，共 `{len(unique_w)}` 个独立（路线，种子）在三组间出现到岸结局变化（步 0 雷达 10.0 s、导频采样 12.0 s、机上接收 12.4 s、摘要生成 16.0 s；目标包截止步 2）。"
    )
    lines.extend(
        [
            "",
            "| 路线 | 种子 | 截止期 | 双向及时（摘要/指令/雷达可用 · 站选→实飞 · SNR · 到岸） | 仅上行迟到 | 仅下行迟到 |",
            "| --- | ---: | --- | --- | --- | --- |",
        ]
    )
    any_chg = False
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            for item in ds["routes"][rt.route_id]["delivery_changed_cases"]:
                any_chg = True
                cells = []
                for arm_id in E08_ARM_IDS:
                    ad = item["arms"][arm_id]
                    deliv_txt = (
                        f"步{ad['target_delivery_step']}({ad['target_delivery_complete_time_s']:.1f}s)"
                        if ad["target_delivered_on_time"]
                        else "过期"
                    )
                    cells.append(
                        f"`{ad['summary_shore_arrival_s']:.0f}s/{ad['cmd_uav1_arrival_s']:.0f}s/{ad['shared_radar_uav1_avail_s']:.0f}s` · "
                        f"`{ad['shore_chosen_label']}→{ad['flown_label']}` · "
                        f"`{_fmt_num(ad['target_collect_snr_db'], 2)} dB` · {deliv_txt}"
                    )
                lines.append(
                    f"| `{item['route_id']}` | `{item['seed']}` | `{item['deadline_id']}` | "
                    + " | ".join(cells)
                    + " |"
                )
    if not any_chg:
        lines.append("| — | — | — | 无变化种子 | — | — |")

    lines.extend(
        [
            "",
            "## 6. 产物清单",
            "",
            "- `docs/experiments/results/E08/report.md`：本实验报告（E08-v1）。",
            "- `docs/experiments/results/E08/summary.json`：三组原值、两种迟到配对对比、95% Bootstrap 区间、E07 基线对齐、离线重放与复跑校验结果。",
            f"- `docs/experiments/results/E08/paired.csv`：共 `{len(result.cases)}` 行三组配对明细（{n_seeds} 种子 × 2 路线 × 2 截止期，{len(E08_PAIRED_CSV_FIELDS)} 列），含消息到达时刻、岸站选点、机上实飞点、对准雷达来源及可用时刻、逐包到岸时刻与分项能耗。",
            "",
        ]
    )
    return "\n".join(lines)
