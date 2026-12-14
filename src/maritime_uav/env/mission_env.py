"""Event-driven centralized continuous-waypoint multi-UAV mission environment.

Stage-2 architectural guarantees:
- Exact-time per-packet transfer settlement: each packet in a batch upload or
  collection settles at its own true completion timestamp using the physical
  channel at that instant (never retroactively at batch end, never reading
  future channels).
- Event-partition-invariant exogenous physical paths: wind, moored buoys, and
  link residuals evolve on absolute-time OU paths independent of how events
  subdivide the timeline.
- Separated decision / send / arrival / lock / departure timing: positive
  downlink delays can still arrive on time when ``downlink_command_delay_s <=
  command_lead_time_s``. Onboard fallback strictly uses preloaded or last
  acknowledged onboard state and NEVER reads from an unarrived shore command.
- Causal concealment before summary arrival: ``pending_summary_count`` never
  exposes training-time counterfactual masking prior to ``SUMMARY_ARRIVAL``.
- Multi-UAV cross-event probe lineage: every committed probe carries a stable
  ``probe_id`` and ``origin_decision_index`` preserved across arbitrary
  intermediate events and round boundaries until its summary arrives.
"""

from __future__ import annotations

import copy
import heapq
import math
from dataclasses import dataclass, replace

from maritime_uav.core.errors import InvalidActionError, MissionStateError
from maritime_uav.core.types import (
    EVENT_PRIORITY,
    SHORE_BASE_ID,
    BeliefState,
    CandidateScreeningStats,
    CommandRecord,
    DataPacket,
    DeliveryLedgerEntry,
    EventKind,
    EventTransition,
    FallbackPlan,
    JointCandidate,
    LinkEndpoint,
    MapLayerKind,
    MeasurementSummaryRecord,
    Observation,
    ObservationBatch,
    ObservationSource,
    ObservationStatus,
    PacketLocation,
    PacketTransferEvent,
    Point2D,
    ShoreDecisionView,
    UAVLegAssignment,
    UAVMode,
    UAVTelemetry,
    format_buoy_subject,
    format_link_subject,
)
from maritime_uav.env.candidates import JointCandidateGenerator
from maritime_uav.env.config import EventMissionConfig, PacketSpec, UAVSpec
from maritime_uav.env.ledger import PacketLedger
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap, align_buoy_from_public_radars
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.random import stable_key_generator
from maritime_uav.physics.world import ContinuousPhysicalWorld, build_continuous_world
from maritime_uav.sensing.measurements import radar_geometry, wrap_angle
from maritime_uav.sensing.transfer import transmission_seconds

# Events that expose a new decision epoch to the shore scheduler
_DECISION_TRIGGER_EVENTS: frozenset[EventKind] = frozenset(
    {
        EventKind.LEG_COMPLETE,
        EventKind.COMM_COMPLETE,
        EventKind.SUMMARY_ARRIVAL,
        EventKind.COMMAND_ARRIVAL,
        EventKind.ORDER_RELEASE,
        EventKind.MISSION_END,
    }
)


@dataclass
class _OnboardRadarItem:
    observation: Observation
    available_time_s: float


@dataclass
class _UAVRuntime:
    spec: UAVSpec
    position: Point2D
    battery_j: float
    cache_packet_ids: list[str]
    mode: UAVMode
    busy_until_s: float
    locked_assignment: UAVLegAssignment | None
    fallback_plan: FallbackPlan
    onboard_radars: list[_OnboardRadarItem]
    # Continuous flight interpolation state for intermediate events
    leg_start_pos: Point2D
    leg_end_pos: Point2D
    leg_start_s: float
    leg_end_s: float
    energy_charged_until_s: float = 0.0
    propulsion_j: float = 0.0
    sensor_j: float = 0.0
    comm_device_j: float = 0.0
    rf_j: float = 0.0
    # Radars gathered during the current active stop (for attachment to summary)
    stop_local_radars: list[Observation] | None = None


@dataclass
class _PacketRuntime:
    spec: PacketSpec
    released: bool
    location: PacketLocation
    holder_id: str
    collected_time_s: float | None = None
    delivered_time_s: float | None = None


@dataclass
class _ScheduledEvent:
    time_s: float
    kind: EventKind
    entity_id: str
    seq: int
    payload: dict[str, object]


class EventDrivenMissionEnv:
    """Single canonical event-driven environment for fixed rules and recurrent PPO."""

    def __init__(self, config: EventMissionConfig) -> None:
        config.validate()
        self.config = config
        self.prior = MapPrior.from_geometry(
            origin_x_m=config.origin_x_m,
            origin_y_m=config.origin_y_m,
            domain_width_m=config.domain_width_m,
            domain_height_m=config.domain_height_m,
            map_cell_size_m=config.map_cell_size_m,
            altitude_m=config.altitude_m,
            shore_xy=config.shore_xy,
            shore_antenna_height_m=config.shore_antenna_height_m,
            buoy_antenna_height_m=config.buoy_antenna_height_m,
            wind_mean_east_mps=config.wind_mean_east_mps,
            wind_mean_north_mps=config.wind_mean_north_mps,
            wind_sigma_mps=config.wind_sigma_mps,
            wind_length_m=config.wind_length_m,
            wind_tau_s=config.wind_tau_s,
            wind_noise_mps=config.wind_noise_mps,
            buoy_specs=config.buoys,
            radar_range_noise_m=config.radar_range_noise_m,
            radar_azimuth_noise_rad=config.radar_azimuth_noise_rad,
            pilot_noise_db=config.pilot_noise_db,
            buoy_link=config.buoy_to_uav,
            shore_link=config.uav_to_shore,
            link_min_distance_m=config.link_min_distance_m,
            link_max_distance_m=config.link_max_distance_m,
        )
        self.mapper = SpatiotemporalBeliefMap(self.prior)
        self.candidate_generator = JointCandidateGenerator(config, self.mapper)

        self._seed: int = 0
        self._world: ContinuousPhysicalWorld | None = None
        self._belief: BeliefState = self.mapper.initial_belief()
        self._ledger: PacketLedger = PacketLedger(config.packets)
        self._uavs: dict[str, _UAVRuntime] = {}
        self._packets: dict[str, _PacketRuntime] = {}
        self._buoy_energy_j: dict[str, float] = {}
        self._event_heap: list[tuple[float, int, str, int, _ScheduledEvent]] = []
        self._event_seq: int = 0
        self._decision_index: int = 0
        self._last_trigger: EventKind = EventKind.ORDER_RELEASE
        self._arrived_summaries: list[MeasurementSummaryRecord] = []
        self._shore_ingested_obs: list[Observation] = []
        self._pending_summary_ids: set[str] = set()
        self._generated_summaries: list[MeasurementSummaryRecord] = []
        self._last_command: CommandRecord | None = None
        self._command_history: list[CommandRecord] = []
        self._transfer_events: list[PacketTransferEvent] = []
        self._event_trace: list[tuple[float, str, str]] = []
        self._terminated: bool = False
        self._truncated: bool = False
        self._blocked_summary_ids: set[str] = set()
        self._current_candidates: tuple[JointCandidate, ...] = ()
        self._current_screening: CandidateScreeningStats = CandidateScreeningStats(0, 0, 0, 0, 0.0)
        self._total_sim_steps: int = 0

    def reset(self, *, seed: int = 0) -> ShoreDecisionView:
        """Initialize a fresh continuous episode at ``t = 0.0``."""

        self._seed = int(seed)
        cfg = self.config
        self._world = build_continuous_world(
            support_points_xy=cfg.physics_support_points(),
            altitude_m=cfg.altitude_m,
            shore_xy=cfg.shore_xy,
            shore_antenna_height_m=cfg.shore_antenna_height_m,
            buoy_antenna_height_m=cfg.buoy_antenna_height_m,
            wind_mean_east_mps=cfg.wind_mean_east_mps,
            wind_mean_north_mps=cfg.wind_mean_north_mps,
            wind_sigma_mps=cfg.wind_sigma_mps,
            wind_length_m=cfg.wind_length_m,
            wind_tau_s=cfg.wind_tau_s,
            buoy_specs=cfg.buoys,
            buoy_link=cfg.buoy_to_uav,
            shore_link=cfg.uav_to_shore,
            rotor=cfg.rotor,
            min_distance_m=cfg.link_min_distance_m,
            max_distance_m=cfg.link_max_distance_m,
            max_physics_dt_s=cfg.max_physics_dt_s,
            seed=self._seed,
        )
        self._belief = self.mapper.initial_belief()
        self._ledger = PacketLedger(cfg.packets)
        self._uavs = {}
        for spec in cfg.uavs:
            fb_buoy = spec.fallback_buoy_id
            if fb_buoy is None:
                # Infer default preloaded buoy nearest to fallback_point using public geometry only
                fb_buoy = min(
                    cfg.buoys,
                    key=lambda b: math.hypot(
                        b.anchor_x_m - spec.fallback_point.x_m,
                        b.anchor_y_m - spec.fallback_point.y_m,
                    ),
                ).buoy_id
            self._uavs[spec.uav_id] = _UAVRuntime(
                spec=spec,
                position=spec.start_point,
                battery_j=spec.battery_capacity_j,
                cache_packet_ids=[],
                mode=UAVMode.IDLE,
                busy_until_s=0.0,
                locked_assignment=None,
                fallback_plan=FallbackPlan(
                    action_kind=spec.fallback_action_kind,
                    target_point=spec.fallback_point,
                    target_buoy_id=fb_buoy,
                    packet_id=None,
                ),
                onboard_radars=[],
                leg_start_pos=spec.start_point,
                leg_end_pos=spec.start_point,
                leg_start_s=0.0,
                leg_end_s=0.0,
                energy_charged_until_s=0.0,
                stop_local_radars=[],
            )
        self._packets = {
            spec.packet_id: _PacketRuntime(
                spec=spec,
                released=False,
                location=PacketLocation.AT_BUOY,
                holder_id=spec.source_buoy_id,
            )
            for spec in cfg.packets
        }
        self._buoy_energy_j = {b.buoy_id: float(b.initial_energy_j) for b in cfg.buoys}
        self._event_heap = []
        self._event_seq = 0
        self._decision_index = 0
        self._last_trigger = EventKind.ORDER_RELEASE
        self._arrived_summaries = []
        self._shore_ingested_obs = []
        self._pending_summary_ids = set()
        self._generated_summaries = []
        self._last_command = None
        self._command_history = []
        self._transfer_events = []
        self._event_trace = []
        self._terminated = False
        self._truncated = False
        self._blocked_summary_ids = set()
        self._total_sim_steps = 0

        for spec in cfg.packets:
            self._push_event(
                spec.release_time_s,
                EventKind.ORDER_RELEASE,
                spec.packet_id,
                {"packet_id": spec.packet_id},
            )
        self._push_event(cfg.horizon_end_s, EventKind.MISSION_END, "horizon", {})

        self._process_events_at_time(0.0)
        view = self._build_decision_view()
        self._refresh_candidates(view)
        return view

    def clone(self) -> EventDrivenMissionEnv:
        """Return an isolated deep copy of the entire live simulation state."""

        if self._world is None:
            raise MissionStateError("cannot clone uninitialized environment")
        cloned = EventDrivenMissionEnv(self.config)
        cloned._seed = self._seed
        cloned._world = self._world.clone()
        cloned._belief = copy.deepcopy(self._belief)
        cloned._ledger = self._ledger.clone()
        cloned._uavs = copy.deepcopy(self._uavs)
        cloned._packets = copy.deepcopy(self._packets)
        cloned._buoy_energy_j = dict(self._buoy_energy_j)
        cloned._event_heap = copy.deepcopy(self._event_heap)
        cloned._event_seq = self._event_seq
        cloned._decision_index = self._decision_index
        cloned._last_trigger = self._last_trigger
        cloned._arrived_summaries = list(self._arrived_summaries)
        cloned._shore_ingested_obs = list(self._shore_ingested_obs)
        cloned._pending_summary_ids = set(self._pending_summary_ids)
        cloned._generated_summaries = list(self._generated_summaries)
        cloned._last_command = self._last_command
        cloned._command_history = list(self._command_history)
        cloned._transfer_events = list(self._transfer_events)
        cloned._event_trace = list(self._event_trace)
        cloned._terminated = self._terminated
        cloned._truncated = self._truncated
        cloned._blocked_summary_ids = set(self._blocked_summary_ids)
        cloned._current_candidates = self._current_candidates
        cloned._current_screening = self._current_screening
        cloned._total_sim_steps = self._total_sim_steps
        return cloned

    def set_blocked_summary_messages(self, message_ids: set[str] | frozenset[str]) -> None:
        """Mask specific measurement summaries from entering the shore scheduler/map.

        Causal concealment: does NOT alter ``pending_summary_count`` or any
        visible state before ``SUMMARY_ARRIVAL`` of the masked message(s).
        """

        self._blocked_summary_ids = set(message_ids)

    def current_view(self) -> ShoreDecisionView:
        return self._build_decision_view()

    def legal_candidates(self) -> tuple[JointCandidate, ...]:
        return self._current_candidates

    def screening_stats(self) -> CandidateScreeningStats:
        return self._current_screening

    def ledger_entries(self) -> tuple[DeliveryLedgerEntry, ...]:
        return self._ledger.entries()

    def transfer_events(self) -> tuple[PacketTransferEvent, ...]:
        return tuple(self._transfer_events)

    def generated_summaries(self) -> tuple[MeasurementSummaryRecord, ...]:
        return tuple(self._generated_summaries)

    def recompute_total_reward(self) -> float:
        return self._ledger.recompute_total_reward()

    def ledger_reconciled(self) -> bool:
        return self._ledger.is_reconciled()

    def event_trace(self) -> tuple[tuple[float, str, str], ...]:
        return tuple(self._event_trace)

    def command_history(self) -> tuple[CommandRecord, ...]:
        return tuple(self._command_history)

    def pending_summary_message_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._pending_summary_ids))

    def next_summary_arrival_message_ids(self) -> tuple[str, ...]:
        ids: list[str] = []
        for _t, _p, _eid, _seq, ev in self._event_heap:
            if ev.kind is EventKind.SUMMARY_ARRIVAL:
                mid = str(ev.payload["summary"].message_id)  # type: ignore[attr-defined]
                ids.append(mid)
        return tuple(sorted(set(ids)))

    def total_energy_summary_j(self) -> dict[str, float]:
        prop = sum(u.propulsion_j for u in self._uavs.values())
        sens = sum(u.sensor_j for u in self._uavs.values())
        comm = sum(u.comm_device_j for u in self._uavs.values())
        rf = sum(u.rf_j for u in self._uavs.values())
        return {
            "propulsion_j": float(prop),
            "sensor_j": float(sens),
            "comm_device_j": float(comm),
            "rf_j": float(rf),
            "total_uav_j": float(prop + sens + comm + rf),
        }

    def physical_snapshot(self):
        if self._world is None:
            raise MissionStateError("environment not reset")
        return self._world.snapshot()

    def step(self, candidate_id: str) -> EventTransition:
        """Commit one shore decision and advance chronologically to the next decision event."""

        if self._world is None:
            raise MissionStateError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise MissionStateError("episode has already ended")

        selected = next((c for c in self._current_candidates if c.candidate_id == candidate_id), None)
        if selected is None:
            raise InvalidActionError(f"illegal_or_unknown_candidate:{candidate_id}")

        self._total_sim_steps += 1
        t_dec = self._world.time_s
        cfg = self.config
        arr_times: list[tuple[str, float]] = []
        lock_times: list[tuple[str, float]] = []
        dep_times: list[tuple[str, float]] = []
        applied_flags: list[tuple[str, bool]] = []
        exec_sources: list[tuple[str, str]] = []
        exec_targets: list[tuple[str, Point2D]] = []
        exec_kinds: list[tuple[str, str]] = []
        exec_pkts: list[tuple[str, str | None]] = []
        fb_reasons: list[tuple[str, str]] = []

        # 1. Dispatch shore command at t_sent = t_dec; separate arrival, lock, and departure
        t_sent = t_dec
        cmd_arr_s = t_sent + cfg.downlink_command_delay_s
        for assign in selected.assignments:
            uav = self._uavs[assign.uav_id]
            arr_times.append((uav.spec.uav_id, cmd_arr_s))
            if assign.action_kind == "locked_continue":
                lock_times.append((uav.spec.uav_id, uav.busy_until_s))
                dep_times.append((uav.spec.uav_id, uav.leg_start_s))
                applied_flags.append((uav.spec.uav_id, False))
                exec_sources.append((uav.spec.uav_id, "already_locked"))
                exec_targets.append((uav.spec.uav_id, uav.leg_end_pos))
                exec_kinds.append(
                    (
                        uav.spec.uav_id,
                        "idle" if uav.locked_assignment is None else uav.locked_assignment.action_kind,
                    )
                )
                exec_pkts.append(
                    (
                        uav.spec.uav_id,
                        None if uav.locked_assignment is None else uav.locked_assignment.packet_id,
                    )
                )
                fb_reasons.append((uav.spec.uav_id, ""))
                continue

            # Free UAV locks at t_lock = t_dec + command_lead_time_s (supports positive timely delay!)
            t_lock = t_dec + cfg.command_lead_time_s
            t_dep = t_lock
            lock_times.append((uav.spec.uav_id, t_lock))
            dep_times.append((uav.spec.uav_id, t_dep))
            on_time = cmd_arr_s <= t_lock + 1e-12

            if on_time:
                applied_flags.append((uav.spec.uav_id, True))
                exec_sources.append((uav.spec.uav_id, "shore_command"))
                exec_targets.append((uav.spec.uav_id, assign.target_point))
                exec_kinds.append((uav.spec.uav_id, assign.action_kind))
                exec_pkts.append((uav.spec.uav_id, assign.packet_id))
                fb_reasons.append((uav.spec.uav_id, ""))
                # Update last acknowledged onboard fallback plan from the on-time command
                if assign.action_kind in ("service_collect", "direct_with_probe", "upload_shore", "hold"):
                    uav.fallback_plan = FallbackPlan(
                        action_kind=(
                            "service_collect"
                            if assign.action_kind == "direct_with_probe"
                            else assign.action_kind
                        ),
                        target_point=assign.target_point,
                        target_buoy_id=assign.target_buoy_id,
                        packet_id=assign.packet_id,
                    )
                self._commit_uav_leg(uav, assign, decision_time_s=t_dec, departure_time_s=t_dep)
            else:
                # Command arrives AFTER t_lock: build fallback STRICTLY from onboard preloaded/acknowledged
                # plan and onboard state — NEVER read anything from the unarrived ``assign``!
                applied_flags.append((uav.spec.uav_id, False))
                exec_sources.append((uav.spec.uav_id, "preloaded_fallback"))
                fb_reasons.append((uav.spec.uav_id, "downlink_command_late"))
                self._push_event(
                    cmd_arr_s,
                    EventKind.COMMAND_ARRIVAL,
                    uav.spec.uav_id,
                    {"uav_id": uav.spec.uav_id, "candidate_id": selected.candidate_id, "late": True},
                )
                fallback_assign = self._build_onboard_fallback(uav, departure_time_s=t_dep)
                exec_targets.append((uav.spec.uav_id, fallback_assign.target_point))
                exec_kinds.append((uav.spec.uav_id, fallback_assign.action_kind))
                exec_pkts.append((uav.spec.uav_id, fallback_assign.packet_id))
                self._commit_uav_leg(uav, fallback_assign, decision_time_s=t_dec, departure_time_s=t_dep)

        cmd_rec = CommandRecord(
            decision_index=self._decision_index,
            candidate_id=selected.candidate_id,
            decision_time_s=t_dec,
            sent_time_s=t_sent,
            arrival_times_s=tuple(arr_times),
            lock_times_s=tuple(lock_times),
            departure_times_s=tuple(dep_times),
            applied_on_time=tuple(applied_flags),
            executed_sources=tuple(exec_sources),
            executed_targets=tuple(exec_targets),
            executed_action_kinds=tuple(exec_kinds),
            executed_packet_ids=tuple(exec_pkts),
            fallback_reasons=tuple(fb_reasons),
        )
        self._last_command = cmd_rec
        self._command_history.append(cmd_rec)

        # 2. Advance chronologically event-by-event until the next decision-triggering timestamp!
        # Intermediate physical sub-events (RADAR_SAMPLE, PACKET_UPLOAD_COMPLETE, COLLECT_COMPLETE,
        # PILOT_COMPLETE) execute at their EXACT physical timestamps without retroactive backfill.
        reward_before = self._ledger.total_reward_emitted()
        bits_before = self._ledger.total_bits_emitted()
        summaries_before = len(self._arrived_summaries)
        transfers_before = len(self._transfer_events)

        reached_decision = False
        while not reached_decision and not self._terminated:
            next_t = self._peek_next_event_time()
            if next_t is None or next_t > cfg.horizon_end_s + 1e-12:
                next_t = cfg.horizon_end_s
            if next_t > self._world.time_s + 1e-12:
                self._advance_world_and_uavs_to(next_t)
            triggered_kinds = self._process_events_at_time(self._world.time_s)
            self._expire_overdue_packets(self._world.time_s)
            if self._world.time_s >= cfg.horizon_end_s - 1e-12:
                self._terminated = True
                reached_decision = True
            elif any(k in _DECISION_TRIGGER_EVENTS for k in triggered_kinds):
                reached_decision = True
            elif not self._event_heap:
                reached_decision = True

        self._belief = replace(
            self.mapper.predict_time(self._belief, self._world.time_s),
            step=self._decision_index + 1,
        )

        self._decision_index += 1
        if self._world.time_s >= cfg.horizon_end_s - 1e-12:
            self._terminated = True
        elif self._all_packets_resolved():
            self._terminated = True
        elif self._decision_index >= cfg.max_decisions:
            self._truncated = True

        dt_s = max(0.0, self._world.time_s - t_dec)
        reward_delta = self._ledger.total_reward_emitted() - reward_before
        bits_delta = self._ledger.total_bits_emitted() - bits_before
        new_summaries = tuple(self._arrived_summaries[summaries_before:])
        new_transfers = tuple(self._transfer_events[transfers_before:])

        view = self._build_decision_view()
        if self._terminated or self._truncated:
            self._current_candidates = ()
            self._current_screening = CandidateScreeningStats(0, 0, 0, 0, 0.0)
        else:
            self._refresh_candidates(view)

        return EventTransition(
            view=view,
            reward=float(reward_delta),
            delivered_bits=int(bits_delta),
            terminated=self._terminated,
            truncated=self._truncated,
            command_record=cmd_rec,
            new_arrived_summaries=new_summaries,
            new_transfer_events=new_transfers,
            dt_s=float(dt_s),
        )

    def _build_onboard_fallback(
        self,
        uav: _UAVRuntime,
        *,
        departure_time_s: float,
    ) -> UAVLegAssignment:
        """Build fallback leg STRICTLY from onboard preloaded/acknowledged plan & state.

        NEVER inspects any field of an unarrived shore command!
        """

        cfg = self.config
        plan = uav.fallback_plan
        # 1. If fallback plan is upload_shore and UAV currently caches valid packet(s)
        if plan.action_kind == "upload_shore" and uav.cache_packet_ids:
            valid_ids = tuple(
                pid
                for pid in uav.cache_packet_ids
                if pid in self._packets
                and self._packets[pid].location is PacketLocation.IN_UAV_CACHE
                and self._packets[pid].spec.deadline_time_s >= departure_time_s - 1e-9
            )
            if valid_ids:
                travel_s = math.hypot(
                    plan.target_point.x_m - uav.position.x_m,
                    plan.target_point.y_m - uav.position.y_m,
                ) / cfg.ground_speed_mps
                return UAVLegAssignment(
                    uav_id=uav.spec.uav_id,
                    action_kind="upload_shore",
                    target_point=plan.target_point,
                    packet_id=valid_ids[0],
                    upload_packet_ids=valid_ids,
                    estimated_travel_s=travel_s,
                )

        # 2. If fallback plan is service_collect, deterministically serve a released packet from
        #    the preloaded/acknowledged buoy (never from the late unarrived command!)
        if plan.action_kind == "service_collect" and len(uav.cache_packet_ids) < uav.spec.cache_capacity_packets:
            target_pkt: _PacketRuntime | None = None
            if (
                plan.packet_id is not None
                and plan.packet_id in self._packets
                and self._packets[plan.packet_id].released
                and self._packets[plan.packet_id].location is PacketLocation.AT_BUOY
                and self._packets[plan.packet_id].spec.deadline_time_s >= departure_time_s - 1e-9
            ):
                target_pkt = self._packets[plan.packet_id]
            elif plan.target_buoy_id is not None:
                candidates = [
                    p
                    for p in self._packets.values()
                    if p.released
                    and p.location is PacketLocation.AT_BUOY
                    and p.spec.source_buoy_id == plan.target_buoy_id
                    and p.spec.deadline_time_s >= departure_time_s - 1e-9
                ]
                if candidates:
                    candidates.sort(key=lambda p: (p.spec.deadline_time_s, p.spec.packet_id))
                    target_pkt = candidates[0]
            if target_pkt is not None:
                travel_s = math.hypot(
                    plan.target_point.x_m - uav.position.x_m,
                    plan.target_point.y_m - uav.position.y_m,
                ) / cfg.ground_speed_mps
                return UAVLegAssignment(
                    uav_id=uav.spec.uav_id,
                    action_kind="service_collect",
                    target_point=plan.target_point,
                    target_buoy_id=target_pkt.spec.source_buoy_id,
                    packet_id=target_pkt.spec.packet_id,
                    estimated_travel_s=travel_s,
                )

        # 3. Default safe onboard hold
        return UAVLegAssignment(
            uav_id=uav.spec.uav_id,
            action_kind="hold",
            target_point=uav.position,
            estimated_travel_s=0.0,
        )

    def _commit_uav_leg(
        self,
        uav: _UAVRuntime,
        assign: UAVLegAssignment,
        *,
        decision_time_s: float,
        departure_time_s: float,
    ) -> None:
        assert self._world is not None
        cfg = self.config

        # Charge hover energy during command lead window [decision_time_s, departure_time_s] if any
        lead_s = max(0.0, departure_time_s - decision_time_s)
        if lead_s > 1e-12:
            lead_hover = self._world.integrate_propulsion_energy(
                uav.position, uav.position, lead_s, start_time_s=decision_time_s
            )
            uav.propulsion_j += lead_hover.propulsion_energy_j
            uav.battery_j = max(0.0, uav.battery_j - lead_hover.propulsion_energy_j)

        if assign.action_kind == "hold":
            dur = min(cfg.hold_step_s, max(0.0, cfg.horizon_end_s - departure_time_s))
            if dur <= 1e-12:
                uav.mode = UAVMode.IDLE
                uav.busy_until_s = departure_time_s
                uav.locked_assignment = None
                return
            uav.mode = UAVMode.IDLE
            uav.busy_until_s = departure_time_s + dur
            uav.locked_assignment = assign
            uav.leg_start_pos = uav.position
            uav.leg_end_pos = uav.position
            uav.leg_start_s = departure_time_s
            uav.leg_end_s = departure_time_s + dur
            uav.energy_charged_until_s = departure_time_s
            self._push_event(
                departure_time_s + dur,
                EventKind.LEG_COMPLETE,
                uav.spec.uav_id,
                {"uav_id": uav.spec.uav_id, "assignment": assign},
            )
            return

        dist_m = math.hypot(assign.target_point.x_m - uav.position.x_m, assign.target_point.y_m - uav.position.y_m)
        travel_s = dist_m / cfg.ground_speed_mps
        leg_end_s = departure_time_s + travel_s

        # Verify sufficient battery before committing non-hold action (prevent zero-battery flight)
        req_prop = self._world.integrate_propulsion_energy(
            uav.position, assign.target_point, travel_s, start_time_s=departure_time_s
        ).propulsion_energy_j
        if req_prop > uav.battery_j + 1e-6:
            # Battery insufficient: downgrade safely to hold/landed rather than flying on zero battery
            uav.mode = UAVMode.LANDED
            uav.busy_until_s = cfg.horizon_end_s
            uav.locked_assignment = None
            return

        uav.mode = UAVMode.EN_ROUTE
        uav.locked_assignment = assign
        uav.leg_start_pos = uav.position
        uav.leg_end_pos = assign.target_point
        uav.leg_start_s = departure_time_s
        uav.leg_end_s = leg_end_s
        uav.energy_charged_until_s = departure_time_s
        uav.stop_local_radars = []

        if assign.action_kind == "upload_shore":
            # Lock ordered packet upload sequence at start; schedule EACH packet's exact completion event!
            requested_ids = assign.upload_packet_ids if assign.upload_packet_ids else tuple(uav.cache_packet_ids)
            ordered_pkts = [
                self._packets[pid]
                for pid in requested_ids
                if pid in uav.cache_packet_ids
                and pid in self._packets
                and self._packets[pid].location is PacketLocation.IN_UAV_CACHE
            ]
            cursor_s = leg_end_s
            for pkt in ordered_pkts:
                tx_s = transmission_seconds(pkt.spec.size_bits, cfg.effective_bit_rate_bps)
                start_s = cursor_s
                complete_s = cursor_s + tx_s
                cursor_s = complete_s
                self._push_event(
                    complete_s,
                    EventKind.PACKET_UPLOAD_COMPLETE,
                    f"{uav.spec.uav_id}:{pkt.spec.packet_id}",
                    {
                        "uav_id": uav.spec.uav_id,
                        "packet_id": pkt.spec.packet_id,
                        "start_s": start_s,
                        "complete_s": complete_s,
                        "tx_s": tx_s,
                        "position": assign.target_point,
                    },
                )
            finish_s = cursor_s
            uav.busy_until_s = finish_s
            self._push_event(
                finish_s,
                EventKind.COMM_COMPLETE,
                uav.spec.uav_id,
                {"uav_id": uav.spec.uav_id, "assignment": assign, "leg_end_s": leg_end_s},
            )
            return

        # Phased stop: [leg_end_s .. sense_end_s] radar -> [collect] -> [pilot + summary] -> COMM_COMPLETE
        sense_end_s = leg_end_s + cfg.sense_duration_s
        radar_sample_s = leg_end_s + min(cfg.radar_sample_offset_s, cfg.sense_duration_s)
        self._push_event(
            radar_sample_s,
            EventKind.RADAR_SAMPLE,
            uav.spec.uav_id,
            {
                "uav_id": uav.spec.uav_id,
                "position": assign.target_point,
                "radar_sample_s": radar_sample_s,
                "sense_end_s": sense_end_s,
            },
        )

        cursor_s = sense_end_s
        if assign.action_kind in ("service_collect", "direct_with_probe") and assign.packet_id is not None:
            pkt = self._packets[assign.packet_id]
            tx_s = transmission_seconds(pkt.spec.size_bits, cfg.effective_bit_rate_bps)
            collect_start_s = cursor_s
            collect_end_s = cursor_s + tx_s
            cursor_s = collect_end_s
            self._push_event(
                collect_end_s,
                EventKind.COLLECT_COMPLETE,
                f"{uav.spec.uav_id}:{pkt.spec.packet_id}",
                {
                    "uav_id": uav.spec.uav_id,
                    "packet_id": pkt.spec.packet_id,
                    "position": assign.target_point,
                    "sense_end_s": sense_end_s,
                    "start_s": collect_start_s,
                    "complete_s": collect_end_s,
                    "tx_s": tx_s,
                },
            )

        if assign.action_kind in ("direct_with_probe", "dedicated_probe") and assign.probe_buoy_id is not None:
            pilot_start_s = cursor_s
            pilot_end_s = pilot_start_s + cfg.pilot_duration_s
            summary_gen_s = pilot_end_s + cfg.control_summary_duration_s
            cursor_s = summary_gen_s
            self._push_event(
                pilot_end_s,
                EventKind.PILOT_COMPLETE,
                f"{uav.spec.uav_id}:{assign.probe_buoy_id}",
                {
                    "uav_id": uav.spec.uav_id,
                    "probe_buoy_id": assign.probe_buoy_id,
                    "position": assign.target_point,
                    "sense_end_s": sense_end_s,
                    "pilot_sample_s": pilot_start_s,
                    "pilot_rx_s": pilot_end_s,
                    "summary_gen_s": summary_gen_s,
                    "potential_user_uav_id": assign.potential_user_uav_id,
                    "latest_useful_time_s": assign.latest_useful_time_s,
                    "is_dedicated_probe": assign.action_kind == "dedicated_probe",
                    "probe_id": assign.probe_id,
                    "origin_decision_index": self._decision_index,
                },
            )

        finish_s = cursor_s
        uav.busy_until_s = finish_s
        self._push_event(
            finish_s,
            EventKind.COMM_COMPLETE,
            uav.spec.uav_id,
            {"uav_id": uav.spec.uav_id, "assignment": assign, "leg_end_s": leg_end_s},
        )

    def _advance_world_and_uavs_to(self, target_time_s: float) -> None:
        """Advance shared exogenous world and incrementally update continuous UAV positions & energy."""

        assert self._world is not None
        t_prev = self._world.time_s
        dt = target_time_s - t_prev
        if dt <= 1e-12:
            return
        cfg = self.config

        # Charge propulsion / hover / avionics incrementally over [t_prev, target_time_s]
        for uav in self._uavs.values():
            if uav.mode is UAVMode.LANDED:
                continue
            seg_start = max(t_prev, uav.energy_charged_until_s)
            if target_time_s <= seg_start + 1e-12:
                continue

            # Split across leg_end_s if vehicle transitions from flying to hovering inside this slice
            if uav.leg_start_s < uav.leg_end_s and seg_start < uav.leg_end_s:
                fly_end = min(target_time_s, uav.leg_end_s)
                fly_dt = fly_end - seg_start
                if fly_dt > 1e-12:
                    p0 = self._interp_leg_pos(uav, seg_start)
                    p1 = self._interp_leg_pos(uav, fly_end)
                    leg = self._world.integrate_propulsion_energy(p0, p1, fly_dt, start_time_s=seg_start)
                    uav.propulsion_j += leg.propulsion_energy_j
                    uav.battery_j = max(0.0, uav.battery_j - leg.propulsion_energy_j)
                    uav.position = p1
                seg_start = fly_end

            if target_time_s > seg_start + 1e-12:
                hov_dt = target_time_s - seg_start
                pos = uav.leg_end_pos if target_time_s >= uav.leg_end_s - 1e-12 else uav.position
                uav.position = pos
                hov = self._world.integrate_propulsion_energy(pos, pos, hov_dt, start_time_s=seg_start)
                uav.propulsion_j += hov.propulsion_energy_j
                extra_w = 0.0
                if uav.locked_assignment is not None and uav.locked_assignment.action_kind != "hold":
                    sense_end_s = uav.leg_end_s + cfg.sense_duration_s
                    if seg_start < sense_end_s and uav.locked_assignment.action_kind != "upload_shore":
                        s_dt = max(0.0, min(target_time_s, sense_end_s) - seg_start)
                        c_dt = max(0.0, target_time_s - max(seg_start, sense_end_s))
                        uav.sensor_j += cfg.sensor_power_w * s_dt
                        uav.comm_device_j += cfg.comm_device_power_w * c_dt
                        extra_w = (cfg.sensor_power_w * s_dt + cfg.comm_device_power_w * c_dt) / hov_dt
                    else:
                        uav.comm_device_j += cfg.comm_device_power_w * hov_dt
                        extra_w = cfg.comm_device_power_w
                uav.battery_j = max(0.0, uav.battery_j - hov.propulsion_energy_j - extra_w * hov_dt)

            uav.energy_charged_until_s = target_time_s

        self._world.set_time(target_time_s)

    @staticmethod
    def _interp_leg_pos(uav: _UAVRuntime, t_s: float) -> Point2D:
        dur = uav.leg_end_s - uav.leg_start_s
        if dur <= 1e-12 or t_s >= uav.leg_end_s - 1e-12:
            return uav.leg_end_pos
        if t_s <= uav.leg_start_s + 1e-12:
            return uav.leg_start_pos
        alpha = (t_s - uav.leg_start_s) / dur
        return Point2D(
            x_m=uav.leg_start_pos.x_m + alpha * (uav.leg_end_pos.x_m - uav.leg_start_pos.x_m),
            y_m=uav.leg_start_pos.y_m + alpha * (uav.leg_end_pos.y_m - uav.leg_start_pos.y_m),
        )

    def _peek_next_event_time(self) -> float | None:
        if not self._event_heap:
            return None
        return float(self._event_heap[0][0])

    def _push_event(
        self,
        time_s: float,
        kind: EventKind,
        entity_id: str,
        payload: dict[str, object],
    ) -> None:
        self._event_seq += 1
        ev = _ScheduledEvent(
            time_s=float(time_s),
            kind=kind,
            entity_id=str(entity_id),
            seq=self._event_seq,
            payload=payload,
        )
        heapq.heappush(self._event_heap, (ev.time_s, EVENT_PRIORITY[kind], ev.entity_id, ev.seq, ev))

    def _process_events_at_time(self, current_time_s: float) -> list[EventKind]:
        triggered: list[EventKind] = []
        while self._event_heap and self._event_heap[0][0] <= current_time_s + 1e-12:
            _t, _prio, _eid, _seq, ev = heapq.heappop(self._event_heap)
            triggered.append(ev.kind)
            if ev.kind in _DECISION_TRIGGER_EVENTS:
                self._last_trigger = ev.kind
            self._event_trace.append((current_time_s, ev.kind.value, ev.entity_id))
            if ev.kind is EventKind.LEG_COMPLETE:
                self._handle_leg_complete(ev, current_time_s)
            elif ev.kind is EventKind.RADAR_SAMPLE:
                self._handle_radar_sample(ev, current_time_s)
            elif ev.kind is EventKind.PACKET_UPLOAD_COMPLETE:
                self._handle_packet_upload_complete(ev, current_time_s)
            elif ev.kind is EventKind.COLLECT_COMPLETE:
                self._handle_collect_complete(ev, current_time_s)
            elif ev.kind is EventKind.PILOT_COMPLETE:
                self._handle_pilot_complete(ev, current_time_s)
            elif ev.kind is EventKind.COMM_COMPLETE:
                self._handle_comm_complete(ev, current_time_s)
            elif ev.kind is EventKind.SUMMARY_ARRIVAL:
                self._handle_summary_arrival(ev, current_time_s)
            elif ev.kind is EventKind.COMMAND_ARRIVAL:
                pass
            elif ev.kind is EventKind.ORDER_RELEASE:
                pid = str(ev.payload["packet_id"])
                self._packets[pid].released = True
            elif ev.kind is EventKind.MISSION_END:
                self._terminated = True
        return triggered

    def _handle_leg_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        uav = self._uavs[str(ev.payload["uav_id"])]
        assign: UAVLegAssignment = ev.payload["assignment"]  # type: ignore[assignment]
        uav.position = assign.target_point
        uav.mode = UAVMode.IDLE
        uav.busy_until_s = now_s
        uav.locked_assignment = None

    def _handle_radar_sample(self, ev: _ScheduledEvent, now_s: float) -> None:
        assert self._world is not None
        cfg = self.config
        uav = self._uavs[str(ev.payload["uav_id"])]
        pos: Point2D = ev.payload["position"]  # type: ignore[assignment]
        radar_sample_s = float(ev.payload["radar_sample_s"])  # type: ignore[arg-type]
        sense_end_s = float(ev.payload["sense_end_s"])  # type: ignore[arg-type]
        uav.position = pos
        uav.mode = UAVMode.SENSING

        local_radars: list[Observation] = []
        for buoy in self._world.buoys:
            geom = radar_geometry(
                self._world.uav_xyz(pos),
                buoy.position_m(),
                max_slant_range_m=cfg.radar_max_slant_range_m,
                min_horizontal_m=cfg.radar_min_horizontal_m,
            )
            if geom is None:
                continue
            rng = stable_key_generator(
                self._seed,
                "radar",
                uav.spec.uav_id,
                buoy.buoy_id,
                round(radar_sample_s, 3),
                round(pos.x_m, 3),
                round(pos.y_m, 3),
            )
            noisy_r = max(1.0, geom[0] + float(rng.normal(0.0, cfg.radar_range_noise_m)))
            noisy_az = wrap_angle(geom[1] + float(rng.normal(0.0, cfg.radar_azimuth_noise_rad)))
            obs = Observation(
                observation_id=f"radar:{uav.spec.uav_id}:{buoy.buoy_id}:{round(radar_sample_s, 3)}:{ev.seq}",
                step=self._decision_index,
                time_s=radar_sample_s,
                source=ObservationSource.RADAR,
                observer_id=uav.spec.uav_id,
                subject_id=format_buoy_subject(buoy.buoy_id),
                layer=MapLayerKind.BUOY_POSITION,
                value=(noisy_r, noisy_az),
                observer_cell=self.prior.cell_for_point(pos),
                observer_xy=pos,
                status=ObservationStatus.VALID_READING,
            )
            local_radars.append(obs)
            uav.onboard_radars.append(_OnboardRadarItem(observation=obs, available_time_s=sense_end_s))
        uav.stop_local_radars = local_radars

    def _handle_packet_upload_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        """Exact-time settlement of a single packet upload (never retroactive)."""

        assert self._world is not None
        cfg = self.config
        uav = self._uavs[str(ev.payload["uav_id"])]
        pid = str(ev.payload["packet_id"])
        start_s = float(ev.payload["start_s"])  # type: ignore[arg-type]
        complete_s = float(ev.payload["complete_s"])  # type: ignore[arg-type]
        tx_s = float(ev.payload["tx_s"])  # type: ignore[arg-type]
        pos: Point2D = ev.payload["position"]  # type: ignore[assignment]
        uav.position = pos
        uav.mode = UAVMode.COMMUNICATING

        pkt = self._packets[pid]
        if pid not in uav.cache_packet_ids or pkt.location is not PacketLocation.IN_UAV_CACHE:
            return

        # Evaluate physical shore link at the TRUE completion timestamp ``now_s == complete_s``
        diag = self._world.evaluate_shore_link(uav_id=uav.spec.uav_id, uav_xy=pos)
        in_range = diag.distance_m <= cfg.shore_upload_max_range_m + 1e-6
        rf_cost = cfg.uav_rf_power_w * tx_s
        uav.rf_j += rf_cost
        uav.battery_j = max(0.0, uav.battery_j - rf_cost)

        if in_range and diag.snr_db >= cfg.snr_threshold_db:
            pkt.location = PacketLocation.AT_SHORE_BASE
            pkt.holder_id = SHORE_BASE_ID
            pkt.delivered_time_s = complete_s
            uav.cache_packet_ids.remove(pid)
            r_delta, b_delta = self._ledger.record_shore_delivery(pid, complete_s)
            status = "success"
        elif not in_range:
            r_delta, b_delta = 0.0, 0
            status = "out_of_range"
        else:
            r_delta, b_delta = 0.0, 0
            status = "channel_failure"

        self._transfer_events.append(
            PacketTransferEvent(
                event_kind="upload",
                packet_id=pid,
                uav_id=uav.spec.uav_id,
                buoy_id=None,
                start_time_s=start_s,
                complete_time_s=complete_s,
                snr_db=float(diag.snr_db),
                in_range=in_range,
                status=status,
                reward_delta=r_delta,
                delivered_bits_delta=b_delta,
            )
        )

    def _handle_collect_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        """Exact-time settlement of a buoy-to-UAV packet collection."""

        assert self._world is not None
        cfg = self.config
        uav = self._uavs[str(ev.payload["uav_id"])]
        pid = str(ev.payload["packet_id"])
        pos: Point2D = ev.payload["position"]  # type: ignore[assignment]
        sense_end_s = float(ev.payload["sense_end_s"])  # type: ignore[arg-type]
        start_s = float(ev.payload["start_s"])  # type: ignore[arg-type]
        complete_s = float(ev.payload["complete_s"])  # type: ignore[arg-type]
        tx_s = float(ev.payload["tx_s"])  # type: ignore[arg-type]
        uav.position = pos
        uav.mode = UAVMode.COMMUNICATING

        pkt = self._packets[pid]
        if pkt.location is not PacketLocation.AT_BUOY:
            return
        if len(uav.cache_packet_ids) >= uav.spec.cache_capacity_packets:
            return

        avail_radars = [
            item.observation for item in uav.onboard_radars if item.available_time_s <= sense_end_s + 1e-12
        ]
        aim_xyz, _used = align_buoy_from_public_radars(
            self.prior,
            pkt.spec.source_buoy_id,
            avail_radars,
            target_time_s=sense_end_s,
        )
        diag = self._world.evaluate_buoy_link(
            uav_id=uav.spec.uav_id,
            uav_xy=pos,
            buoy_id=pkt.spec.source_buoy_id,
            rx_aim_xyz=aim_xyz,
        )
        in_range = diag.distance_m <= cfg.service_max_range_m + 1e-6
        buoy_e_need = cfg.buoy_tx_power_w * tx_s
        has_energy = self._buoy_energy_j[pkt.spec.source_buoy_id] + 1e-9 >= buoy_e_need
        if in_range and has_energy:
            self._buoy_energy_j[pkt.spec.source_buoy_id] = max(
                0.0, self._buoy_energy_j[pkt.spec.source_buoy_id] - buoy_e_need
            )
            if diag.snr_db >= cfg.snr_threshold_db:
                pkt.location = PacketLocation.IN_UAV_CACHE
                pkt.holder_id = uav.spec.uav_id
                pkt.collected_time_s = complete_s
                uav.cache_packet_ids.append(pid)
                status = "success"
            else:
                status = "channel_failure"
        elif not in_range:
            status = "out_of_range"
        else:
            status = "energy_insufficient"

        self._transfer_events.append(
            PacketTransferEvent(
                event_kind="collect",
                packet_id=pid,
                uav_id=uav.spec.uav_id,
                buoy_id=pkt.spec.source_buoy_id,
                start_time_s=start_s,
                complete_time_s=complete_s,
                snr_db=float(diag.snr_db),
                in_range=in_range,
                status=status,
            )
        )

    def _handle_pilot_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        """Exact-time pilot probe measurement and traceable summary scheduling."""

        assert self._world is not None
        cfg = self.config
        uav = self._uavs[str(ev.payload["uav_id"])]
        probe_bid = str(ev.payload["probe_buoy_id"])
        pos: Point2D = ev.payload["position"]  # type: ignore[assignment]
        sense_end_s = float(ev.payload["sense_end_s"])  # type: ignore[arg-type]
        pilot_sample_s = float(ev.payload["pilot_sample_s"])  # type: ignore[arg-type]
        pilot_rx_s = float(ev.payload["pilot_rx_s"])  # type: ignore[arg-type]
        summary_gen_s = float(ev.payload["summary_gen_s"])  # type: ignore[arg-type]
        pot_user = ev.payload["potential_user_uav_id"]
        latest_useful = ev.payload["latest_useful_time_s"]
        is_ded = bool(ev.payload["is_dedicated_probe"])
        probe_id = ev.payload["probe_id"]
        origin_dec = ev.payload["origin_decision_index"]

        uav.position = pos
        uav.mode = UAVMode.COMMUNICATING

        avail_radars = [
            item.observation for item in uav.onboard_radars if item.available_time_s <= sense_end_s + 1e-12
        ]
        aim_xyz, _used = align_buoy_from_public_radars(
            self.prior,
            probe_bid,
            avail_radars,
            target_time_s=pilot_sample_s,
        )
        diag = self._world.evaluate_buoy_link(
            uav_id=uav.spec.uav_id,
            uav_xy=pos,
            buoy_id=probe_bid,
            rx_aim_xyz=aim_xyz,
        )
        buoy_e_need = cfg.buoy_tx_power_w * cfg.pilot_duration_s
        in_range = diag.distance_m <= cfg.service_max_range_m + 1e-6
        has_energy = self._buoy_energy_j[probe_bid] + 1e-9 >= buoy_e_need

        local_radars = uav.stop_local_radars or []
        summary_obs: list[Observation] = [
            obs for obs in local_radars if obs.subject_id == format_buoy_subject(probe_bid)
        ]

        if in_range and has_energy:
            self._buoy_energy_j[probe_bid] = max(0.0, self._buoy_energy_j[probe_bid] - buoy_e_need)
        if in_range and has_energy and diag.snr_db >= cfg.snr_threshold_db:
            rng = stable_key_generator(
                self._seed,
                "pilot",
                uav.spec.uav_id,
                probe_bid,
                round(pilot_sample_s, 3),
                round(pos.x_m, 3),
                round(pos.y_m, 3),
            )
            noisy_snr = diag.snr_db + float(rng.normal(0.0, cfg.pilot_noise_db))
            pilot_obs = Observation(
                observation_id=f"pilot:{uav.spec.uav_id}:{probe_bid}:{round(pilot_sample_s, 3)}:{ev.seq}",
                step=self._decision_index,
                time_s=pilot_sample_s,
                received_time_s=pilot_rx_s,
                source=ObservationSource.COMM_PILOT,
                observer_id=uav.spec.uav_id,
                subject_id=format_link_subject(LinkEndpoint(buoy_id=probe_bid, peer_id=uav.spec.uav_id)),
                layer=MapLayerKind.LINK,
                value=(noisy_snr,),
                observer_cell=self.prior.cell_for_point(pos),
                observer_xy=pos,
                link_direction="buoy_to_uav",
                transmitter_kind="buoy",
                transmitter_id=probe_bid,
                receiver_kind="uav",
                receiver_id=uav.spec.uav_id,
                status=ObservationStatus.VALID_READING,
            )
            summary_obs.append(pilot_obs)
            status = ObservationStatus.VALID_READING
        else:
            status = ObservationStatus.CONFIRMED_NO_PILOT

        msg_id = f"msg:{uav.spec.uav_id}:{probe_bid}:{round(summary_gen_s, 3)}:{ev.seq}"
        shore_arr_s = summary_gen_s + cfg.uplink_summary_delay_s
        summary = MeasurementSummaryRecord(
            message_id=msg_id,
            observer_id=uav.spec.uav_id,
            target_buoy_id=probe_bid,
            service_point=pos,
            status=status,
            sample_time_s=pilot_sample_s,
            generated_time_s=summary_gen_s,
            shore_arrival_time_s=shore_arr_s,
            observations=tuple(summary_obs),
            potential_user_uav_id=None if pot_user is None else str(pot_user),
            latest_useful_time_s=None if latest_useful is None else float(latest_useful),  # type: ignore[arg-type]
            is_dedicated_probe=is_ded,
            probe_id=None if probe_id is None else str(probe_id),
            origin_decision_index=None if origin_dec is None else int(origin_dec),  # type: ignore[arg-type]
        )
        self._generated_summaries.append(summary)
        self._pending_summary_ids.add(msg_id)
        self._push_event(
            shore_arr_s,
            EventKind.SUMMARY_ARRIVAL,
            msg_id,
            {"summary": summary},
        )

    def _handle_comm_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        uav = self._uavs[str(ev.payload["uav_id"])]
        assign: UAVLegAssignment = ev.payload["assignment"]  # type: ignore[assignment]
        uav.position = assign.target_point
        uav.mode = UAVMode.IDLE
        uav.busy_until_s = now_s
        uav.locked_assignment = None
        uav.stop_local_radars = []

    def _handle_summary_arrival(self, ev: _ScheduledEvent, now_s: float) -> None:
        summary: MeasurementSummaryRecord = ev.payload["summary"]  # type: ignore[assignment]
        self._pending_summary_ids.discard(summary.message_id)

        # Counterfactual masking applies ONLY at actual arrival time (zero pre-arrival leakage!)
        if summary.message_id in self._blocked_summary_ids:
            return

        self._arrived_summaries.append(summary)
        if summary.observations:
            self._shore_ingested_obs.extend(summary.observations)
            self._belief = self.mapper.update(
                self._belief,
                ObservationBatch(summary.observations),
                allow_out_of_order_replay=True,
                all_history_observations=self._shore_ingested_obs,
            )
            fwd_avail_s = now_s + self.config.downlink_command_delay_s
            for obs in summary.observations:
                if obs.layer is MapLayerKind.BUOY_POSITION and obs.source is ObservationSource.RADAR:
                    for uid, peer in self._uavs.items():
                        if uid != summary.observer_id:
                            peer.onboard_radars.append(
                                _OnboardRadarItem(observation=obs, available_time_s=fwd_avail_s)
                            )

    def _expire_overdue_packets(self, now_s: float) -> None:
        for pkt in self._packets.values():
            if pkt.location in (PacketLocation.AT_BUOY, PacketLocation.IN_UAV_CACHE):
                if now_s > pkt.spec.deadline_time_s + 1e-12:
                    if pkt.location is PacketLocation.IN_UAV_CACHE and pkt.holder_id in self._uavs:
                        cache = self._uavs[pkt.holder_id].cache_packet_ids
                        if pkt.spec.packet_id in cache:
                            cache.remove(pkt.spec.packet_id)
                    pkt.location = PacketLocation.EXPIRED

    def _all_packets_resolved(self) -> bool:
        return all(
            pkt.location in (PacketLocation.AT_SHORE_BASE, PacketLocation.EXPIRED)
            for pkt in self._packets.values()
        )

    def _build_decision_view(self) -> ShoreDecisionView:
        assert self._world is not None
        now = self._world.time_s
        uav_views = tuple(
            UAVTelemetry(
                uav_id=u.spec.uav_id,
                position=u.position,
                battery_j=u.battery_j,
                cache_packet_ids=tuple(u.cache_packet_ids),
                mode=u.mode,
                busy_until_s=u.busy_until_s,
                locked_target=(
                    None if u.locked_assignment is None else u.locked_assignment.target_point
                ),
                locked_action_kind=(
                    "idle" if u.locked_assignment is None else u.locked_assignment.action_kind
                ),
                committed_fallback=u.fallback_plan.target_point,
                locked_packet_id=(
                    None if u.locked_assignment is None else u.locked_assignment.packet_id
                ),
                fallback_plan=u.fallback_plan,
            )
            for u in (self._uavs[spec.uav_id] for spec in self.config.uavs)
        )
        released_pkts = tuple(
            DataPacket(
                packet_id=p.spec.packet_id,
                round_index=p.spec.round_index,
                source_buoy_id=p.spec.source_buoy_id,
                size_bits=p.spec.size_bits,
                importance=p.spec.importance,
                release_time_s=p.spec.release_time_s,
                deadline_time_s=p.spec.deadline_time_s,
                location=p.location,
                holder_id=p.holder_id,
                collected_time_s=p.collected_time_s,
                delivered_time_s=p.delivered_time_s,
            )
            for p in (self._packets[spec.packet_id] for spec in self.config.packets)
            if p.released
        )
        # CAUSAL CONCEALMENT: Do NOT subtract _blocked_summary_ids prior to SUMMARY_ARRIVAL!
        return ShoreDecisionView(
            decision_index=self._decision_index,
            time_s=now,
            trigger_event=self._last_trigger,
            belief=self._belief,
            uavs=uav_views,
            released_packets=released_pkts,
            demand_cues=self.config.demand_cues,
            arrived_summaries=tuple(self._arrived_summaries),
            pending_summary_count=len(self._pending_summary_ids),
            last_command=self._last_command,
            horizon_end_s=self.config.horizon_end_s,
        )

    def _refresh_candidates(self, view: ShoreDecisionView) -> None:
        cands, stats = self.candidate_generator.generate(view)
        self._current_candidates = cands
        self._current_screening = stats
