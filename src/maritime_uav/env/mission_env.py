"""Event-driven centralized continuous-waypoint multi-UAV mission environment.

Key guarantees:
- Two-round (or multi-round) continuity: absolute clock, continuous physical
  world, shore belief map, UAV caches, absolute packet deadlines, locked flight
  legs, on-board radar caches, and in-flight messages persist continuously
  across rounds; releasing new work orders never resets any state.
- Continuous waypoint flight decoupled from map storage cell size: changing
  ``map_cell_size_m`` never changes the length, duration, or propulsion energy
  of the same physical flight path.
- Strict information permissions: ``ShoreDecisionView`` never exposes hidden
  wind, true buoy positions, true link residuals, unreleased work orders, or
  simulator RNG state.
- Three-state observations: valid numeric readings, confirmed attempts with no
  pilot (never fabricated as 0 dB), and unarrived/unconfirmed summaries.
- Exact deep ``clone()`` and per-message counterfactual visibility masking for
  training-time paired counterfactual branch evaluation without contaminating
  the main trajectory.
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
    JointCandidate,
    MapLayerKind,
    MeasurementSummaryRecord,
    Observation,
    ObservationBatch,
    ObservationSource,
    ObservationStatus,
    PacketLocation,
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
    committed_fallback: Point2D
    onboard_radars: list[_OnboardRadarItem]
    propulsion_j: float = 0.0
    sensor_j: float = 0.0
    comm_device_j: float = 0.0
    rf_j: float = 0.0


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
        self._last_command: CommandRecord | None = None
        self._command_history: list[CommandRecord] = []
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
        self._uavs = {
            spec.uav_id: _UAVRuntime(
                spec=spec,
                position=spec.start_point,
                battery_j=spec.battery_capacity_j,
                cache_packet_ids=[],
                mode=UAVMode.IDLE,
                busy_until_s=0.0,
                locked_assignment=None,
                committed_fallback=spec.fallback_point,
                onboard_radars=[],
            )
            for spec in cfg.uavs
        }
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
        self._last_command = None
        self._command_history = []
        self._event_trace = []
        self._terminated = False
        self._truncated = False
        self._blocked_summary_ids = set()
        self._total_sim_steps = 0

        # Schedule all work-order release events and mission horizon end
        for spec in cfg.packets:
            self._push_event(
                spec.release_time_s,
                EventKind.ORDER_RELEASE,
                spec.packet_id,
                {"packet_id": spec.packet_id},
            )
        self._push_event(cfg.horizon_end_s, EventKind.MISSION_END, "horizon", {})

        # Process any t=0.0 order releases before returning the initial ShoreDecisionView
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
        cloned._last_command = self._last_command
        cloned._command_history = list(self._command_history)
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

        Used strictly on training-time counterfactual branches (z=0): retains normal
        packet collection, confirmations, local radar alignment, and all non-target
        messages, while preventing the specified message(s) from updating the shore
        belief map or visible arrived summaries.
        """

        self._blocked_summary_ids = set(message_ids)
        # Recompute current view/candidates if called at a decision boundary
        if self._world is not None and not self._terminated:
            view = self._build_decision_view()
            self._refresh_candidates(view)

    def current_view(self) -> ShoreDecisionView:
        return self._build_decision_view()

    def legal_candidates(self) -> tuple[JointCandidate, ...]:
        return self._current_candidates

    def screening_stats(self) -> CandidateScreeningStats:
        return self._current_screening

    def ledger_entries(self) -> tuple[DeliveryLedgerEntry, ...]:
        return self._ledger.entries()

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
        """Return message IDs of summaries currently scheduled to arrive at shore."""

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
        """Commit one shore decision and advance to the next decision event."""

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
        applied_flags: list[tuple[str, bool]] = []
        exec_sources: list[tuple[str, str]] = []

        # 1. Dispatch shore command at t_dec; apply downlink delay and onboard lock check
        cmd_arr_s = t_dec + cfg.downlink_command_delay_s
        for assign in selected.assignments:
            uav = self._uavs[assign.uav_id]
            arr_times.append((uav.spec.uav_id, cmd_arr_s))
            if assign.action_kind == "locked_continue":
                # Already locked prior to this decision; never overwrite a locked leg
                lock_times.append((uav.spec.uav_id, uav.busy_until_s))
                applied_flags.append((uav.spec.uav_id, False))
                exec_sources.append((uav.spec.uav_id, "already_locked"))
                continue

            # Free UAV locks its departure leg at t_lock = t_dec
            lock_times.append((uav.spec.uav_id, t_dec))
            on_time = cmd_arr_s <= t_dec + 1e-12
            if on_time:
                applied_flags.append((uav.spec.uav_id, True))
                exec_sources.append((uav.spec.uav_id, "shore_command"))
                self._commit_uav_leg(uav, assign, start_time_s=t_dec)
                # Update last acknowledged fallback route when a command arrives on time
                uav.committed_fallback = assign.target_point
            else:
                # Command is late: execute preloaded/last-acknowledged fallback without
                # falsifying the policy's sampled candidate_id!
                applied_flags.append((uav.spec.uav_id, False))
                exec_sources.append((uav.spec.uav_id, "preloaded_fallback"))
                self._push_event(
                    cmd_arr_s,
                    EventKind.COMMAND_ARRIVAL,
                    uav.spec.uav_id,
                    {"uav_id": uav.spec.uav_id, "candidate_id": selected.candidate_id, "late": True},
                )
                fallback_assign = self._build_fallback_assignment(uav, assign)
                self._commit_uav_leg(uav, fallback_assign, start_time_s=t_dec)

        cmd_rec = CommandRecord(
            decision_index=self._decision_index,
            candidate_id=selected.candidate_id,
            decision_time_s=t_dec,
            sent_time_s=t_dec,
            arrival_times_s=tuple(arr_times),
            lock_times_s=tuple(lock_times),
            applied_on_time=tuple(applied_flags),
            executed_sources=tuple(exec_sources),
        )
        self._last_command = cmd_rec
        self._command_history.append(cmd_rec)

        # 2. Advance the event clock until the next decision-triggering timestamp
        reward_before = self._ledger.total_reward_emitted()
        bits_before = self._ledger.total_bits_emitted()
        summaries_before = len(self._arrived_summaries)

        next_time = self._next_decision_event_time()
        dt_s = max(0.0, next_time - t_dec)
        if dt_s > 0.0:
            self._world.advance(dt_s)
        self._belief = replace(self.mapper.predict_time(self._belief, self._world.time_s), step=self._decision_index + 1)

        # Process all events at exactly next_time in deterministic priority order
        self._process_events_at_time(self._world.time_s)
        self._expire_overdue_packets(self._world.time_s)

        self._decision_index += 1
        if self._world.time_s >= cfg.horizon_end_s - 1e-12:
            self._terminated = True
        elif self._all_packets_resolved():
            self._terminated = True
        elif self._decision_index >= cfg.max_decisions:
            self._truncated = True

        reward_delta = self._ledger.total_reward_emitted() - reward_before
        bits_delta = self._ledger.total_bits_emitted() - bits_before
        new_summaries = tuple(self._arrived_summaries[summaries_before:])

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
            dt_s=float(dt_s),
        )

    def _build_fallback_assignment(
        self,
        uav: _UAVRuntime,
        intended: UAVLegAssignment,
    ) -> UAVLegAssignment:
        """Build onboard preloaded/acknowledged fallback leg when downlink command is late."""

        cfg = self.config
        now = self._world.time_s if self._world is not None else 0.0
        fb_pt = uav.committed_fallback
        travel_s = math.hypot(fb_pt.x_m - uav.position.x_m, fb_pt.y_m - uav.position.y_m) / cfg.ground_speed_mps
        # If the intended action was to collect a released packet from a buoy that fb_pt serves,
        # keep serving that packet from the fallback point (matching E08 fallback P semantics).
        if intended.action_kind in ("service_collect", "direct_with_probe") and intended.packet_id is not None:
            pkt = self._packets.get(intended.packet_id)
            if pkt is not None and pkt.released and pkt.location is PacketLocation.AT_BUOY and pkt.spec.deadline_time_s >= now:
                return UAVLegAssignment(
                    uav_id=uav.spec.uav_id,
                    action_kind="service_collect",
                    target_point=fb_pt,
                    target_buoy_id=pkt.spec.source_buoy_id,
                    packet_id=pkt.spec.packet_id,
                    estimated_travel_s=travel_s,
                )
        if intended.action_kind == "upload_shore" and uav.cache_packet_ids:
            return UAVLegAssignment(
                uav_id=uav.spec.uav_id,
                action_kind="upload_shore",
                target_point=fb_pt,
                packet_id=uav.cache_packet_ids[0],
                estimated_travel_s=travel_s,
            )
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
        start_time_s: float,
    ) -> None:
        assert self._world is not None
        cfg = self.config
        if assign.action_kind == "hold":
            dur = min(cfg.hold_step_s, max(0.0, cfg.horizon_end_s - start_time_s))
            if dur <= 1e-12:
                uav.mode = UAVMode.IDLE
                uav.busy_until_s = start_time_s
                uav.locked_assignment = None
                return
            leg = self._world.integrate_propulsion_energy(uav.position, uav.position, dur)
            uav.propulsion_j += leg.propulsion_energy_j
            uav.battery_j = max(0.0, uav.battery_j - leg.propulsion_energy_j)
            uav.mode = UAVMode.IDLE
            uav.busy_until_s = start_time_s + dur
            uav.locked_assignment = assign
            self._push_event(
                start_time_s + dur,
                EventKind.LEG_COMPLETE,
                uav.spec.uav_id,
                {"uav_id": uav.spec.uav_id, "assignment": assign},
            )
            return

        dist_m = math.hypot(assign.target_point.x_m - uav.position.x_m, assign.target_point.y_m - uav.position.y_m)
        travel_s = dist_m / cfg.ground_speed_mps
        leg = self._world.integrate_propulsion_energy(uav.position, assign.target_point, travel_s)
        uav.propulsion_j += leg.propulsion_energy_j
        uav.battery_j = max(0.0, uav.battery_j - leg.propulsion_energy_j)
        uav.mode = UAVMode.EN_ROUTE
        uav.locked_assignment = assign
        leg_end_s = start_time_s + travel_s

        if assign.action_kind == "upload_shore":
            upload_pkts = [
                self._packets[pid]
                for pid in uav.cache_packet_ids
                if pid in self._packets and self._packets[pid].location is PacketLocation.IN_UAV_CACHE
            ]
            tx_s = sum(transmission_seconds(p.spec.size_bits, cfg.effective_bit_rate_bps) for p in upload_pkts)
            finish_s = leg_end_s + tx_s
            hover = self._world.integrate_propulsion_energy(assign.target_point, assign.target_point, tx_s)
            uav.propulsion_j += hover.propulsion_energy_j
            uav.comm_device_j += cfg.comm_device_power_w * tx_s
            uav.battery_j = max(0.0, uav.battery_j - hover.propulsion_energy_j - cfg.comm_device_power_w * tx_s)
            uav.busy_until_s = finish_s
            self._push_event(
                finish_s,
                EventKind.COMM_COMPLETE,
                uav.spec.uav_id,
                {"uav_id": uav.spec.uav_id, "assignment": assign, "leg_end_s": leg_end_s},
            )
            return

        # service_collect, direct_with_probe, or dedicated_probe
        work_s = cfg.sense_duration_s
        if assign.action_kind in ("service_collect", "direct_with_probe") and assign.packet_id is not None:
            pkt = self._packets[assign.packet_id]
            work_s += transmission_seconds(pkt.spec.size_bits, cfg.effective_bit_rate_bps)
        if assign.action_kind in ("direct_with_probe", "dedicated_probe"):
            work_s += cfg.pilot_duration_s + cfg.control_summary_duration_s
        finish_s = leg_end_s + work_s
        hover = self._world.integrate_propulsion_energy(assign.target_point, assign.target_point, work_s)
        uav.propulsion_j += hover.propulsion_energy_j
        uav.sensor_j += cfg.sensor_power_w * cfg.sense_duration_s
        uav.comm_device_j += cfg.comm_device_power_w * max(0.0, work_s - cfg.sense_duration_s)
        uav.battery_j = max(
            0.0,
            uav.battery_j
            - hover.propulsion_energy_j
            - cfg.sensor_power_w * cfg.sense_duration_s
            - cfg.comm_device_power_w * max(0.0, work_s - cfg.sense_duration_s),
        )
        uav.busy_until_s = finish_s
        self._push_event(
            finish_s,
            EventKind.COMM_COMPLETE,
            uav.spec.uav_id,
            {"uav_id": uav.spec.uav_id, "assignment": assign, "leg_end_s": leg_end_s},
        )

    def _next_decision_event_time(self) -> float:
        assert self._world is not None
        now = self._world.time_s
        for t, _prio, _eid, _seq, ev in sorted(self._event_heap):
            if t > now + 1e-12:
                return min(t, self.config.horizon_end_s)
        return self.config.horizon_end_s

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

    def _process_events_at_time(self, current_time_s: float) -> None:
        while self._event_heap and self._event_heap[0][0] <= current_time_s + 1e-12:
            _t, _prio, _eid, _seq, ev = heapq.heappop(self._event_heap)
            self._last_trigger = ev.kind
            self._event_trace.append((current_time_s, ev.kind.value, ev.entity_id))
            if ev.kind is EventKind.LEG_COMPLETE:
                self._handle_leg_complete(ev, current_time_s)
            elif ev.kind is EventKind.COMM_COMPLETE:
                self._handle_comm_complete(ev, current_time_s)
            elif ev.kind is EventKind.SUMMARY_ARRIVAL:
                self._handle_summary_arrival(ev, current_time_s)
            elif ev.kind is EventKind.COMMAND_ARRIVAL:
                # Late command logged onboard; does NOT overwrite an already locked leg
                pass
            elif ev.kind is EventKind.ORDER_RELEASE:
                pid = str(ev.payload["packet_id"])
                self._packets[pid].released = True
            elif ev.kind is EventKind.MISSION_END:
                self._terminated = True

    def _handle_leg_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        uav = self._uavs[str(ev.payload["uav_id"])]
        assign: UAVLegAssignment = ev.payload["assignment"]  # type: ignore[assignment]
        uav.position = assign.target_point
        uav.mode = UAVMode.IDLE
        uav.busy_until_s = now_s
        uav.locked_assignment = None

    def _handle_comm_complete(self, ev: _ScheduledEvent, now_s: float) -> None:
        assert self._world is not None
        cfg = self.config
        uav = self._uavs[str(ev.payload["uav_id"])]
        assign: UAVLegAssignment = ev.payload["assignment"]  # type: ignore[assignment]
        leg_end_s = float(ev.payload["leg_end_s"])  # type: ignore[arg-type]
        uav.position = assign.target_point
        uav.mode = UAVMode.IDLE
        uav.busy_until_s = now_s
        uav.locked_assignment = None

        if assign.action_kind == "upload_shore":
            cursor_s = leg_end_s
            remaining_cache: list[str] = []
            for pid in list(uav.cache_packet_ids):
                pkt = self._packets[pid]
                tx_s = transmission_seconds(pkt.spec.size_bits, cfg.effective_bit_rate_bps)
                complete_s = cursor_s + tx_s
                cursor_s = complete_s
                diag = self._world.evaluate_shore_link(uav_id=uav.spec.uav_id, uav_xy=uav.position)
                in_range = diag.distance_m <= cfg.shore_upload_max_range_m + 1e-6
                uav.rf_j += cfg.uav_rf_power_w * tx_s
                uav.battery_j = max(0.0, uav.battery_j - cfg.uav_rf_power_w * tx_s)
                if in_range and diag.snr_db >= cfg.snr_threshold_db:
                    pkt.location = PacketLocation.AT_SHORE_BASE
                    pkt.holder_id = SHORE_BASE_ID
                    pkt.delivered_time_s = complete_s
                    self._ledger.record_shore_delivery(pid, complete_s)
                else:
                    remaining_cache.append(pid)
            uav.cache_packet_ids = remaining_cache
            return

        sense_end_s = leg_end_s + cfg.sense_duration_s
        radar_sample_s = leg_end_s + min(cfg.radar_sample_offset_s, cfg.sense_duration_s)

        # 1. Local same-frame radar scan of buoys within radar slant range
        local_radars: list[Observation] = []
        for buoy in self._world.buoys:
            geom = radar_geometry(
                self._world.uav_xyz(uav.position),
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
                round(uav.position.x_m, 1),
                round(uav.position.y_m, 1),
            )
            noisy_r = max(1.0, geom[0] + float(rng.normal(0.0, cfg.radar_range_noise_m)))
            noisy_az = wrap_angle(geom[1] + float(rng.normal(0.0, cfg.radar_azimuth_noise_rad)))
            obs = Observation(
                observation_id=f"radar:{uav.spec.uav_id}:{buoy.buoy_id}:{round(radar_sample_s, 3)}:{self._event_seq}",
                step=self._decision_index,
                time_s=radar_sample_s,
                source=ObservationSource.RADAR,
                observer_id=uav.spec.uav_id,
                subject_id=format_buoy_subject(buoy.buoy_id),
                layer=MapLayerKind.BUOY_POSITION,
                value=(noisy_r, noisy_az),
                observer_cell=self.prior.cell_for_point(uav.position),
                observer_xy=uav.position,
                status=ObservationStatus.VALID_READING,
            )
            local_radars.append(obs)
            uav.onboard_radars.append(_OnboardRadarItem(observation=obs, available_time_s=sense_end_s))

        # 2. Data collection (if service_collect or direct_with_probe)
        if assign.action_kind in ("service_collect", "direct_with_probe") and assign.packet_id is not None:
            pkt = self._packets[assign.packet_id]
            if pkt.location is PacketLocation.AT_BUOY and len(uav.cache_packet_ids) < uav.spec.cache_capacity_packets:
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
                    uav_xy=uav.position,
                    buoy_id=pkt.spec.source_buoy_id,
                    rx_aim_xyz=aim_xyz,
                )
                tx_s = transmission_seconds(pkt.spec.size_bits, cfg.effective_bit_rate_bps)
                buoy_e_need = cfg.buoy_tx_power_w * tx_s
                if (
                    diag.distance_m <= cfg.service_max_range_m + 1e-6
                    and self._buoy_energy_j[pkt.spec.source_buoy_id] + 1e-9 >= buoy_e_need
                ):
                    self._buoy_energy_j[pkt.spec.source_buoy_id] = max(
                        0.0, self._buoy_energy_j[pkt.spec.source_buoy_id] - buoy_e_need
                    )
                    if diag.snr_db >= cfg.snr_threshold_db:
                        pkt.location = PacketLocation.IN_UAV_CACHE
                        pkt.holder_id = uav.spec.uav_id
                        pkt.collected_time_s = sense_end_s + tx_s
                        uav.cache_packet_ids.append(pkt.spec.packet_id)

        # 3. Active measurement summary (pilot + radar) for direct_with_probe or dedicated_probe
        if assign.action_kind in ("direct_with_probe", "dedicated_probe") and assign.probe_buoy_id is not None:
            probe_bid = assign.probe_buoy_id
            pilot_sample_s = sense_end_s
            pilot_rx_s = sense_end_s + cfg.pilot_duration_s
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
                uav_xy=uav.position,
                buoy_id=probe_bid,
                rx_aim_xyz=aim_xyz,
            )
            buoy_e_need = cfg.buoy_tx_power_w * cfg.pilot_duration_s
            in_range = diag.distance_m <= cfg.service_max_range_m + 1e-6
            has_energy = self._buoy_energy_j[probe_bid] + 1e-9 >= buoy_e_need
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
                    round(uav.position.x_m, 1),
                    round(uav.position.y_m, 1),
                )
                noisy_snr = diag.snr_db + float(rng.normal(0.0, cfg.pilot_noise_db))
                pilot_obs = Observation(
                    observation_id=f"pilot:{uav.spec.uav_id}:{probe_bid}:{round(pilot_sample_s, 3)}:{self._event_seq}",
                    step=self._decision_index,
                    time_s=pilot_sample_s,
                    received_time_s=pilot_rx_s,
                    source=ObservationSource.COMM_PILOT,
                    observer_id=uav.spec.uav_id,
                    subject_id=format_link_subject(
                        self._link_endpoint(probe_bid, uav.spec.uav_id)
                    ),
                    layer=MapLayerKind.LINK,
                    value=(noisy_snr,),
                    observer_cell=self.prior.cell_for_point(uav.position),
                    observer_xy=uav.position,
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
                # Confirmed attempt with no valid pilot: NEVER fabricate 0 dB!
                status = ObservationStatus.CONFIRMED_NO_PILOT

            msg_id = f"msg:{uav.spec.uav_id}:{probe_bid}:{round(now_s, 3)}:{self._event_seq}"
            shore_arr_s = now_s + cfg.uplink_summary_delay_s
            summary = MeasurementSummaryRecord(
                message_id=msg_id,
                observer_id=uav.spec.uav_id,
                target_buoy_id=probe_bid,
                service_point=uav.position,
                status=status,
                sample_time_s=pilot_sample_s,
                generated_time_s=now_s,
                shore_arrival_time_s=shore_arr_s,
                observations=tuple(summary_obs),
                potential_user_uav_id=assign.potential_user_uav_id,
                latest_useful_time_s=assign.latest_useful_time_s,
                is_dedicated_probe=(assign.action_kind == "dedicated_probe"),
            )
            self._pending_summary_ids.add(msg_id)
            self._push_event(
                shore_arr_s,
                EventKind.SUMMARY_ARRIVAL,
                msg_id,
                {"summary": summary},
            )

    def _handle_summary_arrival(self, ev: _ScheduledEvent, now_s: float) -> None:
        summary: MeasurementSummaryRecord = ev.payload["summary"]  # type: ignore[assignment]
        self._pending_summary_ids.discard(summary.message_id)

        # Counterfactual masking check (training-only z=0 branch):
        # Blocked summaries do NOT enter the shore scheduler or shore map,
        # while physical collection, local radar alignment, and non-target messages stay intact.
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
            # Forward radar observations to peers subject to downlink delay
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
                committed_fallback=u.committed_fallback,
            )
            for u in (self._uavs[spec.uav_id] for spec in self.config.uavs)
        )
        # Strictly disclose ONLY released packets (never unreleased future orders!)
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
        # Only count non-blocked pending summaries in visible telemetry
        visible_pending = sum(
            1 for mid in self._pending_summary_ids if mid not in self._blocked_summary_ids
        )
        return ShoreDecisionView(
            decision_index=self._decision_index,
            time_s=now,
            trigger_event=self._last_trigger,
            belief=self._belief,
            uavs=uav_views,
            released_packets=released_pkts,
            demand_cues=self.config.demand_cues,
            arrived_summaries=tuple(self._arrived_summaries),
            pending_summary_count=visible_pending,
            last_command=self._last_command,
            horizon_end_s=self.config.horizon_end_s,
        )

    def _refresh_candidates(self, view: ShoreDecisionView) -> None:
        cands, stats = self.candidate_generator.generate(view)
        self._current_candidates = cands
        self._current_screening = stats

    @staticmethod
    def _link_endpoint(buoy_id: str, peer_id: str):
        from maritime_uav.core.types import LinkEndpoint

        return LinkEndpoint(buoy_id=buoy_id, peer_id=peer_id)
