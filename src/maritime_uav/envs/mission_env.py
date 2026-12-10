"""Phased sensing, collection, and deadline-aware delivery.

The decision view at the start of a step is index ``t``. Measurements and
deliveries from that action are stamped with ``t``. A committed step returns
the view at ``t + 1``. ``deadline_step == t`` can still be delivered in this
step. After those deliveries are recorded, other packets with
``deadline_step <= t`` expire.

Communication uses the channel at the physics substep that contains the
configured subslot start. That read does not add an extra wind, buoy, or
residual update. Packet length, a pilot, and action order do not change how
many times the shared world advances. The physics knots stay on the
configured grid. Each vehicle records the first time its airspeed exceeds
the cap. A slot is then settled in the original order: an operation that
starts at or after that time does not run, is not linked, and does not spend
energy. An operation that already started spends only the airtime that
occurred, using the channel saved when its slot opened. The pilot request
does not use the buoy radio. At the start of a communication substep the
airspeed check runs before any slot in that substep opens, so a vehicle that
is already outside the envelope does not spend buoy energy.

Sense substeps include the configured sample offset, including the end of
the window. The same knots are used whichever sensor the action requests.
A pilot observation records the channel sample time separately from the
reception-complete time. The sample time is the one a later filter uses.

A near request for a pilot is a configured control trigger. The buoy's short
reply uses the buoy-to-UAV link and consumes ``buoy_tx_power_w * response_s``.
The request itself does not use the buoy radio. UAV radio energy is charged
only while a shore upload is actually transmitted. Sensor and communication
device power are electrical loads, separate from that radio power.

A finite airspeed above the cap fails that vehicle for the whole step. Its
collections, uploads, and observations from this step are dropped, including
a transfer that had already finished and a provisional shore receipt. Cache
it still held at the start of the step is lost. A packet it tried to collect
stays at the buoy. Energy that had already been drawn is kept, including a
reply or upload cut off by the breach and a finite propulsion cost on the
breaching substep. Energy for an operation that had not started is not drawn,
and that operation is not linked. If the breaching substep's rotor power is
outside the model, the failure is still recorded and that substep is not
charged. The other vehicle finishes the same step. Numeric overflow under the
cap, and invalid geometry of an operation that does start, abort the trial
and leave the committed state unchanged. The physical mode still rejects an
envelope breach without
committing. A committed cell change records one arrival, including a vehicle
that fails after the move has already reached the new cell. A failure that
leaves the cell unchanged does not.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from maritime_uav.core.types import (
    SHORE_BASE_ID,
    DataPacket,
    DecisionView,
    EnvironmentStep,
    FailureInfo,
    FailureKind,
    GridCoord,
    JointAction,
    LinkEndpoint,
    MapLayerKind,
    Move,
    Observation,
    ObservationBatch,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    UAVAction,
    UAVMode,
    UAVState,
    VisitCount,
    format_buoy_subject,
    format_cell_subject,
    format_link_subject,
)
from maritime_uav.envs.errors import (
    EpisodeClosedError,
    IllegalActionError,
    PhysicalStateError,
)
from maritime_uav.envs.grid_env import GridMaritimeEnv, _destination, _in_grid
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.envs.physical_env import (
    PhysicalMaritimeEnv,
    PropulsionReport,
    PropulsionSample,
    SimulatorSnapshot,
    _add_energy,
    _require_finite,
    _require_samples_finite,
    _zero_energy,
)
from maritime_uav.physics.links import LinkClassParameters, LinkDiagnostic, LinkEnd, propagation
from maritime_uav.physics.propulsion import relative_airspeed, rotor_power_w
from maritime_uav.physics.random import clone_generator, generator_token, named_generator
from maritime_uav.physics.timing import sense_substep_durations, substep_durations
from maritime_uav.physics.world import PhysicalSnapshot, PhysicalWorld, ResolvedMotion, build_world
from maritime_uav.sensing.measurements import radar_geometry, wrap_angle
from maritime_uav.sensing.transfer import (
    RESULT_SUCCESS,
    TransferAsk,
    TransferOutcome,
    plan_slot,
    transmission_seconds,
)

_PHASE_INDEX = {"move": 0, "sense": 1, "communicate": 2}
_SENSE_ACTIVE = {SenseRequest.RADAR, SenseRequest.WIND, SenseRequest.PILOT}

RxAimResolver = Callable[
    [str, str, GridCoord, float, tuple[Observation, ...]],
    tuple[float, float, float] | None,
]


@dataclass(frozen=True, slots=True)
class CommEvent:
    """One communication result inside a committed step."""

    uav_id: str
    kind: str
    result: str
    packet_id: str | None
    buoy_id: str | None
    start_s: float
    end_s: float
    duration_s: float
    energy_j: float
    snr_db: float | None
    direction: str | None
    transmitter_kind: str | None
    transmitter_id: str | None
    receiver_kind: str | None
    receiver_id: str | None


@dataclass(frozen=True, slots=True)
class MissionCostReport:
    """Joules recorded for the last committed step and the buoy radio ledger."""

    propulsion: PropulsionReport
    sensor_j: tuple[tuple[str, float], ...]
    comm_device_j: tuple[tuple[str, float], ...]
    rf_j: tuple[tuple[str, float], ...]
    buoy_tx_j: tuple[tuple[str, float], ...]
    buoy_remaining_j: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class MissionSnapshot:
    """Committed mission state, including hidden streams, for tests."""

    step: int
    time_s: float
    closed: bool
    uavs: tuple[object, ...]
    packets: tuple[DataPacket, ...]
    trace_length: int
    cumulative_energy: tuple[PropulsionSample, ...]
    buoy_remaining_j: tuple[tuple[str, float], ...]
    events: tuple[CommEvent, ...]
    hidden: PhysicalSnapshot
    observation_tokens: tuple[tuple[str, tuple[int, int, int]], ...]


class PhasedMissionEnv(PhysicalMaritimeEnv):
    """Two-UAV mission that senses, collects, and delivers on the physical clock."""

    def __init__(self, scenario: MissionScenario) -> None:
        if not isinstance(scenario, MissionScenario):
            raise TypeError("scenario must be a MissionScenario")
        super().__init__(scenario.physical)
        self.mission = scenario
        self._packets: tuple[DataPacket, ...] = ()
        self._buoy_energy: dict[str, float] = {}
        self._events: tuple[CommEvent, ...] = ()
        self._obs_wind = None
        self._obs_radar = None
        self._obs_pilot = None
        self._sensor_last: tuple[tuple[str, float], ...] = ()
        self._comm_last: tuple[tuple[str, float], ...] = ()
        self._rf_last: tuple[tuple[str, float], ...] = ()
        self._buoy_tx_last: tuple[tuple[str, float], ...] = ()

    @property
    def mode(self) -> str:
        return "mission"

    def reset(self, *, seed: int | None = None) -> DecisionView:
        """Validate the seed, build the replacement state, then commit it together."""

        chosen = self._scenario.seed if seed is None else seed
        if type(chosen) is not int:
            raise TypeError("seed must be an int")
        world = build_world(self.physical, chosen)
        wind_gen = named_generator(chosen, "mission.observation.wind")
        radar_gen = named_generator(chosen, "mission.observation.radar")
        pilot_gen = named_generator(chosen, "mission.observation.pilot")
        packets = _initial_packets(self.mission)
        buoy_energy = {item.buoy_id: self.mission.buoy_energy_j for item in self.physical.buoys}
        zeros = _zero_energy(self._scenario.uav_ids)
        GridMaritimeEnv.reset(self, seed=chosen)
        self._world = world
        self._last_energy = zeros
        self._cumulative_energy = zeros
        self._links = ()
        self._packets = packets
        self._buoy_energy = buoy_energy
        self._obs_wind = wind_gen
        self._obs_radar = radar_gen
        self._obs_pilot = pilot_gen
        self._events = ()
        self._sensor_last = _named_zeros(self._scenario.uav_ids)
        self._comm_last = _named_zeros(self._scenario.uav_ids)
        self._rf_last = _named_zeros(self._scenario.uav_ids)
        self._buoy_tx_last = tuple((item.buoy_id, 0.0) for item in self.physical.buoys)
        self._uavs = tuple(
            replace(uav, cache=_cache_ids(uav.uav_id, packets)) for uav in self._uavs
        )
        self._trace = (self._uavs,)
        return self._view()

    def check_action(self, action: JointAction) -> tuple[str, ...]:
        """Reject a bad mission action without changing the committed step."""

        self._require_open()
        if not isinstance(action, JointAction):
            raise TypeError("action must be a JointAction")
        return self._mission_reasons(action)

    def step(
        self,
        action: JointAction,
        *,
        rx_aim_resolver: RxAimResolver | None = None,
    ) -> EnvironmentStep:
        """Trial the phased step, then commit it or leave every ledger unchanged."""

        reasons = self.check_action(action)
        if reasons:
            raise IllegalActionError(reasons)
        if self._world is None or self._obs_wind is None:
            raise EpisodeClosedError("Call reset before the next mission step.")
        step_index = self._step
        trial = _Trial(
            world=self._world.clone(),
            packets=self._packets,
            buoy_energy=dict(self._buoy_energy),
            obs_wind=clone_generator(self._obs_wind),
            obs_radar=clone_generator(self._obs_radar),
            obs_pilot=clone_generator(self._obs_pilot),
        )
        outcome = run_phased_transition(
            self, action, trial, step_index, rx_aim_resolver=rx_aim_resolver
        )
        updated = _add_energy(self._cumulative_energy, outcome.energy)
        require_finite_outcome(outcome, updated)
        self._commit_motion(action, outcome.failed_phase, outcome.packets)
        self._world = trial.world
        self._packets = outcome.packets
        self._uavs = tuple(
            replace(uav, cache=_cache_ids(uav.uav_id, outcome.packets)) for uav in self._uavs
        )
        self._trace = self._trace[:-1] + (self._uavs,)
        self._buoy_energy = trial.buoy_energy
        self._obs_wind = trial.obs_wind
        self._obs_radar = trial.obs_radar
        self._obs_pilot = trial.obs_pilot
        self._last_energy = outcome.energy
        self._cumulative_energy = updated
        self._links = outcome.links
        self._events = outcome.events
        self._sensor_last = outcome.sensor_j
        self._comm_last = outcome.comm_j
        self._rf_last = outcome.rf_j
        self._buoy_tx_last = outcome.buoy_tx_j
        alive = any(uav.mode == UAVMode.ON_MISSION for uav in self._uavs)
        truncated = self._step >= self._scenario.max_motion_steps
        terminated = not alive
        self._closed = truncated or terminated
        return EnvironmentStep(
            view=self._view(),
            observations=ObservationBatch(outcome.observations),
            reward=outcome.reward,
            terminated=terminated,
            truncated=truncated,
            failure=outcome.failures[0] if outcome.failures else None,
            failures=outcome.failures,
            delivered_bits=outcome.delivered_bits,
        )

    def comm_events(self) -> tuple[CommEvent, ...]:
        """Communication results of the last committed step."""

        return self._events

    def mission_costs(self) -> MissionCostReport:
        """Phase joules and radio joules. Reading them does not advance time."""

        return MissionCostReport(
            propulsion=self.propulsion_report(),
            sensor_j=self._sensor_last,
            comm_device_j=self._comm_last,
            rf_j=self._rf_last,
            buoy_tx_j=self._buoy_tx_last,
            buoy_remaining_j=tuple(self._buoy_energy.items()),
        )

    def mission_snapshot(self) -> MissionSnapshot:
        """Copy the committed inventory, clock, and hidden streams."""

        if self._world is None or not self._ready or self._obs_wind is None:
            raise EpisodeClosedError("Call reset before reading the mission snapshot.")
        hidden = self._world.snapshot()
        return MissionSnapshot(
            step=self._step,
            time_s=self._world.time_s,
            closed=self._closed,
            uavs=self._uavs,
            packets=self._packets,
            trace_length=len(self._trace),
            cumulative_energy=self._cumulative_energy,
            buoy_remaining_j=tuple(self._buoy_energy.items()),
            events=self._events,
            hidden=hidden,
            observation_tokens=(
                ("mission.observation.wind", generator_token(self._obs_wind)),
                ("mission.observation.radar", generator_token(self._obs_radar)),
                ("mission.observation.pilot", generator_token(self._obs_pilot)),
            ),
        )

    def debug_snapshot(self) -> SimulatorSnapshot:
        return super().debug_snapshot()

    def _view(self) -> DecisionView:
        view = super()._view()
        resources = replace(view.resources, packets=self._packets)
        if self.mission.candidate_routes:
            resources = replace(resources, routes=self.mission.candidate_routes)
        return replace(view, resources=resources)

    def _active_ids(self) -> tuple[str, ...]:
        return tuple(uav.uav_id for uav in self._uavs if uav.mode == UAVMode.ON_MISSION)

    def _commit_motion(
        self,
        action: JointAction,
        failed_phase: dict[str, str],
        packets: tuple[DataPacket, ...],
    ) -> None:
        updated, arrived = next_vehicle_states(self._uavs, action, failed_phase, packets)
        for cell in arrived:
            self._note_arrival(cell)
        self._uavs = updated
        self._step += 1
        self._trace = self._trace + (self._uavs,)

    def _mission_reasons(self, action: JointAction) -> tuple[str, ...]:
        reasons: list[str] = []
        expected = self._active_ids()
        known = set(self._scenario.uav_ids)
        records = action.actions
        if not isinstance(records, tuple):
            return ("invalid_action_container",)
        if len(records) != len(expected):
            reasons.append(f"uav_count: expected {len(expected)}, got {len(records)}")
        seen: list[str] = []
        moves: dict[str, Move] = {}
        claims: dict[str, list[str]] = {}
        packets = {item.packet_id: item for item in self._packets}
        buoys = {item.buoy_id for item in self.physical.buoys}
        for item in records:
            if not isinstance(item, UAVAction):
                reasons.append("invalid_action_record")
                continue
            uav_id = item.uav_id
            if type(uav_id) is not str or not uav_id:
                reasons.append("invalid_uav_id")
                continue
            if uav_id in seen:
                reasons.append(f"duplicate_uav_id:{uav_id}")
            seen.append(uav_id)
            if uav_id not in known:
                reasons.append(f"unknown_uav_id:{uav_id}")
                continue
            if uav_id not in expected:
                reasons.append(f"inactive_uav:{uav_id}")
                continue
            if not isinstance(item.move, Move):
                reasons.append(f"invalid_move:{uav_id}")
            else:
                moves[uav_id] = item.move
            if not isinstance(item.sense, SenseRequest):
                reasons.append(f"invalid_sense:{uav_id}")
            elif item.sense is SenseRequest.PILOT and (
                type(item.pilot_buoy_id) is not str or not item.pilot_buoy_id
            ):
                reasons.append(f"missing_pilot:{uav_id}")
            pilot = item.pilot_buoy_id
            if pilot is not None:
                if type(pilot) is not str or not pilot:
                    reasons.append(f"invalid_pilot:{uav_id}")
                elif pilot not in buoys:
                    reasons.append(f"unknown_buoy:{uav_id}:{pilot}")
            task = item.task_packet_id
            if task is not None:
                if type(task) is not str or not task:
                    reasons.append(f"invalid_task:{uav_id}")
                elif task not in packets:
                    reasons.append(f"unknown_packet:{uav_id}:{task}")
                elif packets[task].location is not PacketLocation.AT_BUOY:
                    reasons.append(f"not_at_buoy:{uav_id}:{task}")
                else:
                    claims.setdefault(task, []).append(uav_id)
            uploads = item.upload_packet_ids
            if not isinstance(uploads, tuple) or any(type(part) is not str or not part for part in uploads):
                reasons.append(f"invalid_upload:{uav_id}")
                continue
            seen_upload: set[str] = set()
            for packet_id in uploads:
                if packet_id in seen_upload:
                    reasons.append(f"duplicate_upload:{uav_id}:{packet_id}")
                    continue
                seen_upload.add(packet_id)
                if packet_id == task:
                    reasons.append(f"same_step_upload:{uav_id}:{packet_id}")
                    continue
                packet = packets.get(packet_id)
                if packet is None:
                    reasons.append(f"unknown_packet:{uav_id}:{packet_id}")
                elif (
                    packet.location is PacketLocation.IN_UAV_CACHE
                    and packet.holder_id != uav_id
                ):
                    reasons.append(f"cross_upload:{uav_id}:{packet_id}")
                elif not (
                    packet.location is PacketLocation.IN_UAV_CACHE and packet.holder_id == uav_id
                ):
                    reasons.append(f"not_owned:{uav_id}:{packet_id}")
        for uav_id in expected:
            if uav_id not in seen:
                reasons.append(f"missing_uav_id:{uav_id}")
        for packet_id, holders in claims.items():
            if len(holders) > 1:
                reasons.append(f"duplicate_claim:{packet_id}")
        if any(
            reason.startswith(
                (
                    "uav_count",
                    "duplicate_uav_id",
                    "unknown_uav_id",
                    "missing_uav_id",
                    "inactive_uav",
                    "invalid_move",
                    "invalid_action_record",
                    "invalid_action_container",
                    "invalid_uav_id",
                    "invalid_sense",
                    "invalid_task",
                    "invalid_pilot",
                    "invalid_upload",
                )
            )
            for reason in reasons
        ):
            return tuple(reasons)
        if any(uav_id not in moves for uav_id in expected):
            return tuple(reasons)
        starts = {uav.uav_id: uav.cell for uav in self._uavs}
        targets = {uav_id: _destination(starts[uav_id], moves[uav_id]) for uav_id in expected}
        blocked = set(self._scenario.blocked_cells)
        for uav_id in expected:
            target = targets[uav_id]
            if not _in_grid(self._scenario, target):
                reasons.append(f"out_of_bounds:{uav_id}:{target.row},{target.col}")
            elif target in blocked:
                reasons.append(f"blocked_cell:{uav_id}:{target.row},{target.col}")
        if len(expected) == 2:
            first, second = expected
            if targets[first] == targets[second]:
                shared = targets[first]
                reasons.append(f"same_target:{shared.row},{shared.col}")
            if (
                targets[first] == starts[second]
                and targets[second] == starts[first]
                and starts[first] != starts[second]
            ):
                reasons.append("swap")
            for mover, other in ((first, second), (second, first)):
                if (
                    targets[other] == starts[other]
                    and targets[mover] == starts[other]
                    and starts[mover] != starts[other]
                ):
                    reasons.append(f"enter_occupied_stay:{mover}:{other}")
        return tuple(reasons)


@dataclass(frozen=True, slots=True)
class SampleContext:
    """Ideal measurement saved when one transition drew or refused an observation.

    ``time_s`` is the sample instant. ``ideal`` is the noise-free value at
    that instant, before the world advances to the end of the step.
    ``mode`` is ``received`` when the transition emitted the measurement,
    ``missing`` when it was attempted and not emitted, and ``failure`` when
    a flight failure dropped an emission. ``observable`` stays false for the
    latter two. Layer, subject, source, and observer identify the event
    without using its continuous value.
    """

    observation_id: str
    ideal: tuple[float, ...]
    observable: bool
    mode: str = ""
    layer: str = ""
    subject_id: str = ""
    source: str = ""
    time_s: float | None = None
    observer_id: str = ""

    def __post_init__(self) -> None:
        if self.mode == "":
            object.__setattr__(self, "mode", "received" if self.observable else "missing")
        if self.mode not in {"received", "missing", "failure"}:
            raise ValueError("observation mode must be received, missing, or failure")


@dataclass
class _Trial:
    world: PhysicalWorld
    packets: tuple[DataPacket, ...]
    buoy_energy: dict[str, float]
    obs_wind: object
    obs_radar: object
    obs_pilot: object
    sample_contexts: list[SampleContext] | None = None

    def __post_init__(self) -> None:
        if self.sample_contexts is None:
            self.sample_contexts = []


@dataclass(frozen=True, slots=True)
class _Outcome:
    energy: tuple[PropulsionSample, ...]
    links: tuple[LinkDiagnostic, ...]
    observations: tuple[Observation, ...]
    events: tuple[CommEvent, ...]
    failures: tuple[FailureInfo, ...]
    failed_phase: dict[str, str]
    packets: tuple[DataPacket, ...]
    reward: float
    delivered_bits: int
    sensor_j: tuple[tuple[str, float], ...]
    comm_j: tuple[tuple[str, float], ...]
    rf_j: tuple[tuple[str, float], ...]
    buoy_tx_j: tuple[tuple[str, float], ...]
    sample_contexts: tuple[SampleContext, ...] = ()


def run_phased_transition(
    host: object,
    action: JointAction,
    trial: _Trial,
    step_index: int,
    *,
    rx_aim_resolver: RxAimResolver | None = None,
) -> _Outcome:
    """Run one mission transition on an independent trial.

    ``host`` supplies the scenario, the vehicles, and the motion rules. The
    live environment and a search branch both call this function. It mutates
    only ``trial``.
    """

    return _execute(host, action, trial, step_index, rx_aim_resolver=rx_aim_resolver)


def _execute(
    env: object,
    action: JointAction,
    trial: _Trial,
    step_index: int,
    *,
    rx_aim_resolver: RxAimResolver | None = None,
) -> _Outcome:
    motions = _active_motions(env, action)
    by_action = {item.uav_id: item for item in action.actions}
    buckets = {uav_id: [0.0, 0.0, 0.0] for uav_id in env._scenario.uav_ids}
    sensor = {uav_id: 0.0 for uav_id in env._scenario.uav_ids}
    comm = {uav_id: 0.0 for uav_id in env._scenario.uav_ids}
    rf = {uav_id: 0.0 for uav_id in env._scenario.uav_ids}
    failed: dict[str, str] = {}
    failure_infos: list[FailureInfo] = []
    observations: list[Observation] = []
    events: list[CommEvent] = []
    links: list[LinkDiagnostic] = []
    before_buoy = dict(trial.buoy_energy)
    failed_at: dict[str, float] = {}
    _fly(
        env, trial, motions, "move", buckets, sensor, comm, failed, failed_at,
        failure_infos, by_action, step_index, observations,
    )
    _fly(
        env, trial, motions, "sense", buckets, sensor, comm, failed, failed_at,
        failure_infos, by_action, step_index, observations,
    )
    sense_visible_obs = tuple(item for item in observations if item.observer_id not in failed)
    _communicate(
        env,
        trial,
        motions,
        by_action,
        buckets,
        sensor,
        comm,
        rf,
        failed,
        failed_at,
        failure_infos,
        observations,
        events,
        links,
        step_index,
        sense_visible_obs=sense_visible_obs,
        rx_aim_resolver=rx_aim_resolver,
    )
    kept = tuple(item for item in observations if item.observer_id not in failed)
    kept_ids = {item.observation_id for item in kept}
    emitted_ids = {item.observation_id for item in observations}
    remembered_items: list[SampleContext] = []
    for item in trial.sample_contexts or ():
        if item.observation_id in kept_ids:
            remembered_items.append(item)
        elif item.observation_id not in emitted_ids:
            remembered_items.append(item)
        else:
            remembered_items.append(
                SampleContext(
                    item.observation_id,
                    item.ideal,
                    False,
                    "failure",
                    item.layer,
                    item.subject_id,
                    item.source,
                    item.time_s,
                    item.observer_id,
                )
            )
    remembered = tuple(remembered_items)
    public_events = tuple(
        replace(event, result="voided_by_flight_failure")
        if event.uav_id in failed and event.result == RESULT_SUCCESS
        else event
        for event in events
    )
    packets, reward, bits = _settle(trial.packets, public_events, failed, step_index)
    order = {uav_id: index for index, uav_id in enumerate(env._scenario.uav_ids)}
    failures = tuple(sorted(failure_infos, key=lambda item: order[str(item.subject_id)]))
    energy = tuple(
        PropulsionSample(uav_id, parts[0], parts[1], parts[2])
        for uav_id, parts in buckets.items()
    )
    _require_samples_finite("step energy", energy)
    buoy_tx = tuple(
        (buoy_id, before_buoy[buoy_id] - trial.buoy_energy[buoy_id])
        for buoy_id in before_buoy
    )
    return _Outcome(
        energy=energy,
        links=tuple(links),
        observations=kept,
        events=public_events,
        failures=failures,
        failed_phase=failed,
        packets=packets,
        reward=reward,
        delivered_bits=bits,
        sensor_j=tuple(sensor.items()),
        comm_j=tuple(comm.items()),
        rf_j=tuple(rf.items()),
        buoy_tx_j=buoy_tx,
        sample_contexts=remembered,
    )


@dataclass(frozen=True, slots=True)
class _OpenedSlot:
    """A communication slot whose channel was read, before energy is settled."""

    uav_id: str
    start_s: float
    duration_s: float
    asks: tuple[TransferAsk, ...]
    sample_s: float
    motion: ResolvedMotion
    resolve: Callable[[TransferAsk], tuple[float | None, bool]]


def _fly(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    phase: str,
    buckets: dict[str, list[float]],
    sensor: dict[str, float],
    comm: dict[str, float],
    failed: dict[str, str],
    failed_at: dict[str, float],
    failure_infos: list[FailureInfo],
    by_action: dict[str, UAVAction],
    step_index: int,
    observations: list[Observation],
) -> None:
    del comm
    duration = {
        "move": env.physical.move_duration_s,
        "sense": env.physical.sense_duration_s,
        "communicate": env.physical.communicate_duration_s,
    }[phase]
    if phase == "sense":
        pieces = sense_substep_durations(
            duration,
            env.physical.max_physics_dt_s,
            env.mission.sample_offset_s,
        )
    else:
        pieces = substep_durations(duration, env.physical.max_physics_dt_s)
    sampled = False
    phase_start = trial.world.time_s

    def capture() -> None:
        nonlocal sampled
        if phase != "sense" or sampled:
            return
        target = phase_start + env.mission.sample_offset_s
        if abs(trial.world.time_s - target) <= 1e-8:
            _sample(env, trial, motions, by_action, failed, observations, step_index)
            sampled = True

    capture()
    for index, dt_s in enumerate(pieces):
        _substep(
            env,
            trial,
            motions,
            phase,
            index,
            len(pieces),
            dt_s,
            buckets,
            sensor,
            by_action,
            failed,
            failed_at,
            failure_infos,
            step_index,
        )
        capture()


def _communicate(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    by_action: dict[str, UAVAction],
    buckets: dict[str, list[float]],
    sensor: dict[str, float],
    comm: dict[str, float],
    rf: dict[str, float],
    failed: dict[str, str],
    failed_at: dict[str, float],
    failure_infos: list[FailureInfo],
    observations: list[Observation],
    events: list[CommEvent],
    links: list[LinkDiagnostic],
    step_index: int,
    *,
    sense_visible_obs: tuple[Observation, ...] = (),
    rx_aim_resolver: RxAimResolver | None = None,
) -> None:
    comm_start = trial.world.time_s
    starts: list[tuple[float, object]] = []
    cursor = comm_start
    for slot in env.mission.slots:
        starts.append((cursor, slot))
        cursor += slot.duration_s
    opened: set[str] = set()
    scheduled: list[_OpenedSlot] = []
    pieces = substep_durations(env.physical.communicate_duration_s, env.physical.max_physics_dt_s)
    if not pieces:
        _capture_slots(
            env, trial, motions, by_action, starts, opened, scheduled, failed,
            links, comm_start, 0.0,
            sense_visible_obs=sense_visible_obs,
            rx_aim_resolver=rx_aim_resolver,
        )
    else:
        for index, dt_s in enumerate(pieces):
            blocked = _preview_failures(
                env, trial, motions, "communicate", index, len(pieces), failed
            )
            _capture_slots(
                env, trial, motions, by_action, starts, opened, scheduled, failed,
                links, trial.world.time_s, dt_s, blocked,
                sense_visible_obs=sense_visible_obs,
                rx_aim_resolver=rx_aim_resolver,
            )
            _substep(
                env, trial, motions, "communicate", index, len(pieces), dt_s,
                buckets, sensor, by_action, failed, failed_at, failure_infos, step_index,
            )
    _settle_slots(
        env, trial, scheduled, failed_at, comm, rf, observations, events, step_index
    )


def _capture_slots(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    by_action: dict[str, UAVAction],
    starts: list[tuple[float, object]],
    opened: set[str],
    scheduled: list[_OpenedSlot],
    failed: dict[str, str],
    links: list[LinkDiagnostic],
    now: float,
    dt_s: float,
    blocked: set[str] | None = None,
    *,
    sense_visible_obs: tuple[Observation, ...] = (),
    rx_aim_resolver: RxAimResolver | None = None,
) -> None:
    """Read each slot's channel when its configured start is reached.

    A vehicle that is already outside the envelope is marked opened and
    skipped, so it does not sample a link or join the energy schedule.
    """

    motions_by_id = {motion.uav_id: motion for motion in motions}
    refused = failed if blocked is None else failed.keys() | blocked
    horizon = now + dt_s if dt_s > 0.0 else now + 1e-12
    for start, slot in starts:
        if slot.uav_id in opened or start < now - 1e-9 or start >= horizon - 1e-12:
            continue
        opened.add(slot.uav_id)
        if slot.uav_id in refused or slot.uav_id not in motions_by_id:
            continue
        motion = motions_by_id[slot.uav_id]
        asks, resolve = _asks(
            env,
            trial,
            motion,
            by_action[slot.uav_id],
            links,
            sense_visible_obs=sense_visible_obs,
            rx_aim_resolver=rx_aim_resolver,
        )
        scheduled.append(
            _OpenedSlot(
                uav_id=slot.uav_id,
                start_s=start,
                duration_s=slot.duration_s,
                asks=asks,
                sample_s=now,
                motion=motion,
                resolve=resolve,
            )
        )


def _settle_slots(
    env: PhasedMissionEnv,
    trial: _Trial,
    scheduled: list[_OpenedSlot],
    failed_at: dict[str, float],
    comm: dict[str, float],
    rf: dict[str, float],
    observations: list[Observation],
    events: list[CommEvent],
    step_index: int,
) -> None:
    """Charge shared buoy energy in slot order, clipped by each failure time."""

    for slot in scheduled:
        cutoff = failed_at.get(slot.uav_id)
        if cutoff is not None and slot.start_s >= cutoff - 1e-12:
            continue
        ran = slot.duration_s
        if cutoff is not None:
            ran = min(slot.duration_s, max(0.0, cutoff - slot.start_s))
        comm[slot.uav_id] += env.mission.comm_device_power_w * ran
        _require_finite(f"comm device energy:{slot.uav_id}", comm[slot.uav_id])
        outcomes, radio = plan_slot(
            slot.asks,
            slot_start_s=slot.start_s,
            slot_duration_s=slot.duration_s,
            control_summary_s=env.mission.control_summary_s,
            snr_threshold_db=env.mission.snr_threshold_db,
            buoy_tx_power_w=env.mission.buoy_tx_power_w,
            uav_rf_power_w=env.mission.uav_rf_power_w,
            buoy_energy_j=trial.buoy_energy,
            cutoff_s=cutoff,
            link_of=slot.resolve,
        )
        rf[slot.uav_id] += radio
        _require_finite(f"rf energy:{slot.uav_id}", rf[slot.uav_id])
        for outcome in outcomes:
            events.append(_event(slot.uav_id, outcome))
            if outcome.kind == "pilot" and outcome.result == RESULT_SUCCESS:
                _pilot_observation(
                    env, trial, slot.uav_id, slot.motion, outcome,
                    observations, step_index, slot.sample_s,
                )
            elif outcome.kind == "pilot" and outcome.buoy_id is not None:
                _mark_unobservable(
                    trial,
                    _observation_id(
                        step_index,
                        slot.uav_id,
                        MapLayerKind.LINK.value,
                        format_link_subject(LinkEndpoint(outcome.buoy_id, slot.uav_id)),
                        ObservationSource.COMM_PILOT.value,
                    ),
                    layer=MapLayerKind.LINK.value,
                    subject_id=format_link_subject(LinkEndpoint(outcome.buoy_id, slot.uav_id)),
                    source=ObservationSource.COMM_PILOT.value,
                    time_s=slot.sample_s,
                    observer_id=slot.uav_id,
                )


def _substep(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    phase: str,
    index: int,
    count: int,
    dt_s: float,
    buckets: dict[str, list[float]],
    sensor: dict[str, float],
    by_action: dict[str, UAVAction],
    failed: dict[str, str],
    failed_at: dict[str, float],
    failure_infos: list[FailureInfo],
    step_index: int,
) -> None:
    pending: list[tuple[str, float]] = []
    for motion in motions:
        if motion.uav_id in failed:
            continue
        speed = _airspeed(env, trial, motion, phase, index, count)
        _require_finite(f"airspeed:{motion.uav_id}", speed)
        over_cap = speed > env.physical.max_airspeed_mps
        if over_cap:
            failed[motion.uav_id] = phase
            failed_at.setdefault(motion.uav_id, trial.world.time_s)
            failure_infos.append(
                FailureInfo(
                    kind=FailureKind.FLIGHT_FAILURE,
                    step=step_index,
                    subject_id=motion.uav_id,
                    detail=(
                        f"OUT_OF_FLIGHT_ENVELOPE:{motion.uav_id}:{phase}:"
                        f"{trial.world.time_s}:{speed}"
                    ),
                )
            )
        try:
            power = rotor_power_w(speed, env.physical.rotor)
        except OverflowError as exc:
            if over_cap:
                continue
            raise PhysicalStateError(f"rotor power overflowed: {motion.uav_id}") from exc
        if not math.isfinite(power):
            if over_cap:
                continue
            raise PhysicalStateError(f"rotor power is not finite: {motion.uav_id}")
        try:
            joule = power * dt_s
        except OverflowError as exc:
            if over_cap:
                continue
            raise PhysicalStateError(f"substep energy overflowed: {motion.uav_id}") from exc
        if not math.isfinite(joule):
            if over_cap:
                continue
            raise PhysicalStateError(f"substep energy is not finite: {motion.uav_id}")
        pending.append((motion.uav_id, joule))
        if phase == "sense" and by_action[motion.uav_id].sense in _SENSE_ACTIVE:
            sensor[motion.uav_id] += env.mission.sensor_power_w * dt_s
            _require_finite(f"sensor energy:{motion.uav_id}", sensor[motion.uav_id])
    phase_index = _PHASE_INDEX[phase]
    for uav_id, joule in pending:
        updated = buckets[uav_id][phase_index] + joule
        _require_finite(f"phase energy:{uav_id}:{phase}", updated)
        buckets[uav_id][phase_index] = updated
    trial.world.advance(dt_s)


def _airspeed(
    env: PhasedMissionEnv,
    trial: _Trial,
    motion: ResolvedMotion,
    phase: str,
    index: int,
    count: int,
) -> float:
    wind_east, wind_north = trial.world.wind_for(
        motion, phase=phase, segment_index=index, segment_count=count
    )
    if phase == "move":
        ground_east, ground_north = motion.ground_east_mps, motion.ground_north_mps
    else:
        ground_east, ground_north = 0.0, 0.0
    _east, _north, speed = relative_airspeed(ground_east, ground_north, wind_east, wind_north)
    return speed


def _preview_failures(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    phase: str,
    index: int,
    count: int,
    failed: dict[str, str],
) -> set[str]:
    """Vehicles that breach the envelope at this substep, before it is charged."""

    blocked: set[str] = set()
    if count == 0:
        return blocked
    for motion in motions:
        if motion.uav_id in failed:
            continue
        speed = _airspeed(env, trial, motion, phase, index, count)
        _require_finite(f"airspeed:{motion.uav_id}", speed)
        if speed > env.physical.max_airspeed_mps:
            blocked.add(motion.uav_id)
    return blocked


def _sample(
    env: PhasedMissionEnv,
    trial: _Trial,
    motions: tuple[ResolvedMotion, ...],
    by_action: dict[str, UAVAction],
    failed: dict[str, str],
    observations: list[Observation],
    step_index: int,
) -> None:
    for motion in motions:
        if motion.uav_id in failed:
            continue
        action = by_action[motion.uav_id]
        if action.sense is SenseRequest.WIND:
            east, north = trial.world.wind.vector(trial.world.cell_index(motion.end))
            _require_noise("wind", env.mission.wind_noise_mps)
            _remember(
                trial,
                observations,
                _measurement(
                    step_index,
                    trial.world.time_s,
                    motion.uav_id,
                    motion.end,
                    ObservationSource.AIRBORNE_SENSOR,
                    format_cell_subject(motion.end),
                    MapLayerKind.WIND,
                    _finite_value(
                        "wind",
                        (
                            east + _draw(trial.obs_wind, env.mission.wind_noise_mps),
                            north + _draw(trial.obs_wind, env.mission.wind_noise_mps),
                        ),
                    ),
                ),
                (east, north),
            )
        elif action.sense is SenseRequest.RADAR:
            for buoy in trial.world.buoys:
                geometry = radar_geometry(
                    trial.world.uav_xyz(motion.end),
                    buoy.position_m(),
                    max_slant_range_m=env.mission.radar_max_slant_range_m,
                    min_horizontal_m=env.mission.radar_min_horizontal_m,
                )
                if geometry is None:
                    _mark_unobservable(
                        trial,
                        _observation_id(
                            step_index,
                            motion.uav_id,
                            MapLayerKind.BUOY_POSITION.value,
                            format_buoy_subject(buoy.buoy_id),
                            ObservationSource.RADAR.value,
                        ),
                        layer=MapLayerKind.BUOY_POSITION.value,
                        subject_id=format_buoy_subject(buoy.buoy_id),
                        source=ObservationSource.RADAR.value,
                        time_s=trial.world.time_s,
                        observer_id=motion.uav_id,
                    )
                    continue
                slant, azimuth = geometry
                _require_noise("radar range", env.mission.radar_range_noise_m)
                _require_noise("radar azimuth", env.mission.radar_azimuth_noise_rad)
                _remember(
                    trial,
                    observations,
                    _measurement(
                        step_index,
                        trial.world.time_s,
                        motion.uav_id,
                        motion.end,
                        ObservationSource.RADAR,
                        format_buoy_subject(buoy.buoy_id),
                        MapLayerKind.BUOY_POSITION,
                        _finite_value(
                            "radar",
                            (
                                slant + _draw(trial.obs_radar, env.mission.radar_range_noise_m),
                                wrap_angle(
                                    azimuth
                                    + _draw(trial.obs_radar, env.mission.radar_azimuth_noise_rad)
                                ),
                            ),
                        ),
                    ),
                    (slant, azimuth),
                )


def _asks(
    env: PhasedMissionEnv,
    trial: _Trial,
    motion: ResolvedMotion,
    action: UAVAction,
    links: list[LinkDiagnostic],
    *,
    sense_visible_obs: tuple[Observation, ...] = (),
    rx_aim_resolver: RxAimResolver | None = None,
) -> tuple[tuple[TransferAsk, ...], Callable[[TransferAsk], tuple[float | None, bool]]]:
    """Schedule asks and freeze the slot-open geometry without evaluating it.

    The link is evaluated later, and only for an ask that actually starts.
    The saved geometry is the channel at slot open, not the channel after the
    world has advanced to the end of the phase.
    """

    packets = {item.packet_id: item for item in trial.packets}
    asks: list[TransferAsk] = []
    saved: dict[int, _SavedLink] = {}
    local_sense_obs = tuple(
        item for item in sense_visible_obs if item.observer_id == motion.uav_id
    )

    def schedule(ask: TransferAsk, direction: str, remote_id: str) -> None:
        rx_aim_override: tuple[float, float, float] | None = None
        if (
            direction == "buoy_to_uav"
            and ask.kind == "collect"
            and rx_aim_resolver is not None
        ):
            rx_aim_override = rx_aim_resolver(
                motion.uav_id,
                remote_id,
                motion.end,
                trial.world.time_s,
                local_sense_obs,
            )
        saved[id(ask)] = _save_link(
            trial.world,
            motion,
            direction,
            remote_id,
            rx_aim_override=rx_aim_override,
        )
        asks.append(ask)

    pilot = action.pilot_buoy_id if type(action.pilot_buoy_id) is str else None
    if action.sense is SenseRequest.PILOT or pilot is not None:
        assert pilot is not None
        schedule(
            TransferAsk(
                kind="pilot",
                packet_id=None,
                buoy_id=pilot,
                size_bits=1,
                snr_db=None,
                in_range=True,
                direction="buoy_to_uav",
                transmitter_kind="buoy",
                transmitter_id=pilot,
                receiver_kind="uav",
                receiver_id=motion.uav_id,
                buoy_tx_seconds=env.mission.pilot_response_s,
                occupy_seconds=env.mission.pilot_request_s + env.mission.pilot_response_s,
            ),
            "buoy_to_uav",
            pilot,
        )
    if action.task_packet_id is not None:
        packet = packets[action.task_packet_id]
        seconds = transmission_seconds(packet.size_bits, env.mission.bit_rate_bps)
        schedule(
            TransferAsk(
                kind="collect",
                packet_id=packet.packet_id,
                buoy_id=packet.source_buoy_id,
                size_bits=packet.size_bits,
                snr_db=None,
                in_range=True,
                direction="buoy_to_uav",
                transmitter_kind="buoy",
                transmitter_id=packet.source_buoy_id,
                receiver_kind="uav",
                receiver_id=motion.uav_id,
                buoy_tx_seconds=seconds,
                occupy_seconds=seconds,
            ),
            "buoy_to_uav",
            packet.source_buoy_id,
        )
    for packet_id in action.upload_packet_ids:
        packet = packets[packet_id]
        seconds = transmission_seconds(packet.size_bits, env.mission.bit_rate_bps)
        schedule(
            TransferAsk(
                kind="upload",
                packet_id=packet.packet_id,
                buoy_id=None,
                size_bits=packet.size_bits,
                snr_db=None,
                in_range=True,
                direction="uav_to_shore",
                transmitter_kind="uav",
                transmitter_id=motion.uav_id,
                receiver_kind="shore",
                receiver_id=SHORE_BASE_ID,
                buoy_tx_seconds=0.0,
                occupy_seconds=seconds,
            ),
            "uav_to_shore",
            SHORE_BASE_ID,
        )

    def resolve(ask: TransferAsk) -> tuple[float | None, bool]:
        return _evaluate_saved(saved[id(ask)], links)

    return (tuple(asks), resolve)


@dataclass(frozen=True, slots=True)
class _SavedLink:
    """Geometry and residual captured when a slot opens."""

    direction: str
    remote_id: str
    tx_xyz: tuple[float, float, float]
    rx_xyz: tuple[float, float, float]
    tx_aim_xyz: tuple[float, float, float] | None
    rx_aim_xyz: tuple[float, float, float] | None
    residual_db: float
    time_s: float
    uav_id: str
    uav_cell: object
    link: LinkClassParameters
    min_distance_m: float
    max_distance_m: float
    transmitter: LinkEnd
    receiver: LinkEnd


def _save_link(
    world: PhysicalWorld,
    motion: ResolvedMotion,
    direction: str,
    remote_id: str,
    *,
    rx_aim_override: tuple[float, float, float] | None = None,
) -> _SavedLink:
    cell_index = world.cell_index(motion.end)
    if direction == "buoy_to_uav":
        buoy = next(item for item in world.buoys if item.buoy_id == remote_id)
        tx_xyz = buoy.position_m()
        rx_xyz = world.uav_xyz(motion.end)
        tx_aim = None
        if rx_aim_override is None:
            rx_aim = (buoy.anchor_x_m, buoy.anchor_y_m, buoy.antenna_height_m)
        else:
            if len(rx_aim_override) != 3 or not all(
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                for val in rx_aim_override
            ):
                raise PhysicalStateError(
                    f"rx_aim_override is not usable:{motion.uav_id}:{remote_id}"
                )
            rx_aim = (
                float(rx_aim_override[0]),
                float(rx_aim_override[1]),
                float(rx_aim_override[2]),
            )
        link = world.buoy_link
        transmitter = LinkEnd("buoy", buoy.buoy_id)
        receiver = LinkEnd("uav", motion.uav_id)
    else:
        tx_xyz = world.uav_xyz(motion.end)
        rx_xyz = world.shore_xyz()
        tx_aim = rx_xyz
        rx_aim = None
        link = world.shore_link
        transmitter = LinkEnd("uav", motion.uav_id)
        receiver = LinkEnd("shore", SHORE_BASE_ID)
    return _SavedLink(
        direction=direction,
        remote_id=remote_id,
        tx_xyz=tx_xyz,
        rx_xyz=rx_xyz,
        tx_aim_xyz=tx_aim,
        rx_aim_xyz=rx_aim,
        residual_db=world._residual(direction, remote_id, cell_index),
        time_s=world.time_s,
        uav_id=motion.uav_id,
        uav_cell=motion.end,
        link=link,
        min_distance_m=world.min_distance_m,
        max_distance_m=world.max_distance_m,
        transmitter=transmitter,
        receiver=receiver,
    )


def _evaluate_saved(
    saved: _SavedLink,
    links: list[LinkDiagnostic],
) -> tuple[float | None, bool]:
    distance = math.dist(saved.tx_xyz, saved.rx_xyz)
    if not math.isfinite(distance) or distance == 0.0:
        raise PhysicalStateError(
            f"link distance is not usable:{saved.direction}:{saved.remote_id}"
        )
    if distance < saved.min_distance_m or distance > saved.max_distance_m:
        return (None, False)
    diagnostic = propagation(
        direction=saved.direction,
        transmitter=saved.transmitter,
        receiver=saved.receiver,
        uav_id=saved.uav_id,
        uav_cell=saved.uav_cell,
        time_s=saved.time_s,
        tx_xyz=saved.tx_xyz,
        rx_xyz=saved.rx_xyz,
        tx_aim_xyz=saved.tx_aim_xyz,
        rx_aim_xyz=saved.rx_aim_xyz,
        residual_db=saved.residual_db,
        link=saved.link,
        min_distance_m=saved.min_distance_m,
        max_distance_m=saved.max_distance_m,
    )
    links.append(diagnostic)
    return (diagnostic.snr_db, True)


def _pilot_observation(
    env: PhasedMissionEnv,
    trial: _Trial,
    uav_id: str,
    motion: ResolvedMotion,
    outcome: TransferOutcome,
    observations: list[Observation],
    step_index: int,
    sample_s: float,
) -> None:
    assert outcome.snr_db is not None and outcome.buoy_id is not None
    _require_noise("pilot", env.mission.pilot_noise_db)
    noisy = _finite_value(
        "pilot",
        (outcome.snr_db + _draw(trial.obs_pilot, env.mission.pilot_noise_db),),
    )[0]
    endpoint = LinkEndpoint(outcome.buoy_id, uav_id)
    _remember(
        trial,
        observations,
        Observation(
            observation_id=_observation_id(
                step_index, uav_id, MapLayerKind.LINK.value, format_link_subject(endpoint),
                ObservationSource.COMM_PILOT.value,
            ),
            step=step_index,
            time_s=sample_s,
            source=ObservationSource.COMM_PILOT,
            observer_id=uav_id,
            subject_id=format_link_subject(endpoint),
            layer=MapLayerKind.LINK,
            value=(noisy,),
            observer_cell=motion.end,
            link_direction="buoy_to_uav",
            transmitter_kind="buoy",
            transmitter_id=outcome.buoy_id,
            receiver_kind="uav",
            receiver_id=uav_id,
            received_time_s=outcome.end_s,
        ),
        (outcome.snr_db,),
    )


def _mark_unobservable(
    trial: _Trial,
    observation_id: str,
    *,
    layer: str,
    subject_id: str,
    source: str,
    time_s: float | None,
    observer_id: str,
) -> None:
    """Record an attempted measurement that this transition did not emit."""

    assert trial.sample_contexts is not None
    trial.sample_contexts.append(
        SampleContext(
            observation_id,
            (),
            False,
            "missing",
            layer,
            subject_id,
            source,
            time_s,
            observer_id,
        )
    )


def _remember(
    trial: _Trial,
    observations: list[Observation],
    observation: Observation,
    ideal: tuple[float, ...],
) -> None:
    """Keep the noise-free value from the instant this observation was drawn."""

    observations.append(observation)
    assert trial.sample_contexts is not None
    trial.sample_contexts.append(
        SampleContext(
            observation.observation_id,
            ideal,
            True,
            "received",
            observation.layer.value,
            observation.subject_id,
            observation.source.value,
            observation.time_s,
            observation.observer_id,
        )
    )


def require_finite_outcome(outcome: _Outcome, cumulative: tuple[PropulsionSample, ...]) -> None:
    """Reject a non-finite delivery before either caller commits a snapshot."""

    _require_samples_finite("cumulative energy", cumulative)
    for label, pairs in (
        ("sensor energy", outcome.sensor_j),
        ("comm device energy", outcome.comm_j),
        ("rf energy", outcome.rf_j),
    ):
        for uav_id, joule in pairs:
            _require_finite(f"{label}:{uav_id}", joule)
    if not math.isfinite(outcome.reward):
        raise PhysicalStateError("delivery reward is not finite")


def _measurement(
    step_index: int,
    time_s: float,
    observer_id: str,
    cell: object,
    source: ObservationSource,
    subject_id: str,
    layer: MapLayerKind,
    value: tuple[float, ...],
) -> Observation:
    return Observation(
        observation_id=_observation_id(step_index, observer_id, layer.value, subject_id, source.value),
        step=step_index,
        time_s=time_s,
        source=source,
        observer_id=observer_id,
        subject_id=subject_id,
        layer=layer,
        value=value,
        observer_cell=cell,  # type: ignore[arg-type]
    )


def _event(uav_id: str, outcome: TransferOutcome) -> CommEvent:
    return CommEvent(
        uav_id=uav_id,
        kind=outcome.kind,
        result=outcome.result,
        packet_id=outcome.packet_id,
        buoy_id=outcome.buoy_id,
        start_s=outcome.start_s,
        end_s=outcome.end_s,
        duration_s=outcome.duration_s,
        energy_j=outcome.energy_j,
        snr_db=outcome.snr_db,
        direction=outcome.direction,
        transmitter_kind=outcome.transmitter_kind,
        transmitter_id=outcome.transmitter_id,
        receiver_kind=outcome.receiver_kind,
        receiver_id=outcome.receiver_id,
    )


def next_vehicle_states(
    uavs: tuple[UAVState, ...],
    action: JointAction,
    failed_phase: dict[str, str],
    packets: tuple[DataPacket, ...],
) -> tuple[tuple[UAVState, ...], tuple[GridCoord, ...]]:
    """Return the vehicles after one committed step and the cells they entered.

    A failure during the move leaves the vehicle in its start cell. A later
    failure keeps the destination. Only a cell that actually changed is an
    arrival. The delivery reward is not involved.
    """

    moves = {item.uav_id: item.move for item in action.actions}
    starts = {uav.uav_id: uav.cell for uav in uavs}
    updated: list[UAVState] = []
    arrived: list[GridCoord] = []
    for uav in uavs:
        cache = _cache_ids(uav.uav_id, packets)
        if uav.mode != UAVMode.ON_MISSION:
            updated.append(replace(uav, cache=cache))
            continue
        phase = failed_phase.get(uav.uav_id)
        if phase == "move":
            cell = uav.cell
            mode = UAVMode.FAILED
        else:
            cell = _destination(starts[uav.uav_id], moves[uav.uav_id])
            mode = UAVMode.FAILED if phase is not None else UAVMode.ON_MISSION
        if cell != uav.cell:
            arrived.append(cell)
        updated.append(replace(uav, cell=cell, cache=cache, mode=mode))
    return tuple(updated), tuple(arrived)


def apply_arrival_counts(
    visits: tuple[VisitCount, ...] | None,
    arrived: tuple[GridCoord, ...],
) -> tuple[VisitCount, ...] | None:
    """Add arrivals when the history is known. ``None`` stays unknown."""

    if visits is None:
        return None
    counts = {item.cell: item.count for item in visits}
    for cell in arrived:
        counts[cell] = counts.get(cell, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (item[0].row, item[0].col))
    return tuple(VisitCount(cell, count) for cell, count in ordered)


def _settle(
    packets: tuple[DataPacket, ...],
    events: tuple[CommEvent, ...],
    failed: dict[str, str],
    step_index: int,
) -> tuple[tuple[DataPacket, ...], float, int]:
    by_id = {item.packet_id: item for item in packets}
    reward = 0.0
    bits = 0
    for event in events:
        if event.result != RESULT_SUCCESS or event.packet_id is None:
            continue
        packet = by_id[event.packet_id]
        if event.kind == "collect" and packet.location is PacketLocation.AT_BUOY:
            by_id[event.packet_id] = replace(
                packet, location=PacketLocation.IN_UAV_CACHE, holder_id=event.uav_id
            )
        elif event.kind == "upload" and (
            packet.location is PacketLocation.IN_UAV_CACHE and packet.holder_id == event.uav_id
        ):
            by_id[event.packet_id] = replace(
                packet, location=PacketLocation.AT_SHORE_BASE, holder_id=SHORE_BASE_ID
            )
            if step_index <= packet.deadline_step:
                reward += packet.size_bits * packet.importance
                bits += packet.size_bits
    for uav_id in failed:
        for packet_id, packet in list(by_id.items()):
            if packet.location is PacketLocation.IN_UAV_CACHE and packet.holder_id == uav_id:
                by_id[packet_id] = replace(packet, location=PacketLocation.LOST)
    for packet_id, packet in list(by_id.items()):
        if packet.location in (
            PacketLocation.AT_SHORE_BASE,
            PacketLocation.LOST,
            PacketLocation.EXPIRED,
        ):
            continue
        if packet.deadline_step <= step_index:
            by_id[packet_id] = replace(packet, location=PacketLocation.EXPIRED)
    return tuple(by_id[item.packet_id] for item in packets), reward, bits


def _active_motions(env: PhasedMissionEnv, action: JointAction) -> tuple[ResolvedMotion, ...]:
    starts = {uav.uav_id: uav.cell for uav in env._uavs}
    moves = {item.uav_id: item.move for item in action.actions if isinstance(item.move, Move)}
    speed = env.physical.ground_speed_mps
    resolved: list[ResolvedMotion] = []
    for uav_id in env._active_ids():
        start = starts[uav_id]
        end = _destination(start, moves[uav_id])
        resolved.append(
            ResolvedMotion(
                uav_id=uav_id,
                start=start,
                end=end,
                ground_east_mps=(end.col - start.col) * speed,
                ground_north_mps=(start.row - end.row) * speed,
            )
        )
    return tuple(resolved)


def _initial_packets(scenario: MissionScenario) -> tuple[DataPacket, ...]:
    return tuple(
        DataPacket(
            packet_id=spec.packet_id,
            source_buoy_id=spec.buoy_id,
            size_bits=spec.size_bits,
            importance=spec.importance,
            created_step=0,
            deadline_step=spec.deadline_step,
            location=spec.location,
            holder_id=spec.holder_id,
        )
        for spec in scenario.packets
    )


def _cache_ids(uav_id: str, packets: tuple[DataPacket, ...]) -> tuple[str, ...]:
    return tuple(
        item.packet_id
        for item in packets
        if item.location is PacketLocation.IN_UAV_CACHE and item.holder_id == uav_id
    )


def _named_zeros(uav_ids: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    return tuple((uav_id, 0.0) for uav_id in uav_ids)


def _require_noise(name: str, sigma: float) -> None:
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise PhysicalStateError(f"{name} noise is not finite")
    scale = float(sigma)
    if not math.isfinite(scale) or scale < 0.0 or not math.isfinite(scale * scale):
        raise PhysicalStateError(f"{name} noise variance is not finite")


def _finite_value(name: str, value: tuple[float, ...]) -> tuple[float, ...]:
    if any(not math.isfinite(item) for item in value):
        raise PhysicalStateError(f"{name} measurement is not finite")
    return value


def _draw(generator: object, sigma: float) -> float:
    if sigma == 0.0:
        return 0.0
    return float(generator.normal(0.0, sigma))  # type: ignore[attr-defined]


def _observation_id(step_index: int, observer: str, layer: str, subject: str, source: str) -> str:
    return f"obs:{step_index}:{observer}:{layer}:{subject}:{source}"
