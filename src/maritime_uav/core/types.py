"""Core data structures for centralized event-driven active mapping and delivery.

Strict information boundaries are enforced by type:
- Hidden physical truth (wind, buoy offsets, link residuals, unreleased work
  orders, RNG state) lives strictly inside the simulator.
- ``ShoreDecisionView`` contains only shore-visible state at decision time:
  the probabilistic map posterior, released work orders, public demand cues,
  arrived measurement summaries, vehicle telemetry, and acknowledged commands.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

SHORE_BASE_ID = "shore_base"


class UAVMode(Enum):
    """Operating mode of one vehicle under normal mission execution."""

    IDLE = "idle"
    EN_ROUTE = "en_route"
    SENSING = "sensing"
    COMMUNICATING = "communicating"
    RETURNING = "returning"
    LANDED = "landed"


class PacketLocation(Enum):
    """Location of one payload packet in the delivery ledger."""

    AT_BUOY = "at_buoy"
    IN_UAV_CACHE = "in_uav_cache"
    AT_SHORE_BASE = "at_shore_base"
    EXPIRED = "expired"


class ObservationSource(Enum):
    """Origin of a map posterior estimate or measurement."""

    RADAR = "radar"
    COMM_PILOT = "comm_pilot"
    PRIOR = "prior"


class ObservationStatus(Enum):
    """Three-state observation distinction visible to the shore scheduler.

    - ``VALID_READING``: valid numeric measurement arrived on time.
    - ``CONFIRMED_NO_PILOT``: a sensing/pilot attempt completed and its summary
      arrived, confirming no valid pilot reading was received (never faked as 0 dB).
    - ``UNAVAILABLE_OR_UNCONFIRMED``: summary has not arrived yet or was not attempted.
    """

    VALID_READING = "valid_reading"
    CONFIRMED_NO_PILOT = "confirmed_no_pilot"
    UNAVAILABLE_OR_UNCONFIRMED = "unavailable_or_unconfirmed"


class MapLayerKind(Enum):
    """Probabilistic map layers."""

    WIND = "wind"
    BUOY_POSITION = "buoy_position"
    LINK = "link"


class EventKind(Enum):
    """Deterministic event types processed by the event-driven mission clock."""

    ORDER_RELEASE = "order_release"
    SUMMARY_ARRIVAL = "summary_arrival"
    COMMAND_ARRIVAL = "command_arrival"
    LEG_COMPLETE = "leg_complete"
    COMM_COMPLETE = "comm_complete"
    MISSION_END = "mission_end"


# Deterministic priority when multiple events share the exact same timestamp.
# State completions and inbound messages apply BEFORE releasing new orders
# and BEFORE invoking a decision at that exact timestamp.
EVENT_PRIORITY: dict[EventKind, int] = {
    EventKind.LEG_COMPLETE: 10,
    EventKind.COMM_COMPLETE: 20,
    EventKind.SUMMARY_ARRIVAL: 30,
    EventKind.COMMAND_ARRIVAL: 40,
    EventKind.ORDER_RELEASE: 50,
    EventKind.MISSION_END: 90,
}


@dataclass(frozen=True, slots=True)
class GridCoord:
    """Storage-grid cell address. ``row`` increases south and ``col`` increases east."""

    row: int
    col: int


@dataclass(frozen=True, slots=True)
class Point2D:
    """Continuous planar coordinate ``(x east, y north)`` in metres."""

    x_m: float
    y_m: float


def format_cell_subject(cell: GridCoord) -> str:
    return f"cell:{cell.row}:{cell.col}"


def format_buoy_subject(buoy_id: str) -> str:
    return f"buoy:{buoy_id}"


@dataclass(frozen=True, slots=True)
class LinkEndpoint:
    """Named communication pair (buoy to UAV cell or UAV to shore)."""

    buoy_id: str
    peer_id: str


def format_link_subject(endpoint: LinkEndpoint) -> str:
    return f"link:{endpoint.buoy_id}:{endpoint.peer_id}"


@dataclass(frozen=True, slots=True)
class DataPacket:
    """One payload packet with fixed weight, size, release time, and absolute deadline."""

    packet_id: str
    round_index: int
    source_buoy_id: str
    size_bits: int
    importance: float
    release_time_s: float
    deadline_time_s: float
    location: PacketLocation
    holder_id: str
    collected_time_s: float | None = None
    delivered_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class DemandCue:
    """Publicly disclosed demand cue (never leaks unreleased hidden orders)."""

    cue_id: str
    round_index: int
    buoy_id: str
    candidate_service_points: tuple[Point2D, ...]
    expected_release_time_s: float
    expected_deadline_time_s: float
    priority_hint: float


@dataclass(frozen=True, slots=True)
class UAVTelemetry:
    """Shore-visible telemetry for one UAV."""

    uav_id: str
    position: Point2D
    battery_j: float
    cache_packet_ids: tuple[str, ...]
    mode: UAVMode
    busy_until_s: float
    locked_target: Point2D | None
    locked_action_kind: str
    committed_fallback: Point2D


@dataclass(frozen=True, slots=True)
class LayerEstimate:
    """Posterior estimate for one map record (explicit mean and row-major covariance)."""

    mean: tuple[float, ...]
    covariance: tuple[float, ...]
    observed_at_step: int | None
    source: ObservationSource
    observed_at_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class BuoyBelief:
    """EKF posterior of one buoy's latent displacement around its known anchor."""

    buoy_id: str
    anchor: GridCoord
    position: LayerEstimate


@dataclass(frozen=True, slots=True)
class WindCellBelief:
    """GP-Kalman wind posterior at one map grid cell."""

    cell: GridCoord
    estimate: LayerEstimate


@dataclass(frozen=True, slots=True)
class LinkBelief:
    """Residual posterior in dB at one grid cell for one remote object."""

    endpoint: LinkEndpoint
    estimate: LayerEstimate
    direction: str = "buoy_to_uav"
    cell: GridCoord | None = None


@dataclass(frozen=True, slots=True)
class LinkFieldBelief:
    """Joint GP-Kalman link residual posterior (in dB) over storage cells."""

    direction: str
    remote_id: str
    cells: tuple[GridCoord, ...]
    mean_db: tuple[float, ...]
    covariance: tuple[float, ...]
    observed_at_step: tuple[int | None, ...]
    observed_at_time_s: tuple[float | None, ...]
    source: tuple[ObservationSource, ...]


@dataclass(frozen=True, slots=True)
class Observation:
    """One timestamped physical measurement event."""

    observation_id: str
    step: int
    time_s: float | None
    source: ObservationSource
    observer_id: str
    subject_id: str
    layer: MapLayerKind
    value: tuple[float, ...]
    observer_cell: GridCoord | None = None
    observer_xy: Point2D | None = None
    link_direction: str | None = None
    transmitter_kind: str | None = None
    transmitter_id: str | None = None
    receiver_kind: str | None = None
    receiver_id: str | None = None
    received_time_s: float | None = None
    status: ObservationStatus = ObservationStatus.VALID_READING


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    """Batch of measurements arriving at the shore map."""

    observations: tuple[Observation, ...]

    def observation_ids(self) -> tuple[str, ...]:
        return tuple(item.observation_id for item in self.observations)


@dataclass(frozen=True, slots=True)
class BeliefState:
    """Shore probabilistic map posterior (wind, buoy offsets, link residuals)."""

    information_class: ClassVar[str] = "map_posterior"
    step: int
    wind: tuple[WindCellBelief, ...]
    buoys: tuple[BuoyBelief, ...]
    links: tuple[LinkBelief, ...]
    seen_observation_ids: tuple[str, ...]
    time_s: float | None = None
    wind_covariance_east: tuple[float, ...] = ()
    wind_covariance_north: tuple[float, ...] = ()
    link_fields: tuple[LinkFieldBelief, ...] = ()
    observation_fingerprints: tuple[str, ...] = ()
    fusion_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MeasurementSummaryRecord:
    """Explicit three-state measurement summary message sent from a UAV to shore."""

    message_id: str
    observer_id: str
    target_buoy_id: str
    service_point: Point2D
    status: ObservationStatus
    sample_time_s: float
    generated_time_s: float
    shore_arrival_time_s: float
    observations: tuple[Observation, ...]
    potential_user_uav_id: str | None = None
    latest_useful_time_s: float | None = None
    is_dedicated_probe: bool = False


@dataclass(frozen=True, slots=True)
class UAVLegAssignment:
    """One vehicle's continuous-waypoint assignment inside a joint candidate."""

    uav_id: str
    action_kind: str  # "hold", "service_collect", "direct_with_probe", "dedicated_probe", "upload_shore"
    target_point: Point2D
    target_buoy_id: str | None = None
    packet_id: str | None = None
    probe_buoy_id: str | None = None
    potential_user_uav_id: str | None = None
    latest_useful_time_s: float | None = None
    estimated_travel_s: float = 0.0
    extra_travel_s: float = 0.0


@dataclass(frozen=True, slots=True)
class JointCandidate:
    """One legal joint dispatch plan evaluated directly by the centralized policy."""

    candidate_id: str
    label: str
    category: str  # "direct_probe", "dedicated_probe", "service", "upload", "hold"
    assignments: tuple[UAVLegAssignment, ...]
    estimated_expected_delivery: float
    extra_travel_s: float
    min_deadline_margin_s: float
    uncertainty_reduction: float
    coarse_score: float
    probe_message_key: str | None = None
    is_feasible: bool = True


@dataclass(frozen=True, slots=True)
class CandidateScreeningStats:
    """Diagnostics for candidate generation and Top-K screening."""

    raw_count: int
    dedup_count: int
    feasible_count: int
    kept_count: int
    screening_time_ms: float


@dataclass(frozen=True, slots=True)
class CommandRecord:
    """Audit record of a shore command dispatch and onboard execution."""

    decision_index: int
    candidate_id: str
    decision_time_s: float
    sent_time_s: float
    arrival_times_s: tuple[tuple[str, float], ...]
    lock_times_s: tuple[tuple[str, float], ...]
    applied_on_time: tuple[tuple[str, bool], ...]
    executed_sources: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ShoreDecisionView:
    """Complete shore-visible input at decision index ``decision_index``.

    Strictly excludes hidden wind, true buoy positions, true link residuals,
    unreleased future work orders, and simulator RNG state.
    """

    information_class: ClassVar[str] = "shore_decision_visible"
    decision_index: int
    time_s: float
    trigger_event: EventKind
    belief: BeliefState
    uavs: tuple[UAVTelemetry, ...]
    released_packets: tuple[DataPacket, ...]
    demand_cues: tuple[DemandCue, ...]
    arrived_summaries: tuple[MeasurementSummaryRecord, ...]
    pending_summary_count: int
    last_command: CommandRecord | None
    horizon_end_s: float


@dataclass(frozen=True, slots=True)
class DeliveryLedgerEntry:
    """Audit entry for one packet in the episode reward ledger."""

    packet_id: str
    round_index: int
    size_bits: int
    importance: float
    release_time_s: float
    deadline_time_s: float
    first_delivered_time_s: float | None
    on_time: bool
    reward_credited: float
    delivery_attempt_count: int


@dataclass(frozen=True, slots=True)
class EventTransition:
    """Result of committing one centralized decision until the next decision event."""

    view: ShoreDecisionView
    reward: float
    delivered_bits: int
    terminated: bool
    truncated: bool
    command_record: CommandRecord
    new_arrived_summaries: tuple[MeasurementSummaryRecord, ...]
    dt_s: float
