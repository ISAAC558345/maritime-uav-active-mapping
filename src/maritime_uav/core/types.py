"""Core data structures.

Five information classes are kept in different containers:

1. ``WorldState`` is ground truth and stays inside the live simulator.
2. ``DecisionView`` is what a planner or proposal policy may read. It combines
   the shared map posterior, reported task and resource state, and the risk
   budget.
3. ``BeliefState`` is the probabilistic map posterior.
4. ``GraphFeatures`` are neural encoder features and do not replace covariance.
5. ``SimulatedState`` is a hypothesized state inside one search branch.

True buoy motion, true wind, and true links are fields of ``WorldState`` and of
sampled ``SimulatedState`` objects only. They are not fields of ``DecisionView``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

# Confirmed labels mirrored by configs/base.yaml. A future config loader must
# keep these equal to the corresponding YAML values.
SHORE_BASE_ID = "shore_base"
CONFIRMED_MISSION_RISK_LIMIT = 0.01
PHASE_ORDER: tuple[str, ...] = ("move", "sense", "communicate")


class Move(Enum):
    """One grid step. Row 0 is the north edge and column 0 is the west edge."""

    STAY = "stay"
    NORTH = "north"
    SOUTH = "south"
    WEST = "west"
    EAST = "east"


MOVE_DELTAS: dict[Move, tuple[int, int]] = {
    Move.STAY: (0, 0),
    Move.NORTH: (-1, 0),
    Move.SOUTH: (1, 0),
    Move.WEST: (0, -1),
    Move.EAST: (0, 1),
}


class UAVMode(Enum):
    ON_MISSION = "on_mission"
    RETURNING = "returning"
    LANDED = "landed"
    FAILED = "failed"


class PacketLocation(Enum):
    AT_BUOY = "at_buoy"
    IN_UAV_CACHE = "in_uav_cache"
    AT_SHORE_BASE = "at_shore_base"
    EXPIRED = "expired"
    LOST = "lost"


class ObservationSource(Enum):
    RADAR = "radar"
    AIRBORNE_SENSOR = "airborne_sensor"
    COMM_PILOT = "comm_pilot"
    COMM_FEEDBACK = "comm_feedback"
    PRIOR = "prior"
    PREDICTION = "prediction"


class MapLayerKind(Enum):
    WIND = "wind"
    BUOY_POSITION = "buoy_position"
    LINK = "link"


class SenseRequest(Enum):
    NONE = "none"
    RADAR = "radar"
    WIND = "wind"
    PILOT = "pilot"


class FailureKind(Enum):
    MISSION_RISK = "mission_risk"
    SURVIVOR_CONDITIONAL_RISK = "survivor_conditional_risk"
    BATTERY = "battery"
    DEADLINE = "deadline"
    RETURN_HOME = "return_home"
    INVALID_ACTION = "invalid_action"
    FLIGHT_FAILURE = "flight_failure"


class BudgetStatus(Enum):
    OPEN = "open"
    EXHAUSTED = "exhausted"
    NOT_CONFIGURED = "not_configured"
    NOT_ASSESSED = "not_assessed"


@dataclass(frozen=True, slots=True)
class GridCoord:
    """A cell address. ``row`` increases south and ``col`` increases east."""

    row: int
    col: int


def is_legal_move(origin: GridCoord, destination: GridCoord) -> bool:
    """Return whether one step stays put or enters a side-adjacent cell.

    The Manhattan distance is 0 or 1. A step that changes row and column
    together is outside the action set.
    """

    return abs(origin.row - destination.row) + abs(origin.col - destination.col) <= 1


def is_legal_route(cells: Sequence[GridCoord]) -> bool:
    """Return whether every consecutive pair is a legal grid step."""

    return all(is_legal_move(left, right) for left, right in zip(cells, cells[1:]))


def format_cell_subject(cell: GridCoord) -> str:
    """Subject id for a wind-field cell. This is not an observation id."""

    return f"cell:{cell.row}:{cell.col}"


def format_buoy_subject(buoy_id: str) -> str:
    """Subject id for one identified buoy. This is not an observation id."""

    return f"buoy:{buoy_id}"


@dataclass(frozen=True, slots=True)
class DataPacket:
    """One payload item.

    ``importance`` is the delivery weight. Waiting may change scheduling
    urgency elsewhere, but no operation may increase this weight. Delivery
    credit exists only when ``location`` becomes ``AT_SHORE_BASE`` at a step
    no later than ``deadline_step``.
    """

    packet_id: str
    source_buoy_id: str
    size_bits: int
    importance: float
    created_step: int
    deadline_step: int
    location: PacketLocation
    holder_id: str


@dataclass(frozen=True, slots=True)
class TaskRoute:
    """A candidate future task route.

    Routes are inputs to information-demand prediction. Visiting a cell on a
    route does not by itself add a reward. ``start_step`` is the decision
    step at ``cells[0]``; later cells follow one step apart. ``collect_index``
    and ``upload_index`` name the route positions of those service events.
    A newly collected packet is uploaded on a later step. Several routes may
    share one ``task_id``.
    """

    route_id: str
    cells: tuple[GridCoord, ...]
    task_id: str = ""
    packet_id: str | None = None
    uav_id: str | None = None
    start_step: int = 0
    collect_cell: GridCoord | None = None
    upload_cell: GridCoord | None = None
    buoy_id: str | None = None
    collect_index: int | None = None
    upload_index: int | None = None


@dataclass(frozen=True, slots=True)
class UAVState:
    """Reported vehicle state: position, battery, cache, and operating mode.

    ``cache`` stores packet ids. The packet records live in the task inventory.
    A cache id is consistent only when that packet's location is
    ``IN_UAV_CACHE`` and its holder is this vehicle.
    """

    uav_id: str
    cell: GridCoord
    battery: float
    cache: tuple[str, ...]
    mode: UAVMode


@dataclass(frozen=True, slots=True)
class BuoyState:
    """Ground-truth buoy identity, known anchor, and hidden motion.

    Offsets are meters east and north of the anchor. ``true_cell`` is the
    simulator's cell for that offset. This scaffold does not convert between
    them, because the cell size is not yet configured.
    """

    buoy_id: str
    anchor: GridCoord
    true_offset_east_m: float
    true_offset_north_m: float
    true_cell: GridCoord


@dataclass(frozen=True, slots=True)
class LayerEstimate:
    """Posterior record for one map item.

    ``covariance`` is stored row-major and is the uncertainty record. An
    encoder embedding must not replace it. ``observed_at_step``,
    ``observed_at_time_s``, and ``source`` refer to the last direct
    observation of this record. Correlation may shrink a neighbour's
    covariance without changing those three fields. Aging changes the estimate
    and the posterior clock without erasing that observation identity, and
    without marking every layer of a cell as known.
    """

    mean: tuple[float, ...]
    covariance: tuple[float, ...]
    observed_at_step: int | None
    source: ObservationSource
    observed_at_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class BuoyBelief:
    """EKF posterior of one buoy's latent displacement. The anchor is known.

    ``position.mean`` is the OU latent in metres. It is not a map coordinate.
    The reported position is the anchor plus the radial compression of that
    latent. A zero radius keeps the buoy on the anchor.
    """

    buoy_id: str
    anchor: GridCoord
    position: LayerEstimate


@dataclass(frozen=True, slots=True)
class WindCellTruth:
    """Hidden wind vector at one cell, in meters per second."""

    cell: GridCoord
    east_m_per_s: float
    north_m_per_s: float


@dataclass(frozen=True, slots=True)
class WindCellBelief:
    """Spatiotemporal GP-Kalman posterior for wind at one cell."""

    cell: GridCoord
    estimate: LayerEstimate


@dataclass(frozen=True, slots=True)
class LinkEndpoint:
    """A designated communication pair. The peer is a UAV or the shore base."""

    buoy_id: str
    peer_id: str


def format_link_subject(endpoint: LinkEndpoint) -> str:
    """Subject id for one buoy-to-peer link. This is not an observation id."""

    return f"link:{endpoint.buoy_id}:{endpoint.peer_id}"


@dataclass(frozen=True, slots=True)
class LinkTruth:
    """Hidden quality of one designated link. The unit is not yet defined."""

    endpoint: LinkEndpoint
    quality: float


@dataclass(frozen=True, slots=True)
class LinkBelief:
    """Residual posterior in dB for one direction, remote object, and UAV cell.

    ``estimate.mean`` is the residual, not an SNR. An SNR is the geometric
    baseline plus this residual. ``endpoint.peer_id`` is ``cell:{row}:{col}``.
    An observation still names the buoy and the observing vehicle in its own
    subject id.
    """

    endpoint: LinkEndpoint
    estimate: LayerEstimate
    direction: str = "buoy_to_uav"
    cell: GridCoord | None = None


@dataclass(frozen=True, slots=True)
class LinkFieldBelief:
    """Joint residual posterior in dB for one direction and one remote object.

    ``mean_db`` is the residual, not an SNR. ``cells`` and the covariance use
    the scenario's row-major cell order. Only a cell that is directly measured
    changes its observation time.
    """

    direction: str
    remote_id: str
    cells: tuple[GridCoord, ...]
    mean_db: tuple[float, ...]
    covariance: tuple[float, ...]
    observed_at_step: tuple[int | None, ...]
    observed_at_time_s: tuple[float | None, ...]
    source: tuple[ObservationSource, ...]


@dataclass(frozen=True, slots=True)
class VisitCount:
    """Arrivals into one cell, used with candidate routes to forecast demand.

    A stay, a rejected action, and a move that does not change the cell are
    not arrivals. This count is not a reward.
    """

    cell: GridCoord
    count: int


@dataclass(frozen=True, slots=True)
class Observation:
    """One measurement event.

    ``observation_id`` identifies the event. Sharing the same event reuses the
    id; a later measurement of the same subject gets a new id. ``subject_id``
    identifies the map item and uses ``format_cell_subject``,
    ``format_buoy_subject``, or ``format_link_subject``.     ``step`` is the
    decision index of the action that produced the measurement. ``time_s`` is
    the physical sampling time when a clock exists. ``received_time_s`` is the
    later reception-complete time of a pilot; the map uses ``time_s``, not
    that completion time. ``observer_cell`` is the known cell of the observer.
    Link measurements also name the direction and both endpoints. A shore
    endpoint uses those fields and does not invent a buoy id.
    ``LinkEndpoint`` remains the buoy-to-peer subject used by
    ``format_link_subject``.
    """

    observation_id: str
    step: int
    time_s: float | None
    source: ObservationSource
    observer_id: str
    subject_id: str
    layer: MapLayerKind
    value: tuple[float, ...]
    observer_cell: GridCoord | None = None
    link_direction: str | None = None
    transmitter_kind: str | None = None
    transmitter_id: str | None = None
    receiver_kind: str | None = None
    receiver_id: str | None = None
    received_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    """Observations collected for one decision step, possibly from both UAVs."""

    observations: tuple[Observation, ...]

    def observation_ids(self) -> tuple[str, ...]:
        return tuple(item.observation_id for item in self.observations)


@dataclass(frozen=True, slots=True)
class FailureInfo:
    kind: FailureKind
    step: int
    subject_id: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class UAVAction:
    """One vehicle's intent for a phased step: move, then sense, then communicate."""

    uav_id: str
    move: Move
    task_packet_id: str | None
    sense: SenseRequest
    pilot_buoy_id: str | None
    upload_packet_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class JointAction:
    """Joint action for the shared scheduler. Version 1 has two vehicle actions."""

    actions: tuple[UAVAction, ...]


@dataclass(frozen=True, slots=True)
class BeliefState:
    """Shared probabilistic map: wind, identified buoys, and designated links.

    This object contains no true buoy offset, true wind, or true link quality.
    ``time_s`` is the posterior clock. Each record's ``observed_at_time_s`` is
    the last direct measurement of that record and may be earlier.
    ``wind_covariance_east`` and ``wind_covariance_north`` are the row-major
    joint covariances. Per-cell records store the matching marginal.
    ``fusion_notes`` names observations that were skipped because their
    geometry could not be linearised. A buoy mean is a latent displacement.
    A link mean is a residual in dB.
    """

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
class TaskResourceState:
    """Scheduler-visible vehicles, known packets, candidate routes, and visits.

    Known packets can be a subset of the packets that exist in the simulator.
    How an uncollected packet becomes known is an open configuration item.
    ``visit_counts is None`` when arrival history was not supplied. An empty
    tuple means that history is known and no cell has a recorded arrival.
    """

    information_class: ClassVar[str] = "decision_visible"
    step: int
    uavs: tuple[UAVState, ...]
    packets: tuple[DataPacket, ...]
    routes: tuple[TaskRoute, ...]
    visit_counts: tuple[VisitCount, ...] | None = None


@dataclass(frozen=True, slots=True)
class RiskBudget:
    """Mission-risk and survivor-conditional-risk budgets at one decision step.

    The mission limit is the confirmed value 0.01. ``NOT_ASSESSED`` means that
    limit is only retained: no failure probability has been computed, and the
    record is not a safety clearance. The survivor threshold is ``None`` until
    configured, and its status is then ``NOT_CONFIGURED``.
    """

    information_class: ClassVar[str] = "decision_visible"
    step: int
    mission_risk_limit: float
    remaining_mission_risk: float
    mission_status: BudgetStatus
    survivor_conditional_risk_limit: float | None
    survivor_conditional_risk: float | None
    survivor_status: BudgetStatus


@dataclass(frozen=True, slots=True)
class DecisionView:
    """The live-system input visible to planning, proposals, and demand.

    A view is time-aligned when ``belief.step``, ``resources.step``, and
    ``risk.step`` are equal. It is not a sample of the hidden world.
    ``time_s`` is seconds since reset in physical mode and ``None`` in the
    grid-motion mode.
    """

    information_class: ClassVar[str] = "decision_visible"
    belief: BeliefState
    resources: TaskResourceState
    risk: RiskBudget
    time_s: float | None = None


@dataclass(frozen=True, slots=True)
class WorldState:
    """Ground truth held by the live simulator.

    The environment random generator is not stored here. Search code receives
    neither this object nor that generator.
    """

    information_class: ClassVar[str] = "ground_truth"
    step: int
    uavs: tuple[UAVState, ...]
    buoys: tuple[BuoyState, ...]
    wind: tuple[WindCellTruth, ...]
    links: tuple[LinkTruth, ...]
    packets: tuple[DataPacket, ...]
    routes: tuple[TaskRoute, ...]
    visit_counts: tuple[VisitCount, ...]
    terminated: bool
    failure: FailureInfo | None


@dataclass(frozen=True, slots=True)
class SimulatedState:
    """One hypothesized world inside a named search branch.

    Branches are values, not aliases of ``WorldState``. Updating a branch
    produces a new ``SimulatedState`` and does not change the live vehicle
    positions, batteries, caches, or the simulator's random generator.
    ``visit_counts is None`` means the arrival history was not supplied.
    An empty tuple means the history is known and every count is zero.
    ``buoy_latents`` is the OU state. ``buoys`` stores the compressed offset.
    ``buoy_energy_j`` is this branch's own ledger. A mid-episode balance is a
    hypothesis until a public source is confirmed; it is not copied from the
    live environment.
    """

    information_class: ClassVar[str] = "search_simulation"
    branch_id: str
    step: int
    uavs: tuple[UAVState, ...]
    buoys: tuple[BuoyState, ...]
    wind: tuple[WindCellTruth, ...]
    links: tuple[LinkTruth, ...]
    packets: tuple[DataPacket, ...]
    routes: tuple[TaskRoute, ...]
    visit_counts: tuple[VisitCount, ...] | None
    terminated: bool
    failure: FailureInfo | None
    time_s: float = 0.0
    buoy_latents: tuple[tuple[str, float, float], ...] = ()
    residual_fields: tuple[tuple[str, str, tuple[float, ...]], ...] = ()
    cumulative_energy: tuple[tuple[str, float, float, float], ...] = ()
    buoy_energy_j: tuple[tuple[str, float], ...] = ()
    buoy_energy_hypothesis: str = "unspecified"
    sensor_j: tuple[tuple[str, float], ...] = ()
    comm_j: tuple[tuple[str, float], ...] = ()
    rf_j: tuple[tuple[str, float], ...] = ()
    continuation: object | None = None
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class GraphFeatures:
    """Relation-encoder output.

    Embeddings are produced only by an implemented encoder. A zero-filled
    embedding is not a valid stand-in and must not be written into a map
    covariance.
    """

    information_class: ClassVar[str] = "encoder_features"
    node_ids: tuple[str, ...]
    relation_names: tuple[str, ...]
    node_embeddings: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class DemandUse:
    """One future information need inside a cell forecast.

    ``weight`` is that route's share of its task. ``layer`` and ``subject``
    say which information the task will use. ``step`` is the decision step.
    """

    task_id: str
    route_id: str
    step: int
    layer: MapLayerKind
    subject: str
    weight: float


@dataclass(frozen=True, slots=True)
class RegionDemand:
    """Explicit demand forecast for one cell. This is not a visit bonus.

    ``route_demand`` sums the route weights of the information uses at this
    cell. ``history_demand`` is the raw arrival count when history was
    supplied, and zero when it was not. ``demand`` applies the predictor
    weights. History is not copied onto each layer; ``uses`` keeps the step
    and layer breakdown.
    """

    cell: GridCoord
    demand: float
    supporting_route_ids: tuple[str, ...]
    visit_count: int
    route_demand: float = 0.0
    history_demand: float = 0.0
    history_known: bool = False
    uses: tuple[DemandUse, ...] = ()


@dataclass(frozen=True, slots=True)
class InformationRefreshValue:
    """Candidate or search score for refreshing information.

    This value is not a field of ``TransitionSample`` or ``EnvironmentStep``.
    It must not be added to a delivery reward that has already been computed.
    """

    cell: GridCoord
    value: float


@dataclass(frozen=True, slots=True)
class TransitionSample:
    """A generative transition on one search branch.

    ``reward`` counts importance-weighted bits that reach the shore base on
    time during the simulated transition. Information-refresh value is excluded.
    ``next_state`` belongs to the same branch and is not the live world.
    """

    next_state: SimulatedState
    observations: ObservationBatch
    reward: float
    terminated: bool
    failure: FailureInfo | None
    failures: tuple[FailureInfo, ...] = ()
    truncated: bool = False
    delivered_bits: int = 0


@dataclass(frozen=True, slots=True)
class EnvironmentStep:
    """One committed step of the live simulator.

    The hidden successor world stays inside the simulator. Callers receive the
    next decision view, the real observations, delivery reward, and failure.

    ``terminated`` means the full mission ended. ``truncated`` means a stage
    stopped at its own step budget. A motion-test step limit sets ``truncated``
    and leaves ``terminated`` false; it is neither flight failure nor mission
    success. Illegal actions are raised and do not produce a step.

    ``failure`` keeps the first flight-failure event so existing readers still
    see one value. ``failures`` lists every flight failure in that same step.
    ``delivered_bits`` counts raw bits that reached the shore on time. The
    reward is the importance-weighted sum of those bits.
    """

    view: DecisionView
    observations: ObservationBatch
    reward: float
    terminated: bool
    truncated: bool
    failure: FailureInfo | None
    failures: tuple[FailureInfo, ...] = ()
    delivered_bits: int = 0


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Legality, return requirement, and the reasons for a joint action."""

    accepted: bool
    return_required: bool
    reasons: tuple[str, ...]
