"""Physical mode: the same joint grid motion, plus a shared physical clock.

Geometry is accepted or rejected before any trial. A trial that exceeds the
airspeed limit, or that the link model refuses, leaves the committed state
unchanged. Envelope rejection is execution feedback for the runner. It is not
an action mask on the decision view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from maritime_uav.core.types import (
    PHASE_ORDER,
    BudgetStatus,
    DecisionView,
    EnvironmentStep,
    JointAction,
    Move,
    ObservationBatch,
)
from maritime_uav.envs.errors import (
    EpisodeClosedError,
    IllegalActionError,
    PhysicalEnvelopeError,
    PhysicalStateError,
)
from maritime_uav.envs.grid_env import GridMaritimeEnv, _destination
from maritime_uav.envs.physical_scenario import PhysicalScenario
from maritime_uav.physics.links import LinkDiagnostic
from maritime_uav.physics.propulsion import relative_airspeed, rotor_power_w
from maritime_uav.physics.timing import substep_durations
from maritime_uav.physics.world import PhysicalSnapshot, PhysicalWorld, ResolvedMotion, build_world

_PHASE_INDEX = {name: index for index, name in enumerate(PHASE_ORDER)}


@dataclass(frozen=True, slots=True)
class EnvelopeEvent:
    """One local airspeed sample outside the configured limit."""

    code: str
    uav_id: str
    phase: str
    time_s: float
    airspeed_mps: float


@dataclass(frozen=True, slots=True)
class PropulsionSample:
    """Propulsion energy in joules. Stay energy is charged to the move phase."""

    uav_id: str
    move_j: float
    sense_j: float
    communicate_j: float

    @property
    def total_j(self) -> float:
        return self.move_j + self.sense_j + self.communicate_j


@dataclass(frozen=True, slots=True)
class PropulsionReport:
    """Last committed step and the sum of committed steps."""

    last_step: tuple[PropulsionSample, ...]
    cumulative: tuple[PropulsionSample, ...]


@dataclass(frozen=True, slots=True)
class SimulatorSnapshot:
    """Copy of committed motion, energy, links, and hidden physical state."""

    step: int
    time_s: float
    closed: bool
    trace: tuple[tuple[object, ...], ...]
    last_energy: tuple[PropulsionSample, ...]
    cumulative_energy: tuple[PropulsionSample, ...]
    links: tuple[LinkDiagnostic, ...]
    hidden: PhysicalSnapshot
    mission_status: BudgetStatus
    survivor_status: BudgetStatus
    survivor_limit: float | None


class PhysicalMaritimeEnv(GridMaritimeEnv):
    """Two-UAV grid whose successful steps also advance the physical world."""

    def __init__(self, scenario: PhysicalScenario) -> None:
        if not isinstance(scenario, PhysicalScenario):
            raise TypeError("scenario must be a PhysicalScenario")
        super().__init__(scenario.motion)
        self.physical = scenario
        self._world: PhysicalWorld | None = None
        self._last_energy: tuple[PropulsionSample, ...] = ()
        self._cumulative_energy: tuple[PropulsionSample, ...] = ()
        self._links: tuple[LinkDiagnostic, ...] = ()

    @property
    def mode(self) -> str:
        return "physical"

    def reset(self, *, seed: int | None = None) -> DecisionView:
        """Rebuild the grid snapshot, clock, energy, hidden state, and streams."""

        chosen = self._scenario.seed if seed is None else seed
        if type(chosen) is not int:
            raise TypeError("seed must be an int")
        # Build the replacement world before touching the committed grid,
        # clock, ledger, or streams. A rejected seed leaves that snapshot.
        world = build_world(self.physical, chosen)
        zeros = _zero_energy(self._scenario.uav_ids)
        super().reset(seed=chosen)
        self._world = world
        self._last_energy = zeros
        self._cumulative_energy = zeros
        self._links = ()
        return self._view()

    def step(self, action: JointAction) -> EnvironmentStep:
        """Trial the whole physical step, then commit it or leave the state."""

        reasons = self.check_action(action)
        if reasons:
            raise IllegalActionError(reasons)
        if self._world is None:
            raise EpisodeClosedError("Call reset before the next motion step.")
        trial = self._world.clone()
        motions = _motions(self, action)
        outcome = _roll(trial, motions, self.physical)
        if outcome.violations:
            raise PhysicalEnvelopeError(outcome.violations)
        updated = _add_energy(self._cumulative_energy, outcome.energy)
        _require_samples_finite("cumulative energy", updated)
        self._apply_accepted_motion(action)
        self._world = trial
        self._last_energy = outcome.energy
        self._cumulative_energy = updated
        self._links = outcome.links
        truncated = self._step >= self._scenario.max_motion_steps
        self._closed = truncated
        return EnvironmentStep(
            view=self._view(),
            observations=ObservationBatch(()),
            reward=0.0,
            terminated=False,
            truncated=truncated,
            failure=None,
        )

    def propulsion_report(self) -> PropulsionReport:
        """Return copies of the committed joule ledger. This does not advance time."""

        return PropulsionReport(self._last_energy, self._cumulative_energy)

    def link_report(self) -> tuple[LinkDiagnostic, ...]:
        """Return the links recorded at the last committed communication window."""

        return self._links

    def debug_snapshot(self) -> SimulatorSnapshot:
        """Return an independent copy of committed and hidden simulator state."""

        if self._world is None or not self._ready:
            raise EpisodeClosedError("Call reset before reading the physical snapshot.")
        view = self._view()
        return SimulatorSnapshot(
            step=self._step,
            time_s=self._world.time_s,
            closed=self._closed,
            trace=self._trace,
            last_energy=self._last_energy,
            cumulative_energy=self._cumulative_energy,
            links=self._links,
            hidden=self._world.snapshot(),
            mission_status=view.risk.mission_status,
            survivor_status=view.risk.survivor_status,
            survivor_limit=view.risk.survivor_conditional_risk_limit,
        )

    def _view(self) -> DecisionView:
        view = super()._view()
        limit = self.physical.survivor_conditional_risk_limit
        risk = view.risk
        if limit is not None:
            risk = replace(
                risk,
                survivor_conditional_risk_limit=limit,
                survivor_conditional_risk=None,
                survivor_status=BudgetStatus.NOT_ASSESSED,
            )
        time_s = 0.0 if self._world is None else self._world.time_s
        return replace(view, risk=risk, time_s=time_s)


@dataclass(frozen=True, slots=True)
class _Outcome:
    violations: tuple[EnvelopeEvent, ...]
    energy: tuple[PropulsionSample, ...]
    links: tuple[LinkDiagnostic, ...]


def _roll(
    world: PhysicalWorld,
    motions: tuple[ResolvedMotion, ...],
    scenario: PhysicalScenario,
) -> _Outcome:
    buckets = {motion.uav_id: [0.0, 0.0, 0.0] for motion in motions}
    links: tuple[LinkDiagnostic, ...] = ()
    durations = {
        "move": scenario.move_duration_s,
        "sense": scenario.sense_duration_s,
        "communicate": scenario.communicate_duration_s,
    }
    for phase in PHASE_ORDER:
        if phase == "communicate":
            links = world.measure_links(motions)
        pieces = substep_durations(durations[phase], scenario.max_physics_dt_s)
        for index, dt_s in enumerate(pieces):
            violations: list[EnvelopeEvent] = []
            pending: list[tuple[str, float]] = []
            for motion in motions:
                wind_east, wind_north = world.wind_for(
                    motion,
                    phase=phase,
                    segment_index=index,
                    segment_count=len(pieces),
                )
                if phase == "move":
                    ground_east, ground_north = motion.ground_east_mps, motion.ground_north_mps
                else:
                    ground_east, ground_north = 0.0, 0.0
                _east, _north, speed = relative_airspeed(
                    ground_east, ground_north, wind_east, wind_north
                )
                _require_finite(f"airspeed:{motion.uav_id}", speed)
                if speed > scenario.max_airspeed_mps:
                    violations.append(
                        EnvelopeEvent(
                            code="OUT_OF_FLIGHT_ENVELOPE",
                            uav_id=motion.uav_id,
                            phase=phase,
                            time_s=world.time_s,
                            airspeed_mps=speed,
                        )
                    )
                    continue
                try:
                    power = rotor_power_w(speed, scenario.rotor)
                except OverflowError as exc:
                    raise PhysicalStateError(f"rotor power overflowed: {motion.uav_id}") from exc
                _require_finite(f"rotor power:{motion.uav_id}", power)
                try:
                    joule = power * dt_s
                except OverflowError as exc:
                    raise PhysicalStateError(f"substep energy overflowed: {motion.uav_id}") from exc
                _require_finite(f"substep energy:{motion.uav_id}", joule)
                pending.append((motion.uav_id, joule))
            if violations:
                return _Outcome(tuple(violations), (), ())
            for uav_id, joule in pending:
                phase_index = _PHASE_INDEX[phase]
                updated_phase = buckets[uav_id][phase_index] + joule
                _require_finite(f"phase energy:{uav_id}:{phase}", updated_phase)
                buckets[uav_id][phase_index] = updated_phase
            world.advance(dt_s)
    energy = tuple(
        PropulsionSample(uav_id, parts[0], parts[1], parts[2])
        for uav_id, parts in buckets.items()
    )
    _require_samples_finite("step energy", energy)
    return _Outcome((), energy, links)


def _motions(env: PhysicalMaritimeEnv, action: JointAction) -> tuple[ResolvedMotion, ...]:
    starts = {uav.uav_id: uav.cell for uav in env._uavs}
    moves = {item.uav_id: item.move for item in action.actions if isinstance(item.move, Move)}
    speed = env.physical.ground_speed_mps
    resolved: list[ResolvedMotion] = []
    for uav_id in env._scenario.uav_ids:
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


def _require_finite(label: str, value: float) -> None:
    """Reject NaN, infinities, and overflow results before a commit."""

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise PhysicalStateError(f"{label} is not finite")


def _require_samples_finite(label: str, samples: tuple[PropulsionSample, ...]) -> None:
    for sample in samples:
        for name, value in (
            ("move", sample.move_j),
            ("sense", sample.sense_j),
            ("communicate", sample.communicate_j),
            ("total", sample.total_j),
        ):
            _require_finite(f"{label}:{sample.uav_id}:{name}", value)


def _zero_energy(uav_ids: tuple[str, str]) -> tuple[PropulsionSample, ...]:
    return tuple(PropulsionSample(uav_id, 0.0, 0.0, 0.0) for uav_id in uav_ids)


def _add_energy(
    cumulative: tuple[PropulsionSample, ...],
    step: tuple[PropulsionSample, ...],
) -> tuple[PropulsionSample, ...]:
    current = {item.uav_id: item for item in cumulative}
    return tuple(
        PropulsionSample(
            item.uav_id,
            current[item.uav_id].move_j + item.move_j,
            current[item.uav_id].sense_j + item.sense_j,
            current[item.uav_id].communicate_j + item.communicate_j,
        )
        for item in step
    )
