"""Explicit generative model for independent search branches.

The transition is the same phased mission step the live environment commits.
A branch carries its own world, observation streams, and buoy ledger. It does
not receive the live environment, and stepping it does not draw on the live
random generator. Delivery reward is on-time shore bits only.

The public task state does not include the buoy radio ledger. A branch opened
at the scenario start uses the configured initial energy. A branch opened from
a later posterior uses the caller's named energy hypothesis. Either balance
then stays on that branch. It is not read from the live private ledger.

When the scenario has process noise or observation noise, the ``rng`` passed
to ``step`` reseeds that step's hidden streams and observation streams. A
deterministic scenario does not draw, so that ``rng`` stays where the caller
left it and a same-seed branch still matches a live reset. Observations keep
the ideal value from the sample instant. Later steps copy that record, so the
score does not follow the world after it has moved on.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from maritime_uav.core.types import (
    BeliefState,
    BuoyState,
    GridCoord,
    JointAction,
    LinkEndpoint,
    LinkTruth,
    MapLayerKind,
    Observation,
    ObservationBatch,
    SimulatedState,
    TaskResourceState,
    TransitionSample,
    UAVMode,
    UAVState,
    VisitCount,
    WindCellTruth,
)
from maritime_uav.envs.errors import EpisodeClosedError, IllegalActionError
from maritime_uav.envs.mission_env import (
    PhasedMissionEnv,
    SampleContext,
    _Trial,
    _cache_ids,
    _initial_packets,
    apply_arrival_counts,
    next_vehicle_states,
    require_finite_outcome,
    run_phased_transition,
)
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.envs.physical_env import PropulsionSample, _add_energy
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.buoys import compress_offset
from maritime_uav.physics.coordinates import cell_of_xy
from maritime_uav.physics.random import clone_generator, named_generator
from maritime_uav.physics.world import PhysicalWorld, ResolvedMotion, build_world
from maritime_uav.sensing.measurements import radar_geometry, wrap_angle

_MATCH_ABS = 1e-8


@dataclass(frozen=True, slots=True)
class BranchContinuation:
    """Independent physical continuation of one search branch.

    These objects are not the live environment. ``step`` clones them before
    advancing, so the parent continuation stays where it was.
    """

    world: PhysicalWorld
    obs_wind: object
    obs_radar: object
    obs_pilot: object
    cumulative: tuple[PropulsionSample, ...]
    samples: tuple[SampleContext, ...] = ()
    latest: tuple[SampleContext, ...] = ()


class _BranchHost:
    """Scenario view used by the shared transition. It is not a live env."""

    def __init__(
        self,
        scenario: MissionScenario,
        uavs: tuple[UAVState, ...],
        packets: tuple[object, ...],
    ) -> None:
        self.mission = scenario
        self.physical = scenario.physical
        self._scenario = scenario.physical.motion
        self._uavs = uavs
        self._packets = packets

    def _active_ids(self) -> tuple[str, ...]:
        return tuple(uav.uav_id for uav in self._uavs if uav.mode is UAVMode.ON_MISSION)

    def _mission_reasons(self, action: JointAction) -> tuple[str, ...]:
        return PhasedMissionEnv._mission_reasons(self, action)  # type: ignore[arg-type]


class ExplicitGenerativeModel:
    """Branch rollout and zero-noise or Gaussian observation likelihood."""

    def __init__(self, scenario: MissionScenario) -> None:
        if not isinstance(scenario, MissionScenario):
            raise TypeError("scenario must be a MissionScenario")
        self.scenario = scenario

    def initial_state(
        self,
        *,
        seed: int,
        branch_id: str,
        visit_counts: tuple[VisitCount, ...] | None = (),
    ) -> SimulatedState:
        """Build one branch from the scenario, not from a live environment.

        Buoy energy starts at the configured initial value. That is a
        hypothesis about the ledger, including at step 0 where it happens to
        match a freshly reset mission. A later public balance is not invented.
        """

        if type(seed) is not int:
            raise TypeError("seed must be an int")
        if type(branch_id) is not str or not branch_id:
            raise ValueError("branch_id must be a non-empty string")
        if visit_counts is not None and not isinstance(visit_counts, tuple):
            raise TypeError("visit_counts must be a tuple or None")
        world = build_world(self.scenario.physical, seed)
        packets = _initial_packets(self.scenario)
        uavs = tuple(
            UAVState(
                uav_id,
                cell,
                float(self.scenario.physical.motion.battery_placeholder),
                _cache_ids(uav_id, packets),
                UAVMode.ON_MISSION,
            )
            for uav_id, cell in self.scenario.physical.motion.uavs
        )
        energy = {buoy.buoy_id: self.scenario.buoy_energy_j for buoy in world.buoys}
        continuation = BranchContinuation(
            world=world,
            obs_wind=named_generator(seed, "mission.observation.wind"),
            obs_radar=named_generator(seed, "mission.observation.radar"),
            obs_pilot=named_generator(seed, "mission.observation.pilot"),
            cumulative=tuple(
                PropulsionSample(uav_id, 0.0, 0.0, 0.0)
                for uav_id in self.scenario.physical.motion.uav_ids
            ),
        )
        return _state_from_trial(
            branch_id=branch_id,
            step=0,
            uavs=uavs,
            packets=packets,
            routes=self.scenario.candidate_routes,
            visit_counts=visit_counts,
            continuation=continuation,
            buoy_energy=energy,
            hypothesis="configured_initial",
            sensor_j=(),
            comm_j=(),
            rf_j=(),
            terminated=False,
            failure=None,
        )

    def branch_from_belief(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        *,
        rng: random.Random,
        buoy_energy_j: Mapping[str, float],
        hypothesis: str,
        branch_id: str,
    ) -> SimulatedState:
        """Open one rollable branch from an aligned posterior and public resources.

        The draw uses ``rng``. Buoy energy is the caller's hypothesis: every
        scenario buoy must be named, and the live ledger is not consulted.
        Physical time, wind, buoy latents, link residuals, vehicles, cache, and
        packets come from that posterior and the public resource record.
        """

        if not isinstance(belief, BeliefState):
            raise TypeError("belief must be a BeliefState")
        if not isinstance(resources, TaskResourceState):
            raise TypeError("resources must be a TaskResourceState")
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if type(branch_id) is not str or not branch_id:
            raise ValueError("branch_id must be a non-empty string")
        if type(hypothesis) is not str or not hypothesis:
            raise ValueError("buoy energy hypothesis must be named")
        prior = MapPrior.from_mission(self.scenario)
        if belief.time_s is None or not math.isfinite(belief.time_s):
            raise ValueError("belief time must match the decision clock")
        if abs(float(belief.time_s) - belief.step * prior.decision_period_s) > 1e-9:
            raise ValueError("belief time must match the decision clock")
        expected = tuple(spec.buoy_id for spec in self.scenario.physical.buoys)
        if set(buoy_energy_j) != set(expected):
            raise ValueError("buoy energy hypothesis must name every buoy")
        energy: dict[str, float] = {}
        for buoy_id in expected:
            value = buoy_energy_j[buoy_id]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"buoy energy must be a float:{buoy_id}")
            joule = float(value)
            if not math.isfinite(joule) or joule < 0.0:
                raise ValueError(f"buoy energy must be finite and non-negative:{buoy_id}")
            energy[buoy_id] = joule
        drawn = SpatiotemporalBeliefMap(prior).sample(
            belief, resources, branch_id=branch_id, rng=rng
        )
        world = build_world(self.scenario.physical, seed=0)
        _install_draw(world, drawn)
        world.time_s = float(belief.time_s)
        limit = self.scenario.physical.motion.max_motion_steps
        continuation = BranchContinuation(
            world=world,
            obs_wind=named_generator(0, "mission.observation.wind"),
            obs_radar=named_generator(0, "mission.observation.radar"),
            obs_pilot=named_generator(0, "mission.observation.pilot"),
            cumulative=tuple(
                PropulsionSample(uav_id, 0.0, 0.0, 0.0)
                for uav_id in self.scenario.physical.motion.uav_ids
            ),
        )
        return _state_from_trial(
            branch_id=branch_id,
            step=belief.step,
            uavs=resources.uavs,
            packets=resources.packets,
            routes=resources.routes,
            visit_counts=resources.visit_counts,
            continuation=continuation,
            buoy_energy=energy,
            hypothesis=hypothesis,
            sensor_j=(),
            comm_j=(),
            rf_j=(),
            terminated=False,
            failure=None,
            truncated=belief.step >= limit,
        )

    def step(
        self,
        state: SimulatedState,
        action: JointAction,
        *,
        rng: random.Random,
    ) -> TransitionSample:
        if not isinstance(state, SimulatedState):
            raise TypeError("state must be a SimulatedState")
        if not isinstance(action, JointAction):
            raise TypeError("action must be a JointAction")
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        if state.terminated or state.truncated:
            raise EpisodeClosedError("branch is closed")
        continuation = state.continuation
        if not isinstance(continuation, BranchContinuation):
            raise ValueError("branch has no independent physical continuation")
        host = _BranchHost(self.scenario, state.uavs, state.packets)
        reasons = host._mission_reasons(action)
        if reasons:
            raise IllegalActionError(reasons)
        trial = _Trial(
            world=continuation.world.clone(),
            packets=state.packets,
            buoy_energy=dict(state.buoy_energy_j),
            obs_wind=clone_generator(continuation.obs_wind),
            obs_radar=clone_generator(continuation.obs_radar),
            obs_pilot=clone_generator(continuation.obs_pilot),
        )
        if _stochastic(self.scenario):
            _reseed_trial(trial, rng)
        outcome = run_phased_transition(host, action, trial, state.step)
        vehicles, arrived = next_vehicle_states(
            state.uavs, action, outcome.failed_phase, outcome.packets
        )
        visits = apply_arrival_counts(state.visit_counts, arrived)
        cumulative = _add_energy(continuation.cumulative, outcome.energy)
        require_finite_outcome(outcome, cumulative)
        updated = BranchContinuation(
            world=trial.world,
            obs_wind=trial.obs_wind,
            obs_radar=trial.obs_radar,
            obs_pilot=trial.obs_pilot,
            cumulative=cumulative,
            samples=continuation.samples + outcome.sample_contexts,
            latest=outcome.sample_contexts,
        )
        failure = outcome.failures[0] if outcome.failures else None
        limit = self.scenario.physical.motion.max_motion_steps
        failed_all = bool(vehicles) and all(uav.mode is UAVMode.FAILED for uav in vehicles)
        terminated = failed_all or not any(uav.mode is UAVMode.ON_MISSION for uav in vehicles)
        truncated = state.step + 1 >= limit
        successor = _state_from_trial(
            branch_id=state.branch_id,
            step=state.step + 1,
            uavs=vehicles,
            packets=outcome.packets,
            routes=state.routes,
            visit_counts=visits,
            continuation=updated,
            buoy_energy=dict(trial.buoy_energy),
            hypothesis="branch_ledger",
            sensor_j=outcome.sensor_j,
            comm_j=outcome.comm_j,
            rf_j=outcome.rf_j,
            terminated=terminated,
            failure=failure,
            truncated=truncated,
        )
        return TransitionSample(
            next_state=successor,
            observations=ObservationBatch(outcome.observations),
            reward=outcome.reward,
            terminated=successor.terminated,
            failure=failure,
            failures=outcome.failures,
            truncated=truncated,
            delivered_bits=outcome.delivered_bits,
        )

    def log_likelihood(self, state: SimulatedState, observation: Observation) -> float:
        """Score ``observation`` with the ideal saved at its sample instant.

        A measurement this branch generated keeps that ideal. Later steps copy
        the record, so advancing the world does not change the score.
        ``received_time_s`` is not the sample time. A measurement this
        transition attempted but did not emit is impossible. An observation
        id this branch never recorded is scored against the snapshot at
        ``state.time_s``. Zero noise gives log mass 0 on a match and ``-inf``
        otherwise.
        """

        if not isinstance(state, SimulatedState) or not isinstance(observation, Observation):
            raise TypeError("likelihood needs a SimulatedState and an Observation")
        continuation = state.continuation
        if not isinstance(continuation, BranchContinuation):
            raise ValueError("branch has no independent physical continuation")
        if observation.time_s is None or not math.isfinite(observation.time_s):
            return -math.inf
        stored = next(
            (
                item
                for item in continuation.samples
                if item.observation_id == observation.observation_id
            ),
            None,
        )
        if stored is not None:
            if not stored.observable:
                return -math.inf
            ideal: tuple[float, ...] | None = stored.ideal
        else:
            ideal = _ideal(self.scenario, continuation.world, observation)
        if ideal is None:
            return -math.inf
        if observation.layer is MapLayerKind.WIND:
            return _log_pair(observation.value, ideal, self.scenario.wind_noise_mps, angle=False)
        if observation.layer is MapLayerKind.BUOY_POSITION:
            if len(observation.value) != 2 or len(ideal) != 2:
                return -math.inf
            return _log_component(
                observation.value[0], ideal[0], self.scenario.radar_range_noise_m, angle=False
            ) + _log_component(
                observation.value[1],
                ideal[1],
                self.scenario.radar_azimuth_noise_rad,
                angle=True,
            )
        if observation.layer is MapLayerKind.LINK:
            return _log_component(
                observation.value[0], ideal[0], self.scenario.pilot_noise_db, angle=False
            )
        return -math.inf

    def log_likelihood_batch(
        self,
        state: SimulatedState,
        observations: tuple[Observation, ...],
    ) -> float:
        """Score one transition's observation batch under ``state``.

        The comparison uses only the transition that produced ``state``.
        Received events must match in layer, subject, source, observer, and
        sample time. A particle that emitted a pilot does not explain an
        empty batch, and a particle that missed or lost that pilot does not
        explain a successful one. Continuous values are scored only after
        that pattern matches.
        """

        if not isinstance(state, SimulatedState):
            raise TypeError("likelihood needs a SimulatedState")
        if not isinstance(observations, tuple) or any(
            not isinstance(item, Observation) for item in observations
        ):
            raise TypeError("batch likelihood needs a tuple of observations")
        continuation = state.continuation
        if not isinstance(continuation, BranchContinuation):
            raise ValueError("branch has no independent physical continuation")
        received = tuple(item for item in continuation.latest if item.mode == "received")
        if not _same_emission(received, observations):
            return -math.inf
        total = 0.0
        for observation in observations:
            total += self.log_likelihood(state, observation)
            if total == -math.inf or not math.isfinite(total):
                return -math.inf
        return total


def public_transition_key(state: SimulatedState) -> tuple[object, ...]:
    """Discrete branch identity of the transition that produced ``state``.

    Packet location and holder, vehicle cell, cache, and mode, and the
    termination flags are included. The emission pattern records received,
    missing, and failure events without their continuous values.
    """

    if not isinstance(state, SimulatedState):
        raise TypeError("public key needs a SimulatedState")
    continuation = state.continuation
    latest = continuation.latest if isinstance(continuation, BranchContinuation) else ()
    emissions = tuple(
        sorted(
            (
                item.mode,
                item.layer,
                item.subject_id,
                item.source,
                item.observer_id,
                _rounded_time(item.time_s),
            )
            for item in latest
        )
    )
    packets = tuple(
        sorted(
            (item.packet_id, item.location.value, item.holder_id)
            for item in state.packets
        )
    )
    vehicles = tuple(
        (item.uav_id, item.cell.row, item.cell.col, item.cache, item.mode.value)
        for item in state.uavs
    )
    return (packets, vehicles, state.terminated, state.truncated, emissions)


def all_vehicles_failed(state: SimulatedState) -> bool:
    """Return whether every vehicle in ``state`` has failed."""

    if not isinstance(state, SimulatedState):
        raise TypeError("failure check needs a SimulatedState")
    return bool(state.uavs) and all(item.mode is UAVMode.FAILED for item in state.uavs)


def _same_emission(
    received: tuple[SampleContext, ...],
    observations: tuple[Observation, ...],
) -> bool:
    return _emission_keys(received) == tuple(sorted(_observation_key(item) for item in observations))


def _emission_keys(received: tuple[SampleContext, ...]) -> tuple[tuple[object, ...], ...]:
    return tuple(
        sorted(
            (
                item.layer,
                item.subject_id,
                item.source,
                item.observer_id,
                _rounded_time(item.time_s),
            )
            for item in received
        )
    )


def _observation_key(observation: Observation) -> tuple[object, ...]:
    return (
        observation.layer.value,
        observation.subject_id,
        observation.source.value,
        observation.observer_id,
        _rounded_time(observation.time_s),
    )


def _rounded_time(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return round(float(value), 9)


def _stochastic(scenario: MissionScenario) -> bool:
    physical = scenario.physical
    if physical.wind_sigma_mps > 0.0:
        return True
    if any(spec.sigma_m > 0.0 for spec in physical.buoys):
        return True
    if physical.buoy_to_uav.residual_sigma_db > 0.0 or physical.uav_to_shore.residual_sigma_db > 0.0:
        return True
    return any(
        value > 0.0
        for value in (
            scenario.wind_noise_mps,
            scenario.radar_range_noise_m,
            scenario.radar_azimuth_noise_rad,
            scenario.pilot_noise_db,
        )
    )


def _caller_generator(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.randrange(2**32))


def _reseed_trial(trial: _Trial, rng: random.Random) -> None:
    """Point this trial's future draws at ``rng``. The parent clone is untouched."""

    world = trial.world
    world.wind.east_generator = _caller_generator(rng)
    world.wind.north_generator = _caller_generator(rng)
    for buoy in world.buoys:
        buoy.generator = _caller_generator(rng)
    for field in world.residuals:
        field.generator = _caller_generator(rng)
    trial.obs_wind = _caller_generator(rng)
    trial.obs_radar = _caller_generator(rng)
    trial.obs_pilot = _caller_generator(rng)


def _install_draw(world: PhysicalWorld, drawn: SimulatedState) -> None:
    if len(drawn.wind) != len(world.cells) or any(
        item.cell != cell for item, cell in zip(drawn.wind, world.cells, strict=True)
    ):
        raise ValueError("wind sample does not cover the branch grid")
    world.wind.latent_east = np.array(
        [item.east_m_per_s - world.wind.mean_east_mps for item in drawn.wind],
        dtype=float,
    )
    world.wind.latent_north = np.array(
        [item.north_m_per_s - world.wind.mean_north_mps for item in drawn.wind],
        dtype=float,
    )
    latents = {buoy_id: (east, north) for buoy_id, east, north in drawn.buoy_latents}
    for buoy in world.buoys:
        if buoy.buoy_id not in latents:
            raise ValueError(f"missing buoy latent:{buoy.buoy_id}")
        buoy.latent_m = np.array(latents[buoy.buoy_id], dtype=float)
    fields = {(direction, remote): values for direction, remote, values in drawn.residual_fields}
    for field in world.residuals:
        values = fields.get(field.key)
        if values is None or len(values) != len(field.values_db):
            raise ValueError(f"missing residual:{field.key[0]}:{field.key[1]}")
        field.values_db = np.array(values, dtype=float)


def _state_from_trial(
    *,
    branch_id: str,
    step: int,
    uavs: tuple[UAVState, ...],
    packets: tuple,
    routes: tuple,
    visit_counts: tuple[VisitCount, ...] | None,
    continuation: BranchContinuation,
    buoy_energy: dict[str, float],
    hypothesis: str,
    sensor_j: tuple[tuple[str, float], ...],
    comm_j: tuple[tuple[str, float], ...],
    rf_j: tuple[tuple[str, float], ...],
    terminated: bool,
    failure: object,
    truncated: bool = False,
) -> SimulatedState:
    world = continuation.world
    physical = world
    return SimulatedState(
        branch_id=branch_id,
        step=step,
        uavs=uavs,
        buoys=_buoy_states(physical),
        wind=tuple(
            WindCellTruth(cell, *physical.wind.vector(index))
            for index, cell in enumerate(physical.cells)
        ),
        links=_link_truths(physical),
        packets=packets,
        routes=routes,
        visit_counts=visit_counts,
        terminated=terminated,
        failure=failure,  # type: ignore[arg-type]
        time_s=physical.time_s,
        buoy_latents=tuple(
            (buoy.buoy_id, float(buoy.latent_m[0]), float(buoy.latent_m[1]))
            for buoy in physical.buoys
        ),
        residual_fields=tuple(
            (field.key[0], field.key[1], tuple(float(value) for value in field.values_db))
            for field in physical.residuals
        ),
        cumulative_energy=tuple(
            (item.uav_id, item.move_j, item.sense_j, item.communicate_j)
            for item in continuation.cumulative
        ),
        buoy_energy_j=tuple(buoy_energy.items()),
        buoy_energy_hypothesis=hypothesis,
        sensor_j=sensor_j,
        comm_j=comm_j,
        rf_j=rf_j,
        continuation=continuation,
        truncated=truncated,
    )


def _cell(world: PhysicalWorld, x_m: float, y_m: float) -> GridCoord:
    found = cell_of_xy(
        x_m,
        y_m,
        origin_x_m=world.origin_x_m,
        origin_y_m=world.origin_y_m,
        cell_size_m=world.cell_size_m,
        grid_rows=len({cell.row for cell in world.cells}),
        grid_cols=len({cell.col for cell in world.cells}),
    )
    if found is None:
        raise ValueError("buoy position is outside the branch grid")
    return found


def _buoy_states(world: PhysicalWorld) -> tuple[BuoyState, ...]:
    states: list[BuoyState] = []
    for buoy in world.buoys:
        latent = (float(buoy.latent_m[0]), float(buoy.latent_m[1]))
        offset = compress_offset(latent, buoy.radius_m)
        anchor = _cell(world, buoy.anchor_x_m, buoy.anchor_y_m)
        true = _cell(world, buoy.anchor_x_m + offset[0], buoy.anchor_y_m + offset[1])
        states.append(
            BuoyState(
                buoy_id=buoy.buoy_id,
                anchor=anchor,
                true_offset_east_m=offset[0],
                true_offset_north_m=offset[1],
                true_cell=true,
            )
        )
    return tuple(states)


def _link_truths(world: PhysicalWorld) -> tuple[LinkTruth, ...]:
    truths: list[LinkTruth] = []
    for field in world.residuals:
        _direction, remote_id = field.key
        for index, cell in enumerate(world.cells):
            truths.append(
                LinkTruth(
                    endpoint=LinkEndpoint(remote_id, f"cell:{cell.row}:{cell.col}"),
                    quality=float(field.values_db[index]),
                )
            )
    return tuple(truths)


def _ideal(
    scenario: MissionScenario,
    world: PhysicalWorld,
    observation: Observation,
) -> tuple[float, ...] | None:
    cell = observation.observer_cell
    if cell is None:
        return None
    if observation.layer is MapLayerKind.WIND:
        if observation.subject_id != f"cell:{cell.row}:{cell.col}":
            return None
        east, north = world.wind.vector(world.cell_index(cell))
        return (east, north)
    if observation.layer is MapLayerKind.BUOY_POSITION:
        buoy_id = observation.subject_id.removeprefix("buoy:")
        if observation.subject_id != f"buoy:{buoy_id}":
            return None
        buoy = next((item for item in world.buoys if item.buoy_id == buoy_id), None)
        if buoy is None:
            return None
        geometry = radar_geometry(
            world.uav_xyz(cell),
            buoy.position_m(),
            max_slant_range_m=scenario.radar_max_slant_range_m,
            min_horizontal_m=scenario.radar_min_horizontal_m,
        )
        return geometry
    if observation.layer is MapLayerKind.LINK and observation.link_direction == "buoy_to_uav":
        if not observation.value or observation.transmitter_id is None:
            return None
        motion = ResolvedMotion(
            observation.observer_id,
            cell,
            cell,
            0.0,
            0.0,
        )
        diagnostic = world.measure_one(motion, "buoy_to_uav", observation.transmitter_id)
        return (diagnostic.snr_db,)
    return None


def _log_pair(
    measured: tuple[float, ...],
    ideal: tuple[float, ...],
    sigma: float,
    *,
    angle: bool,
) -> float:
    if len(measured) != len(ideal):
        return -math.inf
    total = 0.0
    for left, right in zip(measured, ideal, strict=True):
        total += _log_component(left, right, sigma, angle=angle)
    return total


def _log_component(measured: float, ideal: float, sigma: float, *, angle: bool) -> float:
    delta = wrap_angle(measured - ideal) if angle else measured - ideal
    if sigma == 0.0:
        if abs(delta) <= _MATCH_ABS:
            return 0.0
        return -math.inf
    variance = sigma * sigma
    if not math.isfinite(variance) or variance <= 0.0:
        return -math.inf
    return -0.5 * (math.log(2.0 * math.pi * variance) + (delta * delta) / variance)
