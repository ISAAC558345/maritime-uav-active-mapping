"""Explicit generative model for independent search branches.

The transition is the same phased mission step the live environment commits.
A branch carries its own world, observation streams, and buoy ledger. It does
not receive the live environment, and stepping it does not draw on the live
random generator. Delivery reward is on-time shore bits only.

The public task state does not include the buoy radio ledger. A branch
therefore starts from the configured initial energy and then keeps its own
running balance. That balance is marked as a branch hypothesis. It is not
read from the live environment's private ledger.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from maritime_uav.core.types import (
    BuoyState,
    GridCoord,
    JointAction,
    LinkEndpoint,
    LinkTruth,
    MapLayerKind,
    Observation,
    ObservationBatch,
    ObservationSource,
    SimulatedState,
    TransitionSample,
    UAVMode,
    UAVState,
    VisitCount,
    WindCellTruth,
)
from maritime_uav.envs.errors import IllegalActionError
from maritime_uav.envs.mission_env import (
    PhasedMissionEnv,
    _Trial,
    _cache_ids,
    _initial_packets,
    apply_arrival_counts,
    next_vehicle_states,
    run_phased_transition,
)
from maritime_uav.envs.mission_scenario import MissionScenario
from maritime_uav.envs.physical_env import PropulsionSample, _add_energy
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
        outcome = run_phased_transition(host, action, trial, state.step)
        vehicles, arrived = next_vehicle_states(
            state.uavs, action, outcome.failed_phase, outcome.packets
        )
        visits = apply_arrival_counts(state.visit_counts, arrived)
        cumulative = _add_energy(continuation.cumulative, outcome.energy)
        updated = BranchContinuation(
            world=trial.world,
            obs_wind=trial.obs_wind,
            obs_radar=trial.obs_radar,
            obs_pilot=trial.obs_pilot,
            cumulative=cumulative,
        )
        failure = outcome.failures[0] if outcome.failures else None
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
            terminated=not any(uav.mode is UAVMode.ON_MISSION for uav in vehicles),
            failure=failure,
        )
        limit = self.scenario.physical.motion.max_motion_steps
        return TransitionSample(
            next_state=successor,
            observations=ObservationBatch(outcome.observations),
            reward=outcome.reward,
            terminated=successor.terminated,
            failure=failure,
            failures=outcome.failures,
            truncated=successor.step >= limit,
            delivered_bits=outcome.delivered_bits,
        )

    def log_likelihood(self, state: SimulatedState, observation: Observation) -> float:
        """Score ``observation`` at its sample time against this snapshot.

        ``received_time_s`` is not the sample time and does not change the
        score. The snapshot is the branch truth at ``state.time_s``. Stepping
        another copy does not move this snapshot, so a saved score stays put.
        Zero noise gives probability mass 1, hence log mass 0, when the value
        matches, and ``-inf`` when it does not.
        """

        if not isinstance(state, SimulatedState) or not isinstance(observation, Observation):
            raise TypeError("likelihood needs a SimulatedState and an Observation")
        continuation = state.continuation
        if not isinstance(continuation, BranchContinuation):
            raise ValueError("branch has no independent physical continuation")
        if observation.time_s is None or not math.isfinite(observation.time_s):
            return -math.inf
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
