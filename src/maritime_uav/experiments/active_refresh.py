"""Paired check that one detour pilot can change the later assignment.

Both detour groups fly the same cells, draw the same physical randomness, and
pay for the same pilot. They then call one decision function. The masked
group gives that function the belief with the new pilot removed. The direct
group has the same horizon and may send the second UAV to the service cell
without a pilot. The opening route comparison uses public prior seeds, not
the live scenario seed. Reward is the on-time shore delivery and nothing else.

Seed 25, the 60 dB extra buoy loss, and the one-million-second residual time
scale are fixed scenario settings. They are not a measured sea state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

from maritime_uav.core.types import (
    BeliefState,
    GridCoord,
    JointAction,
    Move,
    ObservationBatch,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    TaskResourceState,
    UAVAction,
    VisitCount,
)
from maritime_uav.demand.demand_predictor import RouteDemandPredictor
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario
from maritime_uav.envs.mission_scenario import MissionScenario, PacketSpec
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.runners import assimilate_step
from maritime_uav.world_models.generative_model import ExplicitGenerativeModel

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = ROOT / "configs" / "scenarios" / "active_refresh.yaml"
DECISION_STEP = 3
DECISION_DRAW = 0
HORIZON = 10
# Public prior draws. They are not the live evaluation seed.
PLANNING_SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True, slots=True)
class GroupResult:
    """One executed policy, live or inside the world model."""

    name: str
    reward: float
    delivered_bits: int
    assignment: str
    positions: tuple[tuple[tuple[str, int, int], ...], ...]
    pilot_joules: float
    propulsion_j: tuple[tuple[str, float, float, float], ...]
    residual_after_pilot: tuple[tuple[str, float], ...]
    masked_residual_after_pilot: tuple[tuple[str, float], ...]
    route_ids_after_departure: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RefreshStudy:
    """The useful triple, the opening route choice, and the tight-deadline control."""

    choice: str
    direct: GroupResult
    detour_use: GroupResult
    detour_mask: GroupResult
    control_choice: str
    control_direct_reward: float
    control_direct_bits: int
    control_forced_reward: float
    control_forced_bits: int
    demand_route_ids: tuple[tuple[int, int, tuple[str, ...], float], ...]
    fused_minus_masked: float
    fused_minus_direct: float
    planning_seeds: tuple[int, ...]
    planning_direct_reward: float
    planning_detour_reward: float


def load_refresh_scenario() -> MissionScenario:
    return load_mission_scenario(SCENARIO)


def tight_deadline(scenario: MissionScenario) -> MissionScenario:
    """Direct still delivers ``pkt_a``. The detour's later service is late."""

    packets = tuple(
        replace(item, deadline_step=3 if item.packet_id == "pkt_a" else 1)
        if isinstance(item, PacketSpec)
        else item
        for item in scenario.packets
    )
    return replace(scenario, packets=packets)


def run_study(scenario: MissionScenario | None = None) -> RefreshStudy:
    loaded = load_refresh_scenario() if scenario is None else scenario
    control = tight_deadline(loaded)
    choice, plan_direct, plan_detour = _choose(loaded)
    direct = _run(loaded, "direct")
    detour_use = _run(loaded, "detour_use")
    detour_mask = _run(loaded, "detour_mask")
    return RefreshStudy(
        choice=choice,
        direct=direct,
        detour_use=detour_use,
        detour_mask=detour_mask,
        control_choice=_choose(control)[0],
        control_direct_reward=_run(control, "direct").reward,
        control_direct_bits=_run(control, "direct").delivered_bits,
        control_forced_reward=_run(control, "detour_adaptive").reward,
        control_forced_bits=_run(control, "detour_adaptive").delivered_bits,
        demand_route_ids=_demand_rows(loaded),
        fused_minus_masked=detour_use.reward - detour_mask.reward,
        fused_minus_direct=detour_use.reward - direct.reward,
        planning_seeds=PLANNING_SEEDS,
        planning_direct_reward=plan_direct,
        planning_detour_reward=plan_detour,
    )


def _choose(scenario: MissionScenario) -> tuple[str, float, float]:
    """Pair each public prior seed across the two routes.

    The live scenario seed is not one of these draws. A tie keeps the direct
    route. The totals are sums of on-time delivery reward.
    """

    direct_total = 0.0
    detour_total = 0.0
    for seed in PLANNING_SEEDS:
        direct_total += _run(scenario, "direct", host="model", planning_seed=seed).reward
        detour_total += _run(
            scenario, "detour_adaptive", host="model", planning_seed=seed
        ).reward
    if detour_total > direct_total:
        return "detour", direct_total, detour_total
    return "direct", direct_total, detour_total


def _run(
    scenario: MissionScenario,
    policy: str,
    host: str = "live",
    planning_seed: int | None = None,
) -> GroupResult:
    rollout = _Rollout(scenario, host, planning_seed)
    assignment = "fixed_service" if policy == "direct" else "idle"
    collect = False
    residual: tuple[tuple[str, float], ...] = ()
    masked_residual: tuple[tuple[str, float], ...] = ()
    departed: tuple[str, ...] = ()
    for index in range(HORIZON):
        if policy in {"detour_use", "detour_mask", "detour_adaptive"} and index == DECISION_STEP:
            source = rollout.masked if policy == "detour_mask" else rollout.belief
            collect = rollout.predicts_collection(source)
            assignment = "collect_pkt_b" if collect else "idle"
        action = _action(policy, index, rollout.resources().packets, collect)
        rollout.step_once(action)
        if index == 0 and policy.startswith("detour"):
            departed = _route_ids(rollout.resources())
        if index + 1 == DECISION_STEP:
            residual = _residual_pair(rollout.belief)
            masked_residual = _residual_pair(rollout.masked)
    propulsion = rollout.propulsion()
    return GroupResult(
        name=policy,
        reward=rollout.reward,
        delivered_bits=rollout.bits,
        assignment=assignment,
        positions=tuple(rollout.positions),
        pilot_joules=rollout.pilot_joules,
        propulsion_j=propulsion,
        residual_after_pilot=residual,
        masked_residual_after_pilot=masked_residual,
        route_ids_after_departure=departed,
    )


class _Rollout:
    def __init__(
        self,
        scenario: MissionScenario,
        host: str,
        planning_seed: int | None = None,
    ) -> None:
        self.scenario = scenario
        self.host = host
        self.mapper = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))
        self.belief = self.mapper.initial_belief()
        self.masked = self.belief
        self.model = ExplicitGenerativeModel(scenario)
        self.reward = 0.0
        self.bits = 0
        self.positions: list[tuple[tuple[str, int, int], ...]] = []
        self.pilot_joules = 0.0
        self._events: tuple[object, ...] = ()
        seed = scenario.physical.motion.seed if planning_seed is None else planning_seed
        if host == "live":
            self.env = PhasedMissionEnv(scenario)
            self.view = self.env.reset(seed=seed)
            self.state = None
            self.rng = None
        else:
            self.env = None
            self.view = None
            self.rng = random.Random(seed)
            self.state = self.model.initial_state(seed=seed, branch_id=f"choice-{host}")

    def resources(self) -> TaskResourceState:
        if self.view is not None:
            return self.view.resources
        assert self.state is not None
        return TaskResourceState(
            self.state.step,
            self.state.uavs,
            self.state.packets,
            self.scenario.candidate_routes,
            self.state.visit_counts,
        )

    def step_once(self, action: JointAction) -> None:
        if self.env is not None:
            result = self.env.step(action)
            observations = result.observations
            self.reward += result.reward
            self.bits += result.delivered_bits
            self.view = result.view
            self._events = self.env.comm_events()
        else:
            assert self.state is not None and self.rng is not None
            sample = self.model.step(self.state, action, rng=self.rng)
            observations = sample.observations
            self.reward += sample.reward
            self.bits += sample.delivered_bits
            self.state = sample.next_state
            self._events = ()
        resources = self.resources()
        target = resources.step * self.mapper.prior.decision_period_s
        self.belief = assimilate_step(
            self.mapper,
            self.belief,
            observations,
            next_step=resources.step,
            next_time_s=target,
        )
        kept = tuple(
            item for item in observations.observations if item.source is not ObservationSource.COMM_PILOT
        )
        self.masked = assimilate_step(
            self.mapper,
            self.masked,
            ObservationBatch(kept),
            next_step=resources.step,
            next_time_s=target,
        )
        self.positions.append(
            tuple((item.uav_id, item.cell.row, item.cell.col) for item in resources.uavs)
        )
        self.pilot_joules += sum(
            float(event.energy_j) for event in self._events if getattr(event, "kind", "") == "pilot"
        )

    def predicts_collection(self, belief: BeliefState | None = None) -> bool:
        """Predict whether one collect of ``pkt_b`` leaves it in cache.

        ``belief`` is the only map input. The masked and fused groups pass
        different beliefs into this same function.
        """

        resources = self.resources()
        packet = next(item for item in resources.packets if item.packet_id == "pkt_b")
        if packet.location is not PacketLocation.AT_BUOY:
            return False
        action = _action("detour_use", resources.step, resources.packets, True)
        energy = {spec.buoy_id: self.scenario.buoy_energy_j for spec in self.scenario.physical.buoys}
        branch = self.model.branch_from_belief(
            self.belief if belief is None else belief,
            resources,
            rng=random.Random(DECISION_DRAW),
            buoy_energy_j=energy,
            hypothesis="configured_initial",
            branch_id="decision",
        )
        sample = self.model.step(branch, action, rng=random.Random(DECISION_DRAW))
        return any(
            item.packet_id == "pkt_b" and item.location is PacketLocation.IN_UAV_CACHE
            for item in sample.next_state.packets
        )

    def propulsion(self) -> tuple[tuple[str, float, float, float], ...]:
        if self.env is not None:
            cumulative = self.env.propulsion_report().cumulative
            return tuple(
                (item.uav_id, item.move_j, item.sense_j, item.communicate_j) for item in cumulative
            )
        assert self.state is not None
        return self.state.cumulative_energy


def _action(policy: str, step_index: int, packets: tuple[object, ...], collect: bool) -> JointAction:
    idle = (Move.STAY, None, None, ())
    if policy == "direct":
        uav_0 = (
            (Move.EAST, None, None, ()),
            (Move.EAST, _claim(packets, "pkt_a"), None, ()),
            (Move.WEST, None, None, ()),
            (Move.WEST, None, None, _upload(packets, "pkt_a")),
        )
        # The second UAV gets the service cell once the first UAV leaves it.
        # This attempt does not require a pilot.
        uav_1 = (
            idle,
            idle,
            (Move.NORTH, None, None, ()),
            (Move.STAY, _claim(packets, "pkt_b"), None, ()),
            (Move.STAY, None, None, _upload(packets, "pkt_b")),
            (Move.SOUTH, None, None, ()),
        )
        left = uav_0[step_index] if step_index < len(uav_0) else idle
        right = uav_1[step_index] if step_index < len(uav_1) else idle
        return _joint(left, right)
    plans = (
        ((Move.SOUTH, None, None, ()), (Move.STAY, None, None, ())),
        ((Move.EAST, None, None, ()), (Move.STAY, None, None, ())),
        ((Move.EAST, None, "buoy_b", ()), (Move.NORTH, None, None, ())),
        (
            (Move.WEST, None, None, ()),
            (Move.STAY, _claim(packets, "pkt_b") if collect else None, None, ()),
        ),
        (
            (Move.WEST, None, None, ()),
            (Move.STAY, None, None, _upload(packets, "pkt_b") if collect else ()),
        ),
        ((Move.NORTH, None, None, ()), (Move.SOUTH, None, None, ())),
        ((Move.EAST, None, None, ()), (Move.STAY, None, None, ())),
        ((Move.EAST, _claim(packets, "pkt_a"), None, ()), (Move.STAY, None, None, ())),
        ((Move.WEST, None, None, ()), (Move.STAY, None, None, ())),
        ((Move.WEST, None, None, _upload(packets, "pkt_a")), (Move.STAY, None, None, ())),
    )
    return _joint(*plans[step_index])


def _claim(packets: tuple[object, ...], packet_id: str) -> str | None:
    packet = next(item for item in packets if item.packet_id == packet_id)
    if packet.location is PacketLocation.AT_BUOY:
        return packet_id
    return None


def _upload(packets: tuple[object, ...], packet_id: str) -> tuple[str, ...]:
    packet = next(item for item in packets if item.packet_id == packet_id)
    if packet.location is PacketLocation.IN_UAV_CACHE:
        return (packet_id,)
    return ()


def _joint(uav_0: tuple[object, ...], uav_1: tuple[object, ...]) -> JointAction:
    return JointAction((_vehicle("uav_0", uav_0), _vehicle("uav_1", uav_1)))


def _vehicle(uav_id: str, plan: tuple[object, ...]) -> UAVAction:
    move, task, pilot, uploads = plan
    sense = SenseRequest.PILOT if pilot is not None else SenseRequest.NONE
    return UAVAction(
        uav_id,
        move,  # type: ignore[arg-type]
        task,  # type: ignore[arg-type]
        sense,
        pilot,  # type: ignore[arg-type]
        uploads,  # type: ignore[arg-type]
    )


def _residual_pair(belief: BeliefState) -> tuple[tuple[str, float], ...]:
    field = next(
        item
        for item in belief.link_fields
        if item.direction == "buoy_to_uav" and item.remote_id == "buoy_b"
    )
    wanted = (GridCoord(1, 2), GridCoord(0, 2))
    return tuple(
        (f"{cell.row},{cell.col}", float(field.mean_db[field.cells.index(cell)])) for cell in wanted
    )


def _route_ids(resources: TaskResourceState) -> tuple[str, ...]:
    forecast = RouteDemandPredictor().predict(
        BeliefState(resources.step, (), (), (), ()), resources
    )
    found: list[str] = []
    for record in forecast:
        for use in record.uses:
            if use.route_id not in found:
                found.append(use.route_id)
    return tuple(found)


def _demand_rows(
    scenario: MissionScenario,
) -> tuple[tuple[int, int, tuple[str, ...], float], ...]:
    env = PhasedMissionEnv(scenario)
    view = env.reset(seed=scenario.physical.motion.seed)
    resources = replace(view.resources, visit_counts=(VisitCount(GridCoord(1, 1), 4),))
    forecast = RouteDemandPredictor(history_weight=1.0).predict(
        BeliefState(0, (), (), (), ()), resources
    )
    rows = []
    for record in forecast:
        if record.cell in (GridCoord(1, 0), GridCoord(1, 1), GridCoord(1, 2), GridCoord(0, 2)):
            rows.append(
                (
                    record.cell.row,
                    record.cell.col,
                    record.supporting_route_ids,
                    record.history_demand,
                )
            )
    return tuple(rows)
