"""Finite-budget particle search on the debug mission.

The packet table says 100 bits at importance 2 are worth 200 when they reach
shore on time. The search budget below is a test setting, not a paper value.
"""

from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

import pytest

from dataclasses import replace

from maritime_uav.core.types import (
    BudgetStatus,
    JointAction,
    MapLayerKind,
    PacketLocation,
    SenseRequest,
    UAVMode,
)
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.planners.pomcpow import PomcpowPlanner, SearchBudget, normalized_log_weights
from maritime_uav.runners import assimilate_step
from maritime_uav.world_models.generative_model import ExplicitGenerativeModel

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "mission_helpers", ROOT / "tests" / "test_mission_delivery.py"
)
assert _SPEC is not None and _SPEC.loader is not None
mission = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mission)


class _PacketProposal:
    """Offer collection, upload, or a stay, according to the visible packet."""

    def propose(self, belief, resources, risk) -> tuple[JointAction, ...]:
        if belief.step != resources.step or risk.step != resources.step:
            raise AssertionError("belief, resources, and risk are not on the same step")
        if risk.mission_status is not BudgetStatus.NOT_ASSESSED:
            raise AssertionError("search changed the mission-risk status")
        packet = next(item for item in resources.packets if item.packet_id == "pkt_a")
        stay = mission.actions(mission.stay("uav_0"), mission.stay("uav_1"))
        if packet.location is PacketLocation.AT_BUOY:
            collect = mission.actions(
                mission.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
                mission.stay("uav_1"),
            )
            return (collect, stay)
        if packet.location is PacketLocation.IN_UAV_CACHE:
            upload = mission.actions(
                mission.stay("uav_0", uploads=("pkt_a",)),
                mission.stay("uav_1"),
            )
            return (upload, stay)
        return (stay,)


def _budget() -> SearchBudget:
    return SearchBudget(
        queries=30,
        depth=2,
        particles=2,
        discount=1.0,
        exploration=1.0,
        k_action=2.0,
        alpha_action=0.5,
        k_observation=1.0,
        alpha_observation=0.5,
        seed=0,
    )


def test_search_prefers_the_delivery_and_leaves_the_live_mission() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=4)
    before = live.mission_snapshot()
    assert view.risk.mission_status is BudgetStatus.NOT_ASSESSED
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    model = ExplicitGenerativeModel(scenario)
    planner = PomcpowPlanner(
        belief_map=SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        world_model=model,
        proposal=_PacketProposal(),
        budget=_budget(),
    )
    chosen = planner.plan(belief, view.resources, view.risk)
    assert live.mission_snapshot() == before
    assert view.risk.mission_status is BudgetStatus.NOT_ASSESSED
    assert chosen.actions[0].task_packet_id == "pkt_a"
    spec = next(item for item in scenario.packets if item.packet_id == "pkt_a")
    hand = spec.size_bits * spec.importance
    upload = mission.actions(
        mission.stay("uav_0", uploads=("pkt_a",)),
        mission.stay("uav_1"),
    )
    first = model.step(model.initial_state(seed=4, branch_id="hand"), chosen, rng=random.Random(0))
    second = model.step(first.next_state, upload, rng=random.Random(0))
    assert first.reward == 0.0
    assert second.reward == hand
    other = PhasedMissionEnv(scenario)
    other_view = other.reset(seed=7)
    other_planner = PomcpowPlanner(
        belief_map=SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        world_model=ExplicitGenerativeModel(scenario),
        proposal=_PacketProposal(),
        budget=_budget(),
    )
    other_chosen = other_planner.plan(belief, other_view.resources, other_view.risk)
    assert other_chosen == chosen
    assert planner.root is not None
    means = {
        action.actions[0].task_packet_id: planner.root.actions[action].total / planner.root.actions[action].visits
        for action in planner.root.actions
    }
    assert means["pkt_a"] > means[None]
    assert means[None] == 0.0
    collect = next(action for action in planner.root.actions if action.actions[0].task_packet_id == "pkt_a")
    node = planner.root.actions[collect]
    cap = max(1, math.floor(1.0 * node.visits**0.5))
    assert 1 <= len(node.children) <= cap
    assert len(node.children) < node.visits


def test_zero_likelihood_weight_is_not_normalized() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    model = ExplicitGenerativeModel(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.PILOT, pilot="buoy_a"),
        mission.stay("uav_1"),
    )
    rich = model.step(model.initial_state(seed=0, branch_id="rich"), action, rng=random.Random(0))
    pilot = next(item for item in rich.observations.observations if item.layer is MapLayerKind.LINK)
    poor = model.branch_from_belief(
        belief,
        view.resources,
        rng=random.Random(0),
        buoy_energy_j={"buoy_a": 0.0, "buoy_b": 10000.0},
        hypothesis="configured_initial",
        branch_id="poor",
    )
    missed = model.step(poor, action, rng=random.Random(0))
    planner = PomcpowPlanner(
        SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        model,
        _PacketProposal(),
        _budget(),
    )
    assert planner.observation_weight(rich.next_state, (pilot,)) == 1.0
    assert planner.observation_weight(missed.next_state, (pilot,)) == 0.0
    assert planner.normalized_likelihoods((missed.next_state, missed.next_state), (pilot,)) is None
    assert planner.normalized_likelihoods((rich.next_state, missed.next_state), (pilot,)) == (1.0, 0.0)


def test_an_impossible_reused_observation_is_not_added() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    model = ExplicitGenerativeModel(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    action = mission.actions(
        mission.stay("uav_0", sense=SenseRequest.PILOT, pilot="buoy_a"),
        mission.stay("uav_1"),
    )
    rich = model.step(model.initial_state(seed=0, branch_id="rich"), action, rng=random.Random(0))
    poor = model.branch_from_belief(
        belief,
        view.resources,
        rng=random.Random(0),
        buoy_energy_j={"buoy_a": 0.0, "buoy_b": 10000.0},
        hypothesis="configured_initial",
        branch_id="poor",
    )
    missed = model.step(poor, action, rng=random.Random(0))

    class _Scripted(ExplicitGenerativeModel):
        def step(self, state, action, *, rng):
            del state, action, rng
            return self._pending.pop(0)

    scripted = _Scripted(scenario)
    scripted._pending = [rich, missed]
    budget = SearchBudget(
        queries=2,
        depth=1,
        particles=1,
        discount=1.0,
        exploration=1.0,
        k_action=1.0,
        alpha_action=0.0,
        k_observation=1.0,
        alpha_observation=0.0,
        seed=0,
    )
    planner = PomcpowPlanner(
        SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        scripted,
        _PacketProposal(),
        budget,
    )
    planner.plan(belief, view.resources, view.risk)
    assert planner.root is not None
    children = next(iter(planner.root.actions.values())).children
    assert len(children) == 2
    assert children[0].public_key != children[1].public_key
    stored = [particle for child in children for particle in child.belief.particles]
    assert stored == [rich.next_state, missed.next_state]


def test_a_failed_fleet_is_not_searched_further() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")

    class _Stop(ExplicitGenerativeModel):
        def __init__(self, loaded) -> None:
            super().__init__(loaded)
            self.calls = 0

        def step(self, state, action, *, rng):
            self.calls += 1
            sample = super().step(state, action, rng=rng)
            stopped = replace(
                sample.next_state,
                terminated=True,
                uavs=tuple(replace(uav, mode=UAVMode.FAILED) for uav in sample.next_state.uavs),
            )
            return replace(sample, next_state=stopped, terminated=True)

    model = _Stop(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    budget = SearchBudget(
        queries=2,
        depth=3,
        particles=1,
        discount=1.0,
        exploration=1.0,
        k_action=1.0,
        alpha_action=0.0,
        k_observation=1.0,
        alpha_observation=0.0,
        seed=0,
    )
    planner = PomcpowPlanner(
        SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        model,
        _PacketProposal(),
        budget,
    )
    planner.plan(belief, view.resources, view.risk)
    assert model.calls == 2


def test_log_domain_keeps_both_positive_weights() -> None:
    weights = normalized_log_weights((math.log(100.0), math.log(1.0)))
    assert weights == pytest.approx((100.0 / 101.0, 1.0 / 101.0))
    assert normalized_log_weights((-math.inf, -math.inf)) is None


def test_replanning_requires_the_named_buoy_energy() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    collected = live.step(
        mission.actions(
            mission.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
            mission.stay("uav_1"),
        )
    )
    mapper = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))
    belief = assimilate_step(
        mapper,
        mapper.initial_belief(),
        collected.observations,
        next_step=collected.view.resources.step,
        next_time_s=collected.view.resources.step * mapper.prior.decision_period_s,
    )
    planner = PomcpowPlanner(mapper, ExplicitGenerativeModel(scenario), _PacketProposal(), _budget())
    before = live.mission_snapshot()
    with pytest.raises(ValueError, match="explicit buoy energy"):
        planner.plan(belief, collected.view.resources, collected.view.risk)
    planner.plan(
        belief,
        collected.view.resources,
        collected.view.risk,
        buoy_energy_j={"buoy_a": 5000.0, "buoy_b": 10000.0},
        energy_hypothesis="after_collect",
    )
    assert live.mission_snapshot() == before
    assert planner.energy_hypothesis == "after_collect"
    assert planner.root is not None
    assert planner.root.particles[0].buoy_energy_hypothesis == "after_collect"
    assert planner.root.particles[0].buoy_energy_j == (("buoy_a", 5000.0), ("buoy_b", 10000.0))
    assert collected.view.risk.mission_status is BudgetStatus.NOT_ASSESSED


def test_budget_rejects_a_boolean_and_a_blank_limit() -> None:
    with pytest.raises(ValueError):
        SearchBudget(True, 2, 2, 1.0, 1.0, 2.0, 0.5, 1.0, 0.5, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PomcpowPlanner(None, None, None, budget=None)  # type: ignore[arg-type]
