"""Acceptance checks for likelihood sampling and one hand-sized information comparison.

The packet table, not a logged reward, sets the expected deliveries. The
active-refresh study remains the case with no extra on-time bits.
"""

from __future__ import annotations

import importlib.util
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from maritime_uav.core.types import BudgetStatus, MapLayerKind, PacketLocation, SenseRequest
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario
from maritime_uav.experiments.active_refresh import run_study
from maritime_uav.experiments.information_value import (
    HORIZON,
    MARGIN_DB,
    RICH_BUOY,
    RICH_PACKET,
    SERVICE,
    SURE_PACKET,
    run_information_study,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.planners.pomcpow import PomcpowPlanner, SearchBudget
from maritime_uav.world_models.generative_model import ExplicitGenerativeModel, public_transition_key

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "mission_helpers", ROOT / "tests" / "test_mission_delivery.py"
)
assert _SPEC is not None and _SPEC.loader is not None
mission = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mission)


def test_a_hundred_to_one_weight_enters_the_draw() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    planner = PomcpowPlanner(
        SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)),
        ExplicitGenerativeModel(scenario),
        _LegalProposal(),
        _budget(),
    )
    logs = (math.log(100.0), math.log(1.0))
    counts = [0, 0]
    rng = random.Random(0)
    for _ in range(4000):
        counts[planner.resample_index(logs, rng)] += 1
    assert counts[0] > 0
    assert counts[1] > 0
    assert counts[0] > 20 * counts[1]


def test_a_successful_pilot_and_an_empty_batch_reject_each_other() -> None:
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
    assert model.log_likelihood_batch(rich.next_state, (pilot,)) == 0.0
    assert model.log_likelihood_batch(rich.next_state, ()) == -math.inf
    assert model.log_likelihood_batch(missed.next_state, (pilot,)) == -math.inf
    assert model.log_likelihood_batch(missed.next_state, ()) == 0.0
    assert public_transition_key(rich.next_state) != public_transition_key(missed.next_state)


def test_collection_branches_offer_only_legal_actions() -> None:
    scenario = load_mission_scenario(ROOT / "configs" / "scenarios" / "mission_debug.yaml")
    real = ExplicitGenerativeModel(scenario)
    collect = mission.actions(
        mission.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
        mission.stay("uav_1"),
    )
    root = real.initial_state(seed=0, branch_id="root")
    success = real.step(root, collect, rng=random.Random(0))
    again = real.step(real.initial_state(seed=0, branch_id="again"), collect, rng=random.Random(0))
    initial = next(item for item in root.packets if item.packet_id == "pkt_a")
    failed_packets = tuple(
        initial if item.packet_id == "pkt_a" else item for item in again.next_state.packets
    )
    failure_state = replace(again.next_state, packets=failed_packets)
    failure = replace(again, next_state=failure_state, reward=0.0, delivered_bits=0)
    assert _packet(success.next_state, "pkt_a").location is PacketLocation.IN_UAV_CACHE
    assert _packet(failure.next_state, "pkt_a").location is PacketLocation.AT_BUOY
    assert public_transition_key(success.next_state) != public_transition_key(failure.next_state)

    class _Branches(ExplicitGenerativeModel):
        def __init__(self, loaded) -> None:
            super().__init__(loaded)
            self.calls = 0
            self.pending = [success, failure]

        def step(self, state, action, *, rng):
            self.calls += 1
            if self.calls in (1, 3):
                return self.pending.pop(0)
            return super().step(state, action, rng=rng)

    model = _Branches(scenario)
    live = PhasedMissionEnv(scenario)
    view = live.reset(seed=0)
    belief = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario)).initial_belief()
    proposal = _LegalProposal()
    budget = SearchBudget(
        queries=2,
        depth=2,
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
        proposal,
        budget,
    )
    planner.plan(belief, view.resources, view.risk)
    assert model.calls == 4
    assert planner.root is not None
    children = next(iter(planner.root.actions.values())).children
    assert len(children) == 2
    locations = set()
    for child in children:
        resources = child.belief.resources
        posterior = child.belief.posterior
        risk = child.belief.risk
        assert resources is not None and posterior is not None and risk is not None
        assert posterior.step == resources.step == risk.step
        assert risk.mission_status is BudgetStatus.NOT_ASSESSED
        packet = _packet(resources, "pkt_a")
        locations.add(packet.location)
        selected = tuple(child.belief.actions)
        assert selected
        for action in selected:
            vehicle = action.actions[0]
            if packet.location is PacketLocation.AT_BUOY:
                assert vehicle.upload_packet_ids == ()
            if packet.location is PacketLocation.IN_UAV_CACHE:
                assert vehicle.task_packet_id is None
    assert locations == {PacketLocation.AT_BUOY, PacketLocation.IN_UAV_CACHE}
    by_location = {item[0][1]: item[1] for item in proposal.seen if item[0][0] == 1}
    assert set(by_location) == {PacketLocation.AT_BUOY, PacketLocation.IN_UAV_CACHE}
    buoy_actions = by_location[PacketLocation.AT_BUOY]
    cache_actions = by_location[PacketLocation.IN_UAV_CACHE]
    assert any(item.actions[0].task_packet_id == "pkt_a" for item in buoy_actions)
    assert all(item.actions[0].upload_packet_ids == () for item in buoy_actions)
    assert any(item.actions[0].upload_packet_ids == ("pkt_a",) for item in cache_actions)
    assert all(item.actions[0].task_packet_id is None for item in cache_actions)


def test_one_pilot_changes_the_delivery_and_the_old_case_does_not() -> None:
    study = run_information_study()
    packets = {item.packet_id: item for item in study.scenario.packets}
    sure = packets[SURE_PACKET]
    rich = packets[RICH_PACKET]
    sure_reward = sure.size_bits * sure.importance
    rich_reward = rich.size_bits * rich.importance
    assert sure.deadline_step == 0
    assert rich.deadline_step == HORIZON - 1
    assert study.horizon == HORIZON
    assert study.margin_db == MARGIN_DB
    assert study.shore_home_snr_db > study.threshold_db > study.nominal_buoy_snr_db
    assert study.detour_masked.decision_residual_db is not None
    assert study.detour_fused.decision_residual_db is not None
    assert study.detour_masked.decision_residual_db < study.margin_db
    assert study.true_residual_db > study.margin_db
    assert study.detour_fused.decision_residual_db > study.margin_db
    assert study.nominal_buoy_snr_db + study.detour_masked.decision_residual_db < study.threshold_db
    assert study.nominal_buoy_snr_db + study.detour_fused.decision_residual_db > study.threshold_db
    assert study.direct.reward == sure_reward
    assert study.direct.delivered_bits == sure.size_bits
    assert study.direct.assignment == "upload_pkt_sure"
    assert study.direct.pilot_joules == 0.0
    assert study.detour_fused.reward == rich_reward
    assert study.detour_fused.delivered_bits == rich.size_bits
    assert study.detour_fused.assignment == "collect_pkt_rich"
    assert study.detour_fused.collects is True
    assert study.detour_masked.reward == 0.0
    assert study.detour_masked.delivered_bits == 0
    assert study.detour_masked.assignment == "idle"
    assert study.detour_masked.collects is False
    assert study.fused_minus_masked == rich_reward
    assert study.fused_minus_direct == rich_reward - sure_reward
    assert study.detour_fused.positions == study.detour_masked.positions
    assert study.detour_fused.pilot_joules == pytest.approx(study.detour_masked.pilot_joules)
    assert study.detour_fused.pilot_joules > 0.0
    assert len(study.direct.positions) == len(study.detour_fused.positions) == HORIZON
    assert all(item[0] == ("uav_0", 0, 0) for item in study.direct.positions)
    assert study.detour_fused.positions[0][0] == ("uav_0", SERVICE.row, SERVICE.col)
    assert study.detour_fused.positions[-1][0] == ("uav_0", 0, 0)
    for group in (study.direct, study.detour_fused, study.detour_masked):
        assert group.risk_status is BudgetStatus.NOT_ASSESSED
        assert all(len(step) == 2 for step in group.positions)
    for group in (study.detour_fused, study.detour_masked):
        assert group.decision_hypothesis == "configured_initial"
        assert dict(group.decision_energy_j)[RICH_BUOY] == study.scenario.buoy_energy_j
        live = dict(group.live_buoy_remaining_j)["buoy_rich"]
        assert live == pytest.approx(study.scenario.buoy_energy_j - group.pilot_joules)
        assert group.decision_energy_j != group.live_buoy_remaining_j
    control = run_study()
    assert control.choice == "direct"
    assert control.fused_minus_direct == 0.0
    assert control.fused_minus_masked == 300.0
    assert control.direct.reward == 400.0
    assert control.direct.delivered_bits == 200
    assert control.direct.assignment == "fixed_service"
    assert control.detour_use.reward == 400.0
    assert control.detour_use.delivered_bits == 200
    assert control.detour_use.assignment == "collect_pkt_b"
    assert control.detour_mask.reward == 100.0
    assert control.detour_mask.delivered_bits == 100
    assert control.detour_mask.assignment == "idle"
    assert control.planning_direct_reward == 1200.0
    assert control.planning_detour_reward == 600.0
    assert control.control_choice == "direct"


class _LegalProposal:
    """Offer the packet action that its current location allows."""

    def __init__(self) -> None:
        self.seen: list[tuple[tuple[int, PacketLocation], tuple]] = []

    def propose(self, belief, resources, risk):
        if belief.step != resources.step or risk.step != resources.step:
            raise AssertionError("belief, resources, and risk are not on the same step")
        if risk.mission_status is not BudgetStatus.NOT_ASSESSED:
            raise AssertionError("search changed the mission-risk status")
        packet = _packet(resources, "pkt_a")
        stay = mission.actions(mission.stay("uav_0"), mission.stay("uav_1"))
        if packet.location is PacketLocation.AT_BUOY:
            offered = (
                mission.actions(
                    mission.stay("uav_0", task="pkt_a", sense=SenseRequest.WIND),
                    mission.stay("uav_1"),
                ),
                stay,
            )
        elif packet.location is PacketLocation.IN_UAV_CACHE:
            offered = (
                mission.actions(
                    mission.stay("uav_0", uploads=("pkt_a",)),
                    mission.stay("uav_1"),
                ),
                stay,
            )
        else:
            offered = (stay,)
        self.seen.append(((resources.step, packet.location), offered))
        return offered


def _budget() -> SearchBudget:
    return SearchBudget(
        queries=2,
        depth=2,
        particles=1,
        discount=1.0,
        exploration=1.0,
        k_action=1.0,
        alpha_action=0.0,
        k_observation=1.0,
        alpha_observation=0.0,
        seed=0,
    )


def _packet(state, packet_id: str):
    return next(item for item in state.packets if item.packet_id == packet_id)
