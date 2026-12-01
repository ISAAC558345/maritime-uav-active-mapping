"""Paired active-refresh check.

Expected deliveries are the packet table: 100 bits at importance 1 is reward
100, and 100 bits at importance 3 is reward 300. The pilot reply is 1 W for
0.2 s, hence 0.2 J. Those figures are not read back out of the rollout.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from maritime_uav.experiments.active_refresh import (
    PLANNING_SEEDS,
    _Rollout,
    _choose,
    _run,
    load_refresh_scenario,
    run_study,
)


def test_paired_refresh_changes_only_the_later_assignment() -> None:
    scenario = load_refresh_scenario()
    packets = {item.packet_id: item for item in scenario.packets}
    assert packets["pkt_a"].size_bits == 100
    assert packets["pkt_a"].importance == 1.0
    assert packets["pkt_b"].size_bits == 100
    assert packets["pkt_b"].importance == 3.0
    direct_route = next(item for item in scenario.candidate_routes if item.route_id == "direct_1_3_2")
    detour_route = next(item for item in scenario.candidate_routes if item.route_id == "detour_1_4_5_6_2")
    assert [(cell.row, cell.col) for cell in direct_route.cells[:3]] == [(0, 0), (0, 1), (0, 2)]
    assert [(cell.row, cell.col) for cell in detour_route.cells] == [
        (0, 0),
        (1, 0),
        (1, 1),
        (1, 2),
        (0, 2),
    ]

    study = run_study(scenario)
    assert study.choice == "direct"
    assert len(study.direct.positions) == len(study.detour_use.positions) == 10
    assert study.direct.positions[2][1] == ("uav_1", 0, 2)
    assert study.direct.reward == 400.0
    assert study.direct.delivered_bits == 200
    assert study.direct.assignment == "fixed_service"
    assert study.detour_use.reward == 400.0
    assert study.detour_use.delivered_bits == 200
    assert study.detour_use.assignment == "collect_pkt_b"
    assert study.detour_mask.reward == 100.0
    assert study.detour_mask.delivered_bits == 100
    assert study.detour_mask.assignment == "idle"
    assert study.fused_minus_masked == 300.0
    assert study.fused_minus_direct == 0.0
    assert study.planning_seeds == PLANNING_SEEDS
    assert scenario.physical.motion.seed not in PLANNING_SEEDS
    assert study.planning_direct_reward == 1200.0
    assert study.planning_detour_reward == 600.0
    assert study.detour_use.positions == study.detour_mask.positions
    assert study.direct.pilot_joules == 0.0
    assert study.detour_use.pilot_joules == pytest.approx(0.2)
    assert study.detour_mask.pilot_joules == pytest.approx(0.2)
    assert study.detour_use.residual_after_pilot[0][0] == "1,2"
    assert study.detour_use.residual_after_pilot[0][1] > 15.0
    assert study.detour_use.residual_after_pilot[1][0] == "0,2"
    assert study.detour_use.residual_after_pilot[1][1] > 8.0
    assert study.detour_mask.masked_residual_after_pilot == (("1,2", 0.0), ("0,2", 0.0))
    assert "direct_1_3_2" not in study.detour_use.route_ids_after_departure
    assert "detour_1_4_5_6_2" in study.detour_use.route_ids_after_departure
    demand = { (row, col): (routes, history) for row, col, routes, history in study.demand_route_ids }
    assert "detour_1_4_5_6_2" in demand[(1, 1)][0]
    assert demand[(1, 1)][1] == 4.0
    assert study.control_choice == "direct"
    assert study.control_direct_reward == 100.0
    assert study.control_direct_bits == 100
    assert study.control_forced_reward == 0.0
    assert study.control_forced_bits == 0
    use_move = tuple(item[1] for item in study.detour_use.propulsion_j)
    mask_move = tuple(item[1] for item in study.detour_mask.propulsion_j)
    assert use_move == mask_move
    assert use_move[0] > 0.0


def test_both_detour_groups_obey_one_refusing_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Rollout, "predicts_collection", lambda self, belief=None: False)
    scenario = load_refresh_scenario()
    use = _run(scenario, "detour_use")
    mask = _run(scenario, "detour_mask")
    assert use.assignment == "idle"
    assert mask.assignment == "idle"
    assert use.reward == 100.0
    assert mask.reward == 100.0
    assert use.delivered_bits == 100
    assert mask.delivered_bits == 100
    assert use.positions == mask.positions
    assert use.pilot_joules == pytest.approx(0.2)
    assert mask.pilot_joules == pytest.approx(0.2)


def test_opening_choice_ignores_the_live_seed() -> None:
    scenario = load_refresh_scenario()
    shifted = replace(
        scenario,
        physical=replace(
            scenario.physical,
            motion=replace(scenario.physical.motion, seed=8),
        ),
    )
    assert shifted.physical.motion.seed not in PLANNING_SEEDS
    assert _choose(scenario) == _choose(shifted)
