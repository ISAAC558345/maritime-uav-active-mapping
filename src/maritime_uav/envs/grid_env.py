"""Deterministic two-UAV grid motion.

Both vehicles commit from the same previous positions. ``is_legal_move`` only
checks side-adjacency. Bounds, blocked cells, and joint conflicts are checked
here and do not advance the episode when they fail.

The stage does not sense, communicate, filter a map, consume physical energy,
or assess flight risk. Battery is the configured placeholder copied forward.
Delivery reward is 0 because nothing is delivered. Reaching the shore cell
does not end the mission or count as landing. A committed move into a
different cell records one arrival. Staying and a rejected action do not.
"""

from __future__ import annotations

import random
from dataclasses import replace

from maritime_uav.core.types import (
    CONFIRMED_MISSION_RISK_LIMIT,
    MOVE_DELTAS,
    BeliefState,
    BudgetStatus,
    DecisionView,
    EnvironmentStep,
    GridCoord,
    JointAction,
    Move,
    ObservationBatch,
    RiskBudget,
    SenseRequest,
    TaskResourceState,
    UAVAction,
    UAVMode,
    UAVState,
    VisitCount,
)
from maritime_uav.envs.errors import EpisodeClosedError, IllegalActionError
from maritime_uav.envs.scenario import MotionScenario

_STRUCTURAL_REASONS = (
    "uav_count",
    "duplicate_uav_id",
    "unknown_uav_id",
    "missing_uav_id",
    "invalid_move",
    "invalid_action_record",
    "invalid_action_container",
    "invalid_uav_id",
    "invalid_sense",
    "invalid_task",
    "invalid_pilot",
    "invalid_upload",
)


class GridMaritimeEnv:
    """Live discrete grid for two homogeneous UAVs."""

    def __init__(self, scenario: MotionScenario) -> None:
        if not isinstance(scenario, MotionScenario):
            raise TypeError("scenario must be a MotionScenario")
        self._scenario = scenario
        self._ready = False
        self._closed = False
        self._step = 0
        self._uavs: tuple[UAVState, ...] = ()
        self._trace: tuple[tuple[UAVState, ...], ...] = ()
        self._arrivals: dict[GridCoord, int] = {}
        self._rng = random.Random(0)

    @property
    def scenario(self) -> MotionScenario:
        return self._scenario

    @property
    def motion_trace(self) -> tuple[tuple[UAVState, ...], ...]:
        """Position snapshots after reset and after each committed step."""

        return self._trace

    def reset(self, *, seed: int | None = None) -> DecisionView:
        """Restore the motion snapshot and return the initial decision view.

        ``seed`` initializes only this environment's generator. Motion itself
        does not draw random numbers. The global random generator is not
        changed.
        """

        chosen = self._scenario.seed if seed is None else seed
        if type(chosen) is not int:
            raise TypeError("seed must be an int")
        self._rng = random.Random(chosen)
        battery = float(self._scenario.battery_placeholder)
        self._uavs = tuple(
            UAVState(
                uav_id=uav_id,
                cell=cell,
                battery=battery,
                cache=(),
                mode=UAVMode.ON_MISSION,
            )
            for uav_id, cell in self._scenario.uavs
        )
        self._step = 0
        self._ready = True
        self._closed = False
        self._arrivals = {}
        self._trace = (self._uavs,)
        return self._view()

    def check_action(self, action: JointAction) -> tuple[str, ...]:
        """Return rejection reasons without changing positions, time, or battery.

        An empty result means the action can be committed. This method does
        not assess flight risk or continuous separation.
        """

        self._require_open()
        if not isinstance(action, JointAction):
            raise TypeError("action must be a JointAction")
        return self._reasons(action)

    @property
    def mode(self) -> str:
        return "grid_motion"

    def decision_view(self) -> DecisionView:
        """Return the current public view without advancing the episode."""

        if not self._ready:
            raise EpisodeClosedError("Call reset before reading the decision view.")
        return self._view()

    def step(self, action: JointAction) -> EnvironmentStep:
        """Commit one simultaneous joint move, or reject it unchanged."""

        reasons = self.check_action(action)
        if reasons:
            raise IllegalActionError(reasons)
        self._apply_accepted_motion(action)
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

    def _apply_accepted_motion(self, action: JointAction) -> None:
        starts = {uav.uav_id: uav.cell for uav in self._uavs}
        targets = {
            item.uav_id: _destination(starts[item.uav_id], item.move)
            for item in action.actions
        }
        for uav in self._uavs:
            target = targets[uav.uav_id]
            if target != uav.cell:
                self._note_arrival(target)
        self._uavs = tuple(
            replace(uav, cell=targets[uav.uav_id]) for uav in self._uavs
        )
        self._step += 1
        self._trace = self._trace + (self._uavs,)

    def _note_arrival(self, cell: GridCoord) -> None:
        self._arrivals[cell] = self._arrivals.get(cell, 0) + 1

    def _visit_counts(self) -> tuple[VisitCount, ...]:
        ordered = sorted(self._arrivals.items(), key=lambda item: (item[0].row, item[0].col))
        return tuple(VisitCount(cell, count) for cell, count in ordered)

    def _require_open(self) -> None:
        if not self._ready or self._closed:
            raise EpisodeClosedError("Call reset before the next motion step.")

    def _reasons(self, action: JointAction) -> tuple[str, ...]:
        reasons: list[str] = []
        expected = self._scenario.uav_ids
        records = action.actions
        if not isinstance(records, tuple):
            return ("invalid_action_container",)
        seen: list[str] = []
        moves: dict[str, Move] = {}
        if len(records) != len(expected):
            reasons.append(
                f"uav_count: expected {len(expected)}, got {len(records)}"
            )
        for item in records:
            if not isinstance(item, UAVAction):
                reasons.append("invalid_action_record")
                continue
            uav_id = item.uav_id
            if type(uav_id) is not str or not uav_id:
                reasons.append("invalid_uav_id")
                label = "?"
                uav_id = ""
            else:
                label = uav_id
                if uav_id in seen:
                    reasons.append(f"duplicate_uav_id:{uav_id}")
                seen.append(uav_id)
                if uav_id not in expected:
                    reasons.append(f"unknown_uav_id:{uav_id}")
            move = item.move
            if not isinstance(move, Move):
                reasons.append(f"invalid_move:{label}")
            elif uav_id in expected and uav_id not in moves:
                moves[uav_id] = move
            sense = item.sense
            if not isinstance(sense, SenseRequest):
                reasons.append(f"invalid_sense:{label}")
            elif sense is not SenseRequest.NONE:
                reasons.append(f"unsupported_sense:{label}:{sense.value}")
            _optional_id(
                reasons,
                label,
                item.task_packet_id,
                "invalid_task",
                "unsupported_task",
            )
            _optional_id(
                reasons,
                label,
                item.pilot_buoy_id,
                "invalid_pilot",
                "unsupported_pilot",
            )
            uploads = item.upload_packet_ids
            if not isinstance(uploads, tuple) or any(
                type(part) is not str or not part for part in uploads
            ):
                reasons.append(f"invalid_upload:{label}")
            elif uploads:
                reasons.append(f"unsupported_upload:{label}")
        for uav_id in expected:
            if uav_id not in seen:
                reasons.append(f"missing_uav_id:{uav_id}")
        if any(reason.startswith(_STRUCTURAL_REASONS) for reason in reasons):
            return tuple(reasons)
        if any(uav_id not in moves for uav_id in expected):
            return tuple(reasons)

        starts = {uav.uav_id: uav.cell for uav in self._uavs}
        targets = {
            uav_id: _destination(starts[uav_id], moves[uav_id]) for uav_id in expected
        }
        blocked = set(self._scenario.blocked_cells)
        for uav_id in expected:
            target = targets[uav_id]
            if not _in_grid(self._scenario, target):
                reasons.append(f"out_of_bounds:{uav_id}:{target.row},{target.col}")
            elif target in blocked:
                reasons.append(f"blocked_cell:{uav_id}:{target.row},{target.col}")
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
            other_stays = targets[other] == starts[other]
            enters_other = targets[mover] == starts[other]
            if other_stays and enters_other and starts[mover] != starts[other]:
                reasons.append(f"enter_occupied_stay:{mover}:{other}")
        return tuple(reasons)

    def _view(self) -> DecisionView:
        step = self._step
        return DecisionView(
            belief=BeliefState(
                step=step,
                wind=(),
                buoys=(),
                links=(),
                seen_observation_ids=(),
            ),
            resources=TaskResourceState(
                step=step,
                uavs=self._uavs,
                packets=(),
                routes=self._scenario.routes,
                visit_counts=self._visit_counts(),
            ),
            risk=RiskBudget(
                step=step,
                mission_risk_limit=CONFIRMED_MISSION_RISK_LIMIT,
                remaining_mission_risk=CONFIRMED_MISSION_RISK_LIMIT,
                mission_status=BudgetStatus.NOT_ASSESSED,
                survivor_conditional_risk_limit=None,
                survivor_conditional_risk=None,
                survivor_status=BudgetStatus.NOT_CONFIGURED,
            ),
        )


def _optional_id(
    reasons: list[str],
    label: str,
    value: object,
    invalid: str,
    unsupported: str,
) -> None:
    if value is None:
        return
    if type(value) is not str or not value:
        reasons.append(f"{invalid}:{label}")
        return
    reasons.append(f"{unsupported}:{label}")


def _destination(origin: GridCoord, move: Move) -> GridCoord:
    row_delta, col_delta = MOVE_DELTAS[move]
    return GridCoord(origin.row + row_delta, origin.col + col_delta)


def _in_grid(scenario: MotionScenario, cell: GridCoord) -> bool:
    return 0 <= cell.row < scenario.grid_rows and 0 <= cell.col < scenario.grid_cols
