"""Module contracts.

These protocols are the shared signatures. The decision index is ``step``.
Physical and mission modes also report ``DecisionView.time_s``. The shared
map filters wind, buoy position, and link residuals. Demand, the explicit
world model, and the finite-budget particle search have implementations.
Learned proposals and value models still raise ``NotImplementedError``. One
committed step uses ``PHASE_ORDER``. Physical mode reserves sensing and
communication. Mission mode fills those phases with measurements, collection,
and delivery. The mission environment still returns an empty belief; the
runner holds the posterior.
"""

from __future__ import annotations

import random
from typing import Protocol

from maritime_uav.core.types import (
    BeliefState,
    DecisionView,
    EnvironmentStep,
    FailureInfo,
    GraphFeatures,
    JointAction,
    Observation,
    ObservationBatch,
    RegionDemand,
    RiskBudget,
    SafetyDecision,
    SimulatedState,
    TaskResourceState,
    TransitionSample,
    UAVState,
)


class MaritimeEnvironment(Protocol):
    """Live simulator.

    ``reset`` and ``step`` are the only operations that advance the hidden
    world and its private random generator. Planning code does not call them.
    """

    def reset(self, *, seed: int | None = None) -> DecisionView:
        """Initialize an episode and return the first decision view.

        ``seed`` initializes only the simulator's generator. The returned view
        has no true wind, true buoy offsets, or true link quality.
        """
        raise NotImplementedError("Abstract interface.")

    def step(self, action: JointAction) -> EnvironmentStep:
        """Apply one joint action to the live world.

        Reward counts only importance-weighted, on-time bits that arrive at
        the shore base during this step. The motion environment has no
        delivery, so its reward is 0. A motion-test step limit sets
        ``truncated`` and does not set ``terminated``. An illegal action
        raises and leaves the live state unchanged.
        """
        raise NotImplementedError("Abstract interface.")


class BeliefMapModel(Protocol):
    """Probabilistic map: GP-Kalman wind and links, EKF buoy positions."""

    def predict(self, belief: BeliefState, *, to_step: int) -> BeliefState:
        """Propagate the posterior to the decision time of ``to_step``.

        The target time is ``to_step`` times the decision period, measured
        from the episode origin at time 0. A negative step, a backward step,
        or a target earlier than the posterior clock is rejected. Aging may
        change means and covariances. It keeps each record's last direct
        observation step, sample time, and source. Spatial correlation may
        reduce a neighbour's covariance without giving that neighbour a
        direct observation time.
        """
        raise NotImplementedError("Abstract interface.")

    def update(self, belief: BeliefState, observations: ObservationBatch) -> BeliefState:
        """Refresh records that match a new observation's layer and subject.

        Observations are applied at their sample times. An id already listed
        in ``seen_observation_ids`` is checked before the clock: the same
        contents are ignored, and different contents are rejected. A new id
        whose sample time is earlier than the posterior clock is rejected.
        A buoy observation whose azimuth cannot be linearised is recorded in
        ``fusion_notes`` and does not refresh that buoy. Other observations
        in the batch still fuse. Other layers and other subjects stay on
        their previous posterior, except for covariance that correlation
        couples to the measured subject.
        """
        raise NotImplementedError("Abstract interface.")

    def sample(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        *,
        branch_id: str,
        rng: random.Random,
    ) -> SimulatedState:
        """Draw one hypothesized world for a new search branch.

        ``rng`` belongs to the caller. This method does not read or reseed the
        live simulator. Reported vehicles and known packets initialize the
        branch; wind, buoy motion, and links are drawn from the posterior.
        """
        raise NotImplementedError("Abstract interface.")


class DemandPredictor(Protocol):
    """Explicit forecast from candidate routes and historical visits."""

    def predict(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
    ) -> tuple[RegionDemand, ...]:
        """Forecast regional information demand at ``resources.step``.

        Version 1 uses ``resources.routes`` and ``resources.visit_counts``.
        ``belief`` supplies map identity only and does not change the numbers.
        Each cell record names the future task, decision step, layer, and
        subject. A missing visit history is not the same as a supplied zero.
        The forecast is not a reward for entering a cell and does not decide
        whether a detour is worth flying.
        """
        raise NotImplementedError("Abstract interface.")


class GenerativeModel(Protocol):
    """Explicit physical and statistical model used inside search."""

    def step(
        self,
        state: SimulatedState,
        action: JointAction,
        *,
        rng: random.Random,
    ) -> TransitionSample:
        """Sample the next branch state, observations, reward, and failure.

        ``state`` is a branch value. The live environment is not an argument.
        """
        raise NotImplementedError("Abstract interface.")

    def log_likelihood(self, state: SimulatedState, observation: Observation) -> float:
        """Return the natural log observation likelihood under ``state``.

        The observation's subject, layer, source, and value are the modeled
        event. This is not a delivery reward.
        """
        raise NotImplementedError("Abstract interface.")


class ProposalPolicy(Protocol):
    """Candidate generator. It does not choose the executed joint action."""

    def propose(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
    ) -> tuple[JointAction, ...]:
        """Return candidate joint actions, including their scheduling choices.

        The arguments are the shared decision view. Hidden truth is not an
        argument.
        """
        raise NotImplementedError("Abstract interface.")


class Planner(Protocol):
    """Belief search that commits the executed joint action."""

    def plan(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
    ) -> JointAction:
        """Choose one joint action from the shared belief and visible resources.

        The three arguments are the fields of one ``DecisionView``. Search may
        call the belief sampler and the generative model on branch state. It
        does not receive ``WorldState`` and does not call the live environment.
        """
        raise NotImplementedError("Abstract interface.")


class RiskGuard(Protocol):
    """Action legality, return feasibility, and risk-budget updates."""

    def validate(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        action: JointAction,
        risk: RiskBudget,
    ) -> SafetyDecision:
        """Judge whether ``action`` is legal under the visible state and budget.

        The judgment covers grid motion, packet ownership, sensing and upload
        choices, battery, deadlines, return progress, mission risk, and the
        survivor-conditional constraint when that threshold is configured.
        """
        raise NotImplementedError("Abstract interface.")

    def return_feasible(self, uav: UAVState, resources: TaskResourceState) -> bool:
        """Return whether the reported vehicle state can still reach the base.

        The base cell is configuration, not a hidden map field. True wind is
        not an argument.
        """
        raise NotImplementedError("Abstract interface.")

    def update_budget(
        self,
        risk: RiskBudget,
        failure: FailureInfo | None,
        *,
        step: int,
    ) -> RiskBudget:
        """Return the budget that applies at ``step`` after an observed outcome."""
        raise NotImplementedError("Abstract interface.")


class GraphEncoder(Protocol):
    """Heterogeneous graph encoder over the map posterior and task relations."""

    def encode(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        demand: tuple[RegionDemand, ...],
    ) -> GraphFeatures:
        """Encode relations among map records, packets, routes, and demand.

        The result is an encoder feature. It is not a covariance update.
        """
        raise NotImplementedError("Abstract interface.")


class ValueModel(Protocol):
    """MLP value head over encoder features."""

    def value(self, features: GraphFeatures) -> float:
        """Score encoded features for proposal guidance or a search leaf value.

        This score is not the environment delivery reward.
        """
        raise NotImplementedError("Abstract interface.")
