"""Finite-budget POMCPOW-style search.

The tree commits one joint action. Candidates come from the proposal. Each
simulation steps the explicit world model, never the live environment.
Observation branches widen progressively and reuse an existing branch in
proportion to its visits. A particle that cannot emit that branch's
measurements has weight 0 and is not added. A set of weights that sums to 0
stays unnormalized. Delivery reward is the only return. Mission risk is left
``not_assessed``; this search does not estimate a failure probability.

The numeric budget is an argument. The null entries in
``configs/planners/pomcpow.yaml`` stay unset.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from maritime_uav.core.interfaces import BeliefMapModel, GenerativeModel, ProposalPolicy
from maritime_uav.core.types import (
    BeliefState,
    JointAction,
    Observation,
    RiskBudget,
    SimulatedState,
    TaskResourceState,
    TransitionSample,
)
from maritime_uav.world_models.generative_model import (
    all_vehicles_failed,
    public_transition_key,
)


@dataclass(frozen=True, slots=True)
class SearchBudget:
    """Explicit search limits. These are not identified paper settings."""

    queries: int
    depth: int
    particles: int
    discount: float
    exploration: float
    k_action: float
    alpha_action: float
    k_observation: float
    alpha_observation: float
    seed: int

    def __post_init__(self) -> None:
        _count("queries", self.queries)
        _count("depth", self.depth)
        _count("particles", self.particles)
        _unit_interval("discount", self.discount)
        _nonnegative("exploration", self.exploration)
        _positive("k_action", self.k_action)
        _positive("k_observation", self.k_observation)
        _unit_interval("alpha_action", self.alpha_action)
        _unit_interval("alpha_observation", self.alpha_observation)
        if type(self.seed) is not int:
            raise TypeError("seed must be a real integer")


@dataclass
class ObservationNode:
    """One continuous batch inside a single public transition result."""

    reference: tuple[Observation, ...]
    public_key: tuple[object, ...]
    belief: BeliefNode
    visits: int = 0
    total_weight: float = 0.0


@dataclass
class ActionNode:
    """Statistics for one joint action tried at a belief node."""

    visits: int = 0
    total: float = 0.0
    children: list[ObservationNode] = field(default_factory=list)


@dataclass
class BeliefNode:
    """Weighted particles at one history. The list itself is the belief."""

    particles: list[SimulatedState]
    visits: int = 0
    actions: dict[JointAction, ActionNode] = field(default_factory=dict)


class PomcpowPlanner:
    """Search a finite particle tree and return its best joint action."""

    def __init__(
        self,
        belief_map: BeliefMapModel,
        world_model: GenerativeModel,
        proposal: ProposalPolicy,
        budget: SearchBudget,
    ) -> None:
        if not isinstance(budget, SearchBudget):
            raise TypeError("budget must be a SearchBudget")
        self._belief_map = belief_map
        self._world_model = world_model
        self._proposal = proposal
        self.budget = budget
        self.root: BeliefNode | None = None
        self.zero_weight_rejections = 0

    def plan(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
    ) -> JointAction:
        if not isinstance(belief, BeliefState) or not isinstance(resources, TaskResourceState):
            raise TypeError("plan requires a BeliefState and TaskResourceState")
        if not isinstance(risk, RiskBudget):
            raise TypeError("plan requires a RiskBudget")
        if belief.step != resources.step or risk.step != resources.step:
            raise ValueError("belief, resources, and risk must share a step")
        rng = random.Random(self.budget.seed)
        self.zero_weight_rejections = 0
        self.root = BeliefNode(self._root_particles(belief, resources, rng))
        for _ in range(self.budget.queries):
            self._simulate(self.root, belief, risk, depth=0, rng=rng)
        if not self.root.actions:
            raise RuntimeError("search did not try an action")
        return max(self.root.actions, key=self._mean)

    def observation_weight(
        self,
        state: SimulatedState,
        observations: tuple[Observation, ...],
    ) -> float:
        """Return the likelihood weight of ``observations`` under ``state``.

        An impossible measurement has weight 0. A zero-noise match of every
        measurement has weight 1.
        """

        batch = getattr(self._world_model, "log_likelihood_batch", None)
        if batch is None:
            log_mass = 0.0
            for observation in observations:
                log_mass += self._world_model.log_likelihood(state, observation)
                if log_mass == -math.inf or not math.isfinite(log_mass):
                    return 0.0
        else:
            log_mass = batch(state, observations)
            if log_mass == -math.inf or not math.isfinite(log_mass):
                return 0.0
        return math.exp(log_mass)

    def normalized_likelihoods(
        self,
        states: tuple[SimulatedState, ...] | list[SimulatedState],
        observations: tuple[Observation, ...],
    ) -> tuple[float, ...] | None:
        """Normalize likelihood weights. A zero total stays unnormalized."""

        weights = [self.observation_weight(state, observations) for state in states]
        total = math.fsum(weights)
        if total == 0.0:
            return None
        return tuple(weight / total for weight in weights)

    def _mean(self, action: JointAction) -> float:
        assert self.root is not None
        node = self.root.actions[action]
        if node.visits == 0:
            return -math.inf
        return node.total / node.visits

    def _root_particles(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        rng: random.Random,
    ) -> list[SimulatedState]:
        model = self._world_model
        scenario = getattr(model, "scenario", None)
        branch = getattr(model, "branch_from_belief", None)
        if scenario is None or branch is None:
            raise TypeError("search requires a model that can branch from a posterior")
        energy = {
            spec.buoy_id: scenario.buoy_energy_j for spec in scenario.physical.buoys
        }
        return [
            branch(
                belief,
                resources,
                rng=rng,
                buoy_energy_j=energy,
                hypothesis="configured_initial",
                branch_id=f"root-{index}",
            )
            for index in range(self.budget.particles)
        ]

    def _simulate(
        self,
        node: BeliefNode,
        belief: BeliefState,
        risk: RiskBudget,
        depth: int,
        rng: random.Random,
    ) -> float:
        usable = [
            particle
            for particle in node.particles
            if not particle.terminated and not particle.truncated
        ]
        if depth >= self.budget.depth or not usable:
            return 0.0
        node.visits += 1
        particle = usable[rng.randrange(len(usable))]
        resources = TaskResourceState(
            particle.step,
            particle.uavs,
            particle.packets,
            particle.routes,
            particle.visit_counts,
        )
        proposed = self._proposal.propose(belief, resources, risk)
        if not proposed:
            raise ValueError("proposal returned no actions")
        action = self._select_action(node, proposed)
        action_node = node.actions[action]
        sample = self._world_model.step(particle, action, rng=rng)
        future = self._advance(action_node, sample, belief, risk, depth, rng)
        total = sample.reward + self.budget.discount * future
        action_node.visits += 1
        action_node.total += total
        return total

    def _select_action(self, node: BeliefNode, proposed: tuple[JointAction, ...]) -> JointAction:
        limit = _widened(self.budget.k_action, self.budget.alpha_action, node.visits)
        untried = [action for action in proposed if action not in node.actions]
        if untried and len(node.actions) < limit:
            chosen = untried[0]
            node.actions[chosen] = ActionNode()
            return chosen
        return max(node.actions, key=lambda action: self._ucb(node, node.actions[action]))

    def _ucb(self, node: BeliefNode, action_node: ActionNode) -> float:
        if action_node.visits == 0:
            return math.inf
        mean = action_node.total / action_node.visits
        return mean + self.budget.exploration * math.sqrt(math.log(node.visits) / action_node.visits)

    def _advance(
        self,
        action_node: ActionNode,
        sample: TransitionSample,
        belief: BeliefState,
        risk: RiskBudget,
        depth: int,
        rng: random.Random,
    ) -> float:
        observations = tuple(sample.observations.observations)
        if sample.terminated or sample.truncated or all_vehicles_failed(sample.next_state):
            return 0.0
        key = public_transition_key(sample.next_state)
        group = [child for child in action_node.children if child.public_key == key]
        limit = _widened(
            self.budget.k_observation,
            self.budget.alpha_observation,
            action_node.visits + 1,
        )
        if len(group) < limit:
            child = ObservationNode(
                reference=observations,
                public_key=key,
                belief=BeliefNode([sample.next_state]),
                visits=1,
                total_weight=1.0,
            )
            action_node.children.append(child)
            return self._continue(child, sample, belief, risk, depth, rng)
        child = _sample_child(group, rng)
        weight = self.observation_weight(sample.next_state, child.reference)
        if weight == 0.0:
            self.zero_weight_rejections += 1
            return 0.0
        child.total_weight += weight
        child.visits += 1
        child.belief.particles.append(sample.next_state)
        return self._continue(child, sample, belief, risk, depth, rng)

    def _continue(
        self,
        child: ObservationNode,
        sample: TransitionSample,
        belief: BeliefState,
        risk: RiskBudget,
        depth: int,
        rng: random.Random,
    ) -> float:
        if (
            sample.terminated
            or sample.truncated
            or all_vehicles_failed(sample.next_state)
        ):
            return 0.0
        return self._simulate(child.belief, belief, risk, depth + 1, rng)


def _sample_child(children: list[ObservationNode], rng: random.Random) -> ObservationNode:
    total = sum(child.visits for child in children)
    if total <= 0:
        return children[0]
    draw = rng.randrange(total)
    cursor = 0
    for child in children:
        cursor += child.visits
        if draw < cursor:
            return child
    return children[-1]


def _widened(coefficient: float, alpha: float, visits: int) -> int:
    return max(1, math.floor(coefficient * visits**alpha))


def _count(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _positive(name: str, value: float) -> None:
    if type(value) is bool or isinstance(value, int) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive real number")


def _nonnegative(name: str, value: float) -> None:
    if type(value) is bool or isinstance(value, int) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a nonnegative real number")


def _unit_interval(name: str, value: float) -> None:
    if (
        type(value) is bool
        or isinstance(value, int)
        or not math.isfinite(value)
        or value < 0.0
        or value > 1.0
    ):
        raise ValueError(f"{name} must be a real number from 0 to 1")
