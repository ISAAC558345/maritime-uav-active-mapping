"""Finite-budget POMCPOW-style search.

The tree commits one joint action. Candidates come from the proposal at the
same decision step as the posterior and the risk record. Each simulation
steps the explicit world model, never the live environment. Public results
keep separate branches. Continuous batches widen only inside one public
result. A reused batch stores the successor, the immediate reward, and the
log likelihood of that batch. The next particle is drawn from those records
in the log domain, and the backed-up value uses that same record. A set of
weights that sums to zero stays unnormalized. Delivery reward is the only
return. Mission risk is left ``not_assessed``.

The numeric budget is an argument. The null entries in
``configs/planners/pomcpow.yaml`` stay unset. Replanning after step 0 requires
the caller's buoy-energy hypothesis.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from maritime_uav.core.interfaces import BeliefMapModel, GenerativeModel, ProposalPolicy
from maritime_uav.core.types import (
    BeliefState,
    JointAction,
    Observation,
    ObservationBatch,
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


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    """One successor kept on an observation branch.

    ``reward`` is the delivery return of the transition that produced
    ``state``. ``log_likelihood`` is the log weight of the branch's
    representative batch under that successor. The two are backed up together.
    """

    state: SimulatedState
    reward: float
    log_likelihood: float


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
    """Weighted records at one history. The list itself is the belief."""

    particles: list[SimulatedState]
    records: list[TransitionRecord] = field(default_factory=list)
    visits: int = 0
    actions: dict[JointAction, ActionNode] = field(default_factory=dict)
    posterior: BeliefState | None = None
    resources: TaskResourceState | None = None
    risk: RiskBudget | None = None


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
        self.energy_hypothesis = ""

    def plan(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        risk: RiskBudget,
        *,
        buoy_energy_j: Mapping[str, float] | None = None,
        energy_hypothesis: str = "configured_initial",
    ) -> JointAction:
        if not isinstance(belief, BeliefState) or not isinstance(resources, TaskResourceState):
            raise TypeError("plan requires a BeliefState and TaskResourceState")
        if not isinstance(risk, RiskBudget):
            raise TypeError("plan requires a RiskBudget")
        if belief.step != resources.step or risk.step != resources.step:
            raise ValueError("belief, resources, and risk must share a step")
        energy, hypothesis = self._resolve_energy(belief, buoy_energy_j, energy_hypothesis)
        self.energy_hypothesis = hypothesis
        self._energy = energy
        rng = random.Random(self.budget.seed)
        self.zero_weight_rejections = 0
        particles = self._root_particles(belief, resources, rng)
        self.root = BeliefNode(
            particles,
            [TransitionRecord(particle, 0.0, 0.0) for particle in particles],
            posterior=belief,
            resources=resources,
            risk=risk,
        )
        for _ in range(self.budget.queries):
            self._simulate(self.root, depth=0, rng=rng)
        if not self.root.actions:
            raise RuntimeError("search did not try an action")
        return max(self.root.actions, key=self._mean)

    def observation_weight(
        self,
        state: SimulatedState,
        observations: tuple[Observation, ...],
    ) -> float:
        """Return the likelihood weight of one transition batch under ``state``."""

        log_mass = self._batch_log(state, observations)
        if log_mass == -math.inf or not math.isfinite(log_mass):
            return 0.0
        return math.exp(log_mass)

    def normalized_likelihoods(
        self,
        states: tuple[SimulatedState, ...] | list[SimulatedState],
        observations: tuple[Observation, ...],
    ) -> tuple[float, ...] | None:
        """Normalize batch likelihoods in the log domain. A zero total stays unnormalized."""

        logs = [self._batch_log(state, observations) for state in states]
        return normalized_log_weights(logs)

    def resample_index(
        self,
        log_likelihoods: Sequence[float],
        rng: random.Random,
    ) -> int:
        """Draw one record index. Both finite weights stay in the draw."""

        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random")
        weights = normalized_log_weights(log_likelihoods)
        if weights is None:
            raise ValueError("likelihood weights sum to zero")
        draw = rng.random()
        cursor = 0.0
        for index, weight in enumerate(weights):
            cursor += weight
            if draw <= cursor:
                return index
        return len(weights) - 1

    def _mean(self, action: JointAction) -> float:
        assert self.root is not None
        node = self.root.actions[action]
        if node.visits == 0:
            return -math.inf
        return node.total / node.visits

    def _resolve_energy(
        self,
        belief: BeliefState,
        buoy_energy_j: Mapping[str, float] | None,
        energy_hypothesis: str,
    ) -> tuple[dict[str, float], str]:
        scenario = getattr(self._world_model, "scenario", None)
        if scenario is None:
            raise TypeError("search requires a model that can branch from a posterior")
        expected = tuple(spec.buoy_id for spec in scenario.physical.buoys)
        if buoy_energy_j is None:
            if belief.step != 0:
                raise ValueError("replanning requires an explicit buoy energy hypothesis")
            return (
                {buoy_id: scenario.buoy_energy_j for buoy_id in expected},
                "configured_initial",
            )
        if type(energy_hypothesis) is not str or not energy_hypothesis:
            raise ValueError("buoy energy hypothesis must be named")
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
        return energy, energy_hypothesis

    def _root_particles(
        self,
        belief: BeliefState,
        resources: TaskResourceState,
        rng: random.Random,
    ) -> list[SimulatedState]:
        model = self._world_model
        branch = getattr(model, "branch_from_belief", None)
        if branch is None:
            raise TypeError("search requires a model that can branch from a posterior")
        return [
            branch(
                belief,
                resources,
                rng=rng,
                buoy_energy_j=self._energy,
                hypothesis=self.energy_hypothesis,
                branch_id=f"root-{index}",
            )
            for index in range(self.budget.particles)
        ]

    def _simulate(
        self,
        node: BeliefNode,
        depth: int,
        rng: random.Random,
        forced: TransitionRecord | None = None,
    ) -> float:
        if depth >= self.budget.depth:
            return 0.0
        record = forced if forced is not None else _resample(node.records, rng)
        if record is None:
            return 0.0
        if _stopped(record.state):
            return 0.0
        belief = node.posterior
        resources = node.resources
        risk = node.risk
        if belief is None or resources is None or risk is None:
            raise RuntimeError("search node has no aligned decision state")
        if belief.step != resources.step or risk.step != resources.step:
            raise RuntimeError("proposal inputs are not on the same step")
        node.visits += 1
        proposed = tuple(self._proposal.propose(belief, resources, risk))
        if not proposed:
            raise ValueError("proposal returned no actions")
        action = self._select_action(node, proposed)
        action_node = node.actions[action]
        sample = self._world_model.step(record.state, action, rng=rng)
        total = self._advance(action_node, sample, depth, rng)
        action_node.visits += 1
        action_node.total += total
        return total

    def _select_action(self, node: BeliefNode, proposed: tuple[JointAction, ...]) -> JointAction:
        limit = _widened(self.budget.k_action, self.budget.alpha_action, node.visits)
        untried = [action for action in proposed if action not in node.actions]
        legal = [action for action in proposed if action in node.actions]
        if untried and len(legal) < limit:
            chosen = untried[0]
            node.actions[chosen] = ActionNode()
            return chosen
        if not legal:
            raise ValueError("proposal returned no actions")
        return max(legal, key=lambda action: self._ucb(node, node.actions[action]))

    def _ucb(self, node: BeliefNode, action_node: ActionNode) -> float:
        if action_node.visits == 0:
            return math.inf
        mean = action_node.total / action_node.visits
        return mean + self.budget.exploration * math.sqrt(math.log(node.visits) / action_node.visits)

    def _advance(
        self,
        action_node: ActionNode,
        sample: TransitionSample,
        depth: int,
        rng: random.Random,
    ) -> float:
        if sample.terminated or sample.truncated or all_vehicles_failed(sample.next_state):
            return sample.reward
        observations = tuple(sample.observations.observations)
        key = public_transition_key(sample.next_state)
        group = [child for child in action_node.children if child.public_key == key]
        limit = _widened(
            self.budget.k_observation,
            self.budget.alpha_observation,
            action_node.visits + 1,
        )
        if len(group) < limit:
            return self._open_child(action_node, sample, observations, key, depth, rng)
        child = _sample_child(group, rng)
        log_mass = self._batch_log(sample.next_state, child.reference)
        if not math.isfinite(log_mass):
            self.zero_weight_rejections += 1
            return 0.0
        record = TransitionRecord(sample.next_state, sample.reward, log_mass)
        child.belief.records.append(record)
        child.belief.particles.append(sample.next_state)
        child.total_weight += math.exp(log_mass) if log_mass <= 0.0 else math.exp(min(log_mass, 700.0))
        child.visits += 1
        followed = _resample(child.belief.records, rng)
        if followed is None:
            return 0.0
        future = self._continue(child, followed, depth, rng)
        return followed.reward + self.budget.discount * future

    def _open_child(
        self,
        action_node: ActionNode,
        sample: TransitionSample,
        observations: tuple[Observation, ...],
        key: tuple[object, ...],
        depth: int,
        rng: random.Random,
    ) -> float:
        log_mass = self._batch_log(sample.next_state, observations)
        if not math.isfinite(log_mass):
            log_mass = -math.inf
        record = TransitionRecord(sample.next_state, sample.reward, log_mass)
        child_node = BeliefNode([sample.next_state], [record])
        child = ObservationNode(
            reference=observations,
            public_key=key,
            belief=child_node,
            visits=1,
            total_weight=1.0,
        )
        action_node.children.append(child)
        parent = self._parent_decision(action_node)
        if parent is None:
            raise RuntimeError("observation child has no decision state")
        belief, _resources, risk = parent
        child_node.posterior = self._posterior(belief, observations, sample.next_state.step)
        child_node.resources = TaskResourceState(
            sample.next_state.step,
            sample.next_state.uavs,
            sample.next_state.packets,
            sample.next_state.routes,
            sample.next_state.visit_counts,
        )
        child_node.risk = _risk_at(risk, sample.next_state.step)
        if child_node.posterior.step != child_node.resources.step or child_node.risk.step != child_node.resources.step:
            raise RuntimeError("child decision state is not aligned")
        future = self._continue(child, record, depth, rng)
        return record.reward + self.budget.discount * future

    def _continue(
        self,
        child: ObservationNode,
        record: TransitionRecord,
        depth: int,
        rng: random.Random,
    ) -> float:
        if _stopped(record.state):
            return 0.0
        return self._simulate(child.belief, depth + 1, rng, forced=record)

    def _parent_decision(
        self,
        action_node: ActionNode,
    ) -> tuple[BeliefState, TaskResourceState, RiskBudget] | None:
        if self.root is None or self.root.posterior is None or self.root.resources is None or self.root.risk is None:
            return None
        found = self._find_parent(self.root, action_node)
        if found is None or found.posterior is None or found.resources is None or found.risk is None:
            return None
        return found.posterior, found.resources, found.risk

    def _find_parent(self, node: BeliefNode, action_node: ActionNode) -> BeliefNode | None:
        for candidate in node.actions.values():
            if candidate is action_node:
                return node
            for child in candidate.children:
                found = self._find_parent(child.belief, action_node)
                if found is not None:
                    return found
        return None

    def _posterior(
        self,
        belief: BeliefState,
        observations: tuple[Observation, ...],
        next_step: int,
    ) -> BeliefState:
        updated = self._belief_map.update(belief, ObservationBatch(observations))
        return self._belief_map.predict(updated, to_step=next_step)

    def _batch_log(self, state: SimulatedState, observations: tuple[Observation, ...]) -> float:
        batch = getattr(self._world_model, "log_likelihood_batch", None)
        if batch is None:
            total = 0.0
            for observation in observations:
                total += self._world_model.log_likelihood(state, observation)
                if total == -math.inf or not math.isfinite(total):
                    return -math.inf
            return total
        log_mass = batch(state, observations)
        if log_mass == -math.inf or not math.isfinite(log_mass):
            return -math.inf
        return float(log_mass)


def normalized_log_weights(
    log_likelihoods: Sequence[float],
) -> tuple[float, ...] | None:
    """Normalize finite log weights. An all-zero set stays unnormalized."""

    finite = [value for value in log_likelihoods if math.isfinite(value)]
    if not finite:
        return None
    peak = max(finite)
    shifted = [math.exp(value - peak) if math.isfinite(value) else 0.0 for value in log_likelihoods]
    total = math.fsum(shifted)
    if total == 0.0:
        return None
    return tuple(weight / total for weight in shifted)


def _resample(records: list[TransitionRecord], rng: random.Random) -> TransitionRecord | None:
    if not records:
        return None
    weights = normalized_log_weights([record.log_likelihood for record in records])
    if weights is None:
        return None
    draw = rng.random()
    cursor = 0.0
    for record, weight in zip(records, weights, strict=True):
        cursor += weight
        if draw <= cursor:
            return record
    return records[-1]


def _stopped(state: SimulatedState) -> bool:
    return state.terminated or state.truncated or all_vehicles_failed(state)


def _risk_at(risk: RiskBudget, step: int) -> RiskBudget:
    if risk.step == step:
        return risk
    return replace(risk, step=step)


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
