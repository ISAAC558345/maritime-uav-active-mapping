# Architecture

Status: scaffolding only. This document describes the intended system. It is not a report of an executed experiment.

## Research loop

The scheduler maintains one shared map. Search does not step the live environment. It draws a hypothesized world from the posterior, asks the world model for a consequence, and continues from the simulated observation. The joint action returned by search is the only action applied to the live environment. New real observations then refresh the shared map.

```mermaid
flowchart TD
    observations[Observations] --> beliefMap[Probabilistic map]
    beliefMap --> demand[Information demand and candidate generation]
    demand --> search[Belief search]
    worldModel[World model]
    search <--> worldModel
    search --> executed[Executed joint action]
    executed --> liveEnv[Live environment]
    liveEnv --> newObservations[New observations]
    newObservations --> beliefMap
```

## Module responsibilities

| Module | Planned method | Boundary |
| --- | --- | --- |
| `mapping` | Spatiotemporal GP–Kalman for wind and designated links. EKF for each buoy identity. | Owns the posterior covariance. |
| `demand` | Explicit calculation from candidate routes and visit counts. | Forecasts need. It does not emit a cell-visit reward. |
| `models` | HGT relation encoder and MLP value head. | Features guide learning and search. They do not replace covariance. |
| `policies` | PPO proposal policy. | Produces candidates and scheduling choices. It does not commit the executed action. |
| `world_models` | Explicit physics and statistics. | Samples branch transitions, observations, and delivery consequences. |
| `planners` | POMCPOW-style weighted particle belief search. | Commits the joint action from the shared decision view. |
| `safety` | Mission risk, survivor-conditional risk, return, battery, and deadlines. | Rejects illegal expansion and illegal execution. The survivor threshold is unset. |
| `runners` | Live interaction, training, and evaluation. | Not present yet. Notes are in `src/maritime_uav/runners/README.md`. |

## How the pieces call each other

A future runner owns the live `GridMaritimeEnv` and its private random generator.

1. `reset` or `step` returns a `DecisionView`: shared `BeliefState`, reported `TaskResourceState`, and `RiskBudget`.
2. `RouteDemandPredictor.predict` reads that view and returns regional demand.
3. `PomcpowPlanner.plan` receives the same view. Its dependencies are the belief sampler, `ExplicitGenerativeModel`, and `PPOProposalPolicy`. It does not receive `WorldState`.
4. Inside search, the proposal offers candidates. The sampler creates a `SimulatedState` with a caller-owned generator. The world model returns a `TransitionSample`. Search repeats on that branch.
5. `RiskBudgetGuard` checks candidates before expansion and checks the committed action before the live step.
6. After the live step, `predict` ages the shared posterior and `update` applies the new `ObservationBatch`.

HGT encoding, when it exists, reads the belief, reported resources, and demand. PPO consumes those features only to propose actions.

## Rules that the interfaces already enforce

- The planner and proposal signatures have no ground-truth arguments.
- The world-model signature accepts `SimulatedState` and a branch generator, not the live environment.
- `TransitionSample.reward` and `EnvironmentStep.reward` are delivery returns. `InformationRefreshValue` is a separate type and is not a reward field.
- PPO samples and search-executed actions are not one on-policy dataset. The proposal module states that separation, and no training buffer exists yet.
- The first world model is explicit. `configs/planners/pomcpow.yaml` sets `learned_dynamics: false`.

## Code dependencies

`runners` will depend on `envs`, `mapping`, `demand`, `planners`, `policies`, and `safety`.

`planners` depend on `mapping`, `world_models`, and `policies`. They do not depend on `envs`.

`policies` will depend on `models`. `models` read decision-visible types and do not import a live environment.

`world_models` will depend on `physics` and `sensing` once those packages exist. `envs` will use the same physical and sensing rules for committed steps.

`core` depends only on the Python standard library. No module imports PyTorch.

## Configuration layout

Templates distinguish confirmed research settings, debug suggestions, and unset physical or algorithm parameters. The intended merge order is recorded in `configs/base.yaml` under `config_composition`. No loader is implemented. `src/maritime_uav/utils/README.md` repeats that order so later code has one place to implement it.

## Development stages

The scaffold is the only completed setup. Stages 1 through 10 in the README are unimplemented. Stage 1 should add grid kinematics without inventing the unset energy, noise, and base-cell parameters.
