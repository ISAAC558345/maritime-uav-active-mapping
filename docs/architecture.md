# Architecture

The research loop below is the intended system. Discrete two-UAV grid motion, the physical environment, phased sensing and delivery, the shared map, route demand, the explicit world model, and one paired refresh check are implemented. Search and learning are not. This document is not a report of an experiment.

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
| `envs` | `GridMaritimeEnv`, `PhysicalMaritimeEnv`, and `PhasedMissionEnv`. | Mission mode senses, collects, and delivers. It does not update a posterior or assess failure probability. |
| `mapping` | Spatiotemporal GP–Kalman for wind and designated links. EKF for each buoy identity. | Implemented. The runner, not the environment, owns the posterior. |
| `demand` | Explicit calculation from candidate routes and visit counts. | Implemented. The forecast names the task, step, and layer. It does not emit a cell-visit reward or decide whether a detour is worth flying. |
| `models` | HGT relation encoder and MLP value head. | Features guide learning and search. They do not replace covariance. |
| `policies` | PPO proposal policy. | Produces candidates and scheduling choices. It does not commit the executed action. |
| `world_models` | Explicit physics and statistics. | Implemented in `ExplicitGenerativeModel`. A branch replays the mission transition from the scenario or an aligned posterior. It is not a belief-search solver. |
| `planners` | POMCPOW-style weighted particle belief search. | Commits the joint action from the shared decision view. |
| `safety` | Mission risk, survivor-conditional risk, return, battery, and deadlines. | Not implemented. The motion environment does not treat a retained risk limit as a safety clearance. |
| `runners` | Live interaction, training, and evaluation. | Not present yet. Notes are in `src/maritime_uav/runners/README.md`. |

## How the pieces call each other

A runner owns `GridMaritimeEnv`, `PhysicalMaritimeEnv`, or `PhasedMissionEnv` and that environment's private random streams. The physical runner may read propulsion and link reports. The mission runner may also read costs and communication events. A planner receives only the decision view.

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

`world_models` will depend on `physics` and `sensing` when search is implemented. `PhysicalMaritimeEnv` already uses `physics` for a committed step. `SpatiotemporalBeliefMap` updates the shared posterior outside the environment.

`core` depends only on the Python standard library. No module imports PyTorch.

## Configuration layout

Templates distinguish confirmed research settings, debug scenarios, and unset algorithm parameters. `load_motion_scenario` reads one motion file. `load_physical_scenario` reads one physical file and reuses the motion checks. `load_mission_scenario` reads one mission file and reuses the physical checks. The full merge order in `configs/base.yaml` is still not implemented. `src/maritime_uav/utils/README.md` records that future order.

## Development stages

Steps 1 and 2 are implemented: discrete motion, then the physical clock, wind, buoys, propulsion, local airspeed limit, and directed links. Stages 3 through 10 in the README are not. `configs/base.yaml` still leaves the undetermined research parameters null. Debug numbers in `physical_debug.yaml` do not fill those nulls. The formulas and their calibration status are in [physics.md](physics.md).
