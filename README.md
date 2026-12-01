# Task-Driven Active Mapping and Cooperative Planning for Maritime UAVs

A UAV can spend time and energy to refresh regions that future tasks will use. The research question is when that detour improves later routing, communication scheduling, and multi-UAV task division enough to increase long-horizon delivery. The detour is not created by paying an extra reward for entering a designated cell.

Repository: `maritime-uav-active-mapping`. Python package: `maritime_uav`.

## Status

**Grid motion, the physical model, phased sensing and delivery, the shared probabilistic map, route demand, an explicit branch world model, a paired active-refresh check, and a finite-budget particle search are implemented.** Two UAVs can reset and take simultaneous four-connected steps. The physical mode advances a shared clock, wind, buoy positions, propulsion energy, a local airspeed check, and directed buoy-to-UAV and UAV-to-shore links. Mission mode adds timestamped wind, radar, and pilot measurements, buoy collection, UAV cache, and shore delivery. Reward counts importance-weighted bits that arrive complete and on time. The map keeps one posterior for both vehicles: a spatiotemporal Kalman filter for wind and link residuals, and an EKF for each buoy. Route demand names which future task will use which layer in which cell. It is not a cell-visit reward. A search branch replays that same mission transition without the live environment. It can also be opened from the current posterior and an explicit buoy-energy hypothesis. One closed scenario compares a direct delivery, the same detour after a new pilot is fused, and that detour with the pilot withheld from the decision. A second, hand-sized scenario makes a cached packet and an uncertain buoy packet compete for one service slot. On that setting the fused detour delivers the buoy packet and the masked detour delivers nothing. The first scenario still shows no extra on-time delivery. The search reads the public posterior and an explicit buoy-energy hypothesis. It does not assess mission risk. Learning is not implemented.

Public repository: https://github.com/ISAAC558345/maritime-uav-active-mapping

## Verified commands

These commands were run with Python 3.13. The package requires Python 3.11 or newer. The verification machine did not have a 3.11 interpreter. No learning extra was installed.

```text
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\run_motion_check.py
.venv\Scripts\python scripts\run_physical_check.py
.venv\Scripts\python scripts\run_mission_check.py
.venv\Scripts\python scripts\run_active_refresh.py
```

On Python 3.13.5 this tree reported `132 passed`. `scripts/run_motion_check.py` reads `configs/scenarios/motion_debug.yaml`. `scripts/run_physical_check.py` reads `configs/scenarios/physical_debug.yaml` with seed 0. `scripts/run_mission_check.py` reads `configs/scenarios/mission_debug.yaml`, collects `pkt_a` on step 0, and delivers it on step 1 for reward `200` and `100` raw bits. Those three write under `outputs/`, which is gitignored, and none opens a window. Repeating the physical script produced the same text, and the mission script's two internal runs matched. `scripts/run_active_refresh.py` reads `configs/scenarios/active_refresh.yaml` and prints the paired comparison. It does not write a file and it is not a paper result.

## Motion rules

Row 0 is the north edge. `row` increases south and `col` increases east. A vehicle may stay or move `north`, `south`, `east`, or `west`.

Both vehicles compute their target cells from the same previous positions. `GridMaritimeEnv.check_action` reports problems without stepping. `step` raises `IllegalActionError` and leaves time, positions, battery, and cache unchanged when any of these is true:

- the action does not name exactly the two scenario vehicles once each;
- a target is outside the grid or on a configured blocked cell;
- both vehicles target the same cell;
- the vehicles exchange cells;
- one vehicle stays and the other enters its cell.

A vehicle may enter a cell the other vehicle leaves during the same step when those conflicts are absent. This is a discrete cell rule, not a continuous separation or flight-safety proof.

Grid and physical modes reject sensing, pilot, task-service, and upload fields. They are not ignored. Mission mode accepts those fields for the vehicles that are still on the mission. The motion-step budget sets `EnvironmentStep.truncated`. It does not set `terminated`, and it is not flight failure or mission success. Standing on the shore cell does not finish the mission or count as landing. After truncation, or before the first `reset`, `step` raises `EpisodeClosedError`.

`battery_placeholder` in either scenario is an opaque token copied forward. It is not the joule ledger. `configs/scenarios/motion_debug.yaml` is a post-takeoff motion snapshot: the vehicles start on different cells inside one area. It does not authorize takeoff from two bases. `configs/scenarios/small_grid.yaml` remains the route illustration and is not a runner input. Physical parameters used by `PhysicalMaritimeEnv` are in `physical_debug.yaml` and [docs/physics.md](docs/physics.md). Mission timing, sensor noise, the bit rate, and the SNR gate are in `mission_debug.yaml`. The null research fields in `configs/base.yaml` stay unset.

## Core loop

Regional map and its aging → forecast the information future tasks will need → decide which regions are worth refreshing → jointly plan sensing routes and task division → update the map from new observations and decide again.

```text
observations
  → probabilistic map
  → information demand and candidate generation
  → belief search ↔ world model
  → executed joint action
  → new observations
```

The shared scheduler holds the map. Search and the world model alternate on simulated branches. Only the committed joint action is applied to the live environment. See [docs/architecture.md](docs/architecture.md).

## What is present

- Deterministic two-UAV grid motion in `GridMaritimeEnv`, including reset, simultaneous steps, joint rejection, coordinate and route validation, and motion-test truncation.
- `PhysicalMaritimeEnv` and `load_physical_scenario` for the same motion plus wind, buoys, propulsion, airspeed limits, and directed links.
- `PhasedMissionEnv` and `load_mission_scenario` for observations, pilot time, collection, cache ownership, shore upload, deadlines, and whole-step flight failure.
- `SpatiotemporalBeliefMap` for the shared wind, buoy, and link posterior. The mission view's belief layers stay empty; `assimilate_step` fuses a returned batch.
- `RouteDemandPredictor` for an explainable forecast from candidate routes and arrival counts. The forecast is not added to the delivery reward.
- `ExplicitGenerativeModel` for an isolated mission branch and its observation likelihood. Delivery reward still excludes demand.
- `PomcpowPlanner` for a finite-budget particle tree. It commits one joint action from the public posterior and an explicit buoy-energy hypothesis. It does not assess mission risk. Learning still raises `NotImplementedError`.
- Configuration templates that separate confirmed settings, debug scenarios, and unset research parameters.

`is_legal_move` only checks side-adjacency. Bounds, blocked cells, and joint conflicts are `GridMaritimeEnv.check_action`.

## What is not implemented

- A stored posterior inside the mission environment. Observations are returned to the caller. The runner fuses them. A caller can forecast demand, roll a branch, or run the finite-budget search; the mission environment does not invoke them.
- Risk assessment, return-home probability, and continuous separation. The mission-risk limit is retained with status `not_assessed`.
- The HGT encoder, the MLP value head, and PPO proposals.
- Training, evaluation, baselines, and ablation studies.

## Confirmed system boundaries

1. Version 1 uses two homogeneous multirotor UAVs at a fixed altitude.
2. The mission area is a two-dimensional grid.
3. A UAV moves to a side-adjacent cell or stays. Diagonal motion is outside the action set.
4. One shore base schedules the vehicles, receives data, and handles takeoff and landing.
5. Payload flows from buoy to UAV cache to the shore base.
6. UAV-to-UAV payload relay is disabled.
7. The vehicles share environmental information and divide work through the scheduler.
8. Sensing and communication are phased: move, then sense, then communicate.
9. The map stores wind, identified buoy positions, link state for a designated peer, and the related task and resource state.
10. Radar updates buoy geometry, the airborne sensor updates wind, and a pilot or feedback updates the named link.
11. Buoy anchors are known. True positions move near those anchors.
12. Each layer stores an estimate, uncertainty, observation time, and observation source.
13. A new valid observation refreshes the matching record. It does not mark the whole cell as known.
14. Several candidate task routes and historical visit counts forecast where information will be needed.
15. A deliberate detour, a sensing hover, and a short pilot are allowed. Their time and device energy are charged explicitly.
16. The objective is importance-weighted on-time bits. Only data that reaches the shore base counts.
17. Importance is fixed. Waiting may change scheduling urgency and must not increase that packet's weight.
18. Battery, deadlines, return, mission risk, and survivor-conditional risk remain constraints.
19. The mission-risk limit is 0.01. The survivor-conditional risk threshold is unset.
20. Ground speed, waveform, scan template, and transmit power are fixed. The version does not add a satellite, a high-altitude platform, wireless charging, or three-dimensional paths.

Route labels on a two-by-three illustration, with row 0 at the top:

```text
1 — 3 — 2
4 — 5 — 6
```

Direct route: `1 → 3 → 2`, cells `(0,0) → (0,1) → (0,2)`.

Refresh route: `1 → 4 → 5 → 6 → 2`, cells `(0,0) → (1,0) → (1,1) → (1,2) → (0,2)`.

The labels are not row-major indices. Timing, reward, and open parameters are specified in [docs/assumptions.md](docs/assumptions.md).

## Directory responsibilities

| Path | Responsibility |
| --- | --- |
| `configs/` | Confirmed settings, debug suggestions, and unset model and planner parameters. |
| `src/maritime_uav/core/` | Shared types and protocols. |
| `src/maritime_uav/envs/` | Grid motion, the physical environment, and the phased mission. |
| `src/maritime_uav/physics/` | Coordinates, wind, buoys, rotor power, and links. |
| `src/maritime_uav/sensing/` | Future phased sensing and communication records. Notes only. |
| `src/maritime_uav/mapping/` | GP–Kalman wind and links, EKF buoy positions. |
| `src/maritime_uav/demand/` | Explicit route-and-history demand. The forecast is not a visit bonus. |
| `src/maritime_uav/world_models/` | Isolated mission rollouts from the scenario or an aligned posterior, and observation likelihood. |
| `src/maritime_uav/experiments/` | The paired active-refresh comparison and the hand-sized information-value comparison. Neither is a belief-search solver. |
| `src/maritime_uav/planners/` | Finite-budget weighted particle search. It commits one joint action and does not assess risk. |
| `src/maritime_uav/models/` | HGT encoder and MLP value head. Scaffold only. |
| `src/maritime_uav/policies/` | PPO candidate proposals. Scaffold only. |
| `src/maritime_uav/safety/` | Risk, return, and resource checks. Scaffold only. |
| `src/maritime_uav/runners/` | Belief cycle between committed steps. Training and evaluation are later. |
| `src/maritime_uav/utils/` | Future identifiers, seeding, and config merging. |
| `scripts/` | Headless motion, physical, mission, and active-refresh checks. |
| `tests/` | Motion, physical, delivery, belief-map, demand, world-model, active-refresh, particle-search, and information-value tests. Learning and risk probability are not covered. |
| `docs/` | Architecture, interfaces, assumptions, testing, references, and licensing. |

`physics/` and `sensing/` are importable. `runners/` and `utils/` contain notes and are not importable packages yet.

## Dependencies

Python 3.11 or newer is required. This repository is new and does not carry an older compatibility pin.

`pyproject.toml` is the dependency declaration:

- Base: NumPy and PyYAML, used by the physical model and scenario loader.
- Optional `learning` extra: PyTorch, for the later encoder and PPO proposal.
- Optional `dev` extra: pytest.

Nothing in the import path loads PyTorch. There is no lock file. Historical pins from the reference repositories are not reused; see [docs/references.md](docs/references.md).

`load_motion_scenario`, `load_physical_scenario`, and `load_mission_scenario` each read one scenario file. The planned deep merge of `configs/base.yaml`, a scenario, a model file, and a planner file is still not implemented. Files matching `configs/local*.yaml` stay gitignored.

## Development stages

Steps 1 through 8 are implemented. Stages 9 and 10 are not.

1. Two-dimensional grid environment. Implemented, including coordinate, route, and joint-action checks.
2. Dynamic environment and physical models. Implemented as the acceptance model in `docs/physics.md`.
3. Phased sensing, communication, and data delivery. Implemented in `PhasedMissionEnv`. The debug path collects on step 0 and delivers on step 1.
4. Probabilistic map, aging, and sharing. Implemented in `SpatiotemporalBeliefMap`. The mission environment still returns an empty belief; `assimilate_step` builds the next posterior from the observation batch.
5. Regional information-demand prediction. Implemented in `RouteDemandPredictor`. A cell record names the task, step, layer, and subject. It does not decide whether a detour is worth flying.
6. Samplable world model. Implemented in `ExplicitGenerativeModel`. A branch uses the mission transition and does not touch the live environment. It can start from the scenario or from an aligned posterior. It does not decide whether a detour is worth flying.
7. Small-scale check of deliberate detours. Implemented as the paired comparison in `active_refresh.yaml`. Both detour groups call one posterior decision. A fair direct schedule may also serve the second packet. This is not POMCPOW.
8. POMCPOW-style belief search. Implemented as a finite-budget particle tree with observation progressive widening. The checked scenario is `mission_debug.yaml`. Mission risk stays `not_assessed`.
9. HGT and PPO candidate guidance.
10. System integration, baselines, and ablation studies.

## References and acknowledgements

Organization ideas come from the MAPPO `on-policy` repository, the Heterogeneous Graph Transformer `pyHGT` repository, and the Julia `POMCPOW.jl` repository. No third-party algorithm source was copied. Details and the access limits of that reading are in [docs/references.md](docs/references.md).

This project does not yet have a paper title, authors, or DOI. The public repository is https://github.com/ISAAC558345/maritime-uav-active-mapping.

## License

No license has been selected, and no copyright holder has been named. See [docs/licensing.md](docs/licensing.md).

## Repository scope

Source, configuration templates, the documents above, future tests, and reference notes belong in this repository. Chat exports, prompts, review reports, handoff notes, daily logs, and raw run output do not. If those notes later need a directory, put them beside this repository, not inside it. This scaffold does not create that directory and does not depend on it.

Further interface and testing notes: [docs/interfaces.md](docs/interfaces.md), [docs/testing.md](docs/testing.md).
