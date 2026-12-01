# Interfaces

The contracts live in `src/maritime_uav/core/interfaces.py`. The data containers live in `src/maritime_uav/core/types.py`. Protocol bodies that have no implementation raise `NotImplementedError`. Calling a protocol does not return an empty action, an empty forecast, or a zero reward.

Time is an integer decision index, `step`. One committed step applies `move`, then `sense`, then `communicate`. Observations produced by that step carry the same `step`. `time_s` is `None` until `undetermined.step_duration_s` is set. A decision view is aligned only when the belief, task resources, and risk budget share that step.

`observation_id` identifies one measurement event and is an opaque unique string inside an episode. Sharing the event reuses the id. A new measurement receives a new id even when the subject is unchanged. `subject_id` identifies the map item:

- wind cell: `cell:{row}:{col}`
- buoy: `buoy:{buoy_id}`
- designated link: `link:{buoy_id}:{peer_id}`

## Information classes

| Container | Class | Who may read it |
| --- | --- | --- |
| `WorldState` | Ground truth. | Live simulator only. |
| `DecisionView` | Decision-visible aggregate. | Runner, demand, proposal, planner, safety, encoder. |
| `BeliefState` | Map posterior. | Same decision-visible readers, plus the map updater. |
| `TaskResourceState` | Reported vehicles, known packets, routes, visit counts. | Decision-visible readers. |
| `RiskBudget` | Risk limits and remaining budget. | Decision-visible readers. |
| `GraphFeatures` | Encoder features. | Value head, proposal, and search heuristics. |
| `SimulatedState` | One search branch, including hypothesized truth. | Belief sampler and generative model. |

`WorldState` holds true buoy offsets, true wind, true links, the full packet set, and the simulator copy of vehicle state. Its random generator is not a field. The generator stays private to `GridMaritimeEnv`.

`BeliefState` holds wind posteriors, per-buoy EKF posteriors, designated-link posteriors, and the observation ids already applied. It has no true-state fields. `time_s` is the posterior clock. `observed_at_time_s` on a record is the last direct measurement of that record. A neighbour can lose uncertainty through correlation without receiving a direct observation time. A buoy mean is the latent displacement; the map coordinate is the known anchor plus the radial compression of that latent. A link mean is a residual in dB, and an SNR is the geometric baseline plus that residual. `fusion_notes` records an observation that could not be linearised.

`SimulatedState` repeats the hidden fields because a branch is a hypothesized world. It also carries `branch_id`. Producing a successor replaces the value. Search must not use that object as the live `WorldState`.

`GraphFeatures.node_embeddings` exist so an implemented encoder has a return type. No scaffold constructs a zero embedding.

## Types used by name in the research design

| Type | Role |
| --- | --- |
| `UAVState` | Cell, battery, cache packet ids, and mode. |
| `BuoyState` | Identity, known anchor, hidden offset, and hidden cell. |
| `BuoyBelief` | Anchor plus EKF position estimate. |
| `DataPacket` | Source, size, fixed importance, deadline, location, and holder. |
| `TaskRoute` | Candidate route. Not a reward script. |
| `JointAction` | One `UAVAction` per vehicle: move, selected packet, sense request, pilot target, and uploads. |
| `ObservationBatch` | Timestamped, identified observations from one step. |
| `TransitionSample` | Branch successor, simulated observations, delivery reward, termination, and failure. |
| `EnvironmentStep` | Next decision view, observations, delivery reward, `terminated`, `truncated`, and failure. |
| `RiskBudget` | Mission budget and survivor-conditional budget, including whether the latter is configured. |
| `RegionDemand` | Explicit demand for one cell. |
| `InformationRefreshValue` | Separate refresh score. It is not part of either reward container. |
| `SafetyDecision` | Acceptance, return requirement, and reasons. |
| `FailureInfo` | Failure kind, step, subject, and detail. |

Layer means and covariances use tuples so the scaffold does not import NumPy. A later filter may use arrays internally and convert at this boundary.

Covariance layout, once a filter exists:

- wind mean length 2, covariance length 4
- buoy position mean length 2, covariance length 4
- link mean length 1, covariance length 1

Those widths are the planned record shape, not fitted noise parameters.

Packet ownership is one record in the task inventory. `UAVState.cache` repeats ids and does not carry a second copy of the packet. A cached id is consistent only when the packet location is `in_uav_cache` and the holder is that UAV. Delivery location is `at_shore_base` with holder `shore_base`. `expired` and `lost` are terminal inventory states and are not cache ids. A shore endpoint is `transmitter_kind` / `receiver_kind` on the observation or communication event. It does not reuse `LinkEndpoint`, which still names a buoy and a peer.

## Methods

| Method | Input | Output | Time and access |
| --- | --- | --- | --- |
| `MaritimeEnvironment.reset` | Optional episode seed. | `DecisionView`. | `None` uses the scenario seed. A boolean or non-integer raises `TypeError` before any state change. Physical mode builds the replacement world first, then commits the grid, clock, joules, and streams together. A rejected seed leaves the previous snapshot and later draws unchanged. Non-negative seeds keep their streams. A negative seed uses the unsigned low 64 bits. The view starts at step 0. |
| `MaritimeEnvironment.step` | `JointAction`. | `EnvironmentStep`. | Commits one simultaneous move when the action is legal. Reward is 0. `truncated` marks the debug step budget. Illegal actions raise `IllegalActionError` and do not advance time. |
| `GridMaritimeEnv.check_action` | `JointAction`. | Reason strings. | Checks the action container and entry types before hashing or reading enum values. Malformed entries return stable reasons. Geometry then reports bounds, blocked cells, and joint conflicts. Nothing is stepped. Physical mode uses this same check. It is not a flight-safety check and it does not see the wind. |
| `PhysicalMaritimeEnv.step` | `JointAction`. | `EnvironmentStep`. | After geometry succeeds, a copy of the physical state is advanced through move, sense, and communicate. A finite airspeed above the cap raises `PhysicalEnvelopeError` and commits nothing. Overflow or a non-finite airspeed, power, substep joule, phase sum, or cumulative joule total raises `PhysicalStateError` before cells, the clock, the trace, or the random state change. A refused distance does the same. A success adds one decision step and `T_m + T_s + T_c` seconds. |
| `PhasedMissionEnv.step` | `JointAction` for the vehicles still on the mission. | `EnvironmentStep`. | Uses step `t` for observations and deliveries and returns the view at `t + 1`. `delivered_bits` is the raw on-time total. `reward` is `size_bits * importance` for those packets. `failure` is the first flight failure in scenario order. `failures` lists every flight failure in the step. A finite airspeed breach fails that vehicle and still commits the step. Overflow and unusable geometry raise `PhysicalStateError` and commit nothing. |
| `PhasedMissionEnv.mission_costs` and `comm_events` | None. | Joules and communication results. | Read the last committed step. They do not advance time and are not fields of `DecisionView`. |
| `PhysicalMaritimeEnv.propulsion_report` and `link_report` | None. | Ledger and link copies. | Read the last committed diagnostics. They do not advance time and are not part of `DecisionView`. |
| `BeliefMapModel.predict` | `BeliefState`, `to_step`. | `BeliefState`. | Ages to `to_step` times the decision period from time 0. Rejects a negative step and a backward time. Keeps each direct observation step, sample time, and source. |
| `BeliefMapModel.update` | `BeliefState`, `ObservationBatch`. | `BeliefState`. | Predicts to each sample time, then refreshes the matching record. The same id and contents are ignored, even after the clock moves. Different contents are rejected. A new id sampled before the posterior clock is rejected. A degenerate azimuth is noted and skipped. |
| `BeliefMapModel.sample` | Belief, resources, `branch_id`, caller `random.Random`. | `SimulatedState`. | Draws hypothesized truth. Does not read the live generator. |
| `DemandPredictor.predict` | Belief and resources. | `tuple[RegionDemand, ...]`. | Uses routes and visit counts at the resource step. A named UAV is kept only while it stands on the first remaining cell. |
| `GenerativeModel.step` | `SimulatedState`, `JointAction`, branch generator. | `TransitionSample`. | Rolls one branch forward. Live state is not an argument. |
| `GenerativeModel.log_likelihood` | `SimulatedState`, `Observation`. | Natural log likelihood. | Scores the observation under the hypothesis. |
| `ProposalPolicy.propose` | Belief, resources, risk. | Candidate `JointAction` values. | Shared decision view only. |
| `Planner.plan` | Belief, resources, risk. | One `JointAction`. | Final decision. May use sampler, world model, and proposal internally. |
| `RiskGuard.validate` | Belief, resources, action, risk. | `SafetyDecision`. | Legality and budget check from visible state. |
| `RiskGuard.return_feasible` | `UAVState`, resources. | Boolean when implemented. | Uses the reported vehicle and the configured base cell. |
| `RiskGuard.update_budget` | Budget, optional failure, step. | `RiskBudget`. | Budget that applies at the given step. |
| `GraphEncoder.encode` | Belief, resources, demand. | `GraphFeatures`. | Relation encoding, not a covariance write. |
| `ValueModel.value` | `GraphFeatures`. | Feature score. | Not the delivery reward. |

Concrete classes: `GridMaritimeEnv` implements motion, `PhysicalMaritimeEnv` implements the physical clock, `PhasedMissionEnv` implements sensing and delivery, `SpatiotemporalBeliefMap` implements the shared posterior, `RouteDemandPredictor` implements the route-and-history forecast, `ExplicitGenerativeModel` implements an isolated mission branch, and `PomcpowPlanner` implements a finite-budget particle tree. `run_study` compares the direct route, the detour after the new pilot, and the same path with that pilot withheld. `PPOProposalPolicy`, `RiskBudgetGuard`, `HGTGraphEncoder`, and `MLPValueHead` still raise `NotImplementedError`. The mission view's belief layers stay empty. `assimilate_step` in `runners` turns that view's observation batch into the next decision posterior. The mission environment does not call the demand predictor or the planner, and the forecast is not added to the delivery reward.

`PomcpowPlanner` is constructed with a `BeliefMapModel`, a `GenerativeModel`, a `ProposalPolicy`, and a `SearchBudget`. The environment object is not stored. `plan` draws root particles with `branch_from_belief` and the planner's own generator. At step 0 the buoy energy is the configured initial value. A later call passes `buoy_energy_j` and `energy_hypothesis`. The numeric budget is the argument; the null entries in `configs/planners/pomcpow.yaml` stay unset. The returned action is the legal candidate with the highest mean delivery return. The representative observation updates the posterior before the next proposal. Mission risk is left `not_assessed`; only its step moves with the decision.

## Configuration crosswalk

Confirmed Python constants and YAML keys:

| Python | YAML |
| --- | --- |
| `SHORE_BASE_ID` (`shore_base`) | `confirmed.shore_base_id` |
| `CONFIRMED_MISSION_RISK_LIMIT` (`0.01`) | `confirmed.mission_risk_limit` |
| `PHASE_ORDER` | `confirmed.phase_order` |
| `Move` values `north`, `south`, `east`, `west`, `stay` | `confirmed.moves` |
| Two vehicles | `confirmed.num_uavs` |
| No cell-visit reward | `confirmed.cell_visit_bonus: false` |
| Refresh value excluded from delivery reward | `confirmed.info_refresh_value_added_to_delivery_reward: false` |

Planner inputs in `configs/planners/pomcpow.yaml` are `belief_state`, `task_resource_state`, and `risk_budget`, matching `plan(belief, resources, risk)`.

Model roles:

| YAML | Python |
| --- | --- |
| `wind_and_link.filter: spatiotemporal_gp_kalman` | `SpatiotemporalBeliefMap` wind and link records |
| `buoy_position.filter: ekf` | `BuoyBelief` |
| `update_rule: refresh_matching_layer_only` | `BeliefMapModel.update` |
| `encoder.type: hgt` and `replaces_covariance: false` | `HGTGraphEncoder` |
| `value_head.type: mlp` | `MLPValueHead` |
| `proposal.type: ppo` and `replaces_belief_search: false` | `PPOProposalPolicy` |
| `mix_search_executed_actions_into_on_policy_update: false` | PPO data-separation rule |
| `world_model.type: explicit_physics_and_statistics` | `ExplicitGenerativeModel` |
| `mutates_live_environment: false` | Search isolation rule |

`undetermined.survivor_conditional_risk_limit: null` matches `RiskBudget.survivor_conditional_risk_limit` when the survivor constraint is not configured. Both live environments report mission risk as `not_assessed` even though the 0.01 limit is retained. A physical scenario may store an explicit survivor threshold; its status is then `not_assessed` rather than a computed risk. Debug grid size is `debug_suggestions.grid_rows: 2` and `debug_suggestions.grid_cols: 3`. `configs/scenarios/small_grid.yaml` is the non-executable route illustration. `configs/scenarios/motion_debug.yaml` is the runnable motion snapshot. `configs/scenarios/physical_debug.yaml` is the runnable physical snapshot and does not fill the null research parameters. `configs/scenarios/active_refresh.yaml` is the paired detour scenario. Its loss, residual scale, seed, and deadlines are simulation settings, not a measured sea state. The hand-sized information comparison is built in code so its SNR gate is the zero-residual buoy link plus a 1.5 dB margin. It is not a second measured scenario.

`DecisionView.time_s` is seconds since reset for `PhysicalMaritimeEnv` and `None` for `GridMaritimeEnv`. The view's belief layers stay empty in both modes. Propulsion joules and link diagnostics are runner reads, not planner inputs.

Unset physical and algorithm numbers stay `null` in the YAML templates. They are not given hidden defaults in Python.
