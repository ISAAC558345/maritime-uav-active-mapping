# Research assumptions

These are the version-1 assumptions used by the scaffold. Unset items stay unset. No numerical result in this document comes from a run.

## System

1. Two homogeneous multirotor UAVs fly at a fixed altitude.
2. The mission area is a two-dimensional grid.
3. Each vehicle stays or moves to a side-adjacent cell during the move phase.
4. One shore base schedules both vehicles, receives payload, and is the takeoff and landing site. Its cell is not yet chosen.
5. Payload moves from a buoy, to the cache of the UAV that collects it, to the shore base.
6. The vehicles do not relay payload to each other.
7. Environmental observations are merged by the scheduler. Task division is also decided there. There is one shared belief, not a private map per vehicle.
8. A decision step is phased: move, sense, communicate. Sub-step clocks are not defined (`undetermined.substep_clock`).
9. The posterior stores wind, a position filter for each buoy identity, and a link filter for each designated buoy-peer pair. Reported vehicles, known packets, routes, and visit counts are task and resource state, not covariance layers.
10. Radar measures buoy geometry. The airborne sensor measures wind. A communication pilot or feedback measures the named link.
11. Each buoy has a known anchor. Its true position moves near that anchor. The motion scale is unset.
12. A layer record stores mean, covariance, the step of the last real observation, and the source of that observation.
13. A new valid observation updates the matching record only. Other layers at the same location remain on their own posteriors.
14. Demand uses the candidate routes and visit counts carried in task state. Version 1 computes that forecast explicitly.
15. Detours, sensing hovers, and short pilots are ordinary actions. When their energy parameters exist, time and the relevant device energy are charged. No parameter grants a bonus for a cell.
16. The objective maximizes importance-weighted bits that arrive at the shore base on time.
17. `DataPacket.importance` is fixed at creation. Urgency may use the deadline and the current step, and that urgency is not substituted for importance.
18. Battery, deadline, return-home, mission risk, and survivor-conditional risk are constraints.
19. `mission_risk_limit` is 0.01. `survivor_conditional_risk_limit` is null.
20. The choice to fix ground speed, waveform, scan template, and transmit power is confirmed. Their numeric values are null. Satellites, high-altitude platforms, wireless charging, and three-dimensional paths are out of scope.

## Route illustration

The labels below are the example's own labels. They are not a row-major renumbering. Row 0 is the top row and column 0 is the west column.

```text
(0,0)=1   (0,1)=3   (0,2)=2
(1,0)=4   (1,1)=5   (1,2)=6
```

Direct route: `1 → 3 → 2`, which is `(0,0) → (0,1) → (0,2)`.

Refresh route: `1 → 4 → 5 → 6 → 2`, which is `(0,0) → (1,0) → (1,1) → (1,2) → (0,2)`.

Each consecutive pair shares a side. The same sequences are stored in `configs/scenarios/small_grid.yaml` as an illustration and copied into `configs/scenarios/motion_debug.yaml`. `small_grid.yaml` is not a runner input. The grid size is a debug suggestion, not a paper scenario.

## Motion stage

Step 1 counts integer motion steps. Both vehicles commit from the same previous cells. A legal step stays or moves to a side-adjacent cell inside the grid, avoids configured blocked cells, and does not share a target, swap cells, or enter a cell where the other vehicle stays. Entering a cell the other vehicle leaves is allowed. `is_legal_move` does not perform those joint checks. Cell coordinates must be real integers before any bound, distance, or set test. A candidate route is rejected when any of its cells is blocked.

The motion-step budget truncates the episode. Truncation is not mission termination, flight failure, or a successful delivery. Reaching the shore cell does not land the vehicle or end the task. The motion snapshot places two vehicles on different cells after a notional takeoff; it is not a second base.

No radar, wind, pilot, packet, or link observation is produced. Belief layers stay empty. The battery field keeps `battery_placeholder` and is not a physical charge. Mission risk keeps the confirmed 0.01 limit with status `not_assessed`.

## Physical stage

Step 2 keeps those motion rules and adds the model in [physics.md](physics.md). A physical step still returns reward 0, empty observations, and `terminated=False` on success. `truncated` is only the shared debug step budget. Hidden wind, buoy offsets, residuals, joules, and random streams stay in the simulator. `DecisionView.time_s` is the public physical clock. Grid motion leaves that field `None`.

The survivor threshold remains unset in the debug file, with status `not_configured`. If a scenario sets it, the stored value is still `not_assessed`. Estimating failure probability is later work. The 0.01 mission limit cannot be replaced from a physical scenario file.

## Decision time

At the beginning of step `t`, the runner holds a decision view predicted to `t`. The planner reads that view and returns one joint action. The live environment applies the three phases. Observations created by the step use `step == t`. Delivery reward for the step counts packets whose location becomes the shore base during the step and whose deadline is at least `t`. The map update consumes the batch, including duplicates only once. Prediction then produces the posterior used at `t + 1`.

`WorldState` advances only inside `reset` and `step`. Search branches advance only inside `GenerativeModel.step`. Those generators are different objects.

## Sensing, slots, and settlement

Mission mode keeps the same phase order. The returned view after a committed step is `t + 1`. Observations and deliveries from that action use step `t`. A packet with `deadline_step == t` can still be delivered. After those deliveries are recorded, a remaining packet with `deadline_step <= t` that is not at the shore and not already lost becomes `expired`.

The communication channel for a subslot is the link state at the physics substep that contains the subslot start. Packet length, starting or stopping a pilot, and the order of the action entries do not add another wind, buoy, or residual update. The shared world advances once per physics substep of `T_m`, `T_s`, and `T_c`. Those knots stay on the configured grid. The sense phase also inserts the configured sample offset, including the window end. That knot list is fixed by the scenario, so changing the sensor request does not change the wind, buoy, or residual draws. A pilot stores the channel sample time on `time_s` and the reception-complete time on `received_time_s`. At the start of a communication substep, an airspeed breach is decided before a slot in that substep is opened. The first breach time is kept. After the phase, slots settle in their original order. An operation that starts at or after that time does not run, is not linked, and does not spend buoy or radio energy. Its full requested duration still advances the schedule so a later operation keeps its nominal start. An operation that already started spends only the airtime that occurred. Its link is the geometry and residual saved when the slot opened, not a new measurement after the world has advanced. A zero or non-finite distance aborts the trial only when that operation starts. A finite rotor power on the breaching substep is still charged. If that power overflows or is non-finite, the breach is recorded and that substep is not charged. Power outside the model while the airspeed is still inside the cap aborts the trial. The communication-device load is the device power times the portion of the slot that elapsed before the breach. A buoy that holds exactly the full requested reply, within `1e-9` J, completes that reply.

Wind values are east and north components in m/s. Radar values are slant range in metres and azimuth in radians, measured from north toward east and wrapped to `(-pi, pi]`. A buoy is measured when that slant range is within `radar_max_slant_range_m`. If the horizontal separation is below `radar_min_horizontal_m`, the azimuth is undefined and that buoy produces no radar observation. A pilot value is SNR in dB. The near request is a configured control trigger and does not use the buoy radio. The buoy's short reply uses the buoy-to-UAV link and spends `buoy_tx_power_w` times the reply seconds that were actually transmitted. UAV radio energy is `uav_rf_power_w` times the upload airtime that was actually transmitted. Sensor power and communication-device power are electrical loads, separate from that radio power. Airtime of one packet is `size_bits / bit_rate_bps` seconds.

Observation noise uses the streams `mission.observation.wind`, `mission.observation.radar`, and `mission.observation.pilot`. Those streams are not the wind, buoy, or residual streams. The belief layers stay empty; this stage does not update a posterior.

Settlement order on a committed mission step is: reject an illegal action with no change; abort a non-finite or geometrically unusable trial with no change; mark a finite airspeed breach as flight failure for that vehicle and clip its communication to the airtime before that instant; apply collections and uploads that actually finished on vehicles that remain healthy; add reward only for a first delivery with `t <= deadline_step`; then expire the packets above; then mark the failed vehicle's step-start cache `lost`. A collection attempted by the failed vehicle stays at the buoy. An upload that finished before the breach is still voided and does not add reward. Deliveries already at the shore remain. The other vehicle finishes the same step and can continue alone. If both vehicles fail, the mission terminates. Ordinary channel failure, a short slot, insufficient buoy energy, and a link outside the service interval are business results. They do not remove a vehicle. Physical mode still rejects a finite airspeed breach without committing the step.

## Reward and refresh value

The delivery contribution of one packet is `size_bits * importance` when it reaches the shore base on time. A late packet does not add that contribution. Waiting does not change `importance`.

An information-refresh score may rank a candidate or guide search. `InformationRefreshValue` is the type reserved for that score. It is not a field of `TransitionSample` or `EnvironmentStep`, so it cannot be added again to a delivery return that the transition already computed.

Historical visit counts constrain the demand forecast. They are not rewards.

`RouteDemandPredictor` reads candidate routes and those counts. It does not read a hidden latent, and the belief argument does not change the numbers. Cell `i` of a route is used at `start_step + i`. Identical copies of one route id are one route; conflicting copies are rejected. A route must be four-connected, and inside the supplied grid when one is given. Collection and upload name route indices, so the same cell can serve both events on different steps. A packet collected on the route is uploaded at least one step later. The deadline is that upload step, and a step equal to the deadline remains valid. Events before `resources.step` are omitted. A packet still at its buoy needs a future collection by an active UAV. A cached packet stays with that UAV and is not collected again. A route that names a packet is dropped when that packet is missing, already at the shore, expired, or lost. The surviving routes of one task share weight `1/n`. Wind is forecast on every remaining cell. The collection index also forecasts that buoy's position and the buoy-to-UAV link. The upload index forecasts the UAV-to-shore link. `route_demand` is the sum of those weights at the cell. A supplied visit tuple, including an empty one, contributes `history_weight * count` once at cell level and is not copied onto each layer. `visit_counts is None` means the history was not supplied: the route forecast is still returned and the history term is omitted. The fused `demand` is not added to the delivery reward. The forecast itself does not decide whether a detour is worth flying. A route that names a UAV is kept only when that UAV is standing on the first cell of the remaining suffix. A route with no UAV id skips that check.

An arrival is a committed move into a different cell. A stay, a rejected action, a physical trial that is not committed, and a mission failure that leaves the cell unchanged do not count. A mission failure after the vehicle has already reached the new cell does count. The grid, physical, and mission views publish that tally. An empty tally means the history is known and every count is zero.

## Search branch

`ExplicitGenerativeModel` replays the phased mission transition on a copy of the physical world. The live environment is not an argument, and a branch step does not draw on the live random generator. Both the live step and the branch call `run_phased_transition`. Reward remains the on-time shore delivery. Demand is not added. A finished or truncated snapshot refuses another step before a new snapshot is built. A non-finite delivery reward raises the same error as the live step and does not return a successor.

The public task state has no buoy radio ledger. A branch opened at the scenario start uses the configured initial energy and labels it `configured_initial`. `branch_from_belief` opens a branch from an aligned posterior and the public vehicles, cache, and packets. Its buoy energy is the caller's named hypothesis, not the live private ledger. After a step the branch keeps the balance it spent, labeled `branch_ledger`. A mid-episode search still has no confirmed public source for the real remaining energy. The installed state keeps the posterior clock, the drawn wind, the buoy OU latent, and the directed residual fields. `visit_counts is None` stays unknown even if a vehicle enters a cell. An empty tuple is a known history and does receive arrivals.

When the scenario has process noise or observation noise, the `rng` argument of `step` reseeds that step's hidden streams and observation streams. The same seed repeats, a different seed can change the future, and two sibling branches do not depend on which one is stepped first. A deterministic scenario does not draw, so that `rng` is left unchanged and a same-seed branch still matches a live reset.

`log_likelihood` uses the ideal measurement saved when the branch generated the observation. Later steps copy that record, so the score stays put after the world moves. A pilot or radar attempt that this transition did not emit is recorded as impossible, so another particle's copy of that measurement scores `-inf`. An observation id this branch never recorded is scored against the snapshot at `state.time_s`. `received_time_s` is the later pilot completion time and does not change the score. With zero noise, a matching value has log probability mass 0, and any other value is `-inf`. Two emitted pilots with different sample-time ideals give different finite densities when the pilot noise is positive.

`log_likelihood_batch` compares one transition, not the accumulated history. Received events must agree in layer, subject, source, observer, and sample time. A transition that emitted a pilot does not explain an empty batch, and a transition that missed or lost that pilot does not explain a successful one. Continuous values are scored only after that pattern matches. `public_transition_key` adds packet location and holder, vehicle cell, cache, and mode, and the termination flags. Search widens continuous observation children only inside one such key. A transition that leaves every vehicle failed is closed, and another step on that branch is rejected.

## Active-refresh check

`configs/scenarios/active_refresh.yaml` is a closed simulation setting, not a measured sea state and not a belief-search result. Seed 25 is fixed on the 2 by 3 debug grid. `pkt_a` is 100 bits at importance 1 with deadline 9. `pkt_b` is 100 bits at importance 3 with deadline 9. The buoy-to-UAV other loss is 60 dB and the residual scale is 30 dB, with a residual time scale of one million seconds. At residual 0 the same-cell link is usable, and the link from cell `(1,2)` to the buoy anchored at `(0,0)` is not.

All three live groups run for 10 decision steps. Before any live flight, the world model pairs the direct policy with the adaptive detour on public prior seeds `0` through `4`. Those seeds are not the live seed. Each pair starts from `initial_state` of that prior seed. The detour is selected only when the sum of its rewards is strictly greater. A tie keeps the direct route. Changing only the live seed does not change that comparison.

The direct group flies `uav_0` through `(0,0) → (0,1) → (0,2)`, collects `pkt_a`, and uploads it. Once `uav_0` leaves `(0,2)`, `uav_1` moves there and attempts `pkt_b` without a pilot. The detour sends `uav_0` through `(1,0)`, `(1,1)`, and `(1,2)`, where it pilots `buoy_b`, while `uav_1` moves to `(0,2)`. That joint path is not the single polyline `detour_1_4_5_6_2`: `uav_0` does not fly the last edge into `(0,2)`, because `uav_1` is already there. Both detour groups call `predicts_collection` at step 3, before the collection. The fused group passes the belief that absorbed the pilot. The masked group passes the belief that omitted it. The function collects `pkt_b` only when a one-step branch from that belief, using the configured initial buoy energy and `Random(0)`, leaves `pkt_b` in the UAV cache. Forcing the function to refuse makes both groups leave the packet at the buoy. Both still pay the pilot. Reward is only the first on-time shore delivery of each packet.

On live seed 25 the fair direct delivery and the fused detour delivery are the same, so the detour has no extra on-time bits. The masked detour delivers only `pkt_a`, so the pilot still changes that later assignment. The public-prior sums keep the direct route. These are simulation comparisons, not a claim that a detour is generally useful.

The control changes those deadlines to 3 for `pkt_a` and 1 for `pkt_b`. The same comparison keeps the direct route. Forcing the adaptive detour omits the expired collection and upload, so that rollout delivers nothing. After the first detour step, `direct_1_3_2` no longer starts on `uav_0`'s cell and the forecast drops it. Cell `(1,1)` still names `detour_1_4_5_6_2`. Four recorded arrivals there, at history weight 1, give history demand 4. That term explains past use. It is not added to the delivery reward.

## Particle search

`PomcpowPlanner.plan` takes an explicit `SearchBudget`. The null fields in `configs/planners/pomcpow.yaml` stay null. At step 0, root particles use the configured initial buoy energy and hypothesis `configured_initial`. A later call has to pass `buoy_energy_j` and a hypothesis name; the live ledger is not read. The generator is `random.Random(budget.seed)`, not the live scenario seed, and `BeliefMapModel.sample` is not rolled. Each simulation steps `ExplicitGenerativeModel`. The representative batch updates the posterior before the next proposal, so the belief, resources, and risk used to generate candidates share one step. Actions are chosen only from that proposal. A new continuous child opens inside one public result while the child count is below `max(1, floor(k_observation * visits ** alpha_observation))`. Each kept successor stores its immediate reward and the log likelihood of the representative batch. The next record is drawn from those log weights, and the backed-up value is that record's reward plus its own continuation. A likelihood total of 0 is left unnormalized. The backed-up return is the delivery reward only. Demand is not added. Mission risk stays `not_assessed`.

On `mission_debug.yaml`, `pkt_a` is 100 bits at importance 2, so one on-time shore delivery is worth 200. With depth 2 and discount 1, the checked search returns the collection rather than the stay. A one-step branch that stays first does not deliver inside that depth. The live mission snapshot is unchanged, and the risk object stays `not_assessed`. The budget numbers in the test are a check setting, not an identified solver configuration and not a paper result.

## Information-value check

The hand scenario is built in `experiments/information_value.py`. It is a simulation setting, not a measured sea state and not a paper result. The grid is 2 by 3. `uav_0` starts on `(0,0)`, which is also the shore cell. `uav_1` starts on `(1,2)` and stays. `pkt_sure` is 100 bits at importance 1, already in `uav_0`'s cache, with deadline 0. `pkt_rich` is 100 bits at importance 4 at `buoy_rich`, whose anchor is cell `(0,1)`, with deadline 3. Every group runs for 4 steps, and neither packet is removed from a group. The buoy-to-UAV residual scale is 20 dB and its time scale is one million seconds. Pilot noise and the wind scale are 0. The SNR gate is the zero-residual buoy SNR at `(0,1)` plus 1.5 dB. The zero-residual shore SNR at `(0,0)` stays above that gate, so an upload from the home cell does not depend on the unknown buoy residual. Seed 4 puts the live residual and the fused decision draw above the margin, and the masked decision draw below it.

The direct group uploads `pkt_sure` on step 0 and receives `100 * 1`. Both detours spend step 0 flying to `(0,1)` and piloting `buoy_rich`, so the cached packet expires. At step 1 they call the same decision function. It opens one branch with `Random(0)`, the configured initial buoy energy, and hypothesis `configured_initial`. The fused belief collects `pkt_rich`, returns to `(0,0)`, and uploads it on step 3 for `100 * 4`. The masked belief does not collect, so that group delivers nothing. Both detours pay the 0.200 J pilot. The delivery differences are 400 and 300. No cell visit is added to the reward. Mission risk stays `not_assessed`.

`configs/scenarios/active_refresh.yaml` remains the comparison with no extra on-time bits. On seed 25 the direct group and the fused detour both deliver 200 bits for reward 400. The masked detour delivers 100 bits for reward 100. The public-prior sums remain 1200 and 600, so the opening choice remains `direct`.

## Risk

The mission-risk budget starts from the confirmed limit 0.01. How an action consumes that budget is not specified yet, so the guard does not invent a consumption table. The survivor-conditional threshold has no numeric value. Until it is set, that constraint is `not_configured` rather than silently disabled or replaced by the mission limit.

Battery and return checks are not computed. `configs/base.yaml` still leaves the physical shore cell, battery capacity, and power terms null. The cell in `motion_debug.yaml` is only the motion snapshot, so return feasibility stays unanswered.

## Open parameters

The following must be filled before an experiment can claim to use them. They are `null` in `configs/base.yaml`: altitude, cell size, ground speed, step duration, the physical shore-base cell, initial operational cells and battery, radar period, aircraft and sensing energy, battery capacity, wind and buoy and link noise, buoy motion scale, the definition of link quality, the survivor-conditional threshold, the discount factor, and the rule by which the scheduler discovers a packet that is still only at a buoy. Motion tests do not fill those fields.

Known packets in `TaskResourceState` may therefore be a subset of `WorldState.packets`. The scaffold does not assume the scheduler sees every packet.

## Map aging

`predict` may change a mean and its covariance as time advances. It does not change `observed_at_step`, `observed_at_time_s`, or `source`, because those fields describe the last direct observation. `BeliefState.time_s` is the posterior clock and moves even when no record was measured. Correlation may reduce a neighbour's covariance without writing a direct observation time onto that neighbour. A record that has never been observed uses source `prior` and a null observation step and time. Source `prediction` is reserved for a forecast product that is stored separately from the measurement record. An update writes the sensing source and the measurement step and sample time onto the matched record only.

The filter is initialised from the public prior: stationary wind and residual covariances, and a zero-mean buoy latent with its stationary covariance. It does not read the simulator seed or the hidden initial draw. `predict(to_step)` ages to `to_step` times the decision period from the episode origin at time 0. A negative step or a target earlier than the posterior clock is rejected. `assimilate` uses that same clock: `next_time_s` must be `next_step` times the decision period, and a negative step is rejected. `sample` draws only when `resources.step` is the posterior step, and it checks that before using the caller generator. Observations are sorted by sample time. An id that was already fused is compared first, using a lossless fingerprint that includes `received_time_s`, endpoint kinds, and exact float text. The same contents do not update again, and different contents are a conflict, even when the sample time is already behind the clock. A new id whose sample time is earlier than the clock is late. Otherwise the posterior is predicted to that time and the measurement is fused. A buoy whose prior position is vertically aligned with the observer cannot linearise azimuth. That one observation is recorded and skipped, and the rest of the batch continues. When `HPH^T + R` is numerically zero, a matching innovation keeps the mean and covariance and still records the sample time; a different innovation is rejected before the belief is replaced. That covers a zero-radius buoy, whose compression Jacobian is zero, even when the latent covariance is not. A singular innovation covariance that is not numerically zero is still rejected. Wind and link residuals use the same linear OU step as the physical model. The buoy EKF uses that step on the latent displacement and linearises the radar slant and wrapped azimuth. The stored buoy mean stays that latent. Its map coordinate is the known anchor plus the radial compression. A link posterior is a residual in dB. A pilot SNR is the public geometric baseline, using the compressed buoy-position posterior and the known anchor for the boresight, plus the residual posterior and the pilot noise. Shore residuals stay on that prior until a shore observation exists.
