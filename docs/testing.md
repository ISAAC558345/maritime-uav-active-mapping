# Testing

`tests/test_grid_motion.py` checks discrete motion and the input-validation fixes. `tests/test_physical_model.py` checks the physical clock, wind, buoys, propulsion, links, envelope rejection, random streams, and the public decision view. `tests/test_mission_delivery.py` checks step indexing, on-time reward, ownership, sensor layers, slot gates, whole-step flight failure, and atomic rejection. `tests/test_belief_map.py` checks the shared Kalman and EKF updates. `tests/test_demand.py` checks the route forecast and arrival counts. `tests/test_world_model.py` checks isolated rollouts. `tests/test_active_refresh.py` checks the paired detour. Search and risk probability are not covered.

## Run

From the repository root, with the development extra installed:

```text
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/run_motion_check.py
python scripts/run_physical_check.py
python scripts/run_mission_check.py
git diff --check
```

The verification for this physical-model commit used `.venv\Scripts\python` on Python 3.13.5. `pytest -q` reported `54 passed`. `run_motion_check.py` printed the two-step motion snapshot. `run_physical_check.py` was run twice with scenario `physical_debug`, seed 0, and the same actions; the two standard outputs matched. Generated text stays in `outputs/` and is gitignored. No GitHub Actions result is recorded here.

The reset and numeric-validation fix was checked with the same interpreter. `pytest -q` reported `57 passed`. The motion script still printed the two-step snapshot. The physical script was run twice and the two standard outputs matched. `git diff --check` reported only the existing CRLF normalization warnings.

The sensing and delivery commit was checked with the same interpreter. `pytest -q` reported `66 passed`. The motion script still printed the two-step snapshot. The physical script's two captured outputs matched at 3055 bytes. `run_mission_check.py` collected `pkt_a` on step 0 with reward 0 and delivered it on step 1 with reward 200 and 100 raw bits; its two internal runs matched. No GitHub Actions result is recorded here.

The event-timing fix was checked with the same interpreter. `pytest -q` reported `70 passed`. The new mission tests cover a shared-buoy collection after the other vehicle is already outside the envelope, sample instants at 10.2 s, 11.5 s, and 12.0 s, separate pilot sample and completion times, and rejection of a non-finite noise variance before the step commits.

The shared-map commit was checked with Python 3.13.5. `pytest -q` reported `76 passed`. The belief tests compare one wind update, one buoy update, and one pilot update with the textbook formulas written in the test. `run_mission_check.py` still delivered 100 bits and reward 200, and its two runs matched.

The communication-settlement commit was checked with the same interpreter. `pytest -q` reported `79 passed`. The new mission tests use a communicate-phase wind of 15 m/s from a stated instant. At 11 s the finished 0.8 J pilot reply is kept, the 11–12 s collection spends nothing, and the other vehicle still collects 1 J from a buoy that started with 2 J. A reply cut at 10.5 s spends 0.1 J, a request cut before the reply spends nothing, and an upload that finished before the breach is voided with reward 0. `run_mission_check.py` still delivered 100 bits and reward 200.

The observation-fusion commit was checked with the same interpreter. `pytest -q` reported `82 passed`. The default mission's `(0, 0)` wind sample at 10 s now fuses, and predicting to step 1 lands on 16 s. A contradictory zero-variance sample is rejected. A radar batch whose prior sits under the observer records a degenerate azimuth and still updates the other buoy with the textbook EKF. The same mission still delivered 100 bits and reward 200.

The information-demand commit was checked with the same interpreter. `pytest -q` reported `96 passed`. The new tests use a direct route `(0,0)→(0,1)→(0,2)` and a detour `(0,0)→(1,0)→(1,1)→(1,2)→(0,2)`, both starting at step 1 and collecting and uploading at `(0,2)`. Deadline 5 keeps both at weight 1/2. Cell `(0,0)` then has route demand 1 and, with 4 arrivals at history weight 0.25, fused demand 2. Repeating the direct route id does not change those numbers. Raising the count from 4 to 7 changes only the history term, to demand 2.75. Deadline 3 drops the detour and gives the direct route weight 1. A packet that is at the shore, expired, lost, or missing drops both routes. An omitted visit history still returns the route forecast. A stay, a rejected action, a physical envelope rejection, and a mission failure that does not change the cell add no arrival. A mission failure after the move reaches the new cell counts that arrival. `run_motion_check.py` still printed the two-step snapshot. The physical script's two captured outputs matched at 3055 bytes. `run_mission_check.py` still delivered 100 bits and reward 200, and its two runs matched.

The route-timing commit was checked with the same interpreter. `pytest -q` reported `98 passed`. The direct route is now `(0,0)→(0,1)→(0,2)→(0,2)`, collecting at index 2 (step 3) and uploading at index 3 (step 4). The detour adds a second visit to `(0,2)` and uploads at step 6. Deadline 6 keeps both routes at weight 1/2, and cell `(0,2)` then has route demand 5 because each route records wind, the buoy, the uplink, wind again, and the shore link. Deadline 5 keeps only the direct route at weight 1. Cell `(0,0)` is still route demand 1 and fused demand 2 with four arrivals, or 2.75 with seven. A decision at step 6 with the packet already cached emits only the remaining upload cell and does not emit steps 1–5. A route assigned to another UAV is dropped. A diagonal jump and a same-step collect and upload are rejected. The mission debug candidate emits wind, `buoy:buoy_a`, `link:buoy_to_uav:buoy_a`, and `link:uav_to_shore:shore_base` on cell `(0,0)`, with route demand 5.

The execution-boundary commit was checked with the same interpreter. `pytest -q` reported `108 passed`. A shore upload that would start at the 11 s breach is not linked, even when the UAV and the shore antenna occupy the same point, and the step still commits the flight failure. A pilot that starts before that breach still spends its 0.8 J reply. A buoy balance of exactly 0.4 J completes a 1 W, 0.4 s reply and leaves 0 J; 0.399 J does not. An airspeed of `1e308` above the cap records the failure and charges no rotor energy for that substep. The same airspeed under the cap aborts the trial and leaves the snapshot unchanged. A fingerprint distinguishes `received_time_s` and the next float after 1. `sample` rejects a resource step that is not the posterior step before drawing. `assimilate` rejects a negative step and a time that is not the decision clock. A zero-radius radar reading that matches `sqrt(100^2 + 48^2)` and `atan2(100, 0)` keeps the latent mean at 0 and the covariance at `4 I`, and stamps time 4 s. A slant that is 1 m longer is rejected and the prior is unchanged.

The world-model commit was checked with the same interpreter. `pytest -q` reported `111 passed`. On `mission_debug.yaml`, the live mission and an independent branch both collect for reward 0 and then deliver 100 bits for reward 200. The buoy ledger goes from the configured 10000 J to 9999 J on `buoy_a` and stays there on the upload; `buoy_b` stays at 10000 J. A second branch stepped after the first, from the same parent, matches the first branch's collection. The parent snapshot and an unstepped live environment stay at their original clock. A zero-noise wind observation has log probability mass 0, a wind value of `(1, 0)` is `-inf`, and changing `received_time_s` does not change the score. An unknown visit history stays unknown after a move into `(0, 1)`, while a known empty history becomes one arrival. The 11 s gust produces the same failure, packet locations, and buoy ledger on the branch and the live step. `run_motion_check.py` still printed the two-step snapshot with rewards 0. The physical script's two captured outputs matched at 3055 bytes. `run_mission_check.py` still delivered 100 bits and reward 200, and its two runs matched.

The posterior-rollout commit was checked with the same interpreter. `pytest -q` reported `114 passed`. After the debug mission collects and the wind observation is fused, a branch opened from the 16 s posterior uploads for reward 200 and 100 bits, then takes one more step and reaches 48 s. Its buoy hypothesis starts at the named 5000 J on `buoy_a`, not at the live private 9999 J, and the upload does not change it. A separate branch named at 10000 J spends 1 J on the 1 s collection and leaves 9999 J. A wind observation drawn at 10 s in a field with `sigma = 1` and `tau = 0.05` scores 0 against the saved ideal, while the same value plus 1 m/s scores `-inf`. A later step does not change that score. Caller seeds 1 and 2 produce different futures; repeating seed 1 matches, including when the two seeds are stepped in the other order. With `max_motion_steps = 1`, the live step and the branch both stop after the collection and reject the upload. Importance `1e308` makes the delivery reward non-finite; both callers raise and leave the previous snapshot in place.

The active-refresh commit was checked with the same interpreter. `pytest -q` reported `116 passed`. On `active_refresh.yaml` the world-model comparison chose the detour. The live direct group delivered 100 bits for reward 100 and made no pilot. The detour that used the pilot delivered 200 bits for reward 400 and assigned `collect_pkt_b`. The masked twin delivered 100 bits for reward 100, assigned `idle`, and occupied the same cells. Both detour groups spent 0.200 J on the pilot. The script printed posterior means of 22.286 dB at `(1,2)` and 19.667 dB at `(0,2)`; the masked means stayed 0. After the first detour step the forecast no longer named `direct_1_3_2`. Cell `(1,1)` kept `detour_1_4_5_6_2` and history demand 4. Move, sense, and communicate joules matched between the two detour groups. The tight-deadline control chose the direct route, delivered 100 bits for reward 100, and the forced detour delivered nothing. `run_motion_check.py` still printed the two-step snapshot with rewards 0. The physical script's two captured outputs matched at 3055 bytes. `run_mission_check.py` still delivered 100 bits and reward 200, and its two runs matched. These figures are the benchmark log for this simulation setting. They are not a field measurement or a paper result.

## Covered motion behavior

- Five moves, four boundaries, and configured blocked cells.
- Grid coordinates reject booleans, floats, and numeric strings in YAML and in direct `GridCoord` construction before bounds or route-distance checks.
- Candidate routes must stay four-connected and off blocked cells. The `motion_debug.yaml` refresh route `1→4→5→6→2` still loads.
- Duplicate, missing, unknown, and wrong-count vehicle actions.
- Malformed move, sense, id, container, and upload values return stable reasons instead of a type error. `SenseRequest.NONE` is accepted. A named sense enum is `unsupported_sense`.
- Joint-action entry order does not change the committed cells. A rejected action leaves the episode unchanged, and the next legal action matches a control environment.

## Covered physical behavior

- Cell centres, east and north signs, half-open continuous-to-cell mapping, and the 10 s move or stay phase.
- A 2 s sense and 3 s communicate reservation makes one step 15 s and places link diagnostics at 12 s. Zero phases and a duration that is not divisible by the maximum substep are covered.
- Squared-exponential value `exp(-1/2)`, OU coefficient `exp(-1)`, covariance factorization, zero-variance wind, a fixed innovation, and a nonzero-variance time change.
- Buoy compression for radius 5 m and latent `(3, 4)` m, the zero-radius and zero-sigma cases, the offset bound, and identity after a cell crossing.
- Relative airspeed for tailwind, headwind, crosswind, and hover. Rotor power at 0 and 10 m/s against the stated hand values. Move, hover, and cumulative joules, including a headwind case checked with an independent closed form.
- Airspeed equal to the cap, airspeed above the cap, and a breach that appears only in the reserved hover. The failed trial leaves the committed snapshot unchanged, and a later legal action matches a control run.
- Free-space loss at 100 m and 200 m, the 6 dB doubling, thermal noise, zero distance, directed link identity, anchor pointing, and three-dimensional distance.
- Same seed, reset, different seeds, action order, diagnostic reads, illegal actions, and buoy-stream changes that do not move the wind stream.
- Decision views hide wind, buoy offset, residuals, diagnostics, and generators. Reward is 0, belief layers are empty, mission risk is `not_assessed`, and the step budget uses `truncated`.

## Covered mission behavior

- A 100 bit packet with importance 2 and `deadline_step` 1 yields reward 0 on the collection step and reward 200 with 100 raw bits when it reaches shore on step 1. The returned view is step 2. Repeating the upload is rejected. Missing that delivery expires the packet.
- Two vehicles cannot claim one buoy packet, a vehicle cannot upload another vehicle's cache, and a packet cannot be collected and uploaded in the same step. Cache ids match the inventory after collection, channel failure, delivery, expiry, and loss.
- Wind, radar, and pilot measurements produce only their own layer. Uncovered and geometrically degenerate buoys produce no radar observation. Observation noise does not move the environment streams.
- `100 bit / 100 bit/s` occupies 1 second. The tests cover an exact fit, a short slot, both sides of the SNR gate, insufficient buoy energy, transmission with a failed reception, and a link outside the service interval. Changing packet length, the pilot, or action order does not change the hidden physical state.
- One vehicle can record a provisional upload and then breach the airspeed cap in the same step. That upload is voided, its old cache is lost, the packet it tried to collect stays at the buoy, and an earlier shore delivery remains. The other vehicle delivers and can continue. Both vehicles failing terminates the mission. A channel failure does not.
- The same seed and actions match. A rejected reset, an illegal action, and a non-finite power leave the clock, positions, ledger, inventory, trace, and random state unchanged.

## Covered demand behavior

- Two routes of one task each receive weight 1/2 when both uploads meet the deadline. Deadline 6 keeps the direct upload at step 4 and the detour upload at step 6. Deadline 5 keeps only the direct route. A second task is normalized on its own.
- Wind is recorded on every remaining route cell. The collection index also records the buoy position and the buoy-to-UAV link. The upload index records the UAV-to-shore link, including when that cell was already visited for collection.
- An identical duplicate route id does not increase demand. A conflicting duplicate, an off-route collection cell, a repeated cell without an index, a diagonal route, a same-step collect and upload, a blocked cell, a boolean start step, a negative history weight, and a repeated visit cell are rejected. A cached packet is not forecast for another UAV, and events before the decision step are omitted.
- Changing the arrival count changes `history_demand` and the fused demand only. `visit_counts is None` keeps the route term and sets `history_known` false. A delivered, expired, lost, or unknown packet removes its routes and can leave a history-only cell.
- A named UAV that is not standing on the first remaining cell drops that route. A route without a UAV id does not use that check.
- Grid and physical commits count a cell change. Stays, illegal actions, and an uncommitted envelope breach do not. A mission vehicle that fails only after arriving is counted; one that fails without leaving its cell is not. The delivery reward stays unchanged.

## Later behavior

Branch isolation of one mission rollout and the paired refresh comparison are covered. Isolation inside belief search, and survivor-conditional risk, remain future tests. A test should fail until the behavior it names exists. It should not invent a numeric default for a null research parameter in `configs/base.yaml`.
