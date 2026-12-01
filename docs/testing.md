# Testing

`tests/test_grid_motion.py` checks discrete motion and the input-validation fixes. `tests/test_physical_model.py` checks the physical clock, wind, buoys, propulsion, links, envelope rejection, random streams, and the public decision view. `tests/test_mission_delivery.py` checks step indexing, on-time reward, ownership, sensor layers, slot gates, whole-step flight failure, and atomic rejection. `tests/test_belief_map.py` checks the shared Kalman and EKF updates. Demand, search, and risk probability are not covered.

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

## Later behavior

Branch isolation inside search and survivor-conditional risk remain future tests. A test should fail until the behavior it names exists. It should not invent a numeric default for a null research parameter in `configs/base.yaml`.
