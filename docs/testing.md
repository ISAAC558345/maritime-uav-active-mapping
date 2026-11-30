# Testing

`tests/test_grid_motion.py` checks discrete motion and the input-validation fixes. `tests/test_physical_model.py` checks the physical clock, wind, buoys, propulsion, links, envelope rejection, random streams, and the public decision view. Map aging, packet ownership, observation deduplication, search isolation, and risk termination are not covered, because those behaviors are not implemented.

## Run

From the repository root, with the development extra installed:

```text
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/run_motion_check.py
python scripts/run_physical_check.py
git diff --check
```

The verification for this physical-model commit used `.venv\Scripts\python` on Python 3.13.5. `pytest -q` reported `54 passed`. `run_motion_check.py` printed the two-step motion snapshot. `run_physical_check.py` was run twice with scenario `physical_debug`, seed 0, and the same actions; the two standard outputs matched. Generated text stays in `outputs/` and is gitignored. No GitHub Actions result is recorded here.

The reset and numeric-validation fix was checked with the same interpreter. `pytest -q` reported `57 passed`. The motion script still printed the two-step snapshot. The physical script was run twice and the two standard outputs matched at 6112 bytes. `git diff --check` reported only the existing CRLF normalization warnings.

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

## Later behavior

Ownership, delivery credit, observation identity, map aging, branch isolation, and survivor-conditional risk remain future tests. A test should fail until the behavior it names exists. It should not invent a numeric default for a null research parameter in `configs/base.yaml`.
