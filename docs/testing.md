# Testing

No test module is included, and no test, import check, or experiment was run for this scaffold. A passing placeholder would not be evidence, so none was added.

## Categories

Future tests fall into four groups:

- Contract tests check adjacency, ownership, observation identity, and the separation between live state and branch state.
- Map tests check aging and the rule that an observation refreshes one matching record.
- Safety tests check mission-risk termination and the refusal to invent the unset survivor threshold.
- Later algorithm tests check demand, generative likelihood, search, and proposals after those methods exist. They are out of scope until the corresponding stage is implemented.

## Acceptance

A test names one observable behavior and fails while that behavior is absent. It does not assert a constant true value, skip itself, or accept every exception. It does not require a downloaded dataset or a trained weight file. Small grid fixtures may live under `tests/` and remain tracked; generated logs and checkpoints stay gitignored.

Unset research parameters stay outside assertions. A test may assert that missing `shore_base_cell` or `survivor_conditional_risk_limit` is reported as not configured. It may not substitute a private numeric default and then treat that default as a result.

## Behaviors to cover first

- `is_legal_move` accepts a stay and a side-adjacent step, and rejects a step that changes row and column together.
- The direct route `(0,0) → (0,1) → (0,2)` and the refresh route `(0,0) → (1,0) → (1,1) → (1,2) → (0,2)` are legal. Their labels are 1, 3, 2 and 1, 4, 5, 6, 2 as written in `docs/assumptions.md`.
- A packet has one location and one holder. Importance is unchanged by waiting. Delivery reward is added only for on-time arrival at the shore base.
- Reusing an `observation_id` is a shared event. A second measurement of the same subject has a different id. Batches align on `step`.
- Prediction preserves the last observation step and source while uncertainty ages. Update changes the matched layer and subject only.
- A sampled branch and a generative step do not change live positions, battery, cache contents, or the simulator's random generator.
- Exhausting the mission-risk budget is terminal. The survivor-conditional threshold remains an input and is currently unset.

## How to run tests later

After the development extra is installed, from the repository root:

```text
pytest
```

`pyproject.toml` points pytest at `tests/` and adds `src/` to the Python path. That command was not run in this round. Continuous-integration workflows are not part of the scaffold.
