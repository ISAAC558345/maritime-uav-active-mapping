# Tests

No tests are included in this scaffold, and none have been run. Do not add a test that passes without checking a behavior.

When test modules exist, install the project with its development extra and, from the repository root, run:

```text
pytest
```

That command is documentation for a later round. It was not run while creating the scaffold.

Future tests should cover at least:

- Motion stays in place or enters a side-adjacent cell, using `is_legal_move`.
- The documented direct route and refresh route are legal step sequences, and the route labels are the labels in `docs/assumptions.md`.
- A packet has one owner. Delivery credit is given only when that packet reaches the shore base on time, and waiting does not increase `importance`.
- Sharing an observation keeps its `observation_id`. A new measurement receives a new id. Alignment uses `step`.
- Map prediction ages a posterior without erasing the last observation identity. An update refreshes the matching layer and subject only.
- Sampling and generative steps use branch state and a branch generator. They do not change live positions, battery, cache, or the simulator generator.
- Mission-risk exhaustion is a terminal condition. The survivor-conditional threshold stays configurable and is currently unset, so tests must not invent its value.
- Information-refresh value is absent from `TransitionSample.reward` and `EnvironmentStep.reward`.

A test should fail until the behavior it names is implemented.
