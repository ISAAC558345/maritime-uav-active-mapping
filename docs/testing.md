# Testing

`tests/test_grid_motion.py` checks the implemented motion behavior. Map aging, packet ownership, observation deduplication, search isolation, and risk termination are not covered, because those behaviors are not implemented.

## Run

From the repository root, with the development extra installed:

```text
pytest
```

The verification run used `.venv\Scripts\python -m pytest` on Python 3.13. Generated output stays in `outputs/` and is gitignored.

## Covered motion behavior

- Five moves, four boundaries, and configured blocked cells.
- Duplicate, missing, unknown, and wrong-count vehicle actions.
- Same target, cell swap, and entering a cell where the other vehicle stays.
- A simultaneous move and a follow into a cell the other vehicle leaves.
- Rejection leaves step, positions, battery, and the motion trace unchanged.
- `reset` restores the snapshot. Same seed and action sequence repeat. Separate environments do not share positions.
- A returned view keeps its positions after a later step.
- The motion-step budget sets `truncated`, then another `step` requires `reset`. Reaching the shore cell does not terminate the mission.
- Sensing, pilot, task, and upload requests are rejected.
- The decision view has empty wind, buoy, and link layers, and mission risk stays `not_assessed`.

## Later behavior

Ownership, delivery credit, observation identity, map aging, branch isolation, and survivor-conditional risk remain future tests. A test should fail until the behavior it names exists. It should not invent a numeric default for an unset physical parameter.
