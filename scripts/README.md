# Scripts

`run_motion_check.py` loads `configs/scenarios/motion_debug.yaml` and applies one fixed two-step joint sequence. It prints the positions and writes the same text under `outputs/`, which Git ignores.

`run_physical_check.py` loads `configs/scenarios/physical_debug.yaml`, resets with seed 0, and applies one joint step that both moves and stays, then a second joint step. It prints the scenario name, seed, physical time, positions, phase energy, link diagnostics, and risk status.

Neither script opens a window, trains a model, or produces a paper figure.

```text
python scripts/run_motion_check.py
python scripts/run_physical_check.py
```
