# Scripts

`run_motion_check.py` loads `configs/scenarios/motion_debug.yaml` and applies one fixed two-step joint sequence. It prints the positions and writes the same text under `outputs/`, which Git ignores.

`run_physical_check.py` loads `configs/scenarios/physical_debug.yaml`, resets with seed 0, and applies one joint step that both moves and stays, then a second joint step. It prints the scenario name, seed, physical time, positions, phase energy, link diagnostics, and risk status.

`run_mission_check.py` loads `configs/scenarios/mission_debug.yaml`, resets with seed 0, collects `pkt_a` on step 0, and uploads it on step 1. It prints the view step, physical time, observations, packet states, joule costs, raw bits, and weighted reward. It runs that path twice and exits if the texts differ or the delivery is not reward 200 and 100 bits.

None of the scripts opens a window, trains a model, or produces a paper figure.

```text
python scripts/run_motion_check.py
python scripts/run_physical_check.py
python scripts/run_mission_check.py
```
