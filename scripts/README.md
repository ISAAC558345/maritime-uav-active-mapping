# Scripts

`run_motion_check.py` loads `configs/scenarios/motion_debug.yaml` and applies one fixed two-step joint sequence. It prints the positions and writes the same text under `outputs/`, which Git ignores. It does not open a window, train a model, or produce a paper figure.

Run it after installing the package:

```text
python scripts/run_motion_check.py
```
