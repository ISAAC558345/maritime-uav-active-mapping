# Utilities

This directory is reserved for episode identifiers, seeding, and configuration merging. It is not an importable package until an implementation adds `__init__.py`. Motion files are loaded by `maritime_uav.envs.load_motion_scenario`, physical files by `load_physical_scenario`, and mission files by `load_mission_scenario`. A merger for the full config stack is not implemented. The named physical random streams live in `maritime_uav.physics.random`.

Observation subject ids already have a fixed format in `maritime_uav.core.types`. Observation event ids remain opaque unique strings assigned by the future sensing code.

When a loader is added, it will deep-merge YAML in this order:

1. `configs/base.yaml`
2. `configs/scenarios/<scenario>.yaml`
3. `configs/models/<model>.yaml`
4. `configs/planners/<planner>.yaml`

A later file replaces the same key. `configs/local*.yaml` is gitignored and is never a substitute for the tracked templates.
