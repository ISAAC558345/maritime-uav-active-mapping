# Scripts

All runnable CLI entry points for the refactored event-driven architecture:

- `scripts/verify_historical_results.py`: Independently verifies preserved `E01`–`E08` archives (row counts, foreign keys, per-packet ledgers, key published statistics) and the 51-row cleaned commit map (`docs/reproducibility/commit-map.csv`).
- `scripts/run_two_round_smoke.py`: Runs a bounded small-sample smoke verification of centralized two-round recurrent PPO (plain mode by default, or `--aux-head` for training-only counterfactual observation-value supervision) and optional checkpoint export. Does **not** launch large-scale training.
- `scripts/run_inference.py`: Loads a saved checkpoint, strips any training auxiliary head, and executes aux-free, branch-free online inference on a seeded episode.
