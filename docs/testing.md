# Testing & Verification Guide

Run the full deterministic suite with:

```bash
python -m pytest -q
```

## Current Test Suite

| Test file | Coverage |
| --- | --- |
| `tests/test_physics_and_map.py` | ITU-R P.525 FSPL, thermal noise, pointing loss, buoy radial compression, radar geometry, fixed-rate slot accounting, non-axis-aligned continuous flight legs, map cell-size invariance of physical flight path/time/energy, GP-Kalman/EKF updates, idempotence/conflict checks, and no fabricated `0 dB` on `CONFIRMED_NO_PILOT`. |
| `tests/test_event_env_and_permissions.py` | Inclusive deadline `T_p <= D_p`, late/duplicate packet zero-credit, two-round order release isolation & state continuity, deterministic same-timestamp `EVENT_PRIORITY` ordering, parameterized `16 s / 17 s` control timing boundary, late-command fallback without falsifying policy actions, three-state summaries, and strict zero leakage from mutated hidden truth or unreleased future orders. |
| `tests/test_recurrent_ppo_and_counterfactual.py` | Bit-identical policy/value outputs after `strip_aux_head()`, counterfactual state isolation & `Delta(h) = R(h) + I(h, m) - I(h, d)` identity, constructible positive/zero/negative counterfactual labels, shared-encoder gradient flow from aux MSE, small-sample two-round smoke runs for plain & aux PPO, checkpoint save/load pure inference, and shared-interface fixed baseline rules. |
| `tests/test_historical_reproducibility.py` | Independent verification of archived `E01`–`E08` datasets, foreign keys, per-packet ledgers, key published regression metrics, and strict rejection of unknown/invalid short SHAs. |

## Disposition of Legacy Pre-Refactor Tests

- **Migrated into current suite**: physics/propulsion/links (`test_physical_model.py`), fixed-rate transfer/deadline/ledger (`test_mission_delivery.py`), GP-Kalman/EKF belief map (`test_belief_map.py`), and historical `E01`–`E08` archive checks (`test_e01..e08*.py` -> `test_historical_reproducibility.py` + `verify_historical_results.py`).
- **Removed with deprecated algorithms**: `test_pomcpow.py`, `test_world_model.py`, `test_demand.py`, `test_active_refresh.py`, `test_information_value.py`, `test_grid_motion.py`.
