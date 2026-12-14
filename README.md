# Maritime UAV Active Mapping & On-Time Delivery

[中文说明](README.zh-CN.md)

Centralized, event-driven active mapping and cooperative scheduling for multi-UAV maritime buoy data collection, using continuous-waypoint flight, shore probabilistic map posteriors, centralized recurrent PPO, and training-only counterfactual observation-value auxiliary supervision.

## Current Status & Scope

| Area | Status | Notes |
| --- | --- | --- |
| Continuous physical models (propulsion, wind, moored buoys, directed links, exact-time transfer accounting) | **Implemented & audited** | Continuous flight legs are decoupled from map storage grid cell size; `AbsoluteOUPath` makes exogenous wind, buoy, and link processes invariant to arbitrary event-time partitioning. |
| Shore spatiotemporal probabilistic map (`GP-Kalman` wind/links + `EKF` buoy offsets) | **Implemented & audited** | Public-only posterior updates; `CONFIRMED_NO_PILOT` is never fabricated as `0 dB`. |
| Event-driven two-round continuous mission environment, exact-time packet ledger, & Top-K joint candidate screening | **Implemented & audited** | Shared absolute clock, continuous cache/map/in-flight messages across rounds; exact-time per-packet upload settlement; separated decision/send/arrival/lock/departure timing with zero-leak onboard `FallbackPlan`; unified sub-metre canonical candidate IDs; undiscounted (`gamma = 1.0`) first on-time weighted bits objective. |
| Centralized recurrent PPO (`GRU` backbone + per-UAV semantic candidate policy + `V(h)`) & training-only counterfactual aux head `f(u, a)` | **Implemented & small-sample smoke verified** | Verified end-to-end on small fixed-seed runs: cross-event designated-message pre-arrival counterfactual forking, pre-arrival causal concealment, constructible real positive/zero/negative labels, isolated main-policy RNG, truncation bootstrapping `V(h_T)`, shared-encoder gradient flow, checkpoint save/load, and aux-stripped pure inference with screening-inclusive latency measurement. **No large-scale training or held-out performance claim has been run yet.** |
| Archived frame-based validation evidence (`E01`–`E08`) & commit migration map | **Preserved & independently verified** | Original archives under `docs/experiments/results/E01`–`E08` and `paper-iteration/` are preserved verbatim; verified offline and against frozen Git objects via `scripts/verify_historical_results.py`. |

Deprecated first-edition methods (`POMCPOW` tree search, `HGT`/search value estimators, proposal-only PPO, online generative branch search, legacy demand/refresh scoring, mission/survivor risk budgets, and four-neighbor grid-stepping environments) have been completely removed from the codebase.

## Repository Layout

- `src/maritime_uav/core/` — Core types (`Point2D`, `ShoreDecisionView`, `JointCandidate`, `FallbackPlan`, `ProbeSpec`, `PacketTransferEvent`, three-state observations, deterministic event priorities) and errors.
- `src/maritime_uav/physics/` — Continuous-space physical world, `AbsoluteOUPath` event-partition-invariant exogenous processes, rotor propulsion, wind field, bounded buoy motion, directed free-space + residual radio links, and stable-key RNG streams.
- `src/maritime_uav/sensing/` — Radar geometry and fixed-rate communication slot/airtime accounting.
- `src/maritime_uav/mapping/` — Shore `SpatiotemporalBeliefMap` (`GP-Kalman` + `EKF`), public `MapPrior`, and public radar boresight alignment.
- `src/maritime_uav/env/` — `EventMissionConfig`, `PacketLedger`, `JointCandidateGenerator` (canonical sub-metre IDs & Top-K screening), and `EventDrivenMissionEnv`.
- `src/maritime_uav/learning/` — Public zero-leak feature extraction (`candidate_feature_dim`), `SharedRecurrentActorCritic` (`GRU` + masked policy + `V(h)` + optional training-only `f(u, a)`), designated-message pre-arrival counterfactual evaluation (`I(h, a)` & `Delta(h)`), `RecurrentPPOTrainer`, pure inference, and shared-interface fixed baseline rules.
- `src/maritime_uav/reproducibility/` — Standalone offline + Git-object verifier for archived `E01`–`E08` datasets and cleaned commit SHA mapping (`docs/reproducibility/commit-map.csv`).
- `configs/` — Base conventions (`configs/base.yaml`), two-round mission scenario (`configs/scenarios/two_round_default.yaml`), and recurrent PPO configuration (`configs/learning/recurrent_ppo.yaml`).
- `scripts/` — Runnable CLI entry points for historical archive verification, small-sample two-round smoke checks, and aux-stripped pure inference.
- `docs/` — Architecture, assumptions, interfaces, physics, testing, historical `E01`–`E08` index & preserved results, and commit migration records.
- `paper-iteration/` — Preserved manuscript files (`manuscript.md`, `manuscript.docx`).

## Quick Start

### 1. Install (Python >= 3.11)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev,learning]"
```

### 2. Run Full Test Suite

```bash
python -m pytest -v
```

### 3. Verify Historical `E01`–`E08` Archives & Commit Map

```bash
python scripts/verify_historical_results.py
```

### 4. Two-Round Small-Sample Smoke Verification (Plain Recurrent PPO)

```bash
python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --episodes 2 --seed 42
```

### 5. Two-Round Small-Sample Smoke Verification (With Counterfactual Auxiliary Head)

```bash
python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --aux-head --episodes 2 --seed 42 --save-checkpoint outputs/smoke_aux.pt
```

### 6. Pure Online Inference (Aux Head Stripped, Zero Counterfactual Branches)

```bash
python scripts/run_inference.py --config configs/scenarios/two_round_default.yaml --checkpoint outputs/smoke_aux.pt --seed 42
```

## Documentation Index

- [Architecture](docs/architecture.md)
- [Assumptions](docs/assumptions.md)
- [Interfaces](docs/interfaces.md)
- [Physics](docs/physics.md)
- [Testing](docs/testing.md)
- [Historical Experiments Index (`E01`–`E08`)](docs/experiments/README.md)
- [Commit Migration & Reproducibility](docs/reproducibility/README.md)
- [References](docs/references.md) & [Licensing](docs/licensing.md)
