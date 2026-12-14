# System Architecture

This repository implements one canonical closed-loop pipeline aligned with `paper-iteration/manuscript.md`:

```text
ShoreDecisionView (public posterior + released orders + cues + arrived summaries + telemetry)
        │
        ▼
JointCandidateGenerator  ──► Legal Joint Candidates (Top-K screened, zero hidden truth)
        │
        ▼
SharedRecurrentActorCritic (MLP + GRU + Masked Policy Head + V(h))
        │   ├── [Deployment / Inference]: aux head stripped, zero simulation branches
        │   └── [Training-only optional]: CounterfactualBranchEvaluator (z=1 vs z=0 clone)
        │                                 ──► stop-grad Y = G^1 - G^0 ──► lambda * MSE(f(u,a), sg(Y))
        ▼
EventDrivenMissionEnv (continuous waypoints, deterministic event clock, two-round continuity)
        │
        ├── ContinuousPhysicalWorld (propulsion, wind, moored buoys, directed links, decoupled from map cell size)
        ├── SpatiotemporalBeliefMap (GP-Kalman wind/links + EKF buoy offsets)
        └── PacketLedger (sole undiscounted team reward: first on-time weighted delivered bits)
```

## Execution vs. Training-Only Boundaries

- **Shared online execution path** (used identically by fixed baseline rules, plain recurrent PPO, and aux-trained PPO at deployment):
  1. `EventDrivenMissionEnv` advances the continuous physical world and processes deterministic timestamped events (`LEG_COMPLETE < COMM_COMPLETE < SUMMARY_ARRIVAL < COMMAND_ARRIVAL < ORDER_RELEASE < MISSION_END`).
  2. At each decision epoch, only shore-visible state (`ShoreDecisionView`) is passed to `JointCandidateGenerator` and `extract_shore_state_features`.
  3. The policy directly selects one legal joint candidate (no online search tree). Commands experience configurable downlink delay; late commands trigger onboard `preloaded_fallback` execution while preserving the policy's original sampled action record.
  4. `PacketLedger` awards `importance * size_bits` strictly once on the first complete shore delivery with `T_p <= D_p` (`gamma = 1.0`).

- **Training-only logic** (`src/maritime_uav/learning/counterfactual.py` and `aux_head` inside `SharedRecurrentActorCritic`):
  - Active only when `use_aux_head=True` during training rollouts.
  - Clones the simulator before a probe summary enters the shore scheduler, constructs paired `z=1` (available) and `z=0` (masked) continuation branches under identical exogenous fields, frozen policy snapshot, and stable-key paired sampling RNG, and produces stop-gradient labels `Y = G^1 - G^0` (preserving positive, zero, and negative values).
  - Only real main-trajectory transitions enter the PPO policy/value loss; counterfactual branches provide auxiliary supervision only.
  - `strip_aux_head()` removes `aux_head` for pure online inference with bit-identical policy and value outputs.
