# System Architecture

This repository implements one canonical closed-loop pipeline aligned with `paper-iteration/manuscript.md` (Sections 2, 3, and 5):

```text
ShoreDecisionView (public posterior + released orders + cues + arrived summaries + causal pending count)
        │
        ▼
JointCandidateGenerator  ──► Legal Joint Candidates (canonical sub-metre IDs, Top-K screened, zero hidden truth)
        │
        ▼
SharedRecurrentActorCritic (MLP + GRU + Per-UAV Semantic Masked Policy Head + V(h))
        │   ├── [Deployment / Inference]: aux head stripped, zero simulation branches
        │   └── [Training-only optional]: Designated-message CounterfactualBranchEvaluator
        │                                 (cross-event lineage, pre-arrival fork z=1 vs z=0, common-horizon check)
        │                                 ──► stop-grad Y = G^1 - G^0 ──► lambda * MSE(f(u,a,target), sg(Y))
        ▼
EventDrivenMissionEnv (continuous waypoints, separated send/arrival/lock/depart, exact-time per-packet settlement)
        │
        ├── ContinuousPhysicalWorld (AbsoluteOUPath event-partition-invariant wind/buoy/link fields)
        ├── SpatiotemporalBeliefMap (GP-Kalman wind/links + EKF buoy offsets, decoupled map storage grid)
        └── PacketLedger (sole undiscounted team reward: first on-time weighted delivered bits, T_p <= D_p)
```

## Execution vs. Training-Only Boundaries

- **Shared online execution path** (used identically by fixed baseline rules, plain recurrent PPO, and aux-trained PPO at deployment):
  1. `EventDrivenMissionEnv` advances `ContinuousPhysicalWorld` on event-partition-invariant `AbsoluteOUPath` trajectories and settles physical sub-events (`RADAR_SAMPLE`, `PACKET_UPLOAD_COMPLETE`, `COLLECT_COMPLETE`, `PILOT_COMPLETE`) at their exact timestamps before decision triggers (`LEG_COMPLETE`, `COMM_COMPLETE`, `SUMMARY_ARRIVAL`, `COMMAND_ARRIVAL`, `ORDER_RELEASE`, `MISSION_END`).
  2. At each decision epoch, only shore-visible state (`ShoreDecisionView`) is passed to `JointCandidateGenerator` and `extract_shore_state_features` (strictly normalized with public fleet constants; zero dependence on total/unreleased packet count).
  3. Commands separate decision (`t_dec`), send (`t_sent`), arrival (`t_sent + downlink_command_delay_s`), lock (`t_dec + command_lead_time_s`), and departure. Late commands execute strictly onboard `FallbackPlan` without reading any field of the unarrived shore command while keeping the policy's original sampled `candidate_id` and `log_prob`.
  4. `PacketLedger` awards `importance * size_bits` strictly once on the first complete shore delivery with `T_p <= D_p` (`gamma = 1.0`).

- **Training-only logic** (`src/maritime_uav/learning/counterfactual.py` and `aux_head` inside `SharedRecurrentActorCritic`):
  - Active only when `use_aux_head=True` during training rollouts.
  - Tracks every actually executed probe via stable `probe_id` and `origin_decision_index` across arbitrary intermediate events and round boundaries.
  - Forks strictly BEFORE the target summary enters the shore scheduler (`SUMMARY_ARRIVAL`), with identical pre-arrival `pending_summary_count`, features, belief map, hidden states, and paired stable-key sampling RNG.
  - Only real main-trajectory transitions enter PPO policy/value losses (with true value bootstrapping `V(h_T)` on `max_decisions` truncation); only common-horizon-completed counterfactual pairs enter stop-gradient auxiliary supervision `lambda * MSE(f(u, a, target), sg(Y))`.
  - `strip_aux_head()` removes `aux_head` for pure online inference with bit-identical policy, value, and recurrent hidden outputs.
