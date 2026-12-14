# Module Interfaces

## Core & Environment

- `maritime_uav.env.load_event_mission_config(path) -> EventMissionConfig`: Loads and validates scenario YAML (including `command_lead_time_s`, `uplink_summary_delay_s`, `downlink_command_delay_s`, and `FallbackPlan` defaults).
- `maritime_uav.env.EventDrivenMissionEnv(config)`:
  - `reset(seed=0) -> ShoreDecisionView`
  - `legal_candidates() -> tuple[JointCandidate, ...]` (canonical sub-metre unique IDs + multi-UAV `probe_specs`)
  - `screening_stats() -> CandidateScreeningStats`
  - `step(candidate_id: str) -> EventTransition` (includes `new_arrived_summaries` and exact-time `new_transfer_events`)
  - `clone() -> EventDrivenMissionEnv`
  - `set_blocked_summary_messages(message_ids)` (training-only causal masking at `SUMMARY_ARRIVAL`)
  - `ledger_entries()`, `transfer_events()`, `generated_summaries()`, `recompute_total_reward()`, `ledger_reconciled()`
- `maritime_uav.mapping.SpatiotemporalBeliefMap(prior)`:
  - `initial_belief()`, `predict_time(belief, time_s)`, `update(belief, batch, ...)`
  - `predict_link_snr_db(...)`, `predict_shore_snr_db(...)`, `predict_buoy_aim_xyz(...)`, `align_buoy_from_public_radars(...)`

## Learning & Rules

- `maritime_uav.learning.features`:
  - `shore_state_feature_dim(config)`, `extract_shore_state_features(view, config, mapper)` (zero future-order leakage)
  - `candidate_feature_dim(config)`, `extract_candidate_features(candidates, max_candidates=..., horizon_s=..., config=...)` (full per-UAV scheduling semantics)
  - `PROBE_TARGET_FEATURE_DIM`, `extract_probe_target_features(probe_spec, config)`
- `maritime_uav.learning.SharedRecurrentActorCritic(NetworkConfig)`:
  - `init_hidden(batch_size=1)`, `encode_step(...)`, `estimate_value(...)`, `forward_step(...)`
  - `predict_aux_value(u_hidden, cand_embed, action_idx, probe_target_feat=...)`
  - `act_single(...)`, `strip_aux_head()`, `clone_frozen_snapshot()`
- `maritime_uav.learning.RecurrentPPOTrainer(mission_config, ppo_config, torch_seed=0)`:
  - `collect_episode(world_seed, deterministic=False, collect_counterfactuals=None, policy_rng_seed=None) -> EpisodeRollout`
  - `update(rollouts) -> UpdateStats`
  - `save_checkpoint(path)` / `load_inference_network(path, strip_aux_head=True)`
- `maritime_uav.learning.counterfactual`:
  - `evaluate_designated_message_counterfactual(...) -> CounterfactualLabelRecord`
  - `decompose_route_value_I_and_Delta(...) -> RouteValueDecomposition`
- `maritime_uav.learning.run_pure_inference(mission_config, network, world_seed, deterministic=True)`
- Shared-interface fixed rules: `DirectProbeRule`, `AgeVarianceRefreshRule`, `MarginThresholdRule`.

## Historical Archive Reproducibility

- `maritime_uav.reproducibility.load_commit_map(path) -> CommitMap`
- `maritime_uav.reproducibility.verify_all_historical_results(repo_root, verify_git=True) -> HistoricalVerificationReport` (separates `offline_matched` and `git_status` against frozen `775ceb4bb665e4a9995a338fdf2337d679443246`).
