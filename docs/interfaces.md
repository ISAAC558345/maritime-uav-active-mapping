# Module Interfaces

## Core & Environment

- `maritime_uav.env.load_event_mission_config(path) -> EventMissionConfig`: Loads and validates scenario YAML.
- `maritime_uav.env.EventDrivenMissionEnv(config)`:
  - `reset(seed=0) -> ShoreDecisionView`
  - `legal_candidates() -> tuple[JointCandidate, ...]`
  - `screening_stats() -> CandidateScreeningStats`
  - `step(candidate_id: str) -> EventTransition`
  - `clone() -> EventDrivenMissionEnv`
  - `set_blocked_summary_messages(message_ids)` (training-only counterfactual masking)
  - `ledger_entries()`, `recompute_total_reward()`, `ledger_reconciled()`
- `maritime_uav.mapping.SpatiotemporalBeliefMap(prior)`:
  - `initial_belief() -> BeliefState`
  - `predict_time(belief, time_s) -> BeliefState`
  - `update(belief, batch, allow_out_of_order_replay=..., all_history_observations=...) -> BeliefState`
  - `predict_link_snr_db(belief, buoy_id=..., point_xy=..., predict_time_s=...) -> (mean_db, var_db2)`
  - `predict_buoy_aim_xyz(belief, buoy_id=..., target_time_s=...) -> (x, y, z)`

## Learning & Rules

- `maritime_uav.learning.SharedRecurrentActorCritic(NetworkConfig)`:
  - `init_hidden(batch_size=1)`
  - `forward_step(state_feat, cand_feats, cand_mask, hidden)`
  - `predict_aux_value(u_hidden, cand_embed, action_idx)`
  - `act_single(state_np, cand_np, mask_np, hidden, deterministic=..., uniform_sample=...)`
  - `strip_aux_head() -> SharedRecurrentActorCritic`
- `maritime_uav.learning.RecurrentPPOTrainer(mission_config, ppo_config, torch_seed=0)`:
  - `collect_episode(world_seed, deterministic=False) -> EpisodeRollout`
  - `update(rollouts) -> UpdateStats`
  - `save_checkpoint(path)` / `load_inference_network(path, strip_aux_head=True)`
- `maritime_uav.learning.run_pure_inference(mission_config, network, world_seed, deterministic=True)`
- `maritime_uav.learning.decompose_route_value_I_and_Delta(...) -> RouteValueDecomposition`
- Shared-interface fixed rules: `DirectProbeRule`, `AgeVarianceRefreshRule`, `MarginThresholdRule`.

## Historical Archive Reproducibility

- `maritime_uav.reproducibility.load_commit_map(path) -> CommitMap` (`resolve_old_to_new`, `resolve_any_to_cleaned`, strict `CommitMapError` on unknown/ambiguous short SHAs).
- `maritime_uav.reproducibility.verify_all_historical_results(repo_root) -> HistoricalVerificationReport`.
