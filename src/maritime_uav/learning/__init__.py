"""Centralized recurrent PPO, training-time counterfactual supervision, and fixed rules."""

from maritime_uav.learning.counterfactual import (
    CounterfactualLabelRecord,
    ProbeDispatchRecord,
    RouteValueDecomposition,
    decompose_route_value_I_and_Delta,
    evaluate_designated_message_counterfactual,
)
from maritime_uav.learning.features import (
    CANDIDATE_FEATURE_DIM,
    PROBE_TARGET_FEATURE_DIM,
    candidate_feature_dim,
    extract_candidate_features,
    extract_probe_target_features,
    extract_shore_state_features,
    shore_state_feature_dim,
)
from maritime_uav.learning.network import NetworkConfig, SharedRecurrentActorCritic
from maritime_uav.learning.ppo import (
    EpisodeRollout,
    PPOConfig,
    RecurrentPPOTrainer,
    StepRecord,
    UpdateStats,
    load_ppo_config,
    run_pure_inference,
)
from maritime_uav.learning.rules import (
    AgeVarianceRefreshRule,
    DirectProbeRule,
    MarginThresholdRule,
    evaluate_rule_episode,
)

__all__ = [
    "AgeVarianceRefreshRule",
    "CANDIDATE_FEATURE_DIM",
    "CounterfactualLabelRecord",
    "DirectProbeRule",
    "EpisodeRollout",
    "MarginThresholdRule",
    "NetworkConfig",
    "PPOConfig",
    "PROBE_TARGET_FEATURE_DIM",
    "ProbeDispatchRecord",
    "RecurrentPPOTrainer",
    "RouteValueDecomposition",
    "SharedRecurrentActorCritic",
    "StepRecord",
    "UpdateStats",
    "candidate_feature_dim",
    "decompose_route_value_I_and_Delta",
    "evaluate_designated_message_counterfactual",
    "evaluate_rule_episode",
    "extract_candidate_features",
    "extract_probe_target_features",
    "extract_shore_state_features",
    "load_ppo_config",
    "run_pure_inference",
    "shore_state_feature_dim",
]
