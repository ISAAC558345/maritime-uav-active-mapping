"""Centralized recurrent PPO, training-time counterfactual supervision, and fixed rules."""

from maritime_uav.learning.counterfactual import (
    CounterfactualLabelRecord,
    RouteValueDecomposition,
    decompose_route_value_I_and_Delta,
    evaluate_counterfactual_for_probe,
)
from maritime_uav.learning.features import (
    CANDIDATE_FEATURE_DIM,
    extract_candidate_features,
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
    "RecurrentPPOTrainer",
    "RouteValueDecomposition",
    "SharedRecurrentActorCritic",
    "StepRecord",
    "UpdateStats",
    "decompose_route_value_I_and_Delta",
    "evaluate_counterfactual_for_probe",
    "evaluate_rule_episode",
    "extract_candidate_features",
    "extract_shore_state_features",
    "load_ppo_config",
    "run_pure_inference",
    "shore_state_feature_dim",
]
