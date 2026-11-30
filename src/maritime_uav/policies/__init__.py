"""Candidate-action policies."""

from maritime_uav.policies.base import ProposalPolicy
from maritime_uav.policies.ppo_proposal import PPOProposalPolicy

__all__ = ["PPOProposalPolicy", "ProposalPolicy"]
