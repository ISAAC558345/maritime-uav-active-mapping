"""Centralized recurrent GRU Actor–Critic with optional target-aware auxiliary head.

Architecture (shared identically between standard recurrent PPO and aux-head PPO):
- Shared recurrent encoder: ``MLP(state_feat) -> GRUCell -> u_k`` (hidden state
  persists across rounds within an episode).
- Masked candidate policy head: scores each legal candidate ``[u_k, embed(a_j)]``
  with illegal slots masked to ``-1e9``.
- State value head: ``V(h_k) = V_head(u_k)``.
- Training-only auxiliary head ``f(u_k, a, target)``: predicts counterfactual
  observation value ``Y = G^1 - G^0`` for a designated probe message target.
  At inference, ``strip_aux_head()`` removes it while guaranteeing bit-identical
  policy logits, probabilities, value estimates, and GRU hidden states.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from maritime_uav.learning.features import CANDIDATE_FEATURE_DIM, PROBE_TARGET_FEATURE_DIM


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    state_dim: int
    candidate_dim: int = CANDIDATE_FEATURE_DIM
    hidden_dim: int = 64
    candidate_embed_dim: int = 32
    probe_target_dim: int = PROBE_TARGET_FEATURE_DIM
    use_aux_head: bool = False


class SharedRecurrentActorCritic(nn.Module):
    """Shared GRU backbone with masked candidate policy, value head, and optional aux head."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config
        self.state_encoder = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.Tanh(),
        )
        self.gru = nn.GRUCell(config.hidden_dim, config.hidden_dim)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(config.candidate_dim, config.candidate_embed_dim),
            nn.Tanh(),
        )
        joint_dim = config.hidden_dim + config.candidate_embed_dim
        self.policy_head = nn.Sequential(
            nn.Linear(joint_dim, config.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim // 2, 1),
        )
        if config.use_aux_head:
            aux_in = joint_dim + config.probe_target_dim
            self.aux_head: nn.Module | None = nn.Sequential(
                nn.Linear(aux_in, config.hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(config.hidden_dim // 2, 1),
            )
        else:
            self.aux_head = None

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros((batch_size, self.config.hidden_dim), dtype=torch.float32, device=device)

    def encode_step(
        self,
        state_feat: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Advance shared GRU encoder by one decision step: ``(B, D_s), (B, H) -> (B, H)``."""

        embedded = self.state_encoder(state_feat)
        return self.gru(embedded, hidden)

    def estimate_value(
        self,
        state_feat: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(V(h_next), h_next)`` without requiring candidate list (for truncation bootstrapping)."""

        next_hidden = self.encode_step(state_feat, hidden)
        value = self.value_head(next_hidden).squeeze(-1)
        return value, next_hidden

    def forward_step(
        self,
        state_feat: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single decision step forward pass."""

        next_hidden = self.encode_step(state_feat, hidden)
        bsz, k_max, _ = cand_feats.shape
        cand_embed = self.candidate_encoder(cand_feats)
        u_expanded = next_hidden.unsqueeze(1).expand(bsz, k_max, next_hidden.shape[-1])
        joint = torch.cat([u_expanded, cand_embed], dim=-1)
        raw_logits = self.policy_head(joint).squeeze(-1)
        masked_logits = raw_logits.masked_fill(~cand_mask, -1e9)
        value = self.value_head(next_hidden).squeeze(-1)
        return masked_logits, value, next_hidden, cand_embed

    def predict_aux_value(
        self,
        u_hidden: torch.Tensor,
        cand_embed: torch.Tensor,
        action_idx: torch.Tensor,
        probe_target_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict counterfactual observation value ``f(u_k, a, target)`` for a designated probe."""

        if self.aux_head is None:
            raise RuntimeError("aux_head is not enabled on this network")
        gather_idx = action_idx.view(-1, 1, 1).expand(-1, 1, cand_embed.shape[-1])
        chosen_embed = cand_embed.gather(dim=1, index=gather_idx).squeeze(1)
        if probe_target_feat is None:
            probe_target_feat = torch.zeros(
                (u_hidden.shape[0], self.config.probe_target_dim),
                dtype=u_hidden.dtype,
                device=u_hidden.device,
            )
        joint = torch.cat([u_hidden, chosen_embed, probe_target_feat], dim=-1)
        return self.aux_head(joint).squeeze(-1)

    @torch.no_grad()
    def act_single(
        self,
        state_np: np.ndarray,
        cand_np: np.ndarray,
        mask_np: np.ndarray,
        hidden: torch.Tensor,
        *,
        deterministic: bool = False,
        uniform_sample: float | None = None,
    ) -> tuple[int, float, float, torch.Tensor, np.ndarray]:
        """Select one legal candidate index from numpy arrays."""

        device = hidden.device
        s_t = torch.as_tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        c_t = torch.as_tensor(cand_np, dtype=torch.float32, device=device).unsqueeze(0)
        m_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device).unsqueeze(0)
        logits, value, next_h, _ = self.forward_step(s_t, c_t, m_t, hidden)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        dist = Categorical(logits=logits.squeeze(0))

        if deterministic:
            action = int(torch.argmax(logits.squeeze(0)).item())
        elif uniform_sample is not None:
            cdf = torch.cumsum(probs, dim=-1).cpu().numpy()
            legal_indices = np.flatnonzero(mask_np)
            picked = int(legal_indices[-1])
            for idx in legal_indices:
                if uniform_sample < float(cdf[idx]):
                    picked = int(idx)
                    break
            action = picked
        else:
            action = int(dist.sample().item())

        log_prob = float(dist.log_prob(torch.tensor(action, device=device)).item())
        return (
            action,
            log_prob,
            float(value.squeeze(0).item()),
            next_h,
            probs.cpu().numpy(),
        )

    def strip_aux_head(self) -> SharedRecurrentActorCritic:
        """Return an inference-only copy with ``aux_head`` completely removed."""

        inf_cfg = NetworkConfig(
            state_dim=self.config.state_dim,
            candidate_dim=self.config.candidate_dim,
            hidden_dim=self.config.hidden_dim,
            candidate_embed_dim=self.config.candidate_embed_dim,
            probe_target_dim=self.config.probe_target_dim,
            use_aux_head=False,
        )
        inf_net = SharedRecurrentActorCritic(inf_cfg)
        src_state = {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("aux_head.")
        }
        inf_net.load_state_dict(src_state, strict=True)
        inf_net.eval()
        return inf_net

    def clone_frozen_snapshot(self) -> SharedRecurrentActorCritic:
        """Return a deep-copied frozen snapshot for paired counterfactual branch rollouts."""

        snap = copy.deepcopy(self)
        snap.eval()
        for param in snap.parameters():
            param.requires_grad_(False)
        return snap
