"""UVFA model variants: ConcatUVFA, DotUVFA, DistanceUVFA."""

from __future__ import annotations

import torch
import torch.nn as nn

from uvfa.models.encoders import StateEncoder, ActionEncoder, GoalEncoder
from uvfa.models.heads import ConcatHead, DotHead, DistanceHead


class PhiNet(nn.Module):
    """Maps (state, action) -> embedding of dimension embed_dim."""

    def __init__(self, state_dim: int, action_dim: int, embed_dim: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        input_dim = state_dim + action_dim
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, embed_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state_feat: torch.Tensor, action_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state_feat, action_feat], dim=-1)
        return self.net(x)


class PsiNet(nn.Module):
    """Maps goal -> embedding of dimension embed_dim."""

    def __init__(self, goal_dim: int, embed_dim: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        layers = []
        prev = goal_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, embed_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, goal_feat: torch.Tensor) -> torch.Tensor:
        return self.net(goal_feat)


class ConcatUVFA(nn.Module):
    def __init__(self, n_states: int, n_actions: int, n_goals: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        self.state_enc = StateEncoder(n_states)
        self.action_enc = ActionEncoder(n_actions)
        self.goal_enc = GoalEncoder(n_goals)
        input_dim = n_states + n_actions + n_goals
        self.head = ConcatHead(input_dim, hidden_dims)

    def forward(self, s_idx: torch.Tensor, a_idx: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        s_feat = self.state_enc(s_idx)
        a_feat = self.action_enc(a_idx)
        g_feat = self.goal_enc(g_idx)
        x = torch.cat([s_feat, a_feat, g_feat], dim=-1)
        return self.head(x)


class DotUVFA(nn.Module):
    def __init__(self, n_states: int, n_actions: int, n_goals: int,
                 embed_dim: int = 32, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        self.state_enc = StateEncoder(n_states)
        self.action_enc = ActionEncoder(n_actions)
        self.goal_enc = GoalEncoder(n_goals)
        self.phi_net = PhiNet(n_states, n_actions, embed_dim, hidden_dims)
        self.psi_net = PsiNet(n_goals, embed_dim, hidden_dims)
        self.head = DotHead()

    def forward(self, s_idx: torch.Tensor, a_idx: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        s_feat = self.state_enc(s_idx)
        a_feat = self.action_enc(a_idx)
        g_feat = self.goal_enc(g_idx)
        phi = self.phi_net(s_feat, a_feat)
        psi = self.psi_net(g_feat)
        return self.head(phi, psi)

    def get_phi(self, s_idx: torch.Tensor, a_idx: torch.Tensor) -> torch.Tensor:
        s_feat = self.state_enc(s_idx)
        a_feat = self.action_enc(a_idx)
        return self.phi_net(s_feat, a_feat)

    def get_psi(self, g_idx: torch.Tensor) -> torch.Tensor:
        g_feat = self.goal_enc(g_idx)
        return self.psi_net(g_feat)


class DistanceUVFA(nn.Module):
    def __init__(self, n_states: int, n_actions: int, n_goals: int,
                 embed_dim: int = 32, gamma: float = 0.99, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        self.state_enc = StateEncoder(n_states)
        self.action_enc = ActionEncoder(n_actions)
        self.goal_enc = GoalEncoder(n_goals)
        self.phi_net = PhiNet(n_states, n_actions, embed_dim, hidden_dims)
        self.psi_net = PsiNet(n_goals, embed_dim, hidden_dims)
        self.head = DistanceHead(gamma)

    def forward(self, s_idx: torch.Tensor, a_idx: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        s_feat = self.state_enc(s_idx)
        a_feat = self.action_enc(a_idx)
        g_feat = self.goal_enc(g_idx)
        phi = self.phi_net(s_feat, a_feat)
        psi = self.psi_net(g_feat)
        return self.head(phi, psi)

    def forward_all_actions(self, s_idx: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        """Compute Q for all actions. Returns shape (batch, n_actions)."""
        batch = s_idx.shape[0]
        n_a = self.action_enc.enc.num_classes
        # Expand s_idx and g_idx for each action
        s_exp = s_idx.unsqueeze(1).expand(batch, n_a).reshape(-1)
        g_exp = g_idx.unsqueeze(1).expand(batch, n_a).reshape(-1)
        a_all = torch.arange(n_a, device=s_idx.device).unsqueeze(0).expand(batch, n_a).reshape(-1)
        q = self.forward(s_exp, a_all, g_exp)
        return q.reshape(batch, n_a)


def build_model(model_type: str, n_states: int, n_actions: int, n_goals: int, cfg: dict) -> nn.Module:
    embed_dim = cfg.get("embed_dim", 32)
    hidden_dims = cfg.get("hidden_dims", [128, 64])
    gamma = cfg.get("gamma", 0.99)

    if model_type == "concat":
        return ConcatUVFA(n_states, n_actions, n_goals, hidden_dims)
    elif model_type == "dot":
        return DotUVFA(n_states, n_actions, n_goals, embed_dim, hidden_dims)
    elif model_type == "distance":
        return DistanceUVFA(n_states, n_actions, n_goals, embed_dim, gamma, hidden_dims)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
