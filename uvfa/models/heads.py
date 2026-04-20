"""Output heads: concat, dot, distance."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConcatHead(nn.Module):
    """MLP head that takes concatenated (state, action, goal) features."""

    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class DotHead(nn.Module):
    """Dot-product head: Q(s,a,g) = phi(s,a) . psi(g)."""

    def forward(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        return (phi * psi).sum(dim=-1)


class DistanceHead(nn.Module):
    """Distance head: Q(s,a,g) = gamma^(||phi(s,a) - psi(g)||^2).
    Produces values in [0, 1].
    """

    def __init__(self, gamma: float = 0.99):
        super().__init__()
        self.gamma = gamma

    def forward(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        dist_sq = ((phi - psi) ** 2).sum(dim=-1)
        return self.gamma ** dist_sq
