"""State, action, and goal encoders."""

from __future__ import annotations

import torch
import torch.nn as nn


class OneHotEncoder(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return nn.functional.one_hot(indices.long(), self.num_classes).float()

    @property
    def output_dim(self) -> int:
        return self.num_classes


class StateEncoder(nn.Module):
    def __init__(self, n_states: int):
        super().__init__()
        self.enc = OneHotEncoder(n_states)

    def forward(self, state_indices: torch.Tensor) -> torch.Tensor:
        return self.enc(state_indices)

    @property
    def output_dim(self) -> int:
        return self.enc.output_dim


class ActionEncoder(nn.Module):
    def __init__(self, n_actions: int = 4):
        super().__init__()
        self.enc = OneHotEncoder(n_actions)

    def forward(self, action_indices: torch.Tensor) -> torch.Tensor:
        return self.enc(action_indices)

    @property
    def output_dim(self) -> int:
        return self.enc.output_dim


class GoalEncoder(nn.Module):
    def __init__(self, n_goals: int):
        super().__init__()
        self.enc = OneHotEncoder(n_goals)

    def forward(self, goal_indices: torch.Tensor) -> torch.Tensor:
        return self.enc(goal_indices)

    @property
    def output_dim(self) -> int:
        return self.enc.output_dim
