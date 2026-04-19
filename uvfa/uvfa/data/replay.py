"""Replay buffer for RL training."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.s_idx = np.zeros(capacity, dtype=np.int64)
        self.a_idx = np.zeros(capacity, dtype=np.int64)
        self.s_next_idx = np.zeros(capacity, dtype=np.int64)
        self.done = np.zeros(capacity, dtype=np.bool_)
        self.size = 0
        self.pos = 0

    def add(self, s_idx: int, a_idx: int, s_next_idx: int, done: bool) -> None:
        self.s_idx[self.pos] = s_idx
        self.a_idx[self.pos] = a_idx
        self.s_next_idx[self.pos] = s_next_idx
        self.done[self.pos] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return {
            "s_idx": self.s_idx[indices].copy(),
            "a_idx": self.a_idx[indices].copy(),
            "s_next_idx": self.s_next_idx[indices].copy(),
            "done": self.done[indices].copy(),
        }

    def state_dict(self) -> dict:
        return {
            "s_idx": self.s_idx[:self.size].copy(),
            "a_idx": self.a_idx[:self.size].copy(),
            "s_next_idx": self.s_next_idx[:self.size].copy(),
            "done": self.done[:self.size].copy(),
            "size": self.size,
            "pos": self.pos,
            "capacity": self.capacity,
        }

    def load_state_dict(self, state: dict) -> None:
        self.capacity = state["capacity"]
        self.size = state["size"]
        self.pos = state["pos"]
        self.s_idx = np.zeros(self.capacity, dtype=np.int64)
        self.a_idx = np.zeros(self.capacity, dtype=np.int64)
        self.s_next_idx = np.zeros(self.capacity, dtype=np.int64)
        self.done = np.zeros(self.capacity, dtype=np.bool_)
        self.s_idx[:self.size] = state["s_idx"]
        self.a_idx[:self.size] = state["a_idx"]
        self.s_next_idx[:self.size] = state["s_next_idx"]
        self.done[:self.size] = state["done"]

    def __len__(self) -> int:
        return self.size
