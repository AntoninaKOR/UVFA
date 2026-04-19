"""Supervised dataset construction from exact planning."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.planners.value_iteration import compute_optimal_q


@dataclass
class SupervisedData:
    """Holds the full Q* matrix and sample lists.

    Holdout protocol:
    - Goals are split into train_goal_indices and val_goal_indices.
    - Within training goals, (s, g) pairs are split: for each held-out
      (s, g), ALL actions are moved to val_seen_goal_samples.
    - held_out_seen_sg_pairs records these (s_idx, g_idx) pairs explicitly
      so that Stage 1 factorization can mask them out.
    """
    states: list[tuple]
    state_indices: np.ndarray
    actions: np.ndarray
    goals: list[tuple]
    goal_indices: np.ndarray
    Q_matrix: np.ndarray  # shape (n_states * n_actions, n_goals)
    train_samples: list[tuple]  # (s_idx, a, g_idx, q_star)
    val_seen_goal_samples: list[tuple]   # held-out (s,g) pairs × all actions, for training goals
    val_unseen_goal_samples: list[tuple] # all (s,a) pairs for held-out goals
    train_goal_indices: np.ndarray
    val_goal_indices: np.ndarray
    held_out_seen_sg_pairs: list[tuple]  # [(s_idx, g_idx), ...] held out within training goals


class QStarDataset(Dataset):
    def __init__(self, samples: list[tuple]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s_idx, a, g_idx, q_star = self.samples[idx]
        return (
            torch.tensor(s_idx, dtype=torch.long),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(g_idx, dtype=torch.long),
            torch.tensor(q_star, dtype=torch.float32),
        )


def build_supervised_dataset(
    env: LavaWorldEnv,
    goals: list[tuple] | None = None,
    holdout_ratio: float = 0.0,
    goal_holdout_ratio: float = 0.0,
    seed: int = 42,
) -> SupervisedData:
    """Build supervised targets from exact planning.

    Holdout is over (s, g) pairs: for each held-out (s, g) within training
    goals, ALL actions for that pair go to val_seen_goal_samples.

    Args:
        env: Environment
        goals: list of goal states (defaults to all states)
        holdout_ratio: fraction of (s, g) pairs held out for validation
        goal_holdout_ratio: fraction of goals held out entirely
        seed: random seed for splits
    """
    states = env.enumerate_states()
    n_s = len(states)
    n_a = env.n_actions

    if goals is None:
        goals = list(states)
    if len(goals) == 0:
        raise ValueError("goals list cannot be empty")
    n_g = len(goals)

    rng = np.random.RandomState(seed)

    # Compute Q* for each goal
    Q_matrix = np.zeros((n_s * n_a, n_g), dtype=np.float64)
    for g_idx, goal in enumerate(goals):
        Q_star, _ = compute_optimal_q(env, goal)
        for s_idx in range(n_s):
            for a in range(n_a):
                Q_matrix[s_idx * n_a + a, g_idx] = Q_star[s_idx, a]

    # Goal holdout split
    goal_indices = np.arange(n_g)
    if goal_holdout_ratio > 0:
        n_holdout = max(1, int(n_g * goal_holdout_ratio))
        perm = rng.permutation(n_g)
        val_goal_indices = np.sort(perm[:n_holdout])
        train_goal_indices = np.sort(perm[n_holdout:])
    else:
        train_goal_indices = goal_indices.copy()
        val_goal_indices = np.array([], dtype=np.int64)

    # Build sample lists
    all_train = []
    val_seen_goal = []
    val_unseen_goal = []

    state_indices = np.arange(n_s)
    actions = np.arange(n_a)

    # Pairs for training goals — holdout entire (s, g) blocks (all actions)
    sg_pairs = [(s_idx, int(g_idx)) for g_idx in train_goal_indices for s_idx in range(n_s)]
    if holdout_ratio > 0 and len(sg_pairs) > 0:
        rng.shuffle(sg_pairs)
        n_val = max(1, int(len(sg_pairs) * holdout_ratio))
        val_sg = set(map(tuple, sg_pairs[:n_val]))
        held_out_sg = sorted(sg_pairs[:n_val])  # deterministic order
    else:
        val_sg = set()
        held_out_sg = []

    for g_idx in train_goal_indices:
        for s_idx in range(n_s):
            for a in range(n_a):
                q = Q_matrix[s_idx * n_a + a, g_idx]
                sample = (s_idx, a, int(g_idx), float(q))
                if (s_idx, int(g_idx)) in val_sg:
                    val_seen_goal.append(sample)
                else:
                    all_train.append(sample)

    # Pairs for held-out goals -> val_unseen_goal
    for g_idx in val_goal_indices:
        for s_idx in range(n_s):
            for a in range(n_a):
                q = Q_matrix[s_idx * n_a + a, g_idx]
                val_unseen_goal.append((s_idx, a, int(g_idx), float(q)))

    return SupervisedData(
        states=states,
        state_indices=state_indices,
        actions=actions,
        goals=goals,
        goal_indices=goal_indices,
        Q_matrix=Q_matrix,
        train_samples=all_train,
        val_seen_goal_samples=val_seen_goal,
        val_unseen_goal_samples=val_unseen_goal,
        train_goal_indices=train_goal_indices,
        val_goal_indices=val_goal_indices,
        held_out_seen_sg_pairs=held_out_sg,
    )
