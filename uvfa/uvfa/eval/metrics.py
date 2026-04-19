"""Policy quality and evaluation metrics."""

from __future__ import annotations

import numpy as np

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.planners.value_iteration import compute_optimal_q
from uvfa.planners.policy_evaluation import evaluate_policy_return


def softmax_policy_from_q(
    Q: np.ndarray,
    tau: float = 1.0,
) -> np.ndarray:
    """Build softmax policy from Q values.

    Args:
        Q: shape (n_states, n_actions) - Q values
        tau: temperature

    Returns:
        policy: shape (n_states, n_actions) - action probabilities
    """
    Q_scaled = Q / tau
    # Subtract max for numerical stability
    Q_scaled = Q_scaled - Q_scaled.max(axis=1, keepdims=True)
    exp_Q = np.exp(Q_scaled)
    policy = exp_Q / exp_Q.sum(axis=1, keepdims=True)
    return policy


def uniform_policy(n_states: int, n_actions: int) -> np.ndarray:
    return np.ones((n_states, n_actions)) / n_actions


def evaluate_policy_quality(
    env: LavaWorldEnv,
    Q_hat: np.ndarray,
    goals: list[tuple],
    tau: float = 0.01,
    tol: float = 1e-8,
    max_iters: int = 1000,
    state_indices: np.ndarray | None = None,
) -> dict:
    """Compute normalized policy quality.

    Args:
        env: environment
        Q_hat: predicted Q values, shape (n_states, n_actions, n_goals)
        goals: list of goal states
        tau: softmax temperature
        tol, max_iters: for policy evaluation
        state_indices: if provided, average returns only over these states

    Returns:
        dict with 'mean_quality', 'per_goal_quality'
    """
    n_s = env.n_states
    n_a = env.n_actions
    n_g = len(goals)

    pi_uniform = uniform_policy(n_s, n_a)

    qualities = []
    for g_idx, goal in enumerate(goals):
        # Predicted policy
        Q_g = Q_hat[:, :, g_idx]  # (n_states, n_actions)
        pi_hat = softmax_policy_from_q(Q_g, tau)

        # Optimal Q and policy
        Q_star, V_star = compute_optimal_q(env, goal, tol, max_iters)
        pi_opt = softmax_policy_from_q(Q_star, tau=1e-6)  # near-greedy

        # Evaluate returns
        V_hat = evaluate_policy_return(env, pi_hat, goal, tol, max_iters)
        V_random = evaluate_policy_return(env, pi_uniform, goal, tol, max_iters)
        V_opt = evaluate_policy_return(env, pi_opt, goal, tol, max_iters)

        # Average over start states (optionally a subset)
        if state_indices is not None:
            J_hat = V_hat[state_indices].mean()
            J_random = V_random[state_indices].mean()
            J_opt = V_opt[state_indices].mean()
        else:
            J_hat = V_hat.mean()
            J_random = V_random.mean()
            J_opt = V_opt.mean()

        eps = 1e-10
        quality = (J_hat - J_random) / (J_opt - J_random + eps)
        qualities.append(float(quality))

    return {
        "mean_quality": float(np.mean(qualities)),
        "per_goal_quality": qualities,
    }


def compute_mse(Q_hat: np.ndarray, Q_star: np.ndarray) -> float:
    """Compute MSE between predicted and true Q values."""
    return float(np.mean((Q_hat - Q_star) ** 2))
