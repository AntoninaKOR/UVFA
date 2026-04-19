"""Value iteration for goal-conditioned MDPs."""

from __future__ import annotations

import numpy as np

from uvfa.envs.lavaworld import LavaWorldEnv


def compute_optimal_q(
    env: LavaWorldEnv,
    goal: tuple[int, int, int],
    tol: float = 1e-8,
    max_iters: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Q*(s, a | goal) via value iteration.

    Returns:
        Q_star: shape (n_states, n_actions)
        V_star: shape (n_states,)
    """
    n_s = env.n_states
    n_a = env.n_actions
    Q = np.zeros((n_s, n_a), dtype=np.float64)
    V = np.zeros(n_s, dtype=np.float64)

    states = env.enumerate_states()

    for iteration in range(max_iters):
        Q_new = np.zeros((n_s, n_a), dtype=np.float64)
        for s_idx, s in enumerate(states):
            if s == goal:
                # Goal is absorbing with 0 future reward
                Q_new[s_idx, :] = 0.0
                continue
            for a in range(n_a):
                transitions = env.transition_model(s, a)
                q_val = 0.0
                for prob, s_next, terminal in transitions:
                    r = env.goal_reward(s, a, s_next, goal)
                    if terminal or s_next == goal:
                        q_val += prob * r
                    else:
                        s_next_idx = env.state_to_index(s_next)
                        gamma_g = env.goal_discount(s_next, goal)
                        q_val += prob * (r + gamma_g * V[s_next_idx])
                Q_new[s_idx, a] = q_val

        V_new = np.max(Q_new, axis=1)
        delta = np.max(np.abs(V_new - V))
        Q = Q_new
        V = V_new
        if delta < tol:
            break

    return Q, V
