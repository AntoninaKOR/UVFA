"""Policy evaluation for goal-conditioned MDPs."""

from __future__ import annotations

import numpy as np

from uvfa.envs.lavaworld import LavaWorldEnv


def evaluate_policy_return(
    env: LavaWorldEnv,
    policy: np.ndarray,
    goal: tuple[int, int, int],
    tol: float = 1e-8,
    max_iters: int = 1000,
) -> np.ndarray:
    """Evaluate the expected return of a stochastic policy for a given goal.

    Args:
        env: LavaWorldEnv instance
        policy: shape (n_states, n_actions) - probability of each action in each state
        goal: goal state tuple
        tol: convergence tolerance
        max_iters: maximum iterations

    Returns:
        V_pi: shape (n_states,) - value of each state under the policy
    """
    n_s = env.n_states
    n_a = env.n_actions
    states = env.enumerate_states()
    V = np.zeros(n_s, dtype=np.float64)

    for iteration in range(max_iters):
        V_new = np.zeros(n_s, dtype=np.float64)
        for s_idx, s in enumerate(states):
            if s == goal:
                V_new[s_idx] = 0.0
                continue
            val = 0.0
            for a in range(n_a):
                pi_sa = policy[s_idx, a]
                if pi_sa == 0.0:
                    continue
                transitions = env.transition_model(s, a)
                q_val = 0.0
                for prob, s_next, terminal in transitions:
                    r = env.goal_reward(s, a, s_next, goal)

                    if terminal:
                        continuation = 0.0
                    elif s_next == goal:
                        continuation = 0.0
                    else:
                        s_next_idx = env.state_to_index(s_next)
                        continuation = V[s_next_idx]

                    gamma_g = env.goal_discount(s_next, goal)
                    q_val += prob * (r + gamma_g * continuation)
                val += pi_sa * q_val
            V_new[s_idx] = val

        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < tol:
            break

    return V
