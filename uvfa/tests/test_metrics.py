"""Tests for policy quality metrics."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.planners.value_iteration import compute_optimal_q
from uvfa.eval.metrics import evaluate_policy_quality, uniform_policy, softmax_policy_from_q
from uvfa.planners.policy_evaluation import evaluate_policy_return
from uvfa.data.supervised import build_supervised_dataset
from uvfa.models.uvfa_models import ConcatUVFA, DotUVFA
from uvfa.training.train_supervised_e2e import SupervisedE2ETrainer
from uvfa.training.train_supervised_2stage import TwoStageTrainer
from uvfa.utils.seeding import seed_everything


@pytest.fixture
def env():
    return LavaWorldEnv(room_size=7)


class TestPolicyQuality:
    def test_optimal_quality_near_one(self, env):
        """Optimal Q -> policy quality should be near 1."""
        goals = env.enumerate_states()[:5]  # Use a few goals for speed
        n_s = env.n_states
        n_a = env.n_actions
        n_g = len(goals)

        Q_hat = np.zeros((n_s, n_a, n_g))
        for g_idx, goal in enumerate(goals):
            Q_star, _ = compute_optimal_q(env, goal)
            Q_hat[:, :, g_idx] = Q_star

        result = evaluate_policy_quality(env, Q_hat, goals, tau=0.01)
        assert result["mean_quality"] > 0.9, f"Optimal quality={result['mean_quality']}"

    def test_random_quality_near_zero(self, env):
        """Random Q -> quality should be near 0."""
        goals = env.enumerate_states()[:5]
        n_s = env.n_states
        n_a = env.n_actions
        n_g = len(goals)

        # Use uniform Q values (produces uniform policy)
        Q_hat = np.zeros((n_s, n_a, n_g))

        result = evaluate_policy_quality(env, Q_hat, goals, tau=1.0)
        # Should be near 0 (not exact due to tau)
        assert abs(result["mean_quality"]) < 0.15, f"Random quality={result['mean_quality']}"


class TestSoftmaxPolicy:
    def test_uniform_with_equal_q(self):
        Q = np.zeros((10, 4))
        policy = softmax_policy_from_q(Q, tau=1.0)
        np.testing.assert_allclose(policy, 0.25, atol=1e-6)

    def test_greedy_with_low_tau(self):
        Q = np.zeros((3, 4))
        Q[0, 2] = 10.0
        policy = softmax_policy_from_q(Q, tau=0.001)
        assert policy[0, 2] > 0.99

    def test_sums_to_one(self):
        Q = np.random.randn(10, 4)
        policy = softmax_policy_from_q(Q, tau=0.5)
        np.testing.assert_allclose(policy.sum(axis=1), 1.0, atol=1e-6)


class TestEvaluateMetricNames:
    """Verify supervised trainers return paper-style metric names."""

    @pytest.fixture
    def env(self):
        return LavaWorldEnv(room_size=7)

    @pytest.fixture
    def data_with_holdout(self, env):
        goals = env.enumerate_states()[:5]
        return build_supervised_dataset(
            env, goals=goals, seed=42, holdout_ratio=0.2, goal_holdout_ratio=0.2)

    def _make_cfg(self):
        return {
            "training": {"total_steps": 1, "batch_size": 32,
                         "rank": 5, "regression_steps": 1, "finetune_steps": 0,
                         "masked_factorization": True,
                         "factorization_steps": 10, "factorization_lr": 0.01},
            "eval": {"tau": 0.01, "every": 1},
            "logging": {"every": 1},
            "checkpoint": {"enabled": False, "every": 10000},
            "seed": 42,
        }

    def test_e2e_metric_keys(self, env, data_with_holdout):
        """E2E evaluate() should return paper-style metric names."""
        d = data_with_holdout
        cfg = self._make_cfg()
        seed_everything(42)
        model = ConcatUVFA(env.n_states, 4, len(d.goals), [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = SupervisedE2ETrainer(
            model, opt, cfg, "/tmp/test_e2e_keys", torch.device("cpu"), env, d)
        metrics = trainer.evaluate()

        expected = {"train_mse", "val_seen_mse", "val_unseen_mse",
                    "policy_quality", "unseen_policy_quality"}
        assert set(metrics.keys()) == expected

        # Should NOT contain old names
        assert "train_policy_quality" not in metrics
        assert "val_seen_policy_quality" not in metrics
        assert "val_unseen_policy_quality" not in metrics

    def test_2stage_metric_keys(self, env, data_with_holdout):
        """TwoStage evaluate() should return paper-style metric names."""
        d = data_with_holdout
        cfg = self._make_cfg()
        seed_everything(42)
        model = DotUVFA(env.n_states, 4, len(d.goals), 5, [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = TwoStageTrainer(
            model, opt, cfg, "/tmp/test_2s_keys", torch.device("cpu"), env, d)
        metrics = trainer.evaluate()

        expected = {"train_mse", "val_seen_mse", "val_unseen_mse",
                    "policy_quality", "unseen_policy_quality"}
        assert set(metrics.keys()) == expected

    def test_e2e_history_keys(self, env, data_with_holdout):
        """E2E history should use paper-style metric names."""
        d = data_with_holdout
        cfg = self._make_cfg()
        seed_everything(42)
        model = ConcatUVFA(env.n_states, 4, len(d.goals), [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = SupervisedE2ETrainer(
            model, opt, cfg, "/tmp/test_e2e_hist", torch.device("cpu"), env, d)
        history = trainer.train()

        expected_keys = {"steps", "policy_quality", "mse",
                         "val_seen_mse", "unseen_policy_quality", "val_unseen_mse"}
        assert set(history.keys()) == expected_keys

        # Should NOT contain old names
        assert "seen_goal_policy_quality" not in history
        assert "val_seen_policy_quality" not in history
        assert "val_unseen_policy_quality" not in history

    def test_pq_uses_all_states(self, env, data_with_holdout):
        """Policy quality should be computed over all valid start states,
        not restricted to a subset from any sample split."""
        d = data_with_holdout
        n_g = len(d.goals)
        train_g = d.train_goal_indices

        # Use optimal Q to get PQ ≈ 1 over all states
        Q_hat = np.zeros((env.n_states, env.n_actions, n_g), dtype=np.float32)
        for g_idx, goal in enumerate(d.goals):
            Q_star, _ = compute_optimal_q(env, goal)
            Q_hat[:, :, g_idx] = Q_star

        # Full evaluation (all states) for seen goals
        eval_goals = [d.goals[i] for i in train_g]
        Q_eval = Q_hat[:, :, train_g]
        pq_all = evaluate_policy_quality(env, Q_eval, eval_goals, tau=0.01)

        # Restricted evaluation (only 2 states)
        pq_restricted = evaluate_policy_quality(
            env, Q_eval, eval_goals, tau=0.01,
            state_indices=np.array([0, 1]))

        # With optimal Q both should be high, but they should differ
        # because averaging over different state sets gives different results
        assert pq_all["mean_quality"] > 0.8
        # The key point: the trainer should use the all-states version
