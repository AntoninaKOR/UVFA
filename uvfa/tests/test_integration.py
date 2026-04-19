"""Integration tests for training loops and plotting."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest

from uvfa.envs.lavaworld import LavaWorldEnv, make_env
from uvfa.models.uvfa_models import ConcatUVFA, DotUVFA, DistanceUVFA
from uvfa.data.supervised import build_supervised_dataset
from uvfa.training.train_supervised_e2e import SupervisedE2ETrainer
from uvfa.training.train_supervised_2stage import TwoStageTrainer
from uvfa.training.train_direct_bootstrap import DirectBootstrapTrainer
from uvfa.eval.plotting import plot_learning_curves
from uvfa.utils.seeding import seed_everything


@pytest.fixture
def env():
    return LavaWorldEnv(room_size=7)


@pytest.fixture
def data(env):
    goals = env.enumerate_states()[:5]
    return build_supervised_dataset(env, goals=goals, seed=42, holdout_ratio=0.1,
                                    goal_holdout_ratio=0.3)


class TestTrainingIntegration:
    """Run each trainer for enough steps to verify metrics flow end-to-end."""

    def test_e2e_concat_training(self, env, data):
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_everything(0)
            device = torch.device("cpu")
            model = ConcatUVFA(env.n_states, 4, len(data.goals), [32])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"total_steps": 200, "batch_size": 20},
                "eval": {"tau": 0.01, "every": 100},
                "logging": {"every": 100},
                "checkpoint": {"enabled": True, "save_last": True, "save_best": True,
                               "every": 100, "monitor": "policy_quality", "mode": "max"},
            }
            trainer = SupervisedE2ETrainer(model, opt, cfg, tmpdir, device, env, data)
            history = trainer.train()

            assert len(history["steps"]) >= 2
            assert len(history["policy_quality"]) >= 2
            assert all(pq <= 2.0 for pq in history["policy_quality"])
            assert Path(tmpdir, "checkpoints", "last.pt").exists()
            assert Path(tmpdir, "metrics.json").exists()

    def test_e2e_dot_training(self, env, data):
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_everything(0)
            device = torch.device("cpu")
            model = DotUVFA(env.n_states, 4, len(data.goals), 16, [32])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"total_steps": 200, "batch_size": 20},
                "eval": {"tau": 0.01, "every": 100},
                "logging": {"every": 100},
                "checkpoint": {"enabled": False, "every": 10000},
            }
            trainer = SupervisedE2ETrainer(model, opt, cfg, tmpdir, device, env, data)
            history = trainer.train()

            assert len(history["steps"]) >= 2
            assert "mse" in history
            assert all(v >= 0 for v in history["mse"])

    def test_2stage_dot_training(self, env, data):
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_everything(0)
            device = torch.device("cpu")
            model = DotUVFA(env.n_states, 4, len(data.goals), 16, [32])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            cfg = {
                "training": {"regression_steps": 200, "batch_size": 20,
                             "rank": 16, "masked_factorization": True},
                "eval": {"tau": 0.01, "every": 100},
                "logging": {"every": 100},
                "checkpoint": {"enabled": False, "every": 10000},
            }
            trainer = TwoStageTrainer(model, opt, cfg, tmpdir, device, env, data)
            history = trainer.train()

            assert len(history["steps"]) >= 2
            assert "policy_quality" in history

    def test_direct_bootstrap_training(self, env):
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_everything(0)
            device = torch.device("cpu")
            model = DistanceUVFA(env.n_states, 4, env.n_states, 8, env.gamma, [16])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            cfg = {
                "rl": {"total_steps": 100, "batch_size": 8,
                       "target_update_every": 20, "warmup_steps": 30,
                       "replay_capacity": 500, "grad_clip": 1.0,
                       "epsilon": 0.3, "lr": 1e-3},
                "eval": {"tau": 0.01, "every": 50},
                "logging": {"every": 50},
                "seed": 0,
                "checkpoint": {"enabled": False, "every": 10000},
                "env": {"room_size": 7},
            }
            env.reset(seed=0)
            trainer = DirectBootstrapTrainer(model, opt, cfg, tmpdir, device, env)
            history = trainer.train()

            assert len(history["steps"]) >= 1
            assert "policy_quality" in history


class TestPlotting:
    def test_plot_learning_curves_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results = {
                "e2e_dot": [
                    {"steps": [0, 100, 200],
                     "policy_quality": [0.1, 0.3, 0.5],
                     "mse": [1.0, 0.5, 0.3],
                     "unseen_policy_quality": [0.05, 0.2, 0.4],
                     "val_seen_mse": [1.1, 0.6, 0.35],
                     "val_unseen_mse": [1.2, 0.7, 0.4]},
                ],
            }
            out = Path(tmpdir) / "figure.png"
            plot_learning_curves(results, out)
            assert out.exists()
            assert out.stat().st_size > 0

    def test_plot_multiple_methods(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results = {
                "e2e_dot": [
                    {"steps": [0, 100], "policy_quality": [0.1, 0.5], "mse": [1.0, 0.3]},
                ],
                "e2e_concat": [
                    {"steps": [0, 100], "policy_quality": [0.2, 0.6], "mse": [0.9, 0.2]},
                ],
            }
            out = Path(tmpdir) / "figure.png"
            plot_learning_curves(results, out)
            assert out.exists()


class TestValidation:
    def test_make_env_rejects_small_room_size(self):
        with pytest.raises(ValueError, match="room_size must be >= 5"):
            make_env({"room_size": 3})

    def test_make_env_accepts_valid_room_size(self):
        env = make_env({"room_size": 7})
        assert env.n_states > 0

    def test_empty_goals_raises(self):
        env = LavaWorldEnv(room_size=7)
        with pytest.raises(ValueError, match="goals list cannot be empty"):
            build_supervised_dataset(env, goals=[], seed=0)
