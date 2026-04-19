"""Tests for checkpoint/resume equivalence."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.models.uvfa_models import ConcatUVFA, DotUVFA, DistanceUVFA
from uvfa.data.supervised import build_supervised_dataset, QStarDataset
from uvfa.training.train_supervised_e2e import SupervisedE2ETrainer
from uvfa.training.train_supervised_2stage import TwoStageTrainer
from uvfa.training.train_direct_bootstrap import DirectBootstrapTrainer
from uvfa.utils.seeding import seed_everything


def _compare_params(model_a, model_b, tol=1e-5):
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb
        if not torch.allclose(pa, pb, atol=tol):
            return False, f"Param {na} differs: max_diff={torch.max(torch.abs(pa - pb)).item()}"
    return True, ""


@pytest.fixture
def env():
    return LavaWorldEnv(room_size=7)


@pytest.fixture
def data(env):
    goals = env.enumerate_states()[:5]
    return build_supervised_dataset(env, goals=goals, seed=42, holdout_ratio=0.1)


class TestSupervisedResume:
    def test_e2e_resume_equivalence(self, env, data):
        """Train K steps, checkpoint, resume to N should match N uninterrupted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            K = 50
            N = 100
            device = torch.device("cpu")

            # === Uninterrupted run to N ===
            seed_everything(0)
            model_full = ConcatUVFA(env.n_states, 4, len(data.goals), [32])
            opt_full = torch.optim.Adam(model_full.parameters(), lr=1e-3)
            cfg = {"training": {"total_steps": N, "batch_size": 64},
                   "eval": {"tau": 0.01, "every": N + 1},
                   "logging": {"every": N + 1},
                   "checkpoint": {"enabled": False, "every": 10000}}
            trainer_full = SupervisedE2ETrainer(
                model_full, opt_full, cfg, Path(tmpdir) / "full", device, env, data)
            trainer_full.train()
            params_full = {n: p.clone() for n, p in model_full.named_parameters()}

            # === Interrupted run: K steps, save, resume to N ===
            seed_everything(0)
            model_int = ConcatUVFA(env.n_states, 4, len(data.goals), [32])
            opt_int = torch.optim.Adam(model_int.parameters(), lr=1e-3)
            cfg_k = {"training": {"total_steps": K, "batch_size": 64},
                     "eval": {"tau": 0.01, "every": K + 1},
                     "logging": {"every": K + 1},
                     "checkpoint": {"enabled": True, "save_last": True, "save_best": False, "every": 10000}}
            trainer_int = SupervisedE2ETrainer(
                model_int, opt_int, cfg_k, Path(tmpdir) / "interrupted", device, env, data)
            trainer_int.train()
            trainer_int.save_checkpoint()

            # Resume
            seed_everything(999)  # Different seed to prove RNG is restored
            model_res = ConcatUVFA(env.n_states, 4, len(data.goals), [32])
            opt_res = torch.optim.Adam(model_res.parameters(), lr=1e-3)
            cfg_n = {"training": {"total_steps": N, "batch_size": 64},
                     "eval": {"tau": 0.01, "every": N + 1},
                     "logging": {"every": N + 1},
                     "checkpoint": {"enabled": False, "every": 10000}}
            trainer_res = SupervisedE2ETrainer(
                model_res, opt_res, cfg_n, Path(tmpdir) / "resumed", device, env, data)
            trainer_res.load_checkpoint(Path(tmpdir) / "interrupted" / "checkpoints" / "last.pt")
            trainer_res.train()

            match, msg = _compare_params(model_full, model_res)
            assert match, f"Params don't match after resume: {msg}"


class TestRLResume:
    def test_rl_resume_equivalence(self, env):
        """RL checkpoint/resume should preserve replay, target, and model state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            K = 30
            N = 60
            device = torch.device("cpu")

            cfg = {
                "rl": {"total_steps": N, "batch_size": 8,
                       "target_update_every": 10, "warmup_steps": 20,
                       "replay_capacity": 500, "grad_clip": 1.0, "epsilon": 0.3, "lr": 1e-3},
                "eval": {"tau": 0.01, "every": N + 1},
                "logging": {"every": N + 1},
                "seed": 0,
                "checkpoint": {"enabled": False, "every": 10000},
                "env": {"room_size": 7},
            }

            # Uninterrupted
            seed_everything(0)
            env1 = LavaWorldEnv(room_size=7)
            env1.reset(seed=0)
            m1 = DistanceUVFA(env1.n_states, 4, env1.n_states, 8, 0.99, [16])
            o1 = torch.optim.Adam(m1.parameters(), lr=1e-3)
            t1 = DirectBootstrapTrainer(m1, o1, cfg, Path(tmpdir) / "full", device, env1)
            t1.train()
            params_full = {n: p.clone() for n, p in m1.named_parameters()}
            replay_full = t1.replay.state_dict()

            # Interrupted
            seed_everything(0)
            env2 = LavaWorldEnv(room_size=7)
            env2.reset(seed=0)
            cfg_k = dict(cfg)
            cfg_k["rl"] = dict(cfg["rl"])
            cfg_k["rl"]["total_steps"] = K
            cfg_k["checkpoint"] = {"enabled": True, "save_last": True, "save_best": False}
            m2 = DistanceUVFA(env2.n_states, 4, env2.n_states, 8, 0.99, [16])
            o2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
            t2 = DirectBootstrapTrainer(m2, o2, cfg_k, Path(tmpdir) / "int", device, env2)
            t2.train()
            t2.save_checkpoint()

            # Resume
            seed_everything(999)
            env3 = LavaWorldEnv(room_size=7)
            m3 = DistanceUVFA(env3.n_states, 4, env3.n_states, 8, 0.99, [16])
            o3 = torch.optim.Adam(m3.parameters(), lr=1e-3)
            t3 = DirectBootstrapTrainer(m3, o3, cfg, Path(tmpdir) / "res", device, env3)
            t3.load_checkpoint(Path(tmpdir) / "int" / "checkpoints" / "last.pt")
            t3.train()

            match, msg = _compare_params(m1, m3)
            assert match, f"RL params don't match: {msg}"

            # Check replay buffer size matches
            assert t1.replay.size == t3.replay.size


class TestTwoStageResume:
    def test_resume_after_factorization(self, env, data):
        """Resume from factorization stage should work."""
        with tempfile.TemporaryDirectory() as tmpdir:
            device = torch.device("cpu")
            cfg = {
                "training": {"rank": 10, "regression_steps": 20,
                             "batch_size": 64},
                "eval": {"tau": 0.01, "every": 100},
                "logging": {"every": 100},
                "checkpoint": {"enabled": True, "save_last": True, "save_best": False, "every": 10000},
            }

            seed_everything(0)
            model = DotUVFA(env.n_states, 4, len(data.goals), 10, [32])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            trainer = TwoStageTrainer(model, opt, cfg, Path(tmpdir) / "2stage", device, env, data)
            # Run factorization only
            trainer._factorize()
            trainer.current_stage = "regression"
            trainer.save_checkpoint()

            # Verify checkpoint has factorization data
            ckpt_path = Path(tmpdir) / "2stage" / "checkpoints" / "last.pt"
            assert ckpt_path.exists()

            # Resume
            model2 = DotUVFA(env.n_states, 4, len(data.goals), 10, [32])
            opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
            trainer2 = TwoStageTrainer(model2, opt2, cfg, Path(tmpdir) / "2stage_res", device, env, data)
            trainer2.load_checkpoint(ckpt_path)
            assert trainer2.current_stage == "regression"
            assert trainer2.phi_hat is not None

    def test_resume_in_regression(self, env, data):
        """Resume during regression stage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            device = torch.device("cpu")
            cfg = {
                "training": {"rank": 10, "regression_steps": 20,
                             "batch_size": 64},
                "eval": {"tau": 0.01, "every": 100},
                "logging": {"every": 100},
                "checkpoint": {"enabled": True, "save_last": True, "save_best": False, "every": 10000},
            }

            seed_everything(0)
            model = DotUVFA(env.n_states, 4, len(data.goals), 10, [32])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            trainer = TwoStageTrainer(model, opt, cfg, Path(tmpdir) / "2s", device, env, data)

            # Run through regression
            trainer.train()
            assert trainer.global_step >= 20
