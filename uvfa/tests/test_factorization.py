"""Tests for SVD factorization and (s, g) holdout protocol."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.data.supervised import build_supervised_dataset
from uvfa.models.uvfa_models import DotUVFA
from uvfa.training.train_supervised_2stage import TwoStageTrainer
from uvfa.utils.seeding import seed_everything


@pytest.fixture
def env():
    return LavaWorldEnv(room_size=7)


@pytest.fixture
def data(env):
    goals = env.enumerate_states()[:5]
    return build_supervised_dataset(env, goals=goals, seed=42)


@pytest.fixture
def data_with_holdout(env):
    goals = env.enumerate_states()[:5]
    return build_supervised_dataset(
        env, goals=goals, seed=42, holdout_ratio=0.2, goal_holdout_ratio=0.2)


class TestFactorization:
    def test_shapes(self, data, env):
        n_s = env.n_states
        n_a = env.n_actions
        n_g = len(data.goals)
        assert data.Q_matrix.shape == (n_s * n_a, n_g)

    def test_reconstruction_improves_with_rank(self, data):
        M = data.Q_matrix
        U, S, Vt = np.linalg.svd(M, full_matrices=False)

        errors = []
        for r in [1, 5, 10, 20]:
            r = min(r, len(S))
            sqrt_S = np.sqrt(S[:r])
            phi_hat = U[:, :r] * sqrt_S[np.newaxis, :]
            psi_hat = Vt[:r, :].T * sqrt_S[np.newaxis, :]
            M_hat = phi_hat @ psi_hat.T
            err = np.mean((M - M_hat) ** 2)
            errors.append(err)

        # Error should decrease with rank
        for i in range(1, len(errors)):
            assert errors[i] <= errors[i - 1] + 1e-10

    def test_phi_psi_shapes(self, data):
        M = data.Q_matrix
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        r = min(10, len(S))
        sqrt_S = np.sqrt(S[:r])
        phi_hat = U[:, :r] * sqrt_S[np.newaxis, :]
        psi_hat = Vt[:r, :].T * sqrt_S[np.newaxis, :]
        assert phi_hat.shape == (M.shape[0], r)
        assert psi_hat.shape == (M.shape[1], r)

    def test_full_rank_near_perfect(self, data):
        M = data.Q_matrix
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        r = len(S)
        sqrt_S = np.sqrt(S[:r])
        phi_hat = U[:, :r] * sqrt_S[np.newaxis, :]
        psi_hat = Vt[:r, :].T * sqrt_S[np.newaxis, :]
        M_hat = phi_hat @ psi_hat.T
        err = np.mean((M - M_hat) ** 2)
        assert err < 1e-10


class TestSGHoldout:
    """Tests for (s, g) holdout protocol in supervised data."""

    def test_holdout_is_by_sg_not_sga(self, data_with_holdout):
        """All actions for a held-out (s, g) should be in val_seen, none in train."""
        d = data_with_holdout
        held_out = set(map(tuple, d.held_out_seen_sg_pairs))

        # Every val_seen sample should be from a held-out (s, g)
        for s_idx, a, g_idx, q in d.val_seen_goal_samples:
            assert (s_idx, g_idx) in held_out, \
                f"val_seen sample ({s_idx}, {a}, {g_idx}) not in held_out set"

        # No training sample should be from a held-out (s, g)
        for s_idx, a, g_idx, q in d.train_samples:
            assert (s_idx, g_idx) not in held_out, \
                f"train sample ({s_idx}, {a}, {g_idx}) in held_out set"

    def test_all_actions_held_out_together(self, env, data_with_holdout):
        """For each held-out (s, g), all n_a actions must be in val_seen."""
        d = data_with_holdout
        n_a = env.n_actions
        from collections import Counter
        sg_counts = Counter()
        for s_idx, a, g_idx, q in d.val_seen_goal_samples:
            sg_counts[(s_idx, g_idx)] += 1

        for sg, count in sg_counts.items():
            assert count == n_a, \
                f"(s={sg[0]}, g={sg[1]}) has {count} actions in val_seen, expected {n_a}"

    def test_held_out_sg_pairs_populated(self, data_with_holdout):
        """held_out_seen_sg_pairs should be non-empty when holdout_ratio > 0."""
        assert len(data_with_holdout.held_out_seen_sg_pairs) > 0

    def test_no_holdout_when_ratio_zero(self, env):
        """No held-out pairs when holdout_ratio=0."""
        goals = env.enumerate_states()[:5]
        d = build_supervised_dataset(env, goals=goals, seed=42, holdout_ratio=0.0)
        assert len(d.held_out_seen_sg_pairs) == 0
        assert len(d.val_seen_goal_samples) == 0

    def test_train_val_disjoint_by_sg(self, data_with_holdout):
        """Training and val_seen should have disjoint (s, g) pairs."""
        train_sg = {(s, g) for s, a, g, q in data_with_holdout.train_samples}
        val_sg = {(s, g) for s, a, g, q in data_with_holdout.val_seen_goal_samples}
        assert train_sg.isdisjoint(val_sg)


class TestMaskedFactorization:
    """Tests for masked (non-leaky) factorization in TwoStageTrainer."""

    def test_masked_factorization_excludes_held_out(self, env, data_with_holdout):
        """Factorization mask should be False for held-out (s, g) entries."""
        d = data_with_holdout
        device = torch.device("cpu")
        cfg = {
            "training": {"rank": 5, "regression_steps": 1, "finetune_steps": 0,
                         "batch_size": 32, "masked_factorization": True,
                         "factorization_steps": 10, "factorization_lr": 0.01},
            "eval": {"tau": 0.01, "every": 100},
            "logging": {"every": 100},
            "checkpoint": {"enabled": False, "every": 10000},
            "seed": 42,
        }
        model = DotUVFA(env.n_states, 4, len(d.goals), 5, [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = TwoStageTrainer(model, opt, cfg, "/tmp/test_masked", device, env, d)

        mask = trainer._build_factorization_mask()
        train_g = d.train_goal_indices
        g_to_col = {int(g): col for col, g in enumerate(train_g)}
        n_a = env.n_actions

        for s_idx, g_idx in d.held_out_seen_sg_pairs:
            col = g_to_col.get(int(g_idx))
            if col is not None:
                for a in range(n_a):
                    assert not mask[s_idx * n_a + a, col], \
                        f"Mask should be False for held-out (s={s_idx}, g={g_idx}, a={a})"

    def test_masked_factorization_shapes(self, env, data_with_holdout):
        """phi_hat and psi_hat should have correct shapes after masked factorization."""
        d = data_with_holdout
        device = torch.device("cpu")
        rank = 5
        cfg = {
            "training": {"rank": rank, "regression_steps": 1, "finetune_steps": 0,
                         "batch_size": 32, "masked_factorization": True,
                         "factorization_steps": 100, "factorization_lr": 0.01},
            "eval": {"tau": 0.01, "every": 100},
            "logging": {"every": 100},
            "checkpoint": {"enabled": False, "every": 10000},
            "seed": 42,
        }
        model = DotUVFA(env.n_states, 4, len(d.goals), rank, [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = TwoStageTrainer(model, opt, cfg, "/tmp/test_masked2", device, env, d)
        trainer._factorize()

        n_train_g = len(d.train_goal_indices)
        assert trainer.phi_hat.shape == (env.n_states * env.n_actions, rank)
        assert trainer.psi_hat.shape == (n_train_g, rank)

    def test_svd_fallback_when_no_holdout(self, env, data):
        """Without holdout, even with masked_factorization=True, should use SVD."""
        device = torch.device("cpu")
        rank = 5
        cfg = {
            "training": {"rank": rank, "regression_steps": 1, "finetune_steps": 0,
                         "batch_size": 32, "masked_factorization": True},
            "eval": {"tau": 0.01, "every": 100},
            "logging": {"every": 100},
            "checkpoint": {"enabled": False, "every": 10000},
        }
        model = DotUVFA(env.n_states, 4, len(data.goals), rank, [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = TwoStageTrainer(model, opt, cfg, "/tmp/test_svd_fb", device, env, data)
        trainer._factorize()

        # Should have produced valid embeddings (SVD path)
        assert trainer.phi_hat.shape == (env.n_states * env.n_actions, rank)
        assert trainer.psi_hat.shape == (len(data.goals), rank)

    def test_masked_factorization_disabled(self, env, data_with_holdout):
        """With masked_factorization=False, should use SVD even with holdout."""
        d = data_with_holdout
        device = torch.device("cpu")
        rank = 5
        cfg = {
            "training": {"rank": rank, "regression_steps": 1, "finetune_steps": 0,
                         "batch_size": 32, "masked_factorization": False},
            "eval": {"tau": 0.01, "every": 100},
            "logging": {"every": 100},
            "checkpoint": {"enabled": False, "every": 10000},
        }
        model = DotUVFA(env.n_states, 4, len(d.goals), rank, [16])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        trainer = TwoStageTrainer(model, opt, cfg, "/tmp/test_svd_noleak", device, env, d)
        trainer._factorize()

        n_train_g = len(d.train_goal_indices)
        assert trainer.phi_hat.shape == (env.n_states * env.n_actions, rank)
        assert trainer.psi_hat.shape == (n_train_g, rank)
