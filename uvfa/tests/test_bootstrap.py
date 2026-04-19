"""Tests for RL bootstrap update, target network, and replay buffer."""

import copy

import numpy as np
import torch
import pytest

from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.models.uvfa_models import DistanceUVFA
from uvfa.data.replay import ReplayBuffer


@pytest.fixture
def env():
    return LavaWorldEnv(room_size=7)


@pytest.fixture
def model(env):
    return DistanceUVFA(env.n_states, 4, env.n_states, embed_dim=16, gamma=0.99, hidden_dims=[32])


class TestBootstrapUpdate:
    def test_one_update_changes_params(self, env, model):
        """One RL update should change model parameters."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        target_model = copy.deepcopy(model)

        # Collect params before
        params_before = {n: p.clone() for n, p in model.named_parameters()}

        # Fake batch
        s_idx = torch.tensor([0, 1, 2])
        a_idx = torch.tensor([0, 1, 2])
        s_next_idx = torch.tensor([1, 2, 3])
        g_idx = torch.tensor([5, 5, 5])
        rewards = torch.tensor([0.0, 0.0, 0.0])
        gammas = torch.tensor([0.99, 0.99, 0.99])

        with torch.no_grad():
            q_next_all = target_model.forward_all_actions(s_next_idx, g_idx)
            q_next_max = q_next_all.max(dim=1).values
            target = rewards + gammas * q_next_max

        q_online = model(s_idx, a_idx, g_idx)
        loss = torch.nn.MSELoss()(q_online, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        params_after = {n: p.clone() for n, p in model.named_parameters()}
        changed = any(not torch.equal(params_before[n], params_after[n]) for n in params_before)
        assert changed, "Parameters did not change after update"


class TestTargetNetwork:
    def test_hard_update(self, model):
        target = copy.deepcopy(model)
        # Modify model params
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        # Hard update
        target.load_state_dict(model.state_dict())

        for tp, op in zip(target.parameters(), model.parameters()):
            assert torch.equal(tp, op)

    def test_soft_update(self, model):
        target = copy.deepcopy(model)
        old_target_params = {n: p.clone() for n, p in target.named_parameters()}

        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        tau = 0.1
        with torch.no_grad():
            for tp, op in zip(target.parameters(), model.parameters()):
                tp.data.mul_(1 - tau).add_(op.data * tau)

        for n, tp in target.named_parameters():
            assert not torch.equal(tp, old_target_params[n])


class TestReplayBuffer:
    def test_add_and_sample(self):
        buf = ReplayBuffer(100)
        for i in range(50):
            buf.add(i, i % 4, (i + 1) % 50, False)
        assert len(buf) == 50
        batch = buf.sample(10)
        assert len(batch["s_idx"]) == 10

    def test_state_dict_roundtrip(self):
        buf = ReplayBuffer(100)
        for i in range(30):
            buf.add(i, i % 4, (i + 1) % 30, i == 29)
        state = buf.state_dict()

        buf2 = ReplayBuffer(1)  # Will be resized
        buf2.load_state_dict(state)
        assert len(buf2) == len(buf)
        assert np.array_equal(buf2.s_idx[:buf.size], buf.s_idx[:buf.size])

    def test_circular_buffer(self):
        buf = ReplayBuffer(10)
        for i in range(20):
            buf.add(i, 0, i + 1, False)
        assert len(buf) == 10
        # Should contain the last 10 transitions
        assert buf.s_idx[buf.pos - 1] == 19 or buf.s_idx[(buf.pos - 1) % 10] == 19
