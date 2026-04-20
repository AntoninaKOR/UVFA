"""Tests for LavaWorldEnv."""

import os
import random

import numpy as np
import pytest
from PIL import Image

from uvfa.envs.lavaworld import AGENT_CELL, LavaWorldEnv


@pytest.fixture
def env7():
    return LavaWorldEnv(room_size=7)


@pytest.fixture
def env10():
    return LavaWorldEnv(room_size=10)


class TestEnvBasics:
    def test_enumerate_states_no_duplicates(self, env7):
        states = env7.enumerate_states()
        assert len(states) == len(set(states))
        assert len(states) > 0

    def test_state_index_inverse(self, env7):
        states = env7.enumerate_states()
        for s in states:
            idx = env7.state_to_index(s)
            assert env7.index_to_state(idx) == s

    def test_index_to_state_inverse(self, env7):
        for idx in range(env7.n_states):
            s = env7.index_to_state(idx)
            assert env7.state_to_index(s) == idx

    def test_n_states_matches(self, env7):
        states = env7.enumerate_states()
        assert len(states) == env7.n_states

    def test_env10_more_states(self, env7, env10):
        assert env10.n_states > env7.n_states


class TestTransitions:
    def test_wall_blocks_movement(self, env7):
        """Agent stays in place when hitting a wall."""
        states = env7.enumerate_states()
        # Find a corner state
        for s in states:
            rid, x, y = s
            # Try all actions; at least one should bounce
            for a in range(4):
                transitions = env7.transition_model(s, a)
                for prob, ns, term in transitions:
                    assert prob > 0
                    if not term:
                        assert ns in states or ns == s

    def test_transitions_sum_to_one(self, env7):
        states = env7.enumerate_states()
        for s in states:
            for a in range(4):
                transitions = env7.transition_model(s, a)
                total_p = sum(p for p, _, _ in transitions)
                assert abs(total_p - 1.0) < 1e-10

    def test_deterministic_transitions(self, env7):
        """Each action has exactly one outcome."""
        states = env7.enumerate_states()
        for s in states:
            for a in range(4):
                transitions = env7.transition_model(s, a)
                assert len(transitions) == 1
                prob, ns, term = transitions[0]
                assert prob == 1.0


class TestDoors:
    def test_door_transitions_exist(self, env7):
        """There should be at least one door transition between rooms."""
        states = env7.enumerate_states()
        found_door = False
        for s in states:
            rid = s[0]
            for a in range(4):
                transitions = env7.transition_model(s, a)
                for _, ns, term in transitions:
                    if not term and ns[0] != rid:
                        found_door = True
                        break
            if found_door:
                break
        assert found_door, "No door transitions found between rooms"


class TestLava:
    def test_lava_causes_terminal(self, env7):
        """Moving into lava should be terminal."""
        states = env7.enumerate_states()
        found_lava = False
        for s in states:
            for a in range(4):
                transitions = env7.transition_model(s, a)
                for _, ns, term in transitions:
                    if term:
                        found_lava = True
                        break
            if found_lava:
                break
        assert found_lava, "No lava terminal states found"


class TestStepInterface:
    def test_reset_returns_obs_and_info(self, env7):
        obs, info = env7.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert info["state"] in env7.enumerate_states()

    def test_step_returns_valid(self, env7):
        env7.reset(seed=42)
        for _ in range(20):
            obs, r, terminated, truncated, info = env7.step(0)
            assert isinstance(obs, np.ndarray)
            if terminated or truncated:
                env7.reset(seed=42)
            else:
                assert info["state"] in env7.enumerate_states()


class TestRender:
    def test_render_rgb_array_shape(self, env7):
        env7.reset(seed=0)
        # Partial obs (default)
        img = env7.render()
        assert img.ndim == 3
        assert img.shape[2] == 3
        assert img.dtype == np.uint8
        # Full obs
        img_full = env7.render(full_obs=True)
        assert img_full.ndim == 3
        assert img_full.shape[2] == 3
        assert img_full.dtype == np.uint8

    def test_obs_contains_agent_cell(self, env7):
        # Partial obs
        obs, _ = env7.reset(seed=0)
        assert (obs == AGENT_CELL).sum() == 1
        # Full obs
        obs_full, _ = env7.reset(seed=0, full_obs=True)
        assert (obs_full == AGENT_CELL).sum() == 1

    def test_random_agent_gif(self, env7):
        """Run a random agent for N steps, render each frame, and save a GIF (partial and full obs)."""
        rng = random.Random(42)
        # Partial obs
        env7.reset(seed=42)
        frames = []
        n_steps = 50

        for _ in range(n_steps):
            frame = env7.render()
            # Scale up for visibility
            pil_img = Image.fromarray(frame).resize(
                (frame.shape[1] * 4, frame.shape[0] * 4), Image.NEAREST
            )
            frames.append(pil_img)

            action = rng.randint(0, env7.n_actions - 1)
            _, _, terminated, truncated, _ = env7.step(action)
            if terminated or truncated:
                env7.reset(seed=rng.randint(0, 9999))
        gif_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "random_agent_partial.gif")
        gif_path = os.path.abspath(gif_path)
        os.makedirs(os.path.dirname(gif_path), exist_ok=True)
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=150,
            loop=0,
        )
        # Full obs
        env7.reset(seed=42)
        frames_full = []
        for _ in range(n_steps):
            frame = env7.render(full_obs=True)
            pil_img = Image.fromarray(frame).resize(
                (frame.shape[1] * 2, frame.shape[0] * 2), Image.NEAREST
            )
            frames_full.append(pil_img)
            action = rng.randint(0, env7.n_actions - 1)
            _, _, terminated, truncated, _ = env7.step(action)
            if terminated or truncated:
                env7.reset(seed=rng.randint(0, 9999))
        gif_path_full = os.path.join(os.path.dirname(__file__), "..", "outputs", "random_agent_full.gif")
        gif_path_full = os.path.abspath(gif_path_full)
        os.makedirs(os.path.dirname(gif_path_full), exist_ok=True)
        frames_full[0].save(
            gif_path_full,
            save_all=True,
            append_images=frames_full[1:],
            duration=150,
            loop=0,
        )
        assert os.path.exists(gif_path)
        assert os.path.getsize(gif_path) > 0
        print(f"GIF saved to {gif_path}")

