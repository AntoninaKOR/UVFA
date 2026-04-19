"""RL trainer with direct bootstrapping using DistanceUVFA."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uvfa.training.base_trainer import BaseTrainer
from uvfa.data.replay import ReplayBuffer
from uvfa.eval.metrics import evaluate_policy_quality
from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.models.uvfa_models import DistanceUVFA


class DirectBootstrapTrainer(BaseTrainer):
    def __init__(
        self,
        model: DistanceUVFA,
        optimizer: torch.optim.Optimizer,
        config: dict,
        output_dir: str | Path,
        device: torch.device,
        env: LavaWorldEnv,
        scheduler: Any | None = None,
    ):
        super().__init__(model, optimizer, config, output_dir, device, scheduler)
        self.env = env
        self.model: DistanceUVFA

        rl_cfg = config.get("rl", {})
        self.batch_size = rl_cfg.get("batch_size", 64)
        self.total_steps = rl_cfg.get("total_steps", 10000)
        self.target_update_every = rl_cfg.get("target_update_every", 100)
        self.target_soft_tau = rl_cfg.get("target_soft_tau", None)  # None = hard update
        self.grad_clip = rl_cfg.get("grad_clip", 1.0)
        self.gamma = env.gamma
        self.epsilon = rl_cfg.get("epsilon", 0.3)
        self.warmup_steps = rl_cfg.get("warmup_steps", 200)
        self.tau_eval = config.get("eval", {}).get("tau", 0.01)

        # Replay buffer
        replay_cap = rl_cfg.get("replay_capacity", 50000)
        self.replay = ReplayBuffer(replay_cap)

        self.states = env.enumerate_states()
        self.goals = list(self.states)
        self.n_goals = len(self.goals)

        # Target network
        self.target_model = copy.deepcopy(model).to(device)
        self.target_model.eval()
        for p in self.target_model.parameters():
            p.requires_grad = False

        self.loss_fn = torch.nn.MSELoss()
        self.history = {"steps": [], "policy_quality": [], "mse": []}

        # Collection state
        self._collect_state = None

    def _collect_transition(self) -> None:
        """Collect one transition using epsilon-greedy policy."""
        if self._collect_state is None:
            _, info = self.env.reset()
            self._collect_state = info["state"]

        s = self._collect_state
        s_idx = self.env.state_to_index(s)

        if np.random.random() < self.epsilon:
            action = np.random.randint(0, self.env.n_actions)
        else:
            # Greedy w.r.t. some random goal
            g_idx = np.random.randint(0, self.n_goals)
            with torch.no_grad():
                s_t = torch.tensor([s_idx], device=self.device)
                g_t = torch.tensor([g_idx], device=self.device)
                q_all = self.model.forward_all_actions(s_t, g_t)
                action = q_all.argmax(dim=1).item()

        _, _, terminated, truncated, info = self.env.step(action)
        s_next = info["state"]
        done = terminated or truncated
        s_next_idx = self.env.state_to_index(s_next) if not terminated else s_idx
        self.replay.add(s_idx, action, s_next_idx, done)

        if done:
            _, info = self.env.reset()
            self._collect_state = info["state"]
        else:
            self._collect_state = s_next

    def train_step(self, **kwargs) -> dict:
        """One RL update step with direct bootstrapping."""
        if len(self.replay) < self.batch_size:
            return {"train_mse": 0.0}

        batch = self.replay.sample(self.batch_size)
        s_idx = torch.tensor(batch["s_idx"], device=self.device)
        a_idx = torch.tensor(batch["a_idx"], device=self.device)
        s_next_idx = torch.tensor(batch["s_next_idx"], device=self.device)
        done = torch.tensor(batch["done"], dtype=torch.float32, device=self.device)

        # Sample goals
        g_indices = np.random.randint(0, self.n_goals, size=self.batch_size)
        g_idx = torch.tensor(g_indices, device=self.device)

        # Compute rewards
        s_next_np = batch["s_next_idx"]
        g_np = g_indices
        rewards = torch.tensor(
            [1.0 if s_next_np[i] == g_np[i] else 0.0 for i in range(self.batch_size)],
            dtype=torch.float32, device=self.device
        )
        gammas = torch.tensor(
            [0.0 if s_next_np[i] == g_np[i] else self.gamma for i in range(self.batch_size)],
            dtype=torch.float32, device=self.device
        )

        # Target Q
        with torch.no_grad():
            q_next_all = self.target_model.forward_all_actions(s_next_idx, g_idx)
            q_next_max = q_next_all.max(dim=1).values
            target = rewards + gammas * (1.0 - done) * q_next_max

        # Online Q
        q_online = self.model(s_idx, a_idx, g_idx)
        loss = self.loss_fn(q_online, target)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self.global_step += 1
        return {"train_mse": loss.item()}

    def _update_target(self) -> None:
        if self.target_soft_tau is not None:
            for tp, op in zip(self.target_model.parameters(), self.model.parameters()):
                tp.data.mul_(1 - self.target_soft_tau).add_(op.data * self.target_soft_tau)
        else:
            self.target_model.load_state_dict(self.model.state_dict())

    @torch.no_grad()
    def _predict_all_q(self) -> np.ndarray:
        self.model.eval()
        n_s = self.env.n_states
        n_a = self.env.n_actions
        n_g = self.n_goals

        Q_hat = np.zeros((n_s, n_a, n_g), dtype=np.float32)
        for g_idx in range(n_g):
            for a in range(n_a):
                s_indices = torch.arange(n_s, device=self.device)
                a_indices = torch.full((n_s,), a, dtype=torch.long, device=self.device)
                g_indices = torch.full((n_s,), g_idx, dtype=torch.long, device=self.device)
                q = self.model(s_indices, a_indices, g_indices)
                Q_hat[:, a, g_idx] = q.cpu().numpy()
        return Q_hat

    def evaluate(self) -> dict:
        Q_hat = self._predict_all_q()
        n_eval = min(10, self.n_goals)
        eval_indices = np.linspace(0, self.n_goals - 1, n_eval, dtype=int)
        eval_goals = [self.goals[i] for i in eval_indices]
        Q_eval = Q_hat[:, :, eval_indices]

        pq = evaluate_policy_quality(self.env, Q_eval, eval_goals, tau=self.tau_eval)
        return {
            "policy_quality": pq["mean_quality"],
        }

    def train(self) -> dict:
        # Warmup: collect transitions (skip if resuming)
        if self.global_step == 0:
            for _ in range(self.warmup_steps):
                self._collect_transition()

        while self.global_step < self.total_steps:
            # Collect new transition
            self._collect_transition()

            # Train step
            step_metrics = self.train_step()

            # Target update
            if self.global_step > 0 and self.global_step % self.target_update_every == 0:
                self._update_target()

            # Eval
            if self.global_step > 0 and self.global_step % self.every_eval == 0:
                eval_metrics = self.evaluate()
                metrics = {"global_step": self.global_step, **step_metrics, **eval_metrics}
                self.log_metrics(metrics)
                self.maybe_save_checkpoint(eval_metrics)
                self.history["steps"].append(self.global_step)
                self.history["policy_quality"].append(eval_metrics["policy_quality"])
                self.history["mse"].append(step_metrics.get("train_mse", 0.0))

        self.save_checkpoint()
        return self.history

    def get_extra_checkpoint_state(self) -> dict:
        return {
            "target_model_state_dict": self.target_model.state_dict(),
            "replay_buffer_state": self.replay.state_dict(),
            "history": self.history,
            "collect_state": self._collect_state,
            "env_rng_state": self.env._rng.getstate(),
        }

    def load_extra_checkpoint_state(self, state: dict) -> None:
        if "target_model_state_dict" in state:
            self.target_model.load_state_dict(state["target_model_state_dict"])
        if "replay_buffer_state" in state:
            self.replay.load_state_dict(state["replay_buffer_state"])
        if "history" in state:
            self.history = state["history"]
        if "collect_state" in state:
            self._collect_state = state["collect_state"]
            # Also sync the env's current state
            if self._collect_state is not None:
                self.env._current_state = self._collect_state
                self.env._done = False
        if "env_rng_state" in state:
            self.env._rng.setstate(state["env_rng_state"])
