"""End-to-end supervised trainer for concat and dot models.

Evaluation metrics:
    MSE metrics are sample-level and follow train / seen-val / unseen-val
    sample splits (respecting the (s, g) holdout protocol).

    Policy quality metrics are paper-style goal-level metrics: derive a
    softmax policy from Q_hat, compute the true expected discounted return
    under that policy for each goal, average over ALL valid start states
    in the environment, and normalize so that optimal = 1, random = 0.
    Therefore policy quality is NOT a per-sample validation metric.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from uvfa.training.base_trainer import BaseTrainer
from uvfa.data.supervised import SupervisedData, QStarDataset
from uvfa.eval.metrics import evaluate_policy_quality, softmax_policy_from_q
from uvfa.envs.lavaworld import LavaWorldEnv


class SupervisedE2ETrainer(BaseTrainer):
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config: dict,
        output_dir: str | Path,
        device: torch.device,
        env: LavaWorldEnv,
        data: SupervisedData,
        scheduler: Any | None = None,
    ):
        super().__init__(model, optimizer, config, output_dir, device, scheduler)
        self.env = env
        self.data = data

        train_cfg = config.get("training", {})
        self.batch_size = train_cfg.get("batch_size", 256)
        self.total_steps = train_cfg.get("total_steps", 5000)
        self.tau = config.get("eval", {}).get("tau", 0.01)

        self.train_dataset = QStarDataset(data.train_samples)
        self.val_dataset = QStarDataset(data.val_seen_goal_samples) if data.val_seen_goal_samples else None

        self.loss_fn = torch.nn.MSELoss()

        # Metrics history
        self.history = {
            "steps": [],
            "policy_quality": [],
            "mse": [],
            "val_seen_mse": [],
            "unseen_policy_quality": [],
            "val_unseen_mse": [],
        }
        self._epoch_batch_idx = 0

    def _make_loader(self, dataset, shuffle=True):
        g = torch.Generator()
        g.manual_seed(self.current_epoch)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          drop_last=False, generator=g)

    def train_step(self, batch) -> dict:
        self.model.train()
        s_idx, a_idx, g_idx, q_star = [x.to(self.device) for x in batch]
        q_hat = self.model(s_idx, a_idx, g_idx)
        loss = self.loss_fn(q_hat, q_star)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.global_step += 1
        return {"train_mse": loss.item()}

    @torch.no_grad()
    def _predict_all_q(self) -> np.ndarray:
        """Predict Q(s, a, g) for all states, actions, goals."""
        self.model.eval()
        n_s = self.env.n_states
        n_a = self.env.n_actions
        goals = self.data.goals
        n_g = len(goals)

        Q_hat = np.zeros((n_s, n_a, n_g), dtype=np.float32)

        for g_idx in range(n_g):
            for a in range(n_a):
                s_indices = torch.arange(n_s, device=self.device)
                a_indices = torch.full((n_s,), a, dtype=torch.long, device=self.device)
                g_indices = torch.full((n_s,), g_idx, dtype=torch.long, device=self.device)
                q = self.model(s_indices, a_indices, g_indices)
                Q_hat[:, a, g_idx] = q.cpu().numpy()

        return Q_hat

    @staticmethod
    def _sample_mse(Q_hat: np.ndarray, samples: list[tuple]) -> float:
        """MSE over specific (s_idx, a, g_idx, q_star) samples."""
        if not samples:
            return 0.0
        arr = np.array(samples)  # (N, 4)
        s = arr[:, 0].astype(int)
        a = arr[:, 1].astype(int)
        g = arr[:, 2].astype(int)
        q_star = arr[:, 3]
        q_hat = Q_hat[s, a, g]
        return float(np.mean((q_hat - q_star) ** 2))

    def evaluate(self) -> dict:
        """Compute evaluation metrics.

        MSE metrics are sample-level, following train / seen-val / unseen-val
        sample splits.  Policy quality metrics are paper-style goal-level
        metrics averaged over ALL valid start states in the environment
        (not restricted to states from any sample split).

        Returns dict with:
            train_mse:                  MSE on training (s, g, a) samples.
            val_seen_mse:               MSE on held-out (s, g) × all actions,
                                        for training goals.
            val_unseen_mse:             MSE on unseen-goal samples.
            policy_quality:             Policy quality on training goals,
                                        averaged over all valid start states.
            unseen_policy_quality:      Policy quality on unseen goals,
                                        averaged over all valid start states.
        """
        Q_hat = self._predict_all_q()
        goals = self.data.goals
        train_g = self.data.train_goal_indices

        # Sample-level MSE metrics
        result = {
            "train_mse": self._sample_mse(Q_hat, self.data.train_samples),
            "val_seen_mse": self._sample_mse(Q_hat, self.data.val_seen_goal_samples),
        }

        # Paper-style policy quality: seen goals, all start states
        if len(train_g) > 0:
            eval_goals = [goals[i] for i in train_g]
            Q_eval = Q_hat[:, :, train_g]
        else:
            eval_goals = goals
            Q_eval = Q_hat
        pq = evaluate_policy_quality(self.env, Q_eval, eval_goals, tau=self.tau)
        result["policy_quality"] = pq["mean_quality"]

        # Unseen goals
        val_g = self.data.val_goal_indices
        if len(val_g) > 0:
            result["val_unseen_mse"] = self._sample_mse(Q_hat, self.data.val_unseen_goal_samples)
            val_goals = [goals[i] for i in val_g]
            Q_val = Q_hat[:, :, val_g]
            result["unseen_policy_quality"] = evaluate_policy_quality(
                self.env, Q_val, val_goals, tau=self.tau)["mean_quality"]
        else:
            result["val_unseen_mse"] = 0.0
            result["unseen_policy_quality"] = 0.0

        return result

    def train(self) -> dict:
        loader = self._make_loader(self.train_dataset)
        loader_iter = iter(loader)

        # Skip batches already consumed in current epoch (for resume)
        for _ in range(self._epoch_batch_idx):
            try:
                next(loader_iter)
            except StopIteration:
                break

        while self.global_step < self.total_steps:
            try:
                batch = next(loader_iter)
                self._epoch_batch_idx += 1
            except StopIteration:
                self.current_epoch += 1
                self._epoch_batch_idx = 0
                loader = self._make_loader(self.train_dataset)
                loader_iter = iter(loader)
                batch = next(loader_iter)
                self._epoch_batch_idx += 1

            step_metrics = self.train_step(batch)

            if self.global_step % self.every_eval == 0 or self.global_step == self.total_steps:
                eval_metrics = self.evaluate()
                metrics = {
                    "global_step": self.global_step,
                    **step_metrics,
                    **eval_metrics,
                }
                self.log_metrics(metrics)
                self.maybe_save_checkpoint(eval_metrics)
                self.history["steps"].append(self.global_step)
                self.history["policy_quality"].append(eval_metrics["policy_quality"])
                self.history["mse"].append(eval_metrics["train_mse"])
                self.history["val_seen_mse"].append(eval_metrics["val_seen_mse"])
                self.history["unseen_policy_quality"].append(eval_metrics["unseen_policy_quality"])
                self.history["val_unseen_mse"].append(eval_metrics["val_unseen_mse"])

        # Final save
        self.save_checkpoint()
        return self.history

    def get_extra_checkpoint_state(self) -> dict:
        return {
            "history": self.history,
            "train_samples": self.data.train_samples,
            "val_seen_goal_samples": self.data.val_seen_goal_samples,
            "val_unseen_goal_samples": self.data.val_unseen_goal_samples,
            "train_goal_indices": self.data.train_goal_indices.tolist(),
            "val_goal_indices": self.data.val_goal_indices.tolist(),
            "held_out_seen_sg_pairs": getattr(self.data, 'held_out_seen_sg_pairs', []),
            "epoch_batch_idx": self._epoch_batch_idx,
        }

    def load_extra_checkpoint_state(self, state: dict) -> None:
        if "history" in state:
            self.history = state["history"]
        if "epoch_batch_idx" in state:
            self._epoch_batch_idx = state["epoch_batch_idx"]
        if "train_samples" in state:
            self.data.train_samples = state["train_samples"]
            self.train_dataset = QStarDataset(self.data.train_samples)
        if "val_seen_goal_samples" in state:
            self.data.val_seen_goal_samples = state["val_seen_goal_samples"]
        if "val_unseen_goal_samples" in state:
            self.data.val_unseen_goal_samples = state["val_unseen_goal_samples"]
        if "train_goal_indices" in state:
            self.data.train_goal_indices = np.array(state["train_goal_indices"])
        if "val_goal_indices" in state:
            self.data.val_goal_indices = np.array(state["val_goal_indices"])
        if "held_out_seen_sg_pairs" in state:
            self.data.held_out_seen_sg_pairs = state["held_out_seen_sg_pairs"]
