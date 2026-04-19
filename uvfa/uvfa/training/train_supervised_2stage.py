"""Two-stage supervised trainer for dot model with SVD factorization.

Stage 1 — Factorization:
    Low-rank factorization of the Q* matrix restricted to training goals.
    When masked_factorization is enabled (default) and there are held-out
    (s, g) pairs, factorization uses only *observed* training entries,
    preventing information leakage from the seen-goal validation split.

Stage 2 — Regression:
    Train phi_net and psi_net to match the factorized embeddings.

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
from torch.utils.data import Dataset, DataLoader

from uvfa.training.base_trainer import BaseTrainer
from uvfa.data.supervised import SupervisedData
from uvfa.eval.metrics import evaluate_policy_quality
from uvfa.envs.lavaworld import LavaWorldEnv
from uvfa.models.uvfa_models import DotUVFA


class EmbeddingDataset(Dataset):
    """Dataset for regression stage: maps indices to target embeddings."""

    def __init__(self, indices: np.ndarray, targets: np.ndarray):
        self.indices = torch.tensor(indices, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.indices[idx], self.targets[idx]


class TwoStageTrainer(BaseTrainer):
    STAGES = ["factorization", "regression"]

    def __init__(
        self,
        model: DotUVFA,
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
        self.model: DotUVFA

        train_cfg = config.get("training", {})
        self.batch_size = train_cfg.get("batch_size", 256)
        self.rank = train_cfg.get("rank", 32)
        self.regression_steps = train_cfg.get("regression_steps", 3000)
        self.total_steps = self.regression_steps
        self.tau = config.get("eval", {}).get("tau", 0.01)

        self.current_stage = "factorization"
        self.phi_hat = None  # (n_s * n_a, rank)
        self.psi_hat = None  # (n_train_g, rank)
        self.masked_factorization = train_cfg.get("masked_factorization", True)

        self.loss_fn = torch.nn.MSELoss()

        self.history = {
            "steps": [],
            "policy_quality": [],
            "mse": [],
            "val_seen_mse": [],
            "unseen_policy_quality": [],
            "val_unseen_mse": [],
        }

    def _factorize(self) -> None:
        """Stage 1: Low-rank factorization of Q* matrix for training goals.

        When masked_factorization is True and there are held-out (s, g) pairs,
        only observed training entries are used (SGD-based factorization).
        Otherwise falls back to standard SVD on the full training-goal columns.
        """
        train_g = self.data.train_goal_indices
        if len(train_g) > 0:
            M = self.data.Q_matrix[:, train_g]  # (n_s * n_a, n_train_g)
        else:
            M = self.data.Q_matrix

        has_holdout = len(getattr(self.data, 'held_out_seen_sg_pairs', [])) > 0
        use_masked = self.masked_factorization and has_holdout

        if use_masked:
            mask = self._build_factorization_mask()
            phi_hat, psi_hat = self._masked_factorize_sgd(M, mask)
            recon_observed = float(np.mean((M[mask] - (phi_hat @ psi_hat.T)[mask]) ** 2))
            print(f"  Masked factorization done: rank={self.rank}, "
                  f"observed_recon_error={recon_observed:.6f}, "
                  f"masked_entries={int((~mask).sum())}")
        else:
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
            r = min(self.rank, len(S))
            sqrt_S = np.sqrt(S[:r])
            phi_hat = U[:, :r] * sqrt_S[np.newaxis, :]
            psi_hat = Vt[:r, :].T * sqrt_S[np.newaxis, :]

            if r < self.rank:
                phi_hat = np.pad(phi_hat, ((0, 0), (0, self.rank - r)))
                psi_hat = np.pad(psi_hat, ((0, 0), (0, self.rank - r)))

            recon = float(np.mean((M - phi_hat @ psi_hat.T) ** 2))
            print(f"  SVD factorization done: rank={min(self.rank, len(S))}, "
                  f"recon_error={recon:.6f}")

        self.phi_hat = phi_hat
        self.psi_hat = psi_hat

    def _build_factorization_mask(self) -> np.ndarray:
        """Build boolean mask over (n_s*n_a, n_train_g): True = observed entry.

        Held-out (s, g) pairs have ALL actions masked out.
        """
        n_s = self.env.n_states
        n_a = self.env.n_actions
        train_g = self.data.train_goal_indices

        # Map global g_idx -> column position in the training-goal submatrix
        g_to_col = {int(g): col for col, g in enumerate(train_g)}

        mask = np.ones((n_s * n_a, len(train_g)), dtype=bool)
        for s_idx, g_idx in self.data.held_out_seen_sg_pairs:
            col = g_to_col.get(int(g_idx))
            if col is not None:
                for a in range(n_a):
                    mask[s_idx * n_a + a, col] = False
        return mask

    def _masked_factorize_sgd(
        self, M: np.ndarray, mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Low-rank factorization using SGD over observed entries only.

        Minimizes:  (1/N_obs) * sum_{mask[i,j]=True} (M[i,j] - phi[i] @ psi[j])^2

        Returns:
            phi_hat: (n_rows, rank)
            psi_hat: (n_cols, rank)
        """
        train_cfg = self.config.get("training", {})
        n_steps = train_cfg.get("factorization_steps", 5000)
        lr = train_cfg.get("factorization_lr", 0.01)

        n_rows, n_cols = M.shape
        rank = self.rank

        M_t = torch.tensor(M, dtype=torch.float32)
        mask_t = torch.tensor(mask, dtype=torch.bool)

        # Deterministic initialization
        torch.manual_seed(self.config.get("seed", 42))
        phi = torch.randn(n_rows, rank) * 0.01
        psi = torch.randn(n_cols, rank) * 0.01
        phi.requires_grad_(True)
        psi.requires_grad_(True)

        optimizer = torch.optim.Adam([phi, psi], lr=lr)

        for step in range(n_steps):
            pred = phi @ psi.T
            loss = ((pred - M_t)[mask_t] ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return phi.detach().numpy(), psi.detach().numpy()

    def _build_regression_data(self):
        """Build datasets for stage 2 regression."""
        n_s = self.env.n_states
        n_a = self.env.n_actions

        # Phi targets: indexed by (s_idx * n_a + a)
        sa_indices = []
        s_indices_for_phi = []
        a_indices_for_phi = []
        for s_idx in range(n_s):
            for a in range(n_a):
                sa_indices.append(s_idx * n_a + a)
                s_indices_for_phi.append(s_idx)
                a_indices_for_phi.append(a)

        self.phi_s_indices = np.array(s_indices_for_phi)
        self.phi_a_indices = np.array(a_indices_for_phi)
        self.phi_targets = self.phi_hat[sa_indices]

        # Psi targets (only for training goals)
        train_g = self.data.train_goal_indices
        if len(train_g) > 0:
            self.psi_g_indices = train_g
        else:
            self.psi_g_indices = np.arange(len(self.data.goals))
        self.psi_targets = self.psi_hat

    def _regression_step(self, batch_phi, batch_psi) -> dict:
        """One regression step: train phi_net and psi_net to match SVD embeddings."""
        self.model.train()

        # Phi regression
        s_idx, a_idx, phi_target = batch_phi
        s_idx = s_idx.to(self.device)
        a_idx = a_idx.to(self.device)
        phi_target = phi_target.to(self.device)

        s_feat = self.model.state_enc(s_idx)
        a_feat = self.model.action_enc(a_idx)
        phi_pred = self.model.phi_net(s_feat, a_feat)
        loss_phi = self.loss_fn(phi_pred, phi_target)

        # Psi regression
        g_idx, psi_target = batch_psi
        g_idx = g_idx.to(self.device)
        psi_target = psi_target.to(self.device)

        g_feat = self.model.goal_enc(g_idx)
        psi_pred = self.model.psi_net(g_feat)
        loss_psi = self.loss_fn(psi_pred, psi_target)

        loss = loss_phi + loss_psi
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.global_step += 1

        return {"train_mse": loss.item(), "phi_mse": loss_phi.item(), "psi_mse": loss_psi.item()}

    def train_step(self, batch) -> dict:
        """Regression step using original Q* targets."""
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
        # Stage 1: Factorization
        if self.current_stage == "factorization":
            self._factorize()
            self._build_regression_data()
            self.current_stage = "regression"
            self.save_checkpoint()

        # Stage 2: Regression
        if self.current_stage == "regression":
            self._build_regression_data()

            # Build phi dataset with (s_idx, a_idx) -> phi_target
            phi_dataset = PhiRegressionDataset(
                self.phi_s_indices, self.phi_a_indices, self.phi_targets
            )
            psi_dataset = EmbeddingDataset(self.psi_g_indices, self.psi_targets)

            phi_loader = DataLoader(phi_dataset, batch_size=self.batch_size, shuffle=True)
            psi_loader = DataLoader(psi_dataset, batch_size=min(self.batch_size, len(psi_dataset)), shuffle=True)

            phi_iter = iter(phi_loader)
            psi_iter = iter(psi_loader)

            target_step = self.regression_steps
            while self.global_step < target_step:
                try:
                    phi_batch = next(phi_iter)
                except StopIteration:
                    phi_iter = iter(phi_loader)
                    phi_batch = next(phi_iter)
                try:
                    psi_batch = next(psi_iter)
                except StopIteration:
                    psi_iter = iter(psi_loader)
                    psi_batch = next(psi_iter)

                step_metrics = self._regression_step(phi_batch, psi_batch)

                if self.global_step % self.every_eval == 0:
                    eval_metrics = self.evaluate()
                    metrics = {"global_step": self.global_step, "stage": "regression",
                               **step_metrics, **eval_metrics}
                    self.log_metrics(metrics)
                    self.maybe_save_checkpoint(eval_metrics)
                    self.history["steps"].append(self.global_step)
                    self.history["policy_quality"].append(eval_metrics["policy_quality"])
                    self.history["mse"].append(eval_metrics["train_mse"])
                    self.history["val_seen_mse"].append(eval_metrics["val_seen_mse"])
                    self.history["unseen_policy_quality"].append(eval_metrics["unseen_policy_quality"])
                    self.history["val_unseen_mse"].append(eval_metrics["val_unseen_mse"])

        self.save_checkpoint()
        return self.history

    def get_extra_checkpoint_state(self) -> dict:
        state = {
            "stage": self.current_stage,
            "history": self.history,
            "train_samples": self.data.train_samples,
            "val_seen_goal_samples": self.data.val_seen_goal_samples,
            "val_unseen_goal_samples": self.data.val_unseen_goal_samples,
            "train_goal_indices": self.data.train_goal_indices.tolist(),
            "val_goal_indices": self.data.val_goal_indices.tolist(),
            "held_out_seen_sg_pairs": getattr(self.data, 'held_out_seen_sg_pairs', []),
            "masked_factorization": self.masked_factorization,
        }
        if self.phi_hat is not None:
            state["factorization"] = {
                "phi_hat": self.phi_hat,
                "psi_hat": self.psi_hat,
                "rank": self.rank,
            }
        return state

    def load_extra_checkpoint_state(self, state: dict) -> None:
        if "stage" in state:
            self.current_stage = state["stage"]
        if "history" in state:
            self.history = state["history"]
        if "train_samples" in state:
            self.data.train_samples = state["train_samples"]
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
        if "masked_factorization" in state:
            self.masked_factorization = state["masked_factorization"]
        if "factorization" in state:
            fac = state["factorization"]
            self.phi_hat = fac["phi_hat"]
            self.psi_hat = fac["psi_hat"]
            self.rank = fac["rank"]


class PhiRegressionDataset(Dataset):
    def __init__(self, s_indices: np.ndarray, a_indices: np.ndarray, targets: np.ndarray):
        self.s_indices = torch.tensor(s_indices, dtype=torch.long)
        self.a_indices = torch.tensor(a_indices, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.s_indices)

    def __getitem__(self, idx):
        return self.s_indices[idx], self.a_indices[idx], self.targets[idx]
