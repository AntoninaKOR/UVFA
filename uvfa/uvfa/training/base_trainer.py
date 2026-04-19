"""Base trainer with checkpoint/resume support."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch

from uvfa.training import checkpointing
from uvfa.utils.io import ensure_dir, save_yaml
from uvfa.utils.logging import MetricsLogger


class BaseTrainer(ABC):
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config: dict,
        output_dir: str | Path,
        device: torch.device,
        scheduler: Any | None = None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device

        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = None

        # Checkpoint config
        ckpt_cfg = config.get("checkpoint", {})
        self.ckpt_enabled = ckpt_cfg.get("enabled", True)
        self.save_last = ckpt_cfg.get("save_last", True)
        self.save_best = ckpt_cfg.get("save_best", True)
        self.monitor_metric = ckpt_cfg.get("monitor", "policy_quality")
        self.monitor_mode = ckpt_cfg.get("mode", "max")

        # Frequency config — each lives in its own section
        self.every_eval = config.get("eval", {}).get("every", 500)
        self.every_checkpoint = ckpt_cfg.get("every", 1000)
        self.every_log = config.get("logging", {}).get("every", self.every_eval)

        # Dirs
        self.ckpt_dir = ensure_dir(self.output_dir / "checkpoints")

        # Save config copy
        save_yaml(config, self.output_dir / "config.yaml")

        # Metrics logger (terminal + JSON + CSV + optional Comet)
        self.logger = MetricsLogger(
            output_dir=self.output_dir,
            config=config,
            prefix=config.get("_run_prefix", ""),
        )

    def log_metrics(self, metrics: dict) -> None:
        step = metrics.get("global_step", metrics.get("step", self.global_step))
        self.logger.log(metrics, step=step)

    def _is_better(self, new_val: float) -> bool:
        if self.best_metric is None:
            return True
        if self.monitor_mode == "max":
            return new_val > self.best_metric
        return new_val < self.best_metric

    def save_checkpoint(self, path: str | Path | None = None, is_best: bool = False) -> None:
        if not self.ckpt_enabled:
            return
        extra = self.get_extra_checkpoint_state()
        state = checkpointing.build_checkpoint_state(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.global_step,
            epoch=self.current_epoch,
            config=self.config,
            best_metric=self.best_metric,
            extra_state=extra,
        )
        if path is None:
            path = self.ckpt_dir / "last.pt"
        checkpointing.save(state, path, is_best=is_best)

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = checkpointing.load(path, map_location=str(self.device))
        extra = checkpointing.restore_training_state(
            ckpt, self.model, self.optimizer, self.scheduler, self.device
        )
        self.global_step = ckpt["step"]
        self.current_epoch = ckpt.get("epoch", 0)
        self.best_metric = ckpt.get("best_metric", None)
        self.load_extra_checkpoint_state(extra)

    def maybe_save_checkpoint(self, metrics: dict | None = None) -> None:
        if not self.ckpt_enabled:
            return
        is_best = False
        if metrics is not None and self.monitor_metric in metrics:
            val = metrics[self.monitor_metric]
            if self._is_better(val):
                self.best_metric = val
                is_best = True

        if self.save_last:
            self.save_checkpoint()
        if is_best and self.save_best:
            self.save_checkpoint(is_best=True)
        if self.global_step > 0 and self.global_step % self.every_checkpoint == 0:
            step_path = self.ckpt_dir / f"step_{self.global_step:06d}.pt"
            self.save_checkpoint(step_path)

    def get_extra_checkpoint_state(self) -> dict:
        return {}

    def load_extra_checkpoint_state(self, state: dict) -> None:
        pass

    @abstractmethod
    def train_step(self, *args, **kwargs) -> dict:
        ...

    @abstractmethod
    def evaluate(self) -> dict:
        ...

    @abstractmethod
    def train(self) -> None:
        ...
