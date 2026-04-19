"""Checkpointing utilities for save/resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from uvfa.utils.seeding import get_rng_state, set_rng_state
from uvfa.utils.io import save_checkpoint as _save_ckpt, load_checkpoint as _load_ckpt


def build_checkpoint_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    step: int,
    epoch: int,
    config: dict,
    best_metric: float | None,
    extra_state: dict | None = None,
) -> dict:
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "step": step,
        "epoch": epoch,
        "config": config,
        "best_metric": best_metric,
        "extra_state": extra_state or {},
    }
    state.update(get_rng_state())
    return state


def save(state: dict, path: str | Path, is_best: bool = False) -> None:
    p = Path(path)
    _save_ckpt(state, p)
    if is_best:
        best_path = p.parent / "best.pt"
        _save_ckpt(state, best_path)


def load(path: str | Path, map_location: str = "cpu") -> dict:
    return _load_ckpt(path, map_location=map_location)


def restore_training_state(
    ckpt: dict,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    device: torch.device | None = None,
) -> dict:
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    # Move optimizer state to device
    if device is not None:
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    # Restore RNG
    rng_keys = ["rng_state_python", "rng_state_numpy", "rng_state_torch"]
    rng_state = {k: ckpt[k] for k in rng_keys if k in ckpt}
    if "rng_state_torch_cuda" in ckpt:
        rng_state["rng_state_torch_cuda"] = ckpt["rng_state_torch_cuda"]
    if rng_state:
        set_rng_state(rng_state)
    return ckpt.get("extra_state", {})
