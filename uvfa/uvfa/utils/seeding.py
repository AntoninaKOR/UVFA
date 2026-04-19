"""Deterministic seeding utilities."""

import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state() -> dict:
    state = {
        "rng_state_python": random.getstate(),
        "rng_state_numpy": np.random.get_state(),
        "rng_state_torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["rng_state_torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["rng_state_python"])
    np.random.set_state(state["rng_state_numpy"])
    torch.random.set_rng_state(state["rng_state_torch"])
    if torch.cuda.is_available() and "rng_state_torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["rng_state_torch_cuda"])
