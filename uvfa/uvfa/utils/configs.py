"""Config loading and merging utilities."""

from copy import deepcopy
from pathlib import Path
from typing import Any

from uvfa.utils.io import load_yaml


def deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_config(path: str | Path, defaults_path: str | Path | None = None) -> dict:
    cfg = load_yaml(path)
    if defaults_path is not None:
        defaults = load_yaml(defaults_path)
        cfg = deep_merge(defaults, cfg)
    return cfg
