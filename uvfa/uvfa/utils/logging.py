"""Unified metrics logging: terminal, JSON, CSV, and Comet ML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MetricsLogger:
    """Logs metrics to terminal, JSON file, CSV, and optionally Comet ML."""

    def __init__(
        self,
        output_dir: str | Path,
        config: dict | None = None,
        prefix: str = "",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self._config = config or {}

        log_cfg = self._config.get("logging", {})

        # Terminal
        self.terminal_enabled = log_cfg.get("terminal", True)

        # JSON
        self.json_enabled = log_cfg.get("json", True)
        self._json_path = self.output_dir / "metrics.json"
        self._json_records: list[dict] = []
        if self.json_enabled and self._json_path.exists():
            try:
                with open(self._json_path) as f:
                    self._json_records = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._json_records = []

        # Comet ML
        self.comet_enabled = log_cfg.get("comet", {}).get("enabled", False)
        self._experiment = None
        if self.comet_enabled:
            self._init_comet(log_cfg.get("comet", {}))

    def _init_comet(self, comet_cfg: dict) -> None:
        try:
            from comet_ml import Experiment
            self._experiment = Experiment(
                api_key=comet_cfg.get("api_key"),
                project_name=comet_cfg.get("project_name", "uvfa"),
                workspace=comet_cfg.get("workspace"),
                auto_metric_logging=False,
                auto_param_logging=False,
            )
            if comet_cfg.get("experiment_name"):
                self._experiment.set_name(comet_cfg["experiment_name"])
            elif self.prefix:
                self._experiment.set_name(self.prefix)
            if self._config:
                self._experiment.log_parameters(_flatten_dict(self._config))
        except ImportError:
            print("WARNING: comet_ml not installed. Disabling Comet logging.")
            self.comet_enabled = False
        except Exception as e:
            print(f"WARNING: Comet ML init failed: {e}. Disabling Comet logging.")
            self.comet_enabled = False

    def log(self, metrics: dict, step: int | None = None) -> None:
        """Log a dict of metrics to all enabled backends."""
        if step is None:
            step = metrics.get("global_step", metrics.get("step"))

        # Terminal
        if self.terminal_enabled:
            self._log_terminal(metrics, step)

        # JSON
        if self.json_enabled:
            record = dict(metrics)
            if step is not None:
                record["step"] = step
            self._json_records.append(record)
            self._write_json()

        # Comet
        if self.comet_enabled and self._experiment is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._experiment.log_metric(k, v, step=step)

    def _log_terminal(self, metrics: dict, step: int | None) -> None:
        parts = []
        if self.prefix:
            parts.append(f"[{self.prefix}]")
        if step is not None:
            parts.append(f"step={step}")
        for k, v in metrics.items():
            if k in ("global_step", "step"):
                continue
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            elif isinstance(v, (int, bool)):
                parts.append(f"{k}={v}")
        print("  " + "  ".join(parts))

    def _write_json(self) -> None:
        with open(self._json_path, "w") as f:
            json.dump(self._json_records, f, indent=2, default=str)

    def log_summary(self, summary: dict) -> None:
        """Log final summary metrics (e.g. best scores)."""
        if self.json_enabled:
            summary_path = self.output_dir / "summary.json"
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2, default=str)
        if self.comet_enabled and self._experiment is not None:
            for k, v in summary.items():
                if isinstance(v, (int, float)):
                    self._experiment.log_metric(f"summary/{k}", v)

    def end(self) -> None:
        """Finalize logging."""
        if self._experiment is not None:
            self._experiment.end()

    @property
    def experiment(self):
        """Access the raw Comet experiment object."""
        return self._experiment


def _flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Flatten nested dict for Comet parameter logging."""
    items = {}
    for k, v in d.items():
        key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, key, sep))
        elif isinstance(v, (list, tuple)):
            items[key] = str(v)
        else:
            items[key] = v
    return items
