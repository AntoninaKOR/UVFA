"""Train direct bootstrap RL UVFA across seeds."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from uvfa.utils.configs import load_config
from uvfa.utils.seeding import seed_everything
from uvfa.utils.device import get_device
from uvfa.utils.io import ensure_dir, save_yaml
from uvfa.envs.lavaworld import make_env
from uvfa.models.uvfa_models import build_model
from uvfa.training.train_direct_bootstrap import DirectBootstrapTrainer


def run_single_seed(config: dict, seed: int, output_base: Path, resume_path: str | None = None):
    seed_everything(seed)
    cfg = dict(config)
    cfg["seed"] = seed

    env = make_env(cfg.get("env", {}))
    device = get_device(cfg.get("device", "cpu"))

    method = "direct_bootstrap"
    method_dir = output_base / f"seed_{seed}" / method
    ensure_dir(method_dir)

    model_cfg = cfg.get("model", {})
    rl_cfg = cfg.get("rl", {})
    train_cfg = cfg.get("training", {})

    model = build_model("distance", env.n_states, env.n_actions, env.n_states, model_cfg)
    model = model.to(device)
    lr = rl_cfg.get("lr", train_cfg.get("lr", 1e-3))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    method_cfg = dict(cfg)
    method_cfg["checkpoint"] = cfg.get("checkpoint", {})

    trainer = DirectBootstrapTrainer(
        model=model, optimizer=optimizer, config=method_cfg,
        output_dir=method_dir, device=device, env=env,
    )

    if resume_path is not None:
        ckpt = Path(resume_path) / method / "checkpoints" / "last.pt"
        if ckpt.exists():
            print(f"  Resuming from {ckpt}")
            trainer.load_checkpoint(ckpt)

    return trainer.train()


def main():
    parser = argparse.ArgumentParser(description="Train direct bootstrap RL UVFA")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to output dir for resume")
    args = parser.parse_args()

    config = load_config(args.config)

    for key in ["env", "rl", "eval"]:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")

    output_base = Path(config.get("output_dir", "outputs/fig3"))
    ensure_dir(output_base)

    seeds = config.get("seeds", list(range(10)))

    for seed in seeds:
        print(f"\n=== Seed {seed}, Method: direct_bootstrap ===")
        resume_path = None
        if args.resume:
            resume_path = Path(args.resume) / f"seed_{seed}"
        run_single_seed(config, seed, output_base, resume_path=str(resume_path) if resume_path else None)

    print(f"\nDone. Results in {output_base}")


if __name__ == "__main__":
    main()
