# UVFA — Universal Value Function Approximators

A PyTorch implementation of goal-conditioned value function approximation, inspired by [Schaul et al., 2015](https://proceedings.mlr.press/v37/schaul15.html). The current implementation operates in a **discrete/tabular regime**: states and goals are represented as one-hot indices, actions are discrete, and optimal Q-values are computed exactly via value iteration. This is a simplified setting compared to the paper's continuous observation spaces.

## What is implemented

- **LavaWorld environment** — a two-room gridworld with walls, lava cells, and door transitions between rooms.
- **Exact value iteration and policy evaluation** — computes Q\*(s, a | g) and V\_π(s | g) for any goal, used both for building supervised targets and for evaluation.
- **Supervised end-to-end UVFA** — train a model directly on (s, a, g) → Q\* samples with two architecture variants:
  - **Concat**: concatenates one-hot state, action, goal and passes through an MLP.
  - **Dot**: separate φ(s, a) and ψ(g) networks; Q = φ · ψ.
- **Two-stage supervised UVFA** — for the dot-product architecture:
  - **Stage 1**: low-rank SVD factorization of the Q\* matrix (with optional masked factorization to prevent leaking held-out (s, g) pairs).
  - **Stage 2**: regression — train φ\_net and ψ\_net to match the factorized embeddings.
- **Direct bootstrapping RL trainer** — trains a DistanceUVFA model (Q = γ^‖φ − ψ‖²) via epsilon-greedy exploration, experience replay, and target networks.
- **Policy quality evaluation** — paper-style normalized metric: derive a softmax policy from Q\_hat, evaluate its expected return via policy evaluation, and normalize to [0, 1] where 1 = optimal, 0 = random.
- **Train/validation splits** — supports both goal interpolation and extrapolation experiments.
- Hyperparameters (`hidden_dims`, `batch_size`, `tau`, `lr`) follow the paper appendix; environment scale is adapted for single-GPU runs.

## What is NOT fully reproduced from the paper

- **No pixel/observation-based encoding.** The paper uses grid observations as input. This implementation uses one-hot state and goal indices, which makes the function approximation problem easier and removes the need for convolutional encoders.
- **Deterministic environment only.** The environment has no action stochasticity. The paper experiments include stochastic dynamics.

## Repository structure

```
uvfa/
├── configs/             # YAML configuration files
│   └── fig3.yaml        # Figure 3 experiment config
├── tests/              
├── uvfa/
│   ├── data/            # Dataset construction and replay buffer
│   │   ├── supervised.py    # Q* dataset 
│   │   └── replay.py        # Circular replay buffer for RL
│   ├── envs/
│   │   └── lavaworld.py     # Two-room gridworld environment
│   ├── eval/
│   │   ├── metrics.py       # Policy quality and MSE metrics
│   │   └── plotting.py      # Learning curve figures
│   ├── models/
│   │   ├── encoders.py      # One-hot state/action/goal encoders
│   │   ├── heads.py         # Concat, dot, distance output heads
│   │   └── uvfa_models.py   # ConcatUVFA, DotUVFA, DistanceUVFA
│   ├── planners/
│   │   ├── value_iteration.py    
│   │   └── policy_evaluation.py   
│   ├── scripts/
│   │   ├── run_e2e.py         # Train end-to-end (dot or concat)
│   │   ├── run_2stage.py      # Train two-stage (dot)
│   │   ├── run_bootstrap.py   # Train direct bootstrap (RL)
│   │   └── plot_fig3.py       # Plot from saved metrics
│   ├── training/
│   │   ├── base_trainer.py              # Abstract trainer with checkpointing
│   │   ├── checkpointing.py             # Save/load checkpoint utilities
│   │   ├── train_supervised_e2e.py      # End-to-end supervised trainer
│   │   ├── train_supervised_2stage.py   # Two-stage supervised trainer
│   │   └── train_direct_bootstrap.py    # RL bootstrapping trainer
│   └── utils/
│       ├── configs.py    # YAML loading and deep merge
│       ├── device.py     # Auto device selection (CUDA/MPS/CPU)
│       ├── io.py         # File I/O, CSV logging
│       ├── logging.py    # Terminal + JSON + Comet ML logging
│       └── seeding.py    # Deterministic seeding and RNG state
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.10+.

```bash
conda create -n uvfa python=3.10
conda activate uvfa
pip install -r requirements.txt
```

Dependencies: `torch>=2.0`, `numpy`, `scipy`, `matplotlib`, `pyyaml`, `pytest`, `comet-ml`.

## Main concepts

**State, action, goal.** Each state is a walkable cell (room\_id, x, y) in LavaWorld, represented internally by a flat index. Actions are the four cardinal directions. Goals are states that the agent should reach.

**Goal-conditioned reward and discount:**

$$r_g(s, a, s') = \begin{cases} 1 & \text{if } s' = g \\ 0 & \text{otherwise} \end{cases}$$

$$\gamma_g(s) = \begin{cases} 0 & \text{if } s = g \\ \gamma & \text{otherwise} \end{cases}$$

This defines a goal-conditioned MDP where the agent receives reward 1 upon reaching the goal and the episode effectively terminates (discount drops to 0).

**MSE metrics vs. policy quality metrics.** The codebase reports two kinds of evaluation metrics:

- **Sample-level MSE** (`train_mse`, `val_seen_mse`, `val_unseen_mse`): mean squared error between predicted Q\_hat and true Q\* over specific (s, a, g) samples from the train/validation splits.
- **Policy quality** (`policy_quality`, `unseen_policy_quality`): derive a softmax policy from Q\_hat for each goal, compute the expected return over all valid start states via exact policy evaluation, and normalize so that optimal = 1, random = 0. This measures whether the learned Q-values induce a good policy, not just whether they match Q\* pointwise.

## Available training modes

### Supervised end-to-end

Trains a UVFA model (concat or dot architecture) directly on (s\_idx, a\_idx, g\_idx) → Q\*(s, a, g) samples via MSE loss. Requires exact Q\* computation as a preprocessing step.

- **Model families**: `ConcatUVFA`, `DotUVFA`
- **Data**: supervised Q\* samples with (s, g) holdout protocol
- **Output metrics**: `train_mse`, `val_seen_mse`, `val_unseen_mse`, `policy_quality`, `unseen_policy_quality`

### Supervised two-stage

For the `DotUVFA` architecture only. Decomposes training into:

1. **Factorization**: compute a rank-k SVD of the Q\* matrix, producing target embeddings φ\_hat and ψ\_hat.
2. **Regression**: train φ\_net and ψ\_net to match these target embeddings via MSE loss.

The factorization gives the networks a structured initialization target, which can improve generalization to unseen goals compared to end-to-end training.

- **Model family**: `DotUVFA`
- **Data**: supervised Q\* matrix + factorized embedding targets
- **Output metrics**: same as end-to-end

### Direct bootstrapping (RL)

Trains a `DistanceUVFA` model via RL, without access to Q\*. The agent explores the environment with epsilon-greedy, stores transitions in a replay buffer, and updates Q-values via bootstrapping.

- **Model family**: `DistanceUVFA`
- **Data**: online transitions collected by the agent
- **Output metrics**: `policy_quality` (evaluated using exact planning as the reference)

## Running experiments

All commands should be run from the `uvfa/` directory.

### Train individual methods

```bash
# Supervised end-to-end (dot)
python -m uvfa.scripts.run_e2e --config configs/fig3.yaml --method e2e_dot

# Supervised end-to-end (concat)
python -m uvfa.scripts.run_e2e --config configs/fig3.yaml --method e2e_concat

# Two-stage supervised (dot)
python -m uvfa.scripts.run_2stage --config configs/fig3.yaml

# Direct bootstrapping (RL)
python -m uvfa.scripts.run_bootstrap --config configs/fig3.yaml
```

### Plot from saved metrics

After training, generate the aggregated learning curves figure:

```bash
python -m uvfa.scripts.plot_fig3 --output-dir outputs/fig3
```

This reads `metrics.json` files from each `seed_*/method/` subdirectory and produces `outputs/fig3/aggregate/figure3.png`.

## Checkpointing and resume

Checkpoints are saved to `<output_dir>/seed_<N>/<method>/checkpoints/`.

| File | Description |
|---|---|
| `last.pt` | Most recent checkpoint (saved every eval) |
| `best.pt` | Best checkpoint by monitored metric (default: `policy_quality`) |
| `step_NNNNNN.pt` | Periodic checkpoints at configured intervals |

Each checkpoint contains model weights, optimizer state, RNG state (Python, NumPy, PyTorch), and trainer-specific state (data splits, training stage, replay buffer, metrics history).

To resume training:

```bash
python -m uvfa.scripts.run_e2e --config configs/fig3.yaml --method e2e_dot --resume outputs/fig3
```

The `--resume` flag points to the top-level output directory. Each seed/method pair will resume from its `last.pt` if it exists.

## Outputs

Each training run writes to `<output_dir>/seed_<N>/<method>/`:

```
config.yaml        # Copy of the config used for this run
metrics.json       # Per-step metrics (JSON records)
checkpoints/       # Saved model checkpoints
  last.pt
  best.pt
plots/             # (reserved for per-run plots)
```

The `plot_fig3.py` script writes aggregated figures to `<output_dir>/aggregate/`.


## Notes
- `seen` denotes goals encountered during training; `unseen` denotes held-out evaluation goals.
- Experiments run for 10k steps (single seed `0`) rather than $10^7$ steps due to single-GPU compute constraints.

