# Reward Inflation

**NeurIPS 2026 accepted**

This repository contains standalone reinforcement-learning experiments. Each script implements one method; shared helpers are under `cleanrl_utils/` in each Python-version folder.

## Project layout

- `py311/` — SAC experiments and Python 3.11 dependencies.
- `py312/` — Atari DQN experiments and Python 3.12 dependencies.

The two folders use separate environments and requirement files. Install only the dependencies for the folder you plan to run.

## Setup

For example, create a Python 3.12 environment and install its dependencies from the repository root:

```bash
conda create -n reward-inflation-py312 python=3.12
conda activate reward-inflation-py312
python -m pip install -r py312/requirements.txt
```

For SAC, use Python 3.11 and `py311/requirements.txt` instead. **The current Python 3.11 pins conflict:** NumPy is pinned to 1.23.5, while OpenCV 4.12 requires NumPy 2 or newer. Reconcile these versions before a fresh install.

Several scripts hardcode `cuda:0`; run them on a CUDA-enabled machine. The `--no-cuda` option may not enable CPU execution in those scripts.

## Run an experiment

Run commands from the matching folder. Use `--help` to inspect options; running the script without it starts training and may run for a long time:

```bash
cd py312
python dqn_atari_reward_inflation.py --help
```

For SAC, use `cd py311` and select a script such as `sac_reward_inflation.py`. Add the options you want when launching it. Hyperparameters and default run lengths are defined in each script.

## Weights & Biases

W&B logging is enabled by default. Set `--wandb-project-name` and `--wandb-entity` for your account, or pass `--no-log` to disable logging.

## Validation

There is no automated test suite. Running a script with `--help` checks that its imports and command-line options load; a real training run also requires the appropriate environment support, dependencies, and CUDA hardware.
