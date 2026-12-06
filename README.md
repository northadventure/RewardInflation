# RewardInflation
NeurIPS 2026 accepted

Virtual environments for ALE and MuJoCo are separated (Anaconda is recommended).
Each directory corresponds to a different Python version, and the included requirements.txt files also differ accordingly.

Except for the shared dependency on cleanrl_utils, all codes are implemented as independent single-file scripts.
Each filename corresponds to the method name used in the paper.

All experiments can be executed simply via:

python FILENAME.py

for example:

python dqn_atari_reward_inflation.py

Hyperparameters are directly specified within each script for easy modification and reproduction.

Logging is performed using Weights & Biases (wandb) by default.
Therefore, the wandb entity and project name should be specified in the script arguments.
