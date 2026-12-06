# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/dqn/#dqn_ataripy
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import ale_py
gym.register_envs(ale_py)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
import wandb

from cleanrl_utils.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from cleanrl_utils.buffers import ReplayBuffer

INFLATION_TERM = 1e5
ADJUST_PER_YEAR = 12
GRAD_NORM_ESTIMATION_PER_YEAR = 12
ADJUST_ALPHA = 0.2
ADJUST_BETA = 0.2
ADJUST_TAU = 0.83
EMA_BETA = 0.83

inflation_rate = 0.02
target_inflation_rate = 0.02
per_step_inflation_rate = (1 + inflation_rate) ** (1 / INFLATION_TERM)

ADJUST_TERM = INFLATION_TERM // ADJUST_PER_YEAR
GRAD_NORM_ESTIMATION_TERM = INFLATION_TERM // GRAD_NORM_ESTIMATION_PER_YEAR

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = None
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = 'ALE/Breakout-v5'
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 1e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 1.0
    """the target network update rate"""
    target_network_frequency: int = 1000
    """the timesteps it takes to update the target network"""
    batch_size: int = 32
    """the batch size of sample from the reply memory"""
    start_e: float = 1
    """the starting epsilon for exploration"""
    end_e: float = 0.01
    """the ending epsilon for exploration"""
    exploration_fraction: float = 0.10
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 80000
    """timestep to start learning"""
    train_frequency: int = 4
    """the frequency of training"""
    
    no_log: bool = False


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array", frameskip=1, repeat_action_probability=0.0)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id, frameskip=1, repeat_action_probability=0.0)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayscaleObservation(env)
        env = gym.wrappers.FrameStackObservation(env, 4)

        env.action_space.seed(seed)

        print(env.observation_space)
        print(env.action_space)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, env.single_action_space.n),
        )

    def forward(self, x):
        return self.network(x / 255.0)


def compute_grad_norm(models):
    total_norm = 0.0
    for model in models:
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def update_moving_average(prev_ema: float, current_value: float, beta: float = EMA_BETA) -> float:
    return beta * prev_ema + (1 - beta) * current_value


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs are not supported at the moment"
    run_name = f"{args.env_id} {args.exp_name} {args.seed}"
    if not args.no_log:
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda:0")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    q_network = QNetwork(envs).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    target_network = QNetwork(envs).to(device)
    target_network.load_state_dict(q_network.state_dict())

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        optimize_memory_usage=True,
        handle_timeout_termination=False,
    )
    start_time = time.time()
    
    autoreset = np.zeros(envs.num_envs)

    inflation_level = 1.0

    # Moving gradient norm
    moving_grad_norm_q = 0.0
    normalized_grad_norm_q_prev = None

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # Reward inflation
        per_step_inflation_rate = (1 + inflation_rate) ** (1 / INFLATION_TERM)
        rewards *= inflation_level
        inflation_level *= per_step_inflation_rate

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "_episode" in infos and infos["_episode"].any():
            finished_envs = np.where(infos["_episode"])[0]
            for idx in finished_envs:
                if idx == 0:
                    episodic_return = float(infos["episode"]["r"][idx])
                    nominal_return = episodic_return * inflation_level
                    episodic_length = int(infos["episode"]["l"][idx])
                    print(f"global_step={global_step}, episodic_return={episodic_return}")
                    if not args.no_log:
                        wandb.log({
                                "charts/nominal_return": nominal_return,
                                "charts/episodic_return": episodic_return,
                                "charts/episodic_length": episodic_length,
                                "charts/inflation_level": inflation_level,
                            }, step=global_step)

        for j in range(envs.num_envs):
            if not autoreset[j]:
                rb.add(obs[j], next_obs[j], actions[j], rewards[j], terminations[j])

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs
        autoreset = np.logical_or(terminations, truncations)

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                with torch.no_grad():
                    target_max, _ = target_network(data.next_observations).max(dim=1)
                    td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
                old_val = q_network(data.observations).gather(1, data.actions).squeeze()
                loss = F.mse_loss(td_target, old_val)

                if global_step % 1000 == 0:
                    wandb.log({
                        "losses/td_loss": loss,
                        "losses/q_values": old_val.mean().item(),
                        "charts/SPS": int(global_step / (time.time() - start_time)),
                    }, step=global_step)

                # optimize the model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # update target network
            if global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data + (1.0 - args.tau) * target_network_param.data
                    )

        if global_step % ADJUST_TERM == 0 or global_step % GRAD_NORM_ESTIMATION_TERM == 0:
            gradnorm_batch_size = 1024
            data = rb.sample(gradnorm_batch_size)
            with torch.no_grad():
                target_max, _ = target_network(data.next_observations).max(dim=1)
                td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
            old_val = q_network(data.observations).gather(1, data.actions).squeeze()
            loss = F.mse_loss(td_target, old_val)
            optimizer.zero_grad()
            loss.backward()

            grad_norm_q = compute_grad_norm([q_network])
            if global_step % GRAD_NORM_ESTIMATION_TERM == 0:
                if moving_grad_norm_q == 0:
                    moving_grad_norm_q = grad_norm_q
                else:
                    moving_grad_norm_q = update_moving_average(moving_grad_norm_q, grad_norm_q)
                if not args.no_log:
                    wandb.log({
                        "Gradient/Q_moving_grad_norm": moving_grad_norm_q,
                    }, step=global_step)

            if global_step % ADJUST_TERM == 0 and not moving_grad_norm_q == 0:
                normalized_grad_norm_q = grad_norm_q / (moving_grad_norm_q + 1e-6)
                if normalized_grad_norm_q_prev is not None:
                    future_inflation_rate = target_inflation_rate - ADJUST_ALPHA * (normalized_grad_norm_q - 1) - ADJUST_BETA * (normalized_grad_norm_q - normalized_grad_norm_q_prev)
                    print('Future:', future_inflation_rate)
                    print('g_t - 1:', normalized_grad_norm_q - 1)
                    print('g_t - g_(t-1):', normalized_grad_norm_q - normalized_grad_norm_q_prev)
                else:
                    future_inflation_rate = target_inflation_rate - ADJUST_ALPHA * (normalized_grad_norm_q - 1)
                inflation_rate = ADJUST_TAU * inflation_rate + (1 - ADJUST_TAU) * future_inflation_rate
                print('final inflation rate:', inflation_rate)

                if not args.no_log:
                    wandb.log({
                        "Gradient/Q_normalized_grad_norm": normalized_grad_norm_q,
                    }, step=global_step)

            normalized_grad_norm_q_prev = normalized_grad_norm_q

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(q_network.state_dict(), model_path)
        print(f"model saved to {model_path}")
        from cleanrl_utils.evals.dqn_eval import evaluate

        episodic_returns = evaluate(
            model_path,
            make_env,
            args.env_id,
            eval_episodes=10,
            run_name=f"{run_name}-eval",
            Model=QNetwork,
            device=device,
            epsilon=args.end_e,
        )
        for idx, episodic_return in enumerate(episodic_returns):
            if idx == 0:
                wandb.log({
                    "eval/episodic_return": episodic_return,
                }, step=global_step)

        if args.upload_model:
            from cleanrl_utils.huggingface import push_to_hub

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
            push_to_hub(args, episodic_returns, repo_id, "DQN", f"runs/{run_name}", f"videos/{run_name}-eval")

    envs.close()
    wandb.finish()