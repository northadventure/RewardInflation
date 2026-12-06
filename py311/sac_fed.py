# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import os
import sys
import random
import time
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer

import wandb
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg')

INFLATION_TERM = 1e5
ADJUST_PER_YEAR = 8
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

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the environment id of the task"""
    total_timesteps: int = 3000000
    """total timesteps of the experiments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 1e5
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""
    
    eval_term: int = 10000
    no_log: bool = False
    device: int = None
    num_evals: int = 100
    base_path = 'data/models/fed'
    
    save_term: int = field(init=False)
    middle_path: str = field(init=False)
    final_path: str = field(init=False)
    def __post_init__(self):
        self.save_term = self.total_timesteps // 100
        self.middle_path = self.env_id
        self.final_path = f'seed{self.seed}'


def save_checkpoint(actor, qf1, qf2, qf1_target, qf2_target, actor_optimizer, q_optimizer, step, save_dir="checkpoints"):
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"checkpoint_{step}.pt")
    if os.path.exists(save_path):
        print(f"[ERROR] Checkpoint at step {step} already exists. Program will now exit.")
        sys.exit(1)
    checkpoint = {
        "step": step,
        "actor": actor.state_dict(),
        "qf1": qf1.state_dict(),
        "qf2": qf2.state_dict(),
        "qf1_target": qf1_target.state_dict(),
        "qf2_target": qf2_target.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "q_optimizer": q_optimizer.state_dict(),
    }
    torch.save(checkpoint, os.path.join(save_dir, f"checkpoint_{step}.pt"))


def load_checkpoint(path, actor, qf1, qf2, qf1_target, qf2_target, actor_optimizer, q_optimizer, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    actor.load_state_dict(checkpoint["actor"])
    qf1.load_state_dict(checkpoint["qf1"])
    qf2.load_state_dict(checkpoint["qf2"])
    qf1_target.load_state_dict(checkpoint["qf1_target"])
    qf2_target.load_state_dict(checkpoint["qf2_target"])
    actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
    q_optimizer.load_state_dict(checkpoint["q_optimizer"])
    return checkpoint["step"]


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
class SoftQNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod() + np.prod(env.single_action_space.shape), 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(256, np.prod(env.single_action_space.shape))
        # action rescaling
        self.register_buffer(
            "action_scale", torch.tensor((env.action_space.high - env.action_space.low) / 2.0, dtype=torch.float32)
        )
        self.register_buffer(
            "action_bias", torch.tensor((env.action_space.high + env.action_space.low) / 2.0, dtype=torch.float32)
        )

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)  # From SpinUp / Denis Yarats

        return mean, log_std

    def get_action(self, x):
        
        ## Baseline (tanh)
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        
        return action, log_prob, mean_action, mean, std
    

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


if __name__ == "__main__":
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError(
            """Ongoing migration: run the following command to install the new dependencies:
poetry run pip install "stable_baselines3==2.0.0a1"
"""
        )

    args = tyro.cli(Args)
    device = torch.device("cuda:0")

    run_name = f"{args.env_id} SAC fed seed{args.seed}"

    if not args.no_log:
        wandb.init(
                project=args.wandb_project_name,
                entity=args.wandb_entity,
                config=vars(args),
                name=run_name,
                save_code=True
            )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # env setup
    envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    eval_envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    max_action = float(envs.single_action_space.high[0])

    actor = Actor(envs).to(device)
    qf1 = SoftQNetwork(envs).to(device)
    qf2 = SoftQNetwork(envs).to(device)
    qf1_target = SoftQNetwork(envs).to(device)
    qf2_target = SoftQNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    eval_obs, _ = eval_envs.reset(seed=args.seed)
    
    episode_count = 0

    # Reward inflation
    reward_inflator = 1.0
    nominal_return = 0

    # Moving gradient norm
    moving_grad_norm_critic = 0.0
    moving_grad_norm_actor = 0.0
    normalized_grad_norm_actor_prev = None
    
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)
        
        # Reward inflation
        per_step_inflation_rate = (1 + inflation_rate) ** (1 / INFLATION_TERM)
        rewards *= reward_inflator
        reward_inflator *= per_step_inflation_rate
        nominal_return += rewards[0]

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "final_info" in infos:
            for info in infos["final_info"]:
                print(f"[Train] global_step={global_step}, episodic_return={info['episode']['r']}")
                if not args.no_log:
                    wandb.log({
                        'Train/nominal_return': nominal_return,
                        'Train/episodic_return': info["episode"]["r"],
                        'Train/episodic_length': info["episode"]["l"],
                    }, step=global_step)
                break
            episode_count += 1
            nominal_return = 0

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
                
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _, _, _ = actor.get_action(data.next_observations)
                qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                qf2_next_target = qf2_target(data.next_observations, next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * (min_qf_next_target).view(-1)

            qf1_a_values = qf1(data.observations, data.actions).view(-1)
            qf2_a_values = qf2(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            # optimize the model
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_step % args.policy_frequency == 0:  # TD 3 Delayed update support
                for _ in range(
                    args.policy_frequency
                ):  # compensate for the delay by doing 'actor_update_interval' instead of 1
                    pi, log_pi, mean_action, logit, _ = actor.get_action(data.observations)
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _, _, _ = actor.get_action(data.observations)
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # update the target networks
            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if global_step % 100 == 0:
                log_dict = {
                    'Loss/qf1_values': qf1_a_values.mean().item(),
                    'Loss/qf2_values': qf2_a_values.mean().item(),
                    'Loss/qf1_loss': qf1_loss.mean().item(),
                    'Loss/qf2_loss': qf2_loss.mean().item(),
                    'Loss/qf_loss': qf_loss.mean().item(),
                    'Loss/actor_loss': actor_loss.mean().item(),
                    'Loss/alpha': alpha,
                    'Loss/inflation_rate': inflation_rate,
                    'Loss/reward_inflator': reward_inflator,
                    'Misc/SPS': int(global_step / (time.time() - start_time)),
                }
                if args.autotune:
                    log_dict['Loss/alpha_loss'] = alpha_loss.item()
                if not args.no_log:
                    wandb.log(log_dict, step=global_step)

            if global_step % ADJUST_TERM == 0 or global_step % GRAD_NORM_ESTIMATION_TERM == 0:
                gradnorm_batch_size = 1024
                data = rb.sample(gradnorm_batch_size)

                pi, log_pi, mean_action, logit, _ = actor.get_action(data.observations)
                qf1_pi = qf1(data.observations, pi)
                qf2_pi = qf2(data.observations, pi)
                min_qf_pi = torch.min(qf1_pi, qf2_pi)
                actor_loss = ((alpha * log_pi) - min_qf_pi).mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()

                grad_norm_actor = compute_grad_norm([actor])
                if global_step % GRAD_NORM_ESTIMATION_TERM == 0:
                    if moving_grad_norm_actor == 0:
                        moving_grad_norm_actor = grad_norm_actor
                    else:
                        moving_grad_norm_actor = update_moving_average(moving_grad_norm_actor, grad_norm_actor)
                    if not args.no_log:
                        wandb.log({
                            "Gradient/Actor_moving_grad_norm": moving_grad_norm_actor,
                        }, step=global_step)

                if global_step % ADJUST_TERM and not moving_grad_norm_actor == 0:
                    normalized_grad_norm_actor = grad_norm_actor / (moving_grad_norm_actor + 1e-6)
                    if normalized_grad_norm_actor_prev is not None:
                        future_inflation_rate = target_inflation_rate - ADJUST_ALPHA * (normalized_grad_norm_actor - 1) - ADJUST_BETA * (normalized_grad_norm_actor - normalized_grad_norm_actor_prev)
                        print('Future:', future_inflation_rate)
                        print('g_t - 1:', normalized_grad_norm_actor - 1)
                        print('g_t - g_(t-1):', normalized_grad_norm_actor - normalized_grad_norm_actor_prev)
                    else:
                        future_inflation_rate = target_inflation_rate - ADJUST_ALPHA * (normalized_grad_norm_actor - 1)
                    inflation_rate = ADJUST_TAU * inflation_rate + (1 - ADJUST_TAU) * future_inflation_rate
                    print('final inflation rate:', inflation_rate)

                    if not args.no_log:
                        wandb.log({
                            "Gradient/Actor_normalized_grad_norm": normalized_grad_norm_actor,
                        }, step=global_step)

                normalized_grad_norm_actor_prev = normalized_grad_norm_actor


            # Save model
            if global_step % args.save_term == 0 and not args.no_log:
                save_path = os.path.join(args.base_path, args.middle_path, args.final_path)
                save_checkpoint(actor, qf1, qf2, qf1_target, qf2_target, actor_optimizer, q_optimizer, global_step, save_path)
                
            # Evaluation
            if global_step % args.eval_term == 0:
                eval_action_records = []
                eval_logit_records = []
                eval_std_records = []
                
                eval_action_vector_records = []
                eval_nominal_return = 0
                
                while True:
                    _, _, eval_mean_actions, eval_logits, eval_std = actor.get_action(torch.Tensor(eval_obs).to(device))
                    eval_mean_actions = eval_mean_actions.detach().cpu().numpy()
                    eval_next_obs, eval_rewards, eval_terminations, eval_truncations, eval_infos = eval_envs.step(eval_mean_actions)

                    eval_rewards *= reward_inflator
                    eval_nominal_return += eval_rewards[0]
                    
                    for ea, el, es in zip(eval_mean_actions[0], eval_logits[0], eval_std[0]):
                        eval_action_records.append(ea.item())
                        eval_logit_records.append(el.item())
                        eval_std_records.append(es.item())
                        
                    eval_action_vector_records.append(eval_mean_actions[0])

                    # TRY NOT TO MODIFY: record rewards for plotting purposes
                    if "final_info" in eval_infos:
                        for eval_info in eval_infos["final_info"]:
                            print(f"[Eval] global_step={global_step}, episodic_return={eval_info['episode']['r']}")
                            
                            mean_abs_action = np.mean(abs(np.array(eval_action_records)))
                            mean_real_std = np.mean(actor.action_scale[0][0].item() * np.array(eval_std_records) * (1 - np.tanh(np.array(eval_logit_records))**2))
                            
                            action_var = np.var(np.array(eval_action_records))
                            
                            if not args.no_log:
                                wandb.log({
                                    'Eval/nominal_return': eval_nominal_return,
                                    'Eval/episodic_return': eval_info["episode"]["r"],
                                    'Eval/episodic_length': eval_info["episode"]["l"],
                                    'Eval/average_abs_action': mean_abs_action.item(),
                                    'Eval/average_real_std': mean_real_std.item(),
                                    'Eval/action_var': action_var.item()
                                }, step=global_step)

                            break
                        eval_obs = eval_next_obs
                        break
                        
                    eval_obs = eval_next_obs

    envs.close()
    wandb.finish()