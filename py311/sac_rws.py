# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import os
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

from cleanrl_utils.buffers_recency import ReplayBuffer
from tqdm import tqdm


RATE = 0.02
TERM = 100_000


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    no_log: bool = False
    wandb_project_name: str = None
    wandb_entity: str = None
    capture_video: bool = False

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 3000000
    num_envs: int = 1
    buffer_size: int = int(1e6)
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 1e5
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    alpha: float = 0.2
    autotune: bool = True
    
    eval_term: int = 10000
    no_log: bool = False
    device: int = None
    num_evals: int = 100
    base_path = 'data/models/rws'
    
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


class SoftQNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod() + np.prod(env.single_action_space.shape),
            256,
        )
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(256, np.prod(env.single_action_space.shape))
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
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


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id} SAC rws seed{args.seed}"

    if not args.no_log:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda:0")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    eval_envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    assert isinstance(envs.single_action_space, gym.spaces.Box)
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
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )

    start_time = time.time()
    obs, _ = envs.reset(seed=args.seed)
    eval_obs, _ = eval_envs.reset(seed=args.seed)

    preput = True
    add_time_sum = 0
    sample_time_sum = 0
    num_add_calls = 0
    num_sample_calls = 0

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        if "final_info" in infos:
            for info in infos["final_info"]:
                print(f"[Train] global_step={global_step}, episodic_return={info['episode']['r']}")
                if not args.no_log:
                    wandb.log({
                        'Train/episodic_return': info["episode"]["r"],
                        'Train/episodic_length': info["episode"]["l"],
                    }, step=global_step)
                break
            
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]

        for j in range(envs.num_envs):
            st = time.time()
            rb.add(obs[j], real_next_obs[j], actions[j], rewards[j], terminations[j])
            add_time = time.time() - st
            add_time_sum += add_time
            num_add_calls += 1

        obs = next_obs

        if global_step > args.learning_starts:
            st = time.time()
            data = rb.sample_by_recency(args.batch_size, rate=RATE, period=TERM)
            sample_time = time.time() - st
            sample_time_sum += sample_time
            num_sample_calls += 1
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

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_step % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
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

            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if global_step % 1000 == 0 and not args.no_log:
                wandb.log(
                    {
                        "losses/qf1_values": qf1_a_values.mean().item(),
                        "losses/qf2_values": qf2_a_values.mean().item(),
                        "losses/qf1_loss": qf1_loss.item(),
                        "losses/qf2_loss": qf2_loss.item(),
                        "losses/qf_loss": qf_loss.item() / 2.0,
                        "losses/actor_loss": actor_loss.item(),
                        "losses/alpha": alpha,
                        "charts/SPS": int(global_step / (time.time() - start_time)),
                    },
                    step=global_step,
                )
                if args.autotune:
                    wandb.log({"losses/alpha_loss": alpha_loss.item()}, step=global_step)
                    
            # Save model
            if global_step % args.save_term == 0:
                save_path = os.path.join(args.base_path, args.middle_path, args.final_path)
                save_checkpoint(actor, qf1, qf2, qf1_target, qf2_target, actor_optimizer, q_optimizer, global_step, save_path)
                
            # Evaluation
            if global_step % args.eval_term == 0:
                while True:
                    _, _, eval_mean_actions, eval_logits, eval_std = actor.get_action(torch.Tensor(eval_obs).to(device))
                    eval_mean_actions = eval_mean_actions.detach().cpu().numpy()
                    eval_next_obs, eval_rewards, eval_terminations, eval_truncations, eval_infos = eval_envs.step(eval_mean_actions)

                    # TRY NOT TO MODIFY: record rewards for plotting purposes
                    if "final_info" in eval_infos:
                        for eval_info in eval_infos["final_info"]:
                            print(f"[Eval] global_step={global_step}, episodic_return={eval_info['episode']['r']}")
                            if not args.no_log:
                                wandb.log({
                                    'Eval/episodic_return': eval_info["episode"]["r"],
                                    'Eval/episodic_length': eval_info["episode"]["l"],
                                }, step=global_step)

                            break
                        eval_obs = eval_next_obs
                        break
                        
                    eval_obs = eval_next_obs

    envs.close()
    if not args.no_log:
        wandb.finish()
