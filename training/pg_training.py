"""Policy-gradient training suite: PPO, A2C (SB3) + custom REINFORCE."""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.distributions import Categorical

from environment import RwandanFarmEnv

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

def make_env(seed: int = 0):
    def _init():
        env = RwandanFarmEnv()
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def ppo_grid() -> List[Dict]:
    return [
        {"learning_rate": lr, "gamma": gamma, "batch_size": batch, "gae_lambda": lam}
        for lr in [1e-4, 3e-4]
        for gamma in [0.95, 0.99]
        for batch in [128, 256]
        for lam in [0.9, 0.95]
    ]


def a2c_grid() -> List[Dict]:
    return [
        {"learning_rate": lr, "gamma": gamma, "n_steps": n_steps, "ent_coef": ent}
        for lr in [7e-4, 1.5e-3]
        for gamma in [0.9, 0.95]
        for n_steps in [5, 8]
        for ent in [0.0, 0.01]
    ]


def reinforce_grid() -> List[Dict]:
    lrs = [5e-4, 1e-3]
    gammas = [0.9, 0.95]
    entropies = [0.0, 0.01]
    baselines = [False, True]
    combos = []
    for lr in lrs:
        for gamma in gammas:
            for entropy in entropies:
                for use_baseline in baselines:
                    combos.append(
                        {
                            "learning_rate": lr,
                            "gamma": gamma,
                            "entropy_coef": entropy,
                            "use_baseline": use_baseline,
                        }
                    )
    return combos


class ReinforcePolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
            nn.Softmax(dim=-1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def train_sb3(args: argparse.Namespace, algo: str, grid: List[Dict], model_cls):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path("reports")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / f"{algo}_sweeps.csv"
    save_dir = Path("models/pg") / algo
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    runs = min(args.runs, len(grid))
    for idx in range(runs):
        params = grid[idx]
        run_name = f"{algo}_run_{idx+1:02d}_{timestamp}"
        env = DummyVecEnv([make_env(args.seed + idx)])
        eval_env = RwandanFarmEnv(render_mode="rgb_array" if args.record_eval else None)

        model = model_cls(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=str(results_dir / "tensorboard"),
            **params,
        )

        eval_callback = EvalCallback(
            eval_env,
            log_path=str(results_dir / run_name),
            eval_freq=args.eval_freq,
            n_eval_episodes=5,
            deterministic=True,
            render=args.record_eval,
        )

        model.learn(total_timesteps=args.total_steps, callback=eval_callback)
        checkpoint = save_dir / f"{run_name}.zip"
        model.save(checkpoint)
        mean_reward, std_reward = evaluate_policy(
            model, eval_env, n_eval_episodes=5, deterministic=True, render=args.record_eval
        )
        rows.append({"run": run_name, **params, "mean_reward": mean_reward, "std_reward": std_reward})
        env.close()
        eval_env.close()

    df = pd.DataFrame(rows)
    if csv_path.exists():
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved {algo.upper()} metrics to {csv_path}")


def discount_rewards(rewards: List[float], gamma: float) -> List[float]:
    discounted = []
    R = 0.0
    for r in reversed(rewards):
        R = r + gamma * R
        discounted.insert(0, R)
    return discounted


def train_reinforce(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = RwandanFarmEnv()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path("reports")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "reinforce_sweeps.csv"
    save_dir = Path("models/pg/reinforce")
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    grid = reinforce_grid()
    runs = min(args.runs, len(grid))
    for idx in range(runs):
        params = grid[idx]
        run_name = f"reinforce_run_{idx+1:02d}_{timestamp}"
        policy = ReinforcePolicy(obs_dim, act_dim).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=params["learning_rate"])

        episode_rewards = []
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + idx + episode)
            done = False
            log_probs: List[torch.Tensor] = []
            rewards: List[float] = []
            entropies: List[torch.Tensor] = []

            while not done:
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                probs = policy(obs_tensor)
                dist = Categorical(probs)
                action = dist.sample()
                log_probs.append(dist.log_prob(action))
                entropies.append(dist.entropy())
                obs, reward, terminated, truncated, _ = env.step(action.item())
                rewards.append(reward)
                done = terminated or truncated

            returns = discount_rewards(rewards, params["gamma"])
            returns = torch.tensor(returns, dtype=torch.float32, device=device)
            if params["use_baseline"]:
                baseline = returns.mean()
                advantages = returns - baseline
            else:
                advantages = returns

            log_probs_tensor = torch.stack(log_probs)
            entropies_tensor = torch.stack(entropies)
            loss = -(log_probs_tensor * advantages.detach()).sum()
            if params["entropy_coef"] > 0:
                loss -= params["entropy_coef"] * entropies_tensor.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            episode_rewards.append(sum(rewards))

        mean_reward = float(np.mean(episode_rewards[-20:]))
        std_reward = float(np.std(episode_rewards[-20:]))
        checkpoint = save_dir / f"{run_name}.pt"
        torch.save(policy.state_dict(), checkpoint)
        rows.append({"run": run_name, **params, "mean_reward": mean_reward, "std_reward": std_reward})

    df = pd.DataFrame(rows)
    if csv_path.exists():
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved REINFORCE metrics to {csv_path}")
    env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train policy-gradient agents")
    parser.add_argument("--algo", choices=["ppo", "a2c", "reinforce"], default="ppo")
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--record-eval", action="store_true")
    parser.add_argument("--episodes", type=int, default=800, help="Episodes per run for REINFORCE")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.algo == "ppo":
        train_sb3(args, "ppo", ppo_grid(), PPO)
    elif args.algo == "a2c":
        train_sb3(args, "a2c", a2c_grid(), A2C)
    else:
        train_reinforce(args)
