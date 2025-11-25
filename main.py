"""Entry point to evaluate trained agents with the custom visualization."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO

from environment import RwandanFarmEnv
from training.pg_training import ReinforcePolicy

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

SB3_MODELS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def load_model(algo: str, checkpoint: Path, env: RwandanFarmEnv):
    if algo in SB3_MODELS:
        return SB3_MODELS[algo].load(str(checkpoint), env=env)
    if algo == "reinforce":
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.n
        policy = ReinforcePolicy(obs_dim, act_dim)
        policy.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        policy.eval()
        return policy
    raise ValueError(f"Unsupported algorithm {algo}")


def select_action(model, algo: str, obs: np.ndarray) -> int:
    if algo in SB3_MODELS:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        probs = model(obs_tensor)
    action = probs.argmax(dim=-1)
    return int(action.item())


def run_eval(args: argparse.Namespace) -> None:
    env = RwandanFarmEnv(render_mode="human" if not args.headless else None)
    model = load_model(args.algo, Path(args.checkpoint), env)

    rewards = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        total_reward = 0.0
        while not done:
            action = select_action(model, args.algo, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            if not args.headless:
                env.render()
        rewards.append(total_reward)
        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={info['steps']}")
    print(f"Mean reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained agents")
    parser.add_argument("--algo", choices=["dqn", "ppo", "a2c", "reinforce"], required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to model file")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--headless", action="store_true", help="Disable on-screen rendering")
    return parser.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
