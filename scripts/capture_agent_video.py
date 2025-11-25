"""Run a trained agent and export an MP4 with GUI frames."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO

from environment import RwandanFarmEnv
from training.pg_training import ReinforcePolicy

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

SB3_MODELS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def load_model(algo: str, checkpoint: Path, env):
    if algo in SB3_MODELS:
        return SB3_MODELS[algo].load(str(checkpoint), env=env)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    policy = ReinforcePolicy(obs_dim, act_dim)
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    policy.eval()
    return policy


def select_action(model, algo: str, obs: np.ndarray) -> int:
    if algo in SB3_MODELS:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        probs = model(obs_tensor)
    action = probs.argmax(dim=-1)
    return int(action.item())


def record_episode(algo: str, checkpoint: Path, output: Path, fps: int = 15, seed: int = 0):
    env = RwandanFarmEnv(render_mode="rgb_array")
    model = load_model(algo, checkpoint, env)
    obs, _ = env.reset(seed=seed)
    frames = []
    done = False
    while not done:
        action = select_action(model, algo, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        done = terminated or truncated
    env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames, fps=fps)
    print(f"Saved agent video to {output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Capture a trained agent episode")
    parser.add_argument("--algo", choices=["dqn", "ppo", "a2c", "reinforce"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("assets/best_agent_run.mp4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    record_episode(args.algo, Path(args.checkpoint), args.output, fps=args.fps, seed=args.seed)
