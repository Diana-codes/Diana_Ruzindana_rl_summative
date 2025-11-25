"""Quick evaluation script to test best models."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO

from environment import RwandanFarmEnv
from training.pg_training import ReinforcePolicy

SB3_MODELS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}

BEST_MODELS = {
    "dqn": "models/dqn/dqn_run_08_20251124_161010.zip",
    "ppo": "models/pg/ppo/ppo_run_09_20251124_222808.zip",
    "a2c": "models/pg/a2c/a2c_run_10_20251124_233528.zip",
    "reinforce": "models/pg/reinforce/reinforce_run_09_20251125_042703.pt",
}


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


def evaluate(algo: str, n_episodes: int = 10):
    env = RwandanFarmEnv()
    checkpoint = Path(BEST_MODELS[algo])
    model = load_model(algo, checkpoint, env)

    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=42 + ep)
        done = False
        total_reward = 0.0
        while not done:
            action = select_action(model, algo, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={info['steps']}")

    print(f"\n{algo.upper()} Results:")
    print(f"  Mean reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"  Min: {np.min(rewards):.2f}, Max: {np.max(rewards):.2f}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(BEST_MODELS.keys()), required=True)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    evaluate(args.algo, args.episodes)

