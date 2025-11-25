"""Training entrypoint for DQN sweeps on the Coastal Relief environment."""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import RwandanFarmEnv

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# Ten unique combinations for the rubric requirement
HYPERPARAM_GRID: List[Dict[str, float]] = [
    {"learning_rate": lr, "gamma": gamma, "buffer_size": buf, "batch_size": batch, "exploration_fraction": eps}
    for lr in [5e-4, 1e-3]
    for gamma in [0.92, 0.97]
    for buf in [25000, 50000]
    for batch in [64, 128]
    for eps in [0.1, 0.2]
]


def make_env(seed: int = 0):
    def _init():
        env = RwandanFarmEnv()
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def run_training(args: argparse.Namespace) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = Path("reports")
    results_path.mkdir(parents=True, exist_ok=True)
    csv_path = results_path / "dqn_sweeps.csv"
    rows = []

    runs = min(args.runs, len(HYPERPARAM_GRID))
    for idx in range(runs):
        params = HYPERPARAM_GRID[idx]
        run_name = f"dqn_run_{idx+1:02d}_{timestamp}"
        log_dir = results_path / run_name
        log_dir.mkdir(parents=True, exist_ok=True)

        env = DummyVecEnv([make_env(args.seed + idx)])
        eval_env = RwandanFarmEnv(render_mode="rgb_array" if args.record_eval else None)

        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=params["learning_rate"],
            gamma=params["gamma"],
            buffer_size=params["buffer_size"],
            batch_size=params["batch_size"],
            exploration_fraction=params["exploration_fraction"],
            target_update_interval=args.target_update,
            verbose=1,
            tensorboard_log=str(results_path / "tensorboard"),
        )

        eval_callback = EvalCallback(
            eval_env,
            log_path=str(log_dir),
            eval_freq=args.eval_freq,
            n_eval_episodes=5,
            deterministic=True,
            render=args.record_eval,
        )

        model.learn(total_timesteps=args.total_steps, callback=eval_callback)
        save_dir = Path("models/dqn")
        save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = save_dir / f"{run_name}.zip"
        model.save(checkpoint)

        mean_reward, std_reward = evaluate_policy(
            model, eval_env, n_eval_episodes=5, deterministic=True, render=args.record_eval
        )

        rows.append(
            {
                "run": run_name,
                **params,
                "target_update": args.target_update,
                "total_steps": args.total_steps,
                "mean_reward": mean_reward,
                "std_reward": std_reward,
            }
        )

        env.close()
        eval_env.close()

    df = pd.DataFrame(rows)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved sweep metrics to {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN agents on the Coastal Relief mission")
    parser.add_argument("--total-steps", type=int, default=150_000)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-update", type=int, default=1_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--record-eval", action="store_true", help="Save RGB frames during evaluation")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
