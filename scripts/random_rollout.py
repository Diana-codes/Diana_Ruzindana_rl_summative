"""Generate a video of random actions in the custom environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio

from environment import RwandanFarmEnv

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def record_random_play(frames: int, output: Path, seed: int = 0, fps: int = 15) -> None:
    env = RwandanFarmEnv(render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    buffer = []
    for idx in range(frames):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is not None:
            buffer.append(frame)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, buffer, fps=fps)
    print(f"Saved random rollout video to {output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Record a random agent video")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("assets/random_agent_demo.mp4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    record_random_play(args.frames, args.output, seed=args.seed, fps=args.fps)
