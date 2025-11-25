"""Generate analysis plots for the report."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)

REPORTS_DIR = Path("reports")
PLOTS_DIR = Path("assets/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_evaluation_data():
    """Load evaluation data from npz files."""
    data = {}
    for algo in ["dqn", "ppo", "a2c"]:
        algo_data = []
        for run_dir in REPORTS_DIR.glob(f"{algo}_run_*"):
            eval_file = run_dir / "evaluations.npz"
            if eval_file.exists():
                try:
                    eval_data = np.load(eval_file)
                    if "results" in eval_data:
                        results = eval_data["results"]
                        timesteps = eval_data.get("timesteps", np.arange(len(results)) * 10000)
                        algo_data.append({"timesteps": timesteps, "rewards": results})
                except Exception as e:
                    print(f"Warning: Could not load {eval_file}: {e}")
        if algo_data:
            data[algo] = algo_data
    return data


def plot_cumulative_rewards():
    """Plot cumulative rewards over training for all methods."""
    eval_data = load_evaluation_data()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (algo, runs) in enumerate(eval_data.items()):
        ax = axes[idx]
        for run_idx, run in enumerate(runs):
            timesteps = run["timesteps"]
            rewards = run["rewards"]
            if len(rewards) > 0:
                mean_rewards = np.mean(rewards, axis=1) if rewards.ndim > 1 else rewards
                ax.plot(timesteps, mean_rewards, alpha=0.3, linewidth=0.8)
        
        if runs:
            all_timesteps = np.concatenate([r["timesteps"] for r in runs])
            all_rewards = np.concatenate([np.mean(r["rewards"], axis=1) if r["rewards"].ndim > 1 else r["rewards"] for r in runs])
            if len(all_timesteps) > 0:
                sorted_idx = np.argsort(all_timesteps)
                ax.plot(all_timesteps[sorted_idx], all_rewards[sorted_idx], 
                       label=f"{algo.upper()} Mean", linewidth=2, color=sns.color_palette()[idx])
        
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel("Mean Episode Reward")
        ax.set_title(f"{algo.upper()} Training Progress")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cumulative_rewards.png", dpi=300, bbox_inches="tight")
    print(f"Saved cumulative rewards plot to {PLOTS_DIR / 'cumulative_rewards.png'}")
    plt.close()


def plot_hyperparameter_comparison():
    """Compare mean rewards across hyperparameter sweeps."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    algos = ["dqn", "ppo", "a2c", "reinforce"]
    for idx, algo in enumerate(algos):
        csv_path = REPORTS_DIR / f"{algo}_sweeps.csv"
        if not csv_path.exists():
            continue
        
        df = pd.read_csv(csv_path)
        ax = axes[idx]
        
        runs = range(1, len(df) + 1)
        ax.bar(runs, df["mean_reward"], alpha=0.7, color=sns.color_palette()[idx])
        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax.set_xlabel("Run Number")
        ax.set_ylabel("Mean Reward")
        ax.set_title(f"{algo.upper()} Hyperparameter Sweep Results")
        ax.grid(True, alpha=0.3, axis='y')
        
        best_idx = df["mean_reward"].idxmax()
        best_reward = df.loc[best_idx, "mean_reward"]
        ax.scatter([best_idx + 1], [best_reward], color='red', s=100, zorder=5, 
                  label=f'Best: {best_reward:.1f}')
        ax.legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "hyperparameter_comparison.png", dpi=300, bbox_inches="tight")
    print(f"Saved hyperparameter comparison to {PLOTS_DIR / 'hyperparameter_comparison.png'}")
    plt.close()


def plot_best_models_comparison():
    """Compare the best model from each algorithm."""
    best_rewards = {}
    best_stds = {}
    
    for algo in ["dqn", "ppo", "a2c", "reinforce"]:
        csv_path = REPORTS_DIR / f"{algo}_sweeps.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            best_idx = df["mean_reward"].idxmax()
            best_rewards[algo.upper()] = df.loc[best_idx, "mean_reward"]
            best_stds[algo.upper()] = df.loc[best_idx, "std_reward"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    algos = list(best_rewards.keys())
    rewards = [best_rewards[a] for a in algos]
    stds = [best_stds[a] for a in algos]
    
    bars = ax.bar(algos, rewards, yerr=stds, capsize=5, alpha=0.7, 
                  color=sns.color_palette()[:len(algos)])
    ax.set_ylabel("Mean Reward")
    ax.set_title("Best Model Performance Comparison")
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, (algo, reward) in enumerate(zip(algos, rewards)):
        ax.text(i, reward + stds[i] + 10, f'{reward:.1f}', 
               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "best_models_comparison.png", dpi=300, bbox_inches="tight")
    print(f"Saved best models comparison to {PLOTS_DIR / 'best_models_comparison.png'}")
    plt.close()


def plot_convergence_analysis():
    """Analyze convergence speed (episodes to reach stable performance)."""
    eval_data = load_evaluation_data()
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for algo, runs in eval_data.items():
        convergence_episodes = []
        for run in runs:
            rewards = run["rewards"]
            if len(rewards) > 0:
                mean_rewards = np.mean(rewards, axis=1) if rewards.ndim > 1 else rewards
                if len(mean_rewards) > 5:
                    window = 5
                    smoothed = np.convolve(mean_rewards, np.ones(window)/window, mode='valid')
                    if len(smoothed) > 0:
                        threshold = np.max(smoothed) * 0.9
                        converged_idx = np.where(smoothed >= threshold)[0]
                        if len(converged_idx) > 0:
                            convergence_episodes.append(converged_idx[0] + window)
        
        if convergence_episodes:
            ax.bar(algo.upper(), np.mean(convergence_episodes), 
                  yerr=np.std(convergence_episodes), capsize=5, alpha=0.7,
                  label=f"{algo.upper()} (mean: {np.mean(convergence_episodes):.1f})")
    
    ax.set_ylabel("Episodes to Converge")
    ax.set_title("Convergence Analysis")
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "convergence_analysis.png", dpi=300, bbox_inches="tight")
    print(f"Saved convergence analysis to {PLOTS_DIR / 'convergence_analysis.png'}")
    plt.close()


if __name__ == "__main__":
    print("Generating analysis plots...")
    plot_cumulative_rewards()
    plot_hyperparameter_comparison()
    plot_best_models_comparison()
    plot_convergence_analysis()
    print("\nAll plots generated successfully!")

