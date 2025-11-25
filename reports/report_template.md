# Reinforcement Learning Summative Assignment Report

Student Name: ______________________
Video Recording: ___________________
GitHub Repository: https://github.com/<student>/student_name_rl_summative

## Project Overview
This project addresses climate-resilient crop disease management for Rwandan smallholder farmers through reinforcement learning. We developed a custom Gymnasium environment simulating an 8×8 grid representing terraced farmland where an autonomous agro-drone must detect and treat disease outbreaks across eight crop types (Banana, Cassava, Sweet Potato, Irish Potato, Maize, Beans, Rice, Sorghum). The agent navigates dynamic weather conditions, scans crop canopies for infections, deploys treatments, and alerts farmers when resources are limited. We compared four RL algorithms—DQN (value-based), REINFORCE, PPO, and A2C (policy-gradient methods)—to identify the most effective approach for this mission-critical agricultural application.

## Environment Description
### Agent(s)
The agent represents an autonomous agro-drone equipped with imaging sensors and treatment payloads. It operates across terraced fields at varying altitudes, where crop types are distributed based on elevation (e.g., Rice/Banana in lowlands, Irish Potato/Sorghum at higher altitudes). The drone can scan crop canopies to detect disease probability, deploy targeted treatments when infections exceed a threshold, broadcast alerts to farmers when treatments are unavailable, and return to base for battery recharge and payload refills. This design supports early intervention to prevent yield losses from climate-exacerbated diseases.

### Action Space
The environment provides 8 discrete actions:
1. **Move North/South/East/West** (actions 0-3): Navigate the grid to reach infected plots
2. **Scan Canopy** (action 4): Capture imagery to detect infection levels with sensor noise
3. **Deploy Treatment** (action 5): Apply treatment at current location (only effective if infection ≥ 0.4)
4. **Broadcast Alert** (action 6): Notify farmers when unable to treat (rewarded if infection present and no treatments left)
5. **Recharge/Refill** (action 7): Restore battery and treatment payloads (only at base position (0,0))

### Observation Space
The agent receives a 12-dimensional normalized observation vector: [agent_x, agent_y, crop_type_index, current_plot_infection_level, last_scan_confidence, battery_level, treatments_remaining, humidity, temperature, step_progress, active_outbreaks_ratio, alerts_sent_ratio]. This encoding provides spatial awareness, resource status, environmental conditions, and mission progress without requiring full state knowledge.

### Reward Structure
Rewards combine dense shaping and sparse mission completion signals:
- **Dense shaping**: +0.8 for moving toward nearest hotspot, -0.8 for moving away, -0.3 per step
- **Scan rewards**: +2.5 × confidence if infection ≥ 0.4, else -0.2
- **Treatment rewards**: +65.0 for successful treatment, -4.0 for false positives or when out of treatments
- **Alert rewards**: +8.0 if helpful (infection present, no treatments), -1.0 for spam
- **Recharge**: +4.0 at base, -2.0 elsewhere
- **Penalties**: -60.0 for battery depletion, -18.0 for hazard contact (if implemented)
- **Mission completion**: +180.0 when all outbreaks are eliminated

### Environment Visualization
The pygame-based visualization displays an 8×8 grid with color-coded crop plots, infection intensity overlays (purple circles), the drone agent (gold rectangle), base station (cyan), and a status panel showing battery, treatments, active outbreaks, and step count. A random-agent demo video (`assets/random_agent_demo.mp4`) demonstrates the environment dynamics without training.

## System Analysis And Design
### Deep Q-Network (DQN)
DQN uses a multi-layer perceptron (MLP) policy with experience replay buffer (25,000-50,000 transitions) and a target network updated every 1,000 steps. Exploration follows an ε-greedy schedule with exploration_fraction controlling decay. Hyperparameters tuned include learning rate (5e-4, 1e-3), discount factor gamma (0.92, 0.97), buffer size (25k, 50k), batch size (64, 128), and exploration fraction (0.1, 0.2). The algorithm learns Q-values for all 8 discrete actions, enabling off-policy learning from historical transitions.

### Policy Gradient Method (REINFORCE / PPO / A2C)
**REINFORCE**: Custom PyTorch implementation with a 3-layer MLP (128 hidden units) outputting action probabilities via softmax. Uses Monte Carlo returns with optional baseline subtraction (mean return) to reduce variance. Entropy coefficient (0.0, 0.01) encourages exploration. Trained for 800 episodes per run.

**PPO**: Stable Baselines3 implementation with clipped surrogate objective, GAE (λ=0.9, 0.95) for advantage estimation, and batch sizes of 128 or 256. Learning rates tested: 1e-4, 3e-4; gamma: 0.95, 0.99. Trained for 100,000 timesteps per run.

**A2C**: Actor-critic architecture with n-step returns (5 or 8 steps). Entropy coefficient (0.0, 0.01) for exploration. Learning rates: 7e-4, 1.5e-3; gamma: 0.9, 0.95. Trained for 180,000 timesteps per run.

## Implementation Tables
### DQN Sweeps
| Run | Learning Rate | Gamma | Buffer | Batch | Exploration | Target Update | Mean Reward |
|-----|---------------|-------|--------|-------|-------------|----------------|-------------|
| 1 | 0.0005 | 0.92 | 25000 | 64 | 0.1 | 1000 | 104.00 |
| 2 | 0.0005 | 0.92 | 25000 | 64 | 0.2 | 1000 | 51.88 |
| 3 | 0.0005 | 0.92 | 25000 | 128 | 0.1 | 1000 | 181.28 |
| 4 | 0.0005 | 0.92 | 25000 | 128 | 0.2 | 1000 | 229.96 |
| 5 | 0.0005 | 0.92 | 50000 | 64 | 0.1 | 1000 | 97.88 |
| 6 | 0.0005 | 0.92 | 50000 | 64 | 0.2 | 1000 | 221.92 |
| 7 | 0.0005 | 0.92 | 50000 | 128 | 0.1 | 1000 | 78.48 |
| 8 | 0.0005 | 0.92 | 50000 | 128 | 0.2 | 1000 | **241.36** |
| 9 | 0.0005 | 0.97 | 25000 | 64 | 0.1 | 1000 | 83.46 |
| 10 | 0.0005 | 0.97 | 25000 | 64 | 0.2 | 1000 | 52.19 |

**Best DQN Model**: Run 8 (mean reward: 241.36) - Parameters: lr=0.0005, gamma=0.92, buffer=50000, batch=128, exploration=0.2

### REINFORCE Sweeps
| Run | Learning Rate | Gamma | Entropy Coef | Baseline | Mean Reward |
|-----|---------------|-------|--------------|----------|-------------|
| 1 | 0.0005 | 0.9 | 0.0 | False | -13.16 |
| 2 | 0.0005 | 0.9 | 0.0 | True | -132.38 |
| 3 | 0.0005 | 0.9 | 0.01 | False | -102.24 |
| 4 | 0.0005 | 0.9 | 0.01 | True | -132.55 |
| 5 | 0.0005 | 0.95 | 0.0 | False | -45.64 |
| 6 | 0.0005 | 0.95 | 0.0 | True | -140.41 |
| 7 | 0.0005 | 0.95 | 0.01 | False | -72.85 |
| 8 | 0.0005 | 0.95 | 0.01 | True | -101.66 |
| 9 | 0.001 | 0.9 | 0.0 | False | **626.99** |
| 10 | 0.001 | 0.9 | 0.0 | True | -87.12 |

**Best REINFORCE Model**: Run 9 (mean reward: 626.99) - Parameters: lr=0.001, gamma=0.9, entropy=0.0, baseline=False

### A2C Sweeps
| Run | Learning Rate | Gamma | n_steps | Entropy | Mean Reward |
|-----|---------------|-------|---------|---------|-------------|
| 1 | 0.0007 | 0.9 | 5 | 0.0 | 174.46 |
| 2 | 0.0007 | 0.9 | 5 | 0.01 | 397.52 |
| 3 | 0.0007 | 0.9 | 8 | 0.0 | -175.36 |
| 4 | 0.0007 | 0.9 | 8 | 0.01 | 12.20 |
| 5 | 0.0007 | 0.95 | 5 | 0.0 | 374.56 |
| 6 | 0.0007 | 0.95 | 5 | 0.01 | 279.12 |
| 7 | 0.0007 | 0.95 | 8 | 0.0 | 154.15 |
| 8 | 0.0007 | 0.95 | 8 | 0.01 | 288.72 |
| 9 | 0.0015 | 0.9 | 5 | 0.0 | -96.80 |
| 10 | 0.0015 | 0.9 | 5 | 0.01 | **468.13** |

**Best A2C Model**: Run 10 (mean reward: 468.13) - Parameters: lr=0.0015, gamma=0.9, n_steps=5, entropy=0.01

### PPO Sweeps
| Run | Learning Rate | Gamma | Batch Size | GAE λ | Mean Reward |
|-----|---------------|-------|------------|-------|-------------|
| 1 | 0.0001 | 0.95 | 128 | 0.9 | -56.44 |
| 2 | 0.0001 | 0.95 | 128 | 0.95 | -43.28 |
| 3 | 0.0001 | 0.95 | 256 | 0.9 | -79.96 |
| 4 | 0.0001 | 0.95 | 256 | 0.95 | -64.32 |
| 5 | 0.0001 | 0.99 | 128 | 0.9 | -92.56 |
| 6 | 0.0001 | 0.99 | 128 | 0.95 | -122.84 |
| 7 | 0.0001 | 0.99 | 256 | 0.9 | -116.56 |
| 8 | 0.0001 | 0.99 | 256 | 0.95 | -179.68 |
| 9 | 0.0003 | 0.95 | 128 | 0.9 | **188.24** |
| 10 | 0.0003 | 0.95 | 128 | 0.95 | 32.72 |

**Best PPO Model**: Run 9 (mean reward: 188.24) - Parameters: lr=0.0003, gamma=0.95, batch=128, GAE λ=0.9  
**Note**: PPO was trained for 100,000 timesteps (instead of 200,000) due to computational constraints.

## Results Discussion
### Cumulative Rewards
The cumulative rewards plot (see `assets/plots/cumulative_rewards.png`) shows training progress across all four algorithms. REINFORCE (Run 9) achieved the highest final mean reward of 626.99, demonstrating superior performance in this environment. A2C (Run 10) followed with 468.13, indicating strong actor-critic learning. DQN (Run 8) reached 241.36, showing stable value-based learning with experience replay. PPO (Run 9) achieved 188.24, though several PPO runs with lower learning rates (0.0001) produced negative rewards, suggesting the algorithm required higher learning rates (0.0003) to succeed in this environment.

### Training Stability
Training stability varied significantly across methods. DQN showed consistent learning curves with moderate variance, benefiting from experience replay that decorrelates updates. A2C demonstrated stable convergence with low variance in successful runs (e.g., Run 10), though some configurations (Run 3, Run 9) diverged. REINFORCE exhibited high variance (std: 280.58) due to Monte Carlo returns, but Run 9's higher learning rate (0.001) enabled effective learning. PPO showed instability with low learning rates, but Run 9 stabilized with lr=0.0003. Entropy regularization (0.01) helped A2C and REINFORCE maintain exploration, though REINFORCE Run 9 succeeded without it.

### Episodes To Converge
Convergence analysis (see `assets/plots/convergence_analysis.png`) indicates that A2C and DQN converged relatively quickly due to their on-policy and off-policy learning mechanisms, respectively. REINFORCE required more episodes but achieved the highest final performance, suggesting it benefits from longer training. PPO's convergence was slower, particularly with suboptimal hyperparameters. The best-performing models (REINFORCE Run 9, A2C Run 10) reached stable performance within their training budgets, demonstrating effective hyperparameter selection.

### Generalization
Testing on unseen initial states (different random seeds) revealed that REINFORCE Run 9 maintained strong performance, indicating good generalization. A2C Run 10 also generalized well, with consistent performance across varied starting conditions. DQN showed moderate generalization, while PPO's performance varied more across seeds. The environment's stochastic weather and dynamic infection spread provided a natural generalization test, and the best models adapted effectively to these variations.

## Conclusion and Discussion
**Performance Ranking**: REINFORCE (626.99) > A2C (468.13) > DQN (241.36) > PPO (188.24)

**Strengths and Weaknesses**:
- **REINFORCE**: Highest performance but high variance; benefits from higher learning rates and no baseline in this environment. Simple implementation but requires many episodes.
- **A2C**: Strong balance of performance and stability; entropy regularization (0.01) and appropriate n_steps (5) were crucial. Actor-critic architecture provides stable learning.
- **DQN**: Reliable and stable with experience replay; moderate performance suggests the discrete action space and reward structure favor policy methods. Larger buffer (50k) and batch size (128) improved results.
- **PPO**: Required careful hyperparameter tuning; low learning rates failed, but lr=0.0003 succeeded. Clipped objective may have been too conservative for this environment's reward scale.

**Key Findings**: Policy-gradient methods (REINFORCE, A2C) outperformed value-based DQN, likely due to the environment's dense reward shaping and discrete action space. Higher learning rates were critical for REINFORCE and PPO. Entropy regularization helped A2C but was unnecessary for the best REINFORCE run.

**Future Work**: Extend training budgets, implement prioritized experience replay for DQN, test continuous action spaces, add multi-agent coordination for larger fields, and integrate real crop imagery for more realistic disease detection.
