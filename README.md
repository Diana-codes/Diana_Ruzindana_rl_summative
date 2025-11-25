# Rwanda Crop-Disease RL Summative

Mission-driven reinforcement learning project comparing DQN vs. policy-gradient agents on a custom environment inspired by my capstone: **AI-powered crop disease detection for climate-resilient smallholder farming in Rwanda**. The RL agent represents an agro-drone/ground scout that traverses terraced fields, scans crops (bananas, cassava, beans, potatoes, maize, rice, sweet potatoes, sorghum), detects outbreaks (BXW, CBSD, MLN, Late Blight, etc.), and dispatches treatments or farmer alerts under changing weather.

## Project Structure
```
project_root/
├── environment/
│   ├── __init__.py
│   ├── custom_env.py        # Gymnasium environment + mission dynamics
│   └── rendering.py         # Pygame visualization + RGB capture
├── training/
│   ├── dqn_training.py      # DQN sweeps using Stable Baselines 3
│   └── pg_training.py       # PPO, A2C, and REINFORCE experiments
├── models/
│   ├── dqn/                 # Saved value-based checkpoints
│   └── pg/                  # Saved policy-gradient checkpoints
├── assets/                  # Videos, diagrams, plots
├── reports/                 # CSV logs + final PDF/MD report
├── main.py                  # Run the best-performing policy with GUI
├── requirements.txt
└── README.md
```

## Environment Snapshot
- **State (12-D)**: agent coordinates, crop type index, infection level, last scan confidence, battery %, treatment payload, humidity, temperature, normalized steps, outbreak ratio, alerts sent.
- **Actions (8 discrete)**: move N/S/E/W, scan canopy (collect imagery), deploy treatment, broadcast farmer alert, recharge/refill at base.
- **Rewards**: dense shaping for approaching hotspots, bonuses for high-confidence scans, major reward for successful treatment / mission completion, penalties for false treatments, spamming alerts, wasting steps, or draining battery.
- **Termination**: all outbreaks neutralized, battery depleted, or max steps reached.
- **Visualization**: pygame dashboard showing terraced plots colored by crop, red overlays for disease intensity, drone/base icons, and weather/battery HUD. Supports live rendering and RGB capture for videos.

## Getting Started
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run a Random Policy Demo (video-only, no training)
```bash
python scripts/random_rollout.py --frames 600 --output assets/random_agent_demo.mp4
```
This generates the static video required in the rubric (random agent exploring the GUI).

### Launch Interactive Environment With Best Model
```bash
python main.py --algo dqn --checkpoint models/dqn/best_model.zip --episodes 3
```
Arguments:
- `--algo`: `dqn`, `ppo`, `a2c`, or `reinforce`
- `--checkpoint`: path to `.zip` (SB3) or `.pt` (REINFORCE)
- `--episodes`: number of evaluation rollouts with GUI + terminal logs

## Training the Agents
The training scripts share a common sweep workflow: define grids with ≥10 hyperparameter combinations per algorithm, loop through them, log metrics to `reports/*.csv`, and save checkpoints + tensorboard logs.

### Value-Based: `training/dqn_training.py`
```bash
python training/dqn_training.py --total-steps 120000 --runs 12 --video --record-eval
```
Key tunables: learning rate, gamma, buffer size, batch size, exploration fraction, target update interval.

### Policy Gradients: `training/pg_training.py`
```bash
# PPO sweep (default)
python training/pg_training.py --algo ppo --total-steps 200000 --runs 10

# A2C sweep
python training/pg_training.py --algo a2c --total-steps 180000 --runs 10

# REINFORCE (custom torch implementation that still reuses SB3 policies)
python training/pg_training.py --algo reinforce --episodes 600 --runs 10 --entropy-coef 0.01
```
Each run logs `mean_reward`, `episode_len`, entropy metrics, and convergence signals for later plotting.

### Hyperparameter Tracking
- CSV logs stored under `reports/<algo>_sweeps.csv`
- TensorBoard folders live in `reports/tensorboard/<algo>/run_<timestamp>`
- Matplotlib plots (cumulative reward, stability, generalization) saved to `assets/plots/*.png`

## Visualization & Video Artifacts
1. **Random Agent Demo** – `assets/random_agent_demo.mp4`
2. **Best-Agent Run** – `assets/best_agent_run.mp4` (record during the presentation video; script `scripts/capture_agent_video.py` handles capture + overlay)
3. **Diagram** – `assets/mission_diagram.png` summarizing state/action loops

Remember to record the rubric video (≤3 min, camera + screen) showcasing: problem statement, reward logic, objective, GUI playback, terminal verbose output, and concluding analysis.

## Reporting
- Use `reports/report_template.md` (already filled with headings) to draft the final PDF
- Generate plots via the notebook or `notebooks/analysis.ipynb` (optional)
- Export to PDF and attach the GitHub + video links as required by the template

## GitHub Submission
1. `git init && git remote add origin git@github.com:<student>/student_name_rl_summative.git`
2. Commit your work (`git add . && git commit -m "Initial RL summative"`)
3. Push to main (`git push origin main`)

## Troubleshooting
- Missing display? Set `SDL_VIDEODRIVER=dummy` for headless rendering (scripts already do this).
- Long training time? Use `--total-steps` to scale down locally, but document full-scale settings in the report.
- Determinism: pass `--seed` to training scripts for reproducible sweeps.

Good luck with the mission! 🌾🤖
