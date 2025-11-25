# Video Script Guide (≤3 minutes)

## Structure for Your Presentation Video

### 1. Problem Statement (30 seconds)
**What to say:**
- "This project addresses climate-resilient crop disease management for Rwandan smallholder farmers"
- "Smallholder farmers face increasing crop losses due to late detection of plant diseases exacerbated by climate change"
- "We developed a reinforcement learning system where an autonomous agro-drone navigates terraced farmland to detect and treat disease outbreaks across 8 crop types: Banana, Cassava, Sweet Potato, Irish Potato, Maize, Beans, Rice, and Sorghum"

**What to show:**
- Brief screenshot of the environment or mission diagram

---

### 2. Agent Behavior & Objective (30 seconds)
**What to say:**
- "The agent is an autonomous drone that can move across an 8×8 grid representing terraced fields"
- "It can scan crop canopies to detect infection levels, deploy treatments when diseases are found, broadcast alerts to farmers when resources are limited, and recharge at the base station"
- "The objective is to eliminate all disease outbreaks while managing battery and treatment resources efficiently"

**What to show:**
- Point to the GUI showing the grid, agent, and different crop plots

---

### 3. Reward Structure (30 seconds)
**What to say:**
- "The reward structure combines dense shaping and sparse mission completion signals"
- "The agent receives +0.8 for moving toward disease hotspots, +65 for successful treatments, +2.5 for detecting high infection levels, and +180 for completing the mission"
- "Penalties include -0.3 per step, -4 for false treatments, and -60 for battery depletion"
- "This encourages efficient navigation, accurate disease detection, and resource management"

**What to show:**
- Terminal output or a simple diagram showing reward values

---

### 4. Run Simulation with Best Agent (60 seconds)
**What to do:**
- Run: `python -m main --algo reinforce --checkpoint models/pg/reinforce/reinforce_run_09_20251125_042703.pt --episodes 3`
- Show the GUI window with the agent moving
- Show the terminal output with episode rewards and step counts
- Point out how the agent:
  - Scans plots to detect infections
  - Moves toward hotspots
  - Deploys treatments when infections are found
  - Manages battery and returns to base when needed

**What to say:**
- "I'm now running our best-performing agent, which uses the REINFORCE algorithm"
- "As you can see, the agent efficiently navigates the field, scans for diseases, and treats infections"
- "The terminal shows episode rewards and step counts, demonstrating successful mission completion"

---

### 5. Performance Explanation (30 seconds)
**What to say:**
- "We compared four algorithms: DQN, PPO, A2C, and REINFORCE"
- "REINFORCE achieved the highest mean reward of 626.99, followed by A2C at 468.13, DQN at 241.36, and PPO at 188.24"
- "Policy-gradient methods outperformed value-based DQN, likely due to the environment's dense reward shaping"
- "The agent successfully learns to balance exploration, disease detection, and resource management"

**What to show:**
- Best models comparison plot (`assets/plots/best_models_comparison.png`)
- Or show the CSV results briefly

---

## Tips for Recording:
1. **Camera On**: Make sure your face is visible
2. **Share Entire Screen**: Show both GUI and terminal
3. **Speak Clearly**: Explain each section naturally
4. **Keep It Under 3 Minutes**: Practice timing beforehand
5. **Show Both GUI and Terminal**: Switch between them or use split screen
6. **Be Confident**: You've done the work, now explain it clearly!

## Key Points to Emphasize:
- ✅ Mission is non-generic (Rwanda crop disease, not a generic grid)
- ✅ Four algorithms compared with extensive hyperparameter tuning (10+ runs each)
- ✅ Best agent (REINFORCE) successfully completes the mission
- ✅ Clear reward structure and objective
- ✅ Real-time visualization demonstrates agent behavior

Good luck with your recording! 🎥

