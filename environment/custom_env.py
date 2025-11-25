"""Rwandan crop-disease mitigation environment for RL experiments."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class CropSpec:
    name: str
    disease: str
    humidity_pref: float
    temp_pref: float
    spread_rate: float
    color: Tuple[int, int, int]


CROP_LIBRARY: List[CropSpec] = [
    CropSpec("Banana", "BXW", 0.7, 0.65, 0.12, (245, 205, 66)),
    CropSpec("Cassava", "CBSD", 0.35, 0.6, 0.08, (200, 160, 120)),
    CropSpec("Sweet Potato", "SPVD", 0.45, 0.55, 0.07, (227, 111, 30)),
    CropSpec("Irish Potato", "Late Blight", 0.55, 0.5, 0.11, (210, 220, 225)),
    CropSpec("Maize", "MLN", 0.4, 0.65, 0.09, (252, 227, 138)),
    CropSpec("Beans", "Anthracnose", 0.5, 0.55, 0.1, (150, 83, 45)),
    CropSpec("Rice", "Rice Blast", 0.8, 0.7, 0.13, (120, 200, 120)),
    CropSpec("Sorghum", "Smut", 0.3, 0.6, 0.06, (133, 94, 66)),
]


@dataclass
class PlotCell:
    coord: Tuple[int, int]
    crop: CropSpec
    infection_level: float = 0.0
    last_scan_score: float = 0.0


@dataclass
class MissionConfig:
    grid_size: Tuple[int, int] = (8, 8)
    max_battery: float = 120.0
    max_treatments: int = 4
    max_steps: int = 200
    initial_outbreaks: int = 6
    outbreak_threshold: float = 0.4
    spawn_chance: float = 0.08
    penalty_step: float = -0.3
    penalty_low_scan: float = -0.2
    penalty_false_treatment: float = -4.0
    penalty_alert_spam: float = -1.0
    penalty_battery_depleted: float = -60.0
    penalty_move_away: float = -0.8
    bonus_move_towards: float = 0.8
    reward_scan_high: float = 2.5
    reward_treatment: float = 65.0
    reward_alert_helpful: float = 8.0
    reward_mission_complete: float = 180.0


@dataclass
class MissionState:
    agent_pos: Tuple[int, int]
    battery: float
    treatments_left: int
    steps: int
    humidity: float
    temperature: float
    plots: Dict[Tuple[int, int], PlotCell]
    alerts_sent: int = 0
    last_scan_confidence: float = 0.0
    last_hotspot_distance: float = 0.0
    initial_outbreaks: int = 0


class RwandanFarmEnv(gym.Env):
    """Mission environment for climate-resilient crop surveillance."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    MOVE_ACTIONS: Dict[int, Tuple[int, int]] = {
        0: (-1, 0),  # north
        1: (1, 0),   # south
        2: (0, -1),  # west
        3: (0, 1),   # east
    }

    ACTION_NAMES = {
        0: "move_north",
        1: "move_south",
        2: "move_west",
        3: "move_east",
        4: "scan_canopy",
        5: "deploy_treatment",
        6: "broadcast_alert",
        7: "recharge_refill",
    }

    def __init__(self, config: Optional[MissionConfig] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.config = config or MissionConfig()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(self.ACTION_NAMES))
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(12,), dtype=np.float32)
        self._rng = random.Random()
        self.state: Optional[MissionState] = None
        self._viewer = None

    # --------------------------- Gym API ---------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        plots = self._generate_plots()
        self._seed_outbreaks(plots)
        humidity = self._rng.uniform(0.4, 0.8)
        temperature = self._rng.uniform(0.45, 0.75)
        agent_pos = (0, 0)
        battery = float(self.config.max_battery)
        treatments = self.config.max_treatments
        hotspot_distance = self._nearest_hotspot_distance(agent_pos, plots)

        self.state = MissionState(
            agent_pos=agent_pos,
            battery=battery,
            treatments_left=treatments,
            steps=0,
            humidity=humidity,
            temperature=temperature,
            plots=plots,
            alerts_sent=0,
            last_scan_confidence=0.0,
            last_hotspot_distance=hotspot_distance,
            initial_outbreaks=self._active_outbreaks(plots),
        )

        observation = self._get_observation()
        info = self._get_info()
        return observation, info

    def step(self, action: int):
        assert self.state is not None, "Call reset before step"
        assert self.action_space.contains(action), f"Invalid action {action}"

        reward = self.config.penalty_step
        terminated = False
        truncated = False

        if action in self.MOVE_ACTIONS:
            reward += self._handle_movement(action)
        elif action == 4:
            reward += self._handle_scan()
        elif action == 5:
            reward += self._handle_treatment()
        elif action == 6:
            reward += self._handle_alert()
        elif action == 7:
            reward += self._handle_recharge()

        self.state.steps += 1
        self.state.battery -= 1.0
        self._update_weather()
        self._progress_infections()

        if self.state.battery <= 0:
            reward += self.config.penalty_battery_depleted
            terminated = True

        active = self._active_outbreaks(self.state.plots)
        if active == 0:
            reward += self.config.reward_mission_complete
            terminated = True

        if self.state.steps >= self.config.max_steps:
            truncated = True

        observation = self._get_observation()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def render(self):
        from .rendering import MissionRenderer

        if self._viewer is None:
            self._viewer = MissionRenderer(self.config)
        assert self.state is not None
        return self._viewer.draw(self.state, mode=self.render_mode or "human")

    def close(self):
        if self._viewer:
            self._viewer.close()
            self._viewer = None

    # ------------------------ Action handlers ---------------------------
    def _handle_movement(self, action: int) -> float:
        dx, dy = self.MOVE_ACTIONS[action]
        x, y = self.state.agent_pos
        grid_h, grid_w = self.config.grid_size
        new_x = int(np.clip(x + dx, 0, grid_h - 1))
        new_y = int(np.clip(y + dy, 0, grid_w - 1))
        new_pos = (new_x, new_y)
        self.state.agent_pos = new_pos

        new_distance = self._nearest_hotspot_distance(new_pos, self.state.plots)
        reward = 0.0
        if math.isfinite(new_distance) and math.isfinite(self.state.last_hotspot_distance):
            if new_distance + 1e-3 < self.state.last_hotspot_distance:
                reward += self.config.bonus_move_towards
            elif new_distance - 1e-3 > self.state.last_hotspot_distance:
                reward += self.config.penalty_move_away
        self.state.last_hotspot_distance = new_distance
        return reward

    def _handle_scan(self) -> float:
        plot = self.state.plots[self.state.agent_pos]
        noise = self._rng.uniform(-0.05, 0.05)
        confidence = float(np.clip(plot.infection_level + noise, 0.0, 1.0))
        plot.last_scan_score = confidence
        self.state.last_scan_confidence = confidence
        if confidence >= self.config.outbreak_threshold:
            return self.config.reward_scan_high * confidence
        return self.config.penalty_low_scan

    def _handle_treatment(self) -> float:
        plot = self.state.plots[self.state.agent_pos]
        if self.state.treatments_left <= 0:
            return self.config.penalty_false_treatment
        if plot.infection_level < self.config.outbreak_threshold:
            self.state.treatments_left -= 1
            return self.config.penalty_false_treatment
        self.state.treatments_left -= 1
        drop = self._rng.uniform(0.5, 0.8)
        plot.infection_level = float(np.clip(plot.infection_level - drop, 0.0, 1.0))
        return self.config.reward_treatment

    def _handle_alert(self) -> float:
        plot = self.state.plots[self.state.agent_pos]
        self.state.alerts_sent += 1
        if plot.infection_level >= self.config.outbreak_threshold and self.state.treatments_left == 0:
            return self.config.reward_alert_helpful
        return self.config.penalty_alert_spam

    def _handle_recharge(self) -> float:
        if self.state.agent_pos != (0, 0):
            return -2.0
        self.state.battery = float(self.config.max_battery)
        self.state.treatments_left = self.config.max_treatments
        return 4.0

    # --------------------------- Dynamics -------------------------------
    def _generate_plots(self) -> Dict[Tuple[int, int], PlotCell]:
        grid_h, grid_w = self.config.grid_size
        plots: Dict[Tuple[int, int], PlotCell] = {}
        for i in range(grid_h):
            for j in range(grid_w):
                crop = self._sample_crop(i)
                plots[(i, j)] = PlotCell(coord=(i, j), crop=crop, infection_level=0.0)
        return plots

    def _sample_crop(self, row: int) -> CropSpec:
        grid_h, _ = self.config.grid_size
        altitude = row / max(1, grid_h - 1)
        if altitude < 0.25:
            pool = [spec for spec in CROP_LIBRARY if spec.name in {"Rice", "Banana"}]
        elif altitude < 0.55:
            pool = [spec for spec in CROP_LIBRARY if spec.name in {"Banana", "Beans", "Cassava", "Maize"}]
        elif altitude < 0.8:
            pool = [spec for spec in CROP_LIBRARY if spec.name in {"Irish Potato", "Beans", "Sweet Potato", "Maize"}]
        else:
            pool = [spec for spec in CROP_LIBRARY if spec.name in {"Irish Potato", "Beans", "Sweet Potato", "Sorghum"}]
        return self._rng.choice(pool)

    def _seed_outbreaks(self, plots: Dict[Tuple[int, int], PlotCell]) -> None:
        cells = list(plots.keys())
        self._rng.shuffle(cells)
        for coord in cells[: self.config.initial_outbreaks]:
            plots[coord].infection_level = self._rng.uniform(0.5, 0.9)

    def _update_weather(self) -> None:
        drift_h = self._rng.uniform(-0.03, 0.03)
        drift_t = self._rng.uniform(-0.025, 0.025)
        self.state.humidity = float(np.clip(self.state.humidity + drift_h, 0.2, 0.95))
        self.state.temperature = float(np.clip(self.state.temperature + drift_t, 0.3, 0.9))

    def _progress_infections(self) -> None:
        for plot in self.state.plots.values():
            humidity_delta = max(0.0, self.state.humidity - plot.crop.humidity_pref)
            temp_delta = max(0.0, self.state.temperature - plot.crop.temp_pref)
            growth = plot.crop.spread_rate * (0.6 * humidity_delta + 0.4 * temp_delta)
            decay = 0.015 if plot.infection_level < 0.3 else 0.0
            plot.infection_level = float(np.clip(plot.infection_level + growth - decay, 0.0, 1.0))
        if self._rng.random() < self.config.spawn_chance:
            coord = self._rng.choice(list(self.state.plots.keys()))
            plot = self.state.plots[coord]
            plot.infection_level = max(plot.infection_level, self._rng.uniform(0.4, 0.85))

    # --------------------------- Helpers --------------------------------
    def _nearest_hotspot_distance(
        self, pos: Tuple[int, int], plots: Dict[Tuple[int, int], PlotCell]
    ) -> float:
        hotspots = [coord for coord, cell in plots.items() if cell.infection_level >= self.config.outbreak_threshold]
        if not hotspots:
            return float("inf")
        distances = [math.dist(pos, coord) for coord in hotspots]
        return min(distances)

    def _active_outbreaks(self, plots: Dict[Tuple[int, int], PlotCell]) -> int:
        return sum(cell.infection_level >= self.config.outbreak_threshold for cell in plots.values())

    def _get_observation(self) -> np.ndarray:
        grid_h, grid_w = self.config.grid_size
        x, y = self.state.agent_pos
        plot = self.state.plots[self.state.agent_pos]
        crop_index = next(i for i, spec in enumerate(CROP_LIBRARY) if spec.name == plot.crop.name)
        outbreaks = self._active_outbreaks(self.state.plots)
        obs = np.array(
            [
                x / max(1, grid_h - 1),
                y / max(1, grid_w - 1),
                crop_index / (len(CROP_LIBRARY) - 1),
                plot.infection_level,
                self.state.last_scan_confidence,
                self.state.battery / self.config.max_battery,
                self.state.treatments_left / max(1, self.config.max_treatments),
                self.state.humidity,
                self.state.temperature,
                self.state.steps / self.config.max_steps,
                outbreaks / max(1, self.state.initial_outbreaks),
                min(1.0, self.state.alerts_sent / 10.0),
            ],
            dtype=np.float32,
        )
        return obs

    def _get_info(self) -> Dict[str, float]:
        return {
            "steps": self.state.steps,
            "battery": self.state.battery,
            "treatments_left": self.state.treatments_left,
            "humidity": self.state.humidity,
            "temperature": self.state.temperature,
            "active_outbreaks": self._active_outbreaks(self.state.plots),
        }
