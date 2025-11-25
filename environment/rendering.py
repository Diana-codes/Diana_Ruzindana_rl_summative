"""Pygame renderer for the Rwanda crop-disease mitigation environment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pygame

from .custom_env import MissionConfig, MissionState, PlotCell


@dataclass
class RenderConfig:
    cell_size: int = 60
    margin: int = 36
    font_size: int = 18
    background_color: Tuple[int, int, int] = (18, 24, 32)
    grid_color: Tuple[int, int, int] = (46, 59, 80)
    agent_color: Tuple[int, int, int] = (255, 255, 255)
    base_color: Tuple[int, int, int] = (102, 217, 239)
    infection_overlay: Tuple[int, int, int] = (220, 64, 47)


class MissionRenderer:
    """Handles pygame rendering, optionally returning RGB frames."""

    def __init__(self, config: MissionConfig, render_config: Optional[RenderConfig] = None):
        pygame.init()
        self.config = config
        self.render_cfg = render_config or RenderConfig()
        grid_w, grid_h = config.grid_size
        width = grid_w * self.render_cfg.cell_size + self.render_cfg.margin * 2
        height = grid_h * self.render_cfg.cell_size + self.render_cfg.margin * 2 + 90
        self.surface = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Rwanda Crop Surveillance Mission")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", self.render_cfg.font_size)

    def draw(self, state: MissionState, mode: str = "human"):
        self.surface.fill(self.render_cfg.background_color)
        self._draw_plots(state.plots)
        self._draw_base()
        self._draw_agent(state.agent_pos)
        self._draw_status_panel(state)

        pygame.display.flip()
        self.clock.tick(15)

        if mode == "rgb_array":
            frame = pygame.surfarray.array3d(self.surface)
            return np.transpose(frame, (1, 0, 2))
        return None

    def close(self):
        pygame.display.quit()
        pygame.quit()

    # ----------------------- Drawing helpers ----------------------------
    def _plot_rect(self, coord: Tuple[int, int]) -> pygame.Rect:
        i, j = coord
        cs = self.render_cfg.cell_size
        return pygame.Rect(
            self.render_cfg.margin + j * cs,
            self.render_cfg.margin + i * cs,
            cs,
            cs,
        )

    def _draw_plots(self, plots: Dict[Tuple[int, int], PlotCell]):
        for coord, cell in plots.items():
            rect = self._plot_rect(coord)
            pygame.draw.rect(self.surface, cell.crop.color, rect)
            pygame.draw.rect(self.surface, self.render_cfg.grid_color, rect, width=1)

            if cell.infection_level > 0.05:
                alpha = np.clip(cell.infection_level, 0.05, 1.0)
                overlay_color = tuple(
                    int((1 - alpha) * base + alpha * self.render_cfg.infection_overlay[idx])
                    for idx, base in enumerate(cell.crop.color)
                )
                inner_rect = rect.inflate(-rect.width * 0.2, -rect.height * 0.2)
                pygame.draw.rect(self.surface, overlay_color, inner_rect, border_radius=4)

    def _draw_agent(self, position: Tuple[int, int]):
        rect = self._plot_rect(position).inflate(-self.render_cfg.cell_size * 0.4, -self.render_cfg.cell_size * 0.4)
        pygame.draw.rect(self.surface, self.render_cfg.agent_color, rect, border_radius=8)
        nose = pygame.Rect(rect.centerx - 4, rect.y - 6, 8, 10)
        pygame.draw.rect(self.surface, (255, 215, 0), nose, border_radius=3)

    def _draw_base(self):
        rect = self._plot_rect((0, 0)).inflate(-self.render_cfg.cell_size * 0.1, -self.render_cfg.cell_size * 0.1)
        pygame.draw.rect(self.surface, self.render_cfg.base_color, rect, border_radius=10)

    def _draw_status_panel(self, state: MissionState):
        grid_w, grid_h = self.config.grid_size
        cs = self.render_cfg.cell_size
        panel_rect = pygame.Rect(
            self.render_cfg.margin,
            self.render_cfg.margin * 2 + grid_h * cs,
            grid_w * cs,
            80,
        )
        pygame.draw.rect(self.surface, (28, 36, 52), panel_rect, border_radius=8)

        plot = state.plots[state.agent_pos]
        active_outbreaks = sum(
            cell.infection_level >= self.config.outbreak_threshold for cell in state.plots.values()
        )
        status_lines = [
            f"Crop: {plot.crop.name} | Disease risk: {plot.infection_level:.2f} | Last scan: {state.last_scan_confidence:.2f}",
            f"Battery: {state.battery:.0f}/{self.config.max_battery} | Treatments: {state.treatments_left}/{self.config.max_treatments}",
            f"Humidity: {state.humidity:.2f} | Temp: {state.temperature:.2f} | Outbreaks: {active_outbreaks} | Steps: {state.steps}",
        ]
        for idx, line in enumerate(status_lines):
            overlay = self.font.render(line, True, (235, 235, 235))
            self.surface.blit(overlay, (panel_rect.x + 12, panel_rect.y + 8 + idx * 22))
