"""Pygame simulation viewer for The Impostor Protocol.

The renderer draws the public state supplied by :class:`GameController` and
forwards user commands to it. It contains no game rules: every number,
action, signal and vote on screen comes from the real environment.

Main loop: events -> update (autoplay timer, animations) -> draw -> flip, at
a fixed target frame rate. Autoplay uses an accumulated timer, never
``time.sleep``, so the window stays responsive.
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import sys
import traceback
from dataclasses import dataclass
from enum import Enum

import pygame

from environment import GameConfig, Phase
from environment.actions import ActionType
from environment.game import WIN_REASONS
from visualization import colors as C
from visualization.colors import mix
from visualization.components import (
    UI,
    AgentCardData,
    Button,
    Timeline,
    draw_agent_card,
    draw_avatar,
    draw_chip,
    draw_glow,
    draw_message_card,
    draw_panel,
    draw_segment_bar,
    draw_spinner,
)
from visualization.event_log import EventLog, agent_label, describe_public_act, identified_agent
from visualization.game_controller import GameController, PostGameReveal
from visualization.public_view import VOTE_SKIP, PublicView

DEFAULT_SIZE = (1440, 900)
MIN_SIZE = (1200, 760)
SPEEDS = {"SLOW": 2.2, "NORMAL": 1.2, "FAST": 0.45}  # Seconds per sub-phase.
GAME_OVER_DELAY = 1.1
MARGIN = 16

PHASE_DESCRIPTIONS = {
    Phase.ACTION: "All agents choose a main action simultaneously",
    Phase.COMMUNICATION: "All agents broadcast one structured signal",
    Phase.VOTE: "All agents vote for a suspect or skip",
}


class Screen(Enum):
    MAIN = "main"
    GAME_OVER = "game_over"
    ANALYSIS = "analysis"


@dataclass
class Layout:
    header: pygame.Rect
    status: pygame.Rect
    controls: pygame.Rect
    agents: pygame.Rect
    board: pygame.Rect
    timeline: pygame.Rect


def compute_layout(width: int, height: int) -> Layout:
    m = MARGIN
    header = pygame.Rect(m, m, width - 2 * m, 72)
    top = header.bottom + m
    content_h = height - top - m
    left_w = int(min(380, max(300, width * 0.235)))
    right_w = int(min(430, max(320, width * 0.26)))
    center_x = m + left_w + m
    center_w = width - left_w - right_w - 4 * m
    status_h = min(340, int(content_h * 0.42))
    agents_h = int(content_h * 0.42)
    return Layout(
        header=header,
        status=pygame.Rect(m, top, left_w, status_h),
        controls=pygame.Rect(m, top + status_h + m, left_w, content_h - status_h - m),
        agents=pygame.Rect(center_x, top, center_w, agents_h),
        board=pygame.Rect(center_x, top + agents_h + m, center_w, content_h - agents_h - m),
        timeline=pygame.Rect(center_x + center_w + m, top, right_w, content_h),
    )


def enable_dpi_awareness() -> None:
    """Avoid Windows bitmap-scaling the window (blurry and oversized)."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class SimulationApp:
    """Interactive viewer: owns the window, input handling and drawing."""

    def __init__(
        self,
        seed: int | None = None,
        config: GameConfig | None = None,
        speed: str = "NORMAL",
        autoplay: bool = False,
        fps: int = 60,
    ) -> None:
        self.controller = GameController(seed=seed, config=config)
        self.log = EventLog()
        self.timeline = Timeline()
        self.fps = fps
        self.speed = speed if speed in SPEEDS else "NORMAL"
        self.time = 0.0
        self.running = True
        self.buttons: list[Button] = []
        self.ui: UI | None = None
        self.window: pygame.Surface | None = None
        self._canvas: pygame.Surface | None = None
        self._background: pygame.Surface | None = None
        self._stars = [(random.random(), random.random(), random.uniform(0.2, 1.0)) for _ in range(140)]
        self._mouse_scale = (1.0, 1.0)
        self._timeline_rect = pygame.Rect(0, 0, 0, 0)
        self._start_autoplay = autoplay
        self._reset_view_state()

    # ------------------------------------------------------------- state

    def _reset_view_state(self) -> None:
        self.status = "READY"
        self.autoplay = False
        self.step_timer = 0.0
        self.screen = Screen.MAIN
        self.error: str | None = None
        self.last_step_time = -100.0
        self.game_over_time: float | None = None
        self.game_over_shown = False
        self.mission_display = 0.0
        self.sabotage_display = 0.0
        self._card_signatures: dict[int, tuple] = {}
        self._card_changed: dict[int, float] = {}
        self.log.clear()
        self.timeline.reset()
        view = self.controller.public_view
        self.log.record_episode_start(view, self.controller.seed, self.controller.episode_index)

    def restart(self, autoplay: bool = False) -> None:
        self.controller.restart()
        self._reset_view_state()
        if autoplay:
            self._set_autoplay(True)

    @property
    def interval(self) -> float:
        return SPEEDS[self.speed]

    def _set_autoplay(self, enabled: bool) -> None:
        if self.controller.is_over:
            return
        self.autoplay = enabled
        self.status = "RUNNING" if enabled else "PAUSED"
        if enabled:
            self.step_timer = self.interval * 0.6

    def step_once(self) -> None:
        """Execute exactly one ``env.step`` through the controller."""
        if self.controller.is_over:
            return
        try:
            result = self.controller.step_phase()
        except Exception as exc:  # Keep the viewer alive and show the problem.
            traceback.print_exc()
            self.error = f"Environment step failed: {exc}"
            self.autoplay = False
            self.status = "PAUSED"
            return
        self.log.record_step(result)
        self.last_step_time = self.time
        if self.controller.is_over:
            self.autoplay = False
            self.status = "GAME OVER"
            self.game_over_time = self.time
        elif self.status == "READY":
            self.status = "PAUSED"

    def perform(self, action: str) -> None:
        """Handle a UI command (from a button or a keyboard shortcut)."""
        if action == "start" and self.status == "READY":
            self._set_autoplay(True)
        elif action == "pause" and self.status == "RUNNING":
            self._set_autoplay(False)
        elif action == "resume" and self.status == "PAUSED":
            self._set_autoplay(True)
        elif action == "autoplay" and self.status in ("READY", "PAUSED", "RUNNING"):
            self._set_autoplay(not self.autoplay)
        elif action == "toggle":
            if self.status == "RUNNING":
                self.perform("pause")
            elif self.status in ("READY", "PAUSED"):
                self._set_autoplay(True)
            elif self.controller.is_over:
                self.screen = Screen.GAME_OVER
        elif action == "next" and self.status in ("READY", "PAUSED"):
            self.step_once()
        elif action == "restart":
            self.restart()
        elif action == "play_again":
            self.restart(autoplay=True)
        elif action.startswith("speed:"):
            self.speed = action.split(":", 1)[1]
            self.step_timer = min(self.step_timer, self.interval)
        elif action == "results" and self.controller.is_over:
            self.screen = Screen.GAME_OVER
        elif action == "analysis" and self.controller.is_over:
            self.screen = Screen.ANALYSIS
        elif action == "main_view":
            self.screen = Screen.MAIN

    def update(self, dt: float) -> None:
        self.time += dt
        if self.autoplay and not self.controller.is_over:
            self.step_timer -= dt
            if self.step_timer <= 0:
                self.step_once()
                self.step_timer = self.interval
        if (
            self.game_over_time is not None
            and not self.game_over_shown
            and self.time - self.game_over_time >= GAME_OVER_DELAY
        ):
            self.game_over_shown = True
            self.screen = Screen.GAME_OVER
        view = self.controller.public_view
        smoothing = min(1.0, dt * 6)
        self.mission_display += (view.mission_progress - self.mission_display) * smoothing
        self.sabotage_display += (view.sabotage_meter - self.sabotage_display) * smoothing

    # ------------------------------------------------------------- main loop

    def init_display(self) -> None:
        enable_dpi_awareness()
        # Let the click that focuses the window also press a button.
        os.environ.setdefault("SDL_MOUSE_FOCUS_CLICKTHROUGH", "1")
        pygame.init()
        pygame.display.set_caption("The Impostor Protocol - Simulation Viewer")
        info = pygame.display.Info()
        width, height = DEFAULT_SIZE
        if info.current_w > 0 and info.current_h > 0:
            width = min(width, info.current_w - 40)
            height = min(height, info.current_h - 90)
        self.window = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        self.ui = UI()
        self.clock = pygame.time.Clock()
        if self._start_autoplay:
            self._set_autoplay(True)

    def run(self, max_frames: int | None = None) -> None:
        if self.window is None:
            self.init_display()
        frames = 0
        try:
            while self.running:
                dt = min(self.clock.tick(self.fps) / 1000.0, 0.1)
                for event in pygame.event.get():
                    self.handle_event(event)
                self.update(dt)
                self.draw()
                pygame.display.flip()
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            if max_frames is None:
                pygame.quit()

    # ------------------------------------------------------------- input

    def _to_canvas(self, pos: tuple[int, int]) -> tuple[int, int]:
        return int(pos[0] * self._mouse_scale[0]), int(pos[1] * self._mouse_scale[1])

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = self._to_canvas(event.pos)
            for button in self.buttons:
                if button.hit(pos):
                    self.perform(button.action)
                    break
        elif event.type == pygame.MOUSEWHEEL:
            mouse = self._to_canvas(pygame.mouse.get_pos())
            if self.screen == Screen.MAIN and self._timeline_rect.collidepoint(mouse):
                self.timeline.scroll_by(-event.y * 48)
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event.key)
        elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
            self._background = None

    def _handle_key(self, key: int) -> None:
        shortcuts = {
            pygame.K_SPACE: "toggle",
            pygame.K_n: "next",
            pygame.K_RIGHT: "next",
            pygame.K_a: "autoplay",
            pygame.K_r: "restart",
            pygame.K_1: "speed:SLOW",
            pygame.K_2: "speed:NORMAL",
            pygame.K_3: "speed:FAST",
            pygame.K_g: "results",
            pygame.K_v: "analysis",
        }
        if key == pygame.K_ESCAPE:
            if self.screen == Screen.MAIN:
                self.running = False
            else:
                self.screen = Screen.MAIN
        elif key == pygame.K_UP:
            self.timeline.scroll_by(-60)
        elif key == pygame.K_DOWN:
            self.timeline.scroll_by(60)
        elif key in shortcuts:
            self.perform(shortcuts[key])

    # ------------------------------------------------------------- drawing

    def draw(self) -> None:
        window = pygame.display.get_surface()
        win_w, win_h = window.get_size()
        canvas_w, canvas_h = max(win_w, MIN_SIZE[0]), max(win_h, MIN_SIZE[1])
        if (canvas_w, canvas_h) == (win_w, win_h):
            canvas = window
        else:
            # Below the minimum size, draw at minimum size and scale down.
            if self._canvas is None or self._canvas.get_size() != (canvas_w, canvas_h):
                self._canvas = pygame.Surface((canvas_w, canvas_h))
            canvas = self._canvas
        self._mouse_scale = (canvas_w / max(1, win_w), canvas_h / max(1, win_h))

        self.buttons = []
        self._draw_background(canvas)
        if self.screen == Screen.ANALYSIS:
            self._draw_analysis(canvas)
        else:
            self._draw_main(canvas)
            if self.screen == Screen.GAME_OVER:
                self.buttons = []
                self._draw_game_over(canvas)

        mouse = self._to_canvas(pygame.mouse.get_pos())
        for button in self.buttons:
            button.draw(canvas, self.ui, mouse, self.time)
        if canvas is not window:
            pygame.transform.smoothscale(canvas, (win_w, win_h), window)

    def save_screenshot(self, path: str) -> None:
        pygame.image.save(pygame.display.get_surface(), path)

    def _draw_background(self, canvas: pygame.Surface) -> None:
        size = canvas.get_size()
        if self._background is None or self._background.get_size() != size:
            self._background = self._build_background(size)
        canvas.blit(self._background, (0, 0))
        width, height = size
        for x_frac, y_frac, depth in self._stars:
            x = (x_frac * width - self.time * 6 * depth) % width
            y = y_frac * height
            brightness = 0.35 + 0.35 * depth + 0.2 * math.sin(self.time * 1.5 + x_frac * 40)
            canvas.set_at((int(x), int(y)), mix(C.BG_TOP, C.TEXT, brightness * 0.7))

    @staticmethod
    def _build_background(size: tuple[int, int]) -> pygame.Surface:
        width, height = size
        surface = pygame.Surface(size)
        for y in range(height):
            pygame.draw.line(surface, mix(C.BG_TOP, C.BG_BOTTOM, y / max(1, height)), (0, y), (width, y))
        for x in range(0, width, 48):
            pygame.draw.line(surface, mix(C.BG_BOTTOM, C.GRID, 0.5), (x, 0), (x, height))
        for y in range(0, height, 48):
            pygame.draw.line(surface, mix(C.BG_BOTTOM, C.GRID, 0.5), (0, y), (width, y))
        return surface

    # ---------------------------------------------------------- main view

    def _draw_main(self, canvas: pygame.Surface) -> None:
        layout = compute_layout(*canvas.get_size())
        self._timeline_rect = layout.timeline
        self._draw_header(canvas, layout.header)
        self._draw_status_panel(canvas, layout.status)
        self._draw_controls(canvas, layout.controls)
        self._draw_agents(canvas, layout.agents)
        self._draw_board(canvas, layout.board)
        self._draw_timeline(canvas, layout.timeline)
        if self.error:
            banner = pygame.Rect(layout.board.x, layout.board.bottom - 44, layout.board.w, 36)
            pygame.draw.rect(canvas, mix(C.PANEL, C.RED, 0.35), banner, border_radius=8)
            self.ui.text(canvas, self.ui.fit(self.error, 14, banner.w - 20), (banner.x + 10, banner.centery), 14, C.WHITE, anchor="midleft")

    def _draw_header(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui, view = self.ui, self.controller.public_view
        draw_panel(canvas, ui, rect, accent=C.CYAN, glow=0.25, fill=C.PANEL)
        # Emblem.
        cx, cy = rect.x + 38, rect.centery
        points = [(cx + math.cos(a) * 18, cy + math.sin(a) * 18) for a in [i * math.pi / 3 + math.pi / 6 for i in range(6)]]
        pygame.draw.polygon(canvas, mix(C.PANEL, C.CYAN, 0.25), points)
        pygame.draw.polygon(canvas, C.CYAN, points, 2)
        pygame.draw.circle(canvas, C.CYAN, (cx, cy), 5 + 1.5 * math.sin(self.time * 3))
        ui.text(canvas, "THE IMPOSTOR PROTOCOL", (rect.x + 68, rect.y + 12), 27, C.TEXT, bold=True)
        ui.text(canvas, "MULTI-AGENT SOCIAL DEDUCTION  \u00b7  LIVE SIMULATION VIEWER", (rect.x + 70, rect.y + 46), 12, C.TEXT_DIM)

        center_x = rect.centerx + 40
        round_text = f"ROUND {view.current_round + 1} / {view.max_rounds}"
        round_chip = draw_chip(canvas, ui, (center_x - 8, rect.centery), round_text, C.CYAN, size=16, anchor="midright")
        phase_color = C.PHASE_COLORS[view.phase.name]
        phase_label = f"{view.phase.name} PHASE" + (" (FINAL)" if self.controller.is_over else "")
        phase_chip = draw_chip(canvas, ui, (center_x + 8, rect.centery), phase_label, phase_color, size=16, anchor="midleft")
        if not self.controller.is_over:
            draw_glow(canvas, ui, phase_chip, phase_color, 0.35 + 0.25 * math.sin(self.time * 3), radius=phase_chip.h // 2)
        del round_chip

        status_color = C.STATUS_COLORS[self.status]
        status_chip = draw_chip(canvas, ui, (rect.right - 20, rect.y + 14), f"    {self.status}", status_color, size=16, anchor="topright")
        pulse = 0.5 + 0.5 * math.sin(self.time * (6 if self.status == "RUNNING" else 2))
        pygame.draw.circle(canvas, mix(C.PANEL, status_color, 0.4 + 0.6 * pulse), (status_chip.x + 14, status_chip.centery), 5)
        meta = f"EPISODE {self.controller.episode_index}  \u00b7  SEED {self.controller.seed}  \u00b7  STEP {self.controller.step_count}"
        ui.text(canvas, meta, (rect.right - 22, rect.bottom - 12), 12, C.TEXT_DIM, anchor="bottomright")

    def _draw_status_panel(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui, view = self.ui, self.controller.public_view
        content = draw_panel(canvas, ui, rect, accent=C.GREEN, title="MISSION STATUS", glow=0.12)
        track_top = content.bottom - 56
        block_h = (track_top - content.y - 12) // 2
        bar_h = max(22, min(36, block_h - 52))
        y = content.y + 4
        meters = (
            ("MISSION PROGRESS", view.mission_progress, view.tasks_to_win, self.mission_display, C.GREEN),
            ("SABOTAGE METER", view.sabotage_meter, view.sabotage_threshold, self.sabotage_display, C.RED),
        )
        for label, value, maximum, shown, color in meters:
            ui.text(canvas, label, (content.x, y), 14, C.TEXT_DIM, bold=True)
            ui.text(canvas, f"{value} / {maximum}", (content.right, y - 6), 26, color, bold=True, anchor="topright")
            draw_segment_bar(canvas, ui, pygame.Rect(content.x, y + 28, content.w, bar_h), maximum, shown, color, self.time)
            y += block_h

        if not self.controller.is_over and view.sabotage_meter == view.sabotage_threshold - 1:
            blink = 0.55 + 0.45 * math.sin(self.time * 5)
            warning = ui.fit("WARNING: one more sabotage fails the mission", 13, content.w, bold=True)
            ui.text(canvas, warning, (content.x, y - 18), 13, mix(C.PANEL, C.AMBER, blink), bold=True)

        y = track_top
        pygame.draw.line(canvas, mix(C.PANEL, C.BORDER, 0.7), (content.x, y - 8), (content.right, y - 8))
        ui.text(canvas, "ROUND TRACK", (content.x, y), 13, C.TEXT_DIM, bold=True)
        ui.text(canvas, f"REMAINING AFTER THIS: {view.remaining_rounds}", (content.right, y), 12, C.TEXT_DIM, anchor="topright")
        pip_w = (content.w - 8 * (view.max_rounds - 1)) / view.max_rounds
        for i in range(view.max_rounds):
            pip = pygame.Rect(round(content.x + i * (pip_w + 8)), y + 22, round(pip_w), 18)
            if i < view.current_round:
                color = C.CYAN
            elif i == view.current_round:
                color = mix(C.PANEL, C.CYAN, 0.55 + 0.35 * math.sin(self.time * 4)) if not self.controller.is_over else C.CYAN
            else:
                color = C.PANEL_DARK
            pygame.draw.rect(canvas, color, pip, border_radius=5)
            pygame.draw.rect(canvas, mix(C.PANEL, C.CYAN, 0.5), pip, width=1, border_radius=5)
            ui.text(canvas, str(i + 1), pip.center, 11, C.PANEL_DARK if color != C.PANEL_DARK else C.TEXT_FAINT, bold=True, anchor="center")

    def _draw_controls(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui = self.ui
        content = draw_panel(canvas, ui, rect, accent=C.BLUE, title="SIMULATION CONTROL", glow=0.1)
        status, over = self.status, self.controller.is_over
        gap = 10
        button_w = (content.w - gap) // 2
        button_h = 42
        specs = [
            ("START GAME", "start", status == "READY", False, C.GREEN, "SPACE"),
            ("AUTO PLAY", "autoplay", not over, self.autoplay, C.CYAN, "A"),
            ("PAUSE", "pause", status == "RUNNING", False, C.AMBER, "SPACE"),
            ("RESUME", "resume", status == "PAUSED", False, C.GREEN, "SPACE"),
            ("NEXT PHASE", "next", status in ("READY", "PAUSED"), False, C.CYAN, "N"),
            ("RESTART", "restart", True, False, C.VIOLET, "R"),
        ]
        for i, (label, action, enabled, active, accent, key) in enumerate(specs):
            col, row = i % 2, i // 2
            button_rect = pygame.Rect(content.x + col * (button_w + gap), content.y + row * (button_h + gap), button_w, button_h)
            self.buttons.append(Button(button_rect, label, action, enabled, active, accent, key))

        y = content.y + 3 * (button_h + gap) + 6
        ui.text(canvas, "PLAYBACK SPEED", (content.x, y), 13, C.TEXT_DIM, bold=True)
        y += 20
        speed_w = (content.w - 2 * gap) // 3
        for i, (name, seconds) in enumerate(SPEEDS.items()):
            speed_rect = pygame.Rect(content.x + i * (speed_w + gap), y, speed_w, 36)
            self.buttons.append(Button(speed_rect, name, f"speed:{name}", True, self.speed == name, C.BLUE))
        y += 46
        ui.text(canvas, f"{self.interval:.2f} s per phase  \u00b7  keys 1 / 2 / 3", (content.x, y), 12, C.TEXT_FAINT)
        y += 22

        if self.autoplay:
            progress = 1 - max(0.0, self.step_timer) / self.interval
            track = pygame.Rect(content.x, y, content.w, 8)
            pygame.draw.rect(canvas, C.PANEL_DARK, track, border_radius=4)
            pygame.draw.rect(canvas, C.GREEN, (track.x, track.y, max(6, track.w * progress), track.h), border_radius=4)
            ui.text(canvas, f"NEXT STEP IN {max(0.0, self.step_timer):.1f} s", (content.x, y + 12), 12, C.TEXT_DIM)
        elif over:
            results = pygame.Rect(content.x, y, content.w, 40)
            self.buttons.append(Button(results, "VIEW RESULTS", "results", True, True, C.RED, "G"))
        else:
            ui.text(canvas, "NEXT PHASE runs exactly one env.step()", (content.x, y + 4), 12, C.TEXT_FAINT)

        hints = ["SPACE start/pause/resume   N next phase   A autoplay", "R restart   G results   V analysis   ESC back/quit"]
        for i, hint in enumerate(hints):
            hint_y = content.bottom - (len(hints) - i) * 17
            if hint_y > y + 46:
                ui.text(canvas, ui.fit(hint, 12, content.w), (content.x, hint_y), 12, C.TEXT_FAINT)

    def _draw_agents(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui, view = self.ui, self.controller.public_view
        content = draw_panel(canvas, ui, rect, accent=C.CYAN, title="CREW MANIFEST", glow=0.1)
        draw_chip(canvas, ui, (rect.right - 16, rect.y + 12), "ROLES CLASSIFIED", C.AMBER, size=11, anchor="topright")
        gap = 14
        card_w = (content.w - 2 * gap) // 3
        for i in range(view.num_agents):
            card_rect = pygame.Rect(content.x + i * (card_w + gap), content.y, card_w, content.h + 4)
            draw_agent_card(canvas, ui, card_rect, self._agent_card_data(i, view), self.time)

    def _agent_card_data(self, index: int, view: PublicView) -> AgentCardData:
        name = self.controller.agent_names[index]
        identified = identified_agent(view, view.current_round, self.controller.win_reason)
        if not self.controller.is_over:
            active = name in self.controller.active_agents
            status, status_color = ("ACTIVE", C.GREEN) if active else ("INACTIVE", C.TEXT_FAINT)
        elif identified == index:
            status, status_color = "IDENTIFIED BY VOTE", C.RED
        else:
            status, status_color = "EPISODE ENDED", C.TEXT_DIM

        action_text, action_color = "No action yet", C.TEXT_FAINT
        latest_act = view.latest_public_act(index)
        if latest_act is not None:
            round_index, act = latest_act
            if act is None:
                action_text, action_color = f"R{round_index + 1}: private action (hidden)", C.TEXT_DIM
            else:
                action_text = f"R{round_index + 1}: {describe_public_act(act).replace(' -> ', f' {self.ui.arrow} ')}"
                action_color = C.ACTION_COLORS.get(act.action.name, C.TEXT)

        signal_text, signal_color = "No signal yet", C.TEXT_FAINT
        latest_message = view.latest_message(index)
        if latest_message is not None:
            round_index, message = latest_message
            target = f" {self.ui.arrow} {agent_label(message.target)}" if message.target is not None else ""
            signal_text = f"R{round_index + 1}: {message.signal.name}{target}"
            signal_color = C.SIGNAL_COLORS[message.signal.name]

        vote_text = "No vote yet"
        latest_vote = view.latest_vote(index)
        if latest_vote is not None:
            round_index, choice = latest_vote
            vote_text = f"R{round_index + 1}: " + ("SKIP" if choice == VOTE_SKIP else agent_label(choice))

        signature = (action_text, signal_text, vote_text)
        if self._card_signatures.get(index) != signature:
            if index in self._card_signatures:
                self._card_changed[index] = self.time
            self._card_signatures[index] = signature
        flash = max(0.0, 1 - (self.time - self._card_changed.get(index, -100.0)) / 1.2)

        return AgentCardData(
            index=index,
            color=C.AGENT_COLORS[index % len(C.AGENT_COLORS)],
            status=status,
            status_color=status_color,
            action_text=action_text,
            action_color=action_color,
            signal_text=signal_text,
            signal_color=signal_color,
            vote_text=vote_text,
            flash=flash,
            dim=self.controller.is_over and identified == index,
        )

    # ------------------------------------------------------------- board

    def _draw_board(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui, view = self.ui, self.controller.public_view
        last = self.controller.last_result
        board_round = last.round_index if last is not None else view.current_round
        content = draw_panel(canvas, ui, rect, accent=C.VIOLET, title=f"ROUND {board_round + 1}  \u00b7  PHASE BOARD", glow=0.1)

        strip = pygame.Rect(content.x, content.y, content.w, 46)
        self._draw_next_strip(canvas, strip, view)

        gap = 12
        columns_top = strip.bottom + 12
        column_w = (content.w - 2 * gap) // 3
        column_h = content.bottom - columns_top + 6
        for i, phase in enumerate(Phase):
            column = pygame.Rect(content.x + i * (column_w + gap), columns_top, column_w, column_h)
            self._draw_phase_column(canvas, column, phase, board_round, view)

    def _draw_next_strip(self, canvas: pygame.Surface, strip: pygame.Rect, view: PublicView) -> None:
        ui = self.ui
        if self.controller.is_over:
            color = C.GREEN if self.controller.winner == "crewmates" else C.RED
            pygame.draw.rect(canvas, mix(C.PANEL, color, 0.18), strip, border_radius=10)
            pygame.draw.rect(canvas, mix(C.PANEL, color, 0.7), strip, width=1, border_radius=10)
            winner = "CREWMATES WIN" if self.controller.winner == "crewmates" else "IMPOSTOR WINS"
            ui.text(canvas, f"SIMULATION COMPLETE  \u00b7  {winner}", (strip.x + 16, strip.centery), 16, C.WHITE, bold=True, anchor="midleft")
            return
        color = C.PHASE_COLORS[view.phase.name]
        pygame.draw.rect(canvas, mix(C.PANEL, color, 0.1), strip, border_radius=10)
        pygame.draw.rect(canvas, mix(C.PANEL, color, 0.55), strip, width=1, border_radius=10)
        if self.autoplay:
            draw_spinner(canvas, (strip.x + 24, strip.centery), 11, self.time, color)
        else:
            pygame.draw.circle(canvas, color, (strip.x + 24, strip.centery), 6, 2)
        label = f"UP NEXT  \u00b7  ROUND {view.current_round + 1}  \u00b7  {view.phase.name}"
        ui.text(canvas, label, (strip.x + 46, strip.y + 6), 15, color, bold=True)
        detail = PHASE_DESCRIPTIONS[view.phase]
        detail += "  -  deciding..." if self.autoplay else "  -  press NEXT PHASE or AUTO PLAY"
        ui.text(canvas, ui.fit(detail, 12, strip.w - 60), (strip.x + 46, strip.y + 26), 12, C.TEXT_DIM)

    def _draw_phase_column(self, canvas: pygame.Surface, rect: pygame.Rect, phase: Phase, round_index: int, view: PublicView) -> None:
        ui = self.ui
        color = C.PHASE_COLORS[phase.name]
        resolved = {
            Phase.ACTION: view.action_resolved(round_index),
            Phase.COMMUNICATION: view.communication_resolved(round_index),
            Phase.VOTE: view.votes_resolved(round_index),
        }[phase]
        last = self.controller.last_result
        just_resolved = last is not None and last.phase == phase and last.round_index == round_index
        is_next = not self.controller.is_over and round_index == view.current_round and phase == view.phase

        flash = max(0.0, 1 - (self.time - self.last_step_time) / 1.5) if just_resolved else 0.0
        glow = 0.75 * flash + (0.25 + 0.2 * math.sin(self.time * 3) if is_next else 0.0)
        fill = mix(C.PANEL_LIGHT, color, 0.05 + 0.1 * flash)
        draw_panel(canvas, ui, rect, accent=color if (resolved or is_next) else C.BORDER, glow=glow, fill=fill, radius=12)

        ui.text(canvas, f"{phase.value + 1}", (rect.x + 14, rect.y + 10), 22, color, bold=True)
        title = phase.name if rect.w >= 210 else {Phase.COMMUNICATION: "COMMS"}.get(phase, phase.name)
        ui.text(canvas, title, (rect.x + 34, rect.y + 15), 14, C.TEXT, bold=True)
        if resolved:
            chip_text, chip_color = "DONE", color
        elif is_next:
            chip_text, chip_color = "NEXT", C.WHITE
        elif self.controller.is_over:
            chip_text, chip_color = "SKIPPED", C.TEXT_FAINT
        else:
            chip_text, chip_color = "PENDING", C.TEXT_FAINT
        draw_chip(canvas, ui, (rect.right - 10, rect.y + 12), chip_text, chip_color, size=10, anchor="topright", background=fill)

        body = pygame.Rect(rect.x + 12, rect.y + 46, rect.w - 24, rect.h - 56)
        if resolved:
            draw = {Phase.ACTION: self._draw_action_results, Phase.COMMUNICATION: self._draw_comm_results, Phase.VOTE: self._draw_vote_results}
            draw[phase](canvas, body, round_index, view, flash)
        elif is_next and self.autoplay:
            draw_spinner(canvas, (body.centerx, body.y + 46), 20, self.time, color)
            ui.text(canvas, "Agents deciding", (body.centerx, body.y + 82), 14, C.TEXT, bold=True, anchor="midtop")
            ui.text(canvas, "simultaneously", (body.centerx, body.y + 100), 13, C.TEXT_DIM, anchor="midtop")
        elif is_next:
            ui.text(canvas, "Awaiting decisions", (body.centerx, body.y + 40), 14, C.TEXT, bold=True, anchor="midtop")
            ui.text(canvas, "Press NEXT PHASE", (body.centerx, body.y + 60), 13, C.TEXT_DIM, anchor="midtop")
        elif self.controller.is_over:
            ui.text(canvas, "Not reached", (body.centerx, body.y + 40), 14, C.TEXT_FAINT, anchor="midtop")
            ui.text(canvas, "game ended earlier", (body.centerx, body.y + 58), 12, C.TEXT_FAINT, anchor="midtop")
        else:
            ui.text(canvas, "Pending", (body.centerx, body.y + 40), 14, C.TEXT_FAINT, anchor="midtop")

    def _draw_action_results(self, canvas: pygame.Surface, body: pygame.Rect, r: int, view: PublicView, flash: float) -> None:
        ui = self.ui
        sabotages = view.sabotage_events(r)
        stats = (
            ("TASK ATTEMPTS", view.task_attempts(r), C.TEXT),
            ("TASKS COMPLETED", view.tasks_completed(r), C.GREEN),
            ("SABOTAGE EVENTS", sabotages, C.RED if sabotages else C.TEXT_DIM),
        )
        y = body.y
        for label, value, color in stats:
            tile = pygame.Rect(body.x, y, body.w, 30)
            tile_fill = mix(C.PANEL_DARK, color, 0.12 if value else 0.03)
            if label == "SABOTAGE EVENTS" and sabotages:
                tile_fill = mix(tile_fill, C.RED, 0.15 * (0.5 + 0.5 * math.sin(self.time * 6)))
            pygame.draw.rect(canvas, tile_fill, tile, border_radius=7)
            ui.text(canvas, label, (tile.x + 10, tile.centery), 11, C.TEXT_DIM, bold=True, anchor="midleft")
            ui.text(canvas, str(value), (tile.right - 10, tile.centery), 18, color, bold=True, anchor="midright")
            y += 36

        y += 4
        ui.text(canvas, "PUBLIC ACTS", (body.x, y), 11, C.TEXT_FAINT, bold=True)
        y += 16
        acts = [(agent, view.public_act(r, agent)) for agent in range(view.num_agents)]
        acts = [(agent, act) for agent, act in acts if act is not None]
        if not acts:
            ui.text(canvas, "None this round", (body.x, y), 13, C.TEXT_DIM)
            y += 20
        for agent, act in acts:
            text = f"{agent_label(agent)}: {describe_public_act(act).replace(' -> ', f' {ui.arrow} ')}"
            for line in ui.wrap(text, 13, body.w)[:2]:
                if y + 16 > body.bottom - 18:
                    break
                ui.text(canvas, line, (body.x, y), 13, C.ACTION_COLORS.get(act.action.name, C.TEXT))
                y += 16
            y += 3
        ui.text(canvas, "Task & sabotage actors stay hidden", (body.x, body.bottom - 14), 11, C.TEXT_FAINT)

    def _draw_comm_results(self, canvas: pygame.Surface, body: pygame.Rect, r: int, view: PublicView, flash: float) -> None:
        ui = self.ui
        card_h = min(54, (body.h - 34) // view.num_agents - 10)
        y = body.y
        for agent in range(view.num_agents):
            message = view.message(r, agent)
            if message is None:
                continue
            card = pygame.Rect(body.x, y, body.w, card_h)
            target = agent_label(message.target) if message.target is not None else None
            draw_message_card(
                canvas,
                ui,
                card,
                agent_label(agent),
                C.AGENT_COLORS[agent % len(C.AGENT_COLORS)],
                message.signal.name,
                C.SIGNAL_COLORS[message.signal.name],
                target,
                flash,
            )
            y += card_h + 12
        warn = pygame.Rect(body.x, body.bottom - 22, body.w, 22)
        pygame.draw.rect(canvas, mix(C.PANEL, C.AMBER, 0.15), warn, border_radius=6)
        ui.text(canvas, "UNVERIFIED STATEMENTS", warn.center, 11, C.AMBER, bold=True, anchor="center")

    def _draw_vote_results(self, canvas: pygame.Surface, body: pygame.Rect, r: int, view: PublicView, flash: float) -> None:
        ui = self.ui
        y = body.y
        for agent in range(view.num_agents):
            choice = view.vote(r, agent)
            if choice is None:
                continue
            target = "SKIP" if choice == VOTE_SKIP else agent_label(choice)
            row = pygame.Rect(body.x, y, body.w, 24)
            pygame.draw.rect(canvas, C.PANEL_DARK, row, border_radius=6)
            ui.text(canvas, agent_label(agent), (row.x + 8, row.centery), 12, C.AGENT_COLORS[agent], bold=True, anchor="midleft")
            ui.text(canvas, f"{ui.arrow}  {target}", (row.right - 8, row.centery), 13, C.TEXT_DIM if choice == VOTE_SKIP else C.AMBER, bold=True, anchor="midright")
            y += 28

        y += 4
        ui.text(canvas, "VOTES RECEIVED", (body.x, y), 11, C.TEXT_FAINT, bold=True)
        y += 16
        tally = view.vote_tally(r)
        for agent, count in enumerate(tally):
            ui.text(canvas, agent_label(agent), (body.x, y), 12, C.TEXT_DIM)
            for k in range(view.num_agents):
                center = (body.x + 76 + k * 16, y + 7)
                if k < count:
                    pygame.draw.circle(canvas, C.AMBER, center, 5)
                else:
                    pygame.draw.circle(canvas, mix(C.PANEL, C.AMBER, 0.3), center, 5, 1)
            y += 18

        identified = identified_agent(view, r, self.controller.win_reason)
        result = pygame.Rect(body.x, body.bottom - 30, body.w, 30)
        if identified is not None:
            pygame.draw.rect(canvas, mix(C.PANEL, C.RED, 0.3 + 0.2 * flash), result, border_radius=7)
            ui.text(canvas, f"{agent_label(identified)} IDENTIFIED", result.center, 13, C.WHITE, bold=True, anchor="center")
        else:
            pygame.draw.rect(canvas, mix(C.PANEL, C.AMBER, 0.12), result, border_radius=7)
            ui.text(canvas, "VOTE FAILED - NOBODY OUT", result.center, 12, C.AMBER, bold=True, anchor="center")

    def _draw_timeline(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui = self.ui
        content = draw_panel(canvas, ui, rect, accent=C.CYAN, title="EVENT TIMELINE", glow=0.1)
        draw_chip(canvas, ui, (rect.right - 16, rect.y + 12), f"PUBLIC ONLY  \u00b7  {len(self.log.events)}", C.CYAN, size=11, anchor="topright")
        self._timeline_rect = content
        self.timeline.draw(canvas, ui, content, self.log.events, self.time)

    # ---------------------------------------------------------- game over

    def _draw_game_over(self, canvas: pygame.Surface) -> None:
        ui = self.ui
        reveal = self.controller.reveal()
        width, height = canvas.get_size()
        fade = 1.0
        if self.game_over_time is not None:
            fade = max(0.3, min(1.0, (self.time - self.game_over_time - GAME_OVER_DELAY) / 0.4))
        shade = pygame.Surface((width, height), pygame.SRCALPHA)
        shade.fill((2, 5, 14, int(210 * fade)))
        canvas.blit(shade, (0, 0))

        crew_won = reveal.winner == "crewmates"
        color = C.GREEN if crew_won else C.RED
        panel = pygame.Rect(0, 0, min(1000, width - 80), min(590, height - 60))
        panel.center = (width // 2, height // 2)
        draw_panel(canvas, ui, panel, accent=color, glow=0.7 + 0.25 * math.sin(self.time * 2.5), fill=C.PANEL, radius=20)

        ui.text(canvas, "MISSION REPORT", (panel.centerx, panel.y + 22), 14, C.TEXT_DIM, bold=True, anchor="midtop")
        ui.text(canvas, "CREWMATES WIN" if crew_won else "IMPOSTOR WINS", (panel.centerx, panel.y + 42), 54, color, bold=True, anchor="midtop")
        reason = WIN_REASONS.get(reveal.win_reason, reveal.win_reason)
        ui.text(canvas, reason[0].upper() + reason[1:] + ".", (panel.centerx, panel.y + 108), 18, C.TEXT, anchor="midtop")

        draw_chip(canvas, ui, (panel.centerx, panel.y + 146), "ROLES AND RETURNS REVEALED AFTER THE GAME", C.AMBER, size=12, anchor="midtop")
        self._draw_revealed_agents(canvas, pygame.Rect(panel.x + 30, panel.y + 184, panel.w - 60, 230), reveal)

        stats = (
            ("MISSION", f"{self.controller.public_view.mission_progress} / {self.controller.public_view.tasks_to_win}", C.GREEN),
            ("SABOTAGE", f"{self.controller.public_view.sabotage_meter} / {self.controller.public_view.sabotage_threshold}", C.RED),
            ("ROUNDS PLAYED", f"{reveal.rounds_played} / {self.controller.config.max_rounds}", C.CYAN),
            ("SEED", str(reveal.seed), C.TEXT_DIM),
        )
        stat_w = (panel.w - 60) // len(stats)
        for i, (label, value, stat_color) in enumerate(stats):
            x = panel.x + 30 + i * stat_w + stat_w // 2
            ui.text(canvas, label, (x, panel.y + 428), 12, C.TEXT_DIM, bold=True, anchor="midtop")
            ui.text(canvas, value, (x, panel.y + 446), 24, stat_color, bold=True, anchor="midtop")

        button_w, gap = 240, 18
        total = 3 * button_w + 2 * gap
        x = panel.centerx - total // 2
        y = panel.bottom - 70
        for i, (label, action, accent) in enumerate(
            (("VIEW GAME ANALYSIS", "analysis", C.AMBER), ("PLAY AGAIN", "play_again", C.GREEN), ("RETURN TO MAIN VIEW", "main_view", C.CYAN))
        ):
            self.buttons.append(Button(pygame.Rect(x + i * (button_w + gap), y, button_w, 46), label, action, True, False, accent))

    def _draw_revealed_agents(self, canvas: pygame.Surface, rect: pygame.Rect, reveal: PostGameReveal) -> None:
        ui = self.ui
        gap = 18
        card_w = (rect.w - 2 * gap) // len(reveal.roles)
        for i, role in enumerate(reveal.roles):
            card = pygame.Rect(rect.x + i * (card_w + gap), rect.y, card_w, rect.h)
            role_color = C.ROLE_COLORS[role.name]
            draw_panel(canvas, ui, card, accent=role_color, glow=0.25, fill=C.PANEL_LIGHT, radius=14)
            draw_avatar(canvas, (card.centerx, card.y + 58), 86, C.AGENT_COLORS[i], self.time, phase_offset=i * 1.7)
            ui.text(canvas, agent_label(i), (card.centerx, card.y + 112), 20, C.TEXT, bold=True, anchor="midtop")
            draw_chip(canvas, ui, (card.centerx, card.y + 140), role.name, role_color, size=14, anchor="midtop", background=C.PANEL_LIGHT)
            name = self.controller.agent_names[i]
            value = reveal.episode_returns[name]
            ui.text(canvas, "EPISODE RETURN", (card.centerx, card.y + 176), 11, C.TEXT_DIM, bold=True, anchor="midtop")
            ui.text(canvas, f"{value:+.1f}", (card.centerx, card.y + 192), 22, C.GREEN if value >= 0 else C.RED, bold=True, anchor="midtop")

    # ---------------------------------------------------------- analysis

    def _draw_analysis(self, canvas: pygame.Surface) -> None:
        if not self.controller.is_over:
            self.screen = Screen.MAIN
            return
        ui = self.ui
        reveal = self.controller.reveal()
        width, height = canvas.get_size()
        m = MARGIN

        header = pygame.Rect(m, m, width - 2 * m, 72)
        draw_panel(canvas, ui, header, accent=C.AMBER, glow=0.3)
        ui.text(canvas, "POST-GAME ANALYSIS", (header.x + 24, header.y + 12), 26, C.TEXT, bold=True)
        ui.text(canvas, "Revealed information - never available to the agents during play", (header.x + 26, header.y + 46), 13, C.AMBER)
        button_w = 190
        for i, (label, action, accent) in enumerate(
            (("PLAY AGAIN", "play_again", C.GREEN), ("MAIN VIEW", "main_view", C.CYAN), ("BACK TO RESULTS", "results", C.AMBER))
        ):
            button_rect = pygame.Rect(header.right - 20 - (i + 1) * (button_w + 12) + 12, header.y + 15, button_w, 42)
            self.buttons.append(Button(button_rect, label, action, True, False, accent))

        top = header.bottom + m
        summary_h = 168
        summary = pygame.Rect(m, top, int((width - 3 * m) * 0.34), summary_h)
        roles_rect = pygame.Rect(summary.right + m, top, width - summary.w - 3 * m, summary_h)
        self._draw_analysis_summary(canvas, summary, reveal)
        self._draw_analysis_roles(canvas, roles_rect, reveal)

        table_top = top + summary_h + m
        table_h = 56 + 34 * reveal.rounds_played + 20
        table = pygame.Rect(m, table_top, width - 2 * m, table_h)
        self._draw_hidden_action_table(canvas, table, reveal)

        bottom_top = table.bottom + m
        bottom_h = height - bottom_top - m
        clues = pygame.Rect(m, bottom_top, int((width - 3 * m) * 0.55), bottom_h)
        notes = pygame.Rect(clues.right + m, bottom_top, width - clues.w - 3 * m, bottom_h)
        self._draw_clues(canvas, clues, reveal)
        self._draw_logging_notes(canvas, notes)

    def _draw_analysis_summary(self, canvas: pygame.Surface, rect: pygame.Rect, reveal: PostGameReveal) -> None:
        ui, view = self.ui, self.controller.public_view
        color = C.GREEN if reveal.winner == "crewmates" else C.RED
        content = draw_panel(canvas, ui, rect, accent=color, title="OUTCOME", glow=0.2)
        ui.text(canvas, "CREWMATES WIN" if reveal.winner == "crewmates" else "IMPOSTOR WINS", (content.x, content.y), 26, color, bold=True)
        reason = WIN_REASONS.get(reveal.win_reason, reveal.win_reason)
        ui.text(canvas, ui.fit(f"Reason: {reason}", 13, content.w), (content.x, content.y + 34), 13, C.TEXT)
        lines = (
            f"Mission {view.mission_progress}/{view.tasks_to_win}   Sabotage {view.sabotage_meter}/{view.sabotage_threshold}",
            f"Rounds played {reveal.rounds_played}/{view.max_rounds}   Steps {self.controller.step_count}",
            f"Seed {reveal.seed}  (python visualize.py --seed {reveal.seed})",
        )
        for i, line in enumerate(lines):
            ui.text(canvas, ui.fit(line, 13, content.w), (content.x, content.y + 58 + i * 19), 13, C.TEXT_DIM)

    def _draw_analysis_roles(self, canvas: pygame.Surface, rect: pygame.Rect, reveal: PostGameReveal) -> None:
        ui = self.ui
        content = draw_panel(canvas, ui, rect, accent=C.AMBER, title="ROLES & EPISODE RETURNS", glow=0.1)
        draw_chip(canvas, ui, (rect.right - 16, rect.y + 12), "REVEALED POST-GAME", C.AMBER, size=11, anchor="topright")
        gap = 14
        card_w = (content.w - 2 * gap) // len(reveal.roles)
        for i, role in enumerate(reveal.roles):
            card = pygame.Rect(content.x + i * (card_w + gap), content.y, card_w, content.h + 4)
            role_color = C.ROLE_COLORS[role.name]
            pygame.draw.rect(canvas, C.PANEL_LIGHT, card, border_radius=12)
            pygame.draw.rect(canvas, mix(C.PANEL_LIGHT, role_color, 0.6), card, width=1, border_radius=12)
            draw_avatar(canvas, (card.x + 46, card.centery), 66, C.AGENT_COLORS[i], self.time, phase_offset=i * 1.7)
            ui.text(canvas, agent_label(i), (card.x + 92, card.y + 12), 18, C.TEXT, bold=True)
            draw_chip(canvas, ui, (card.x + 92, card.y + 40), role.name, role_color, size=12, background=C.PANEL_LIGHT)
            value = reveal.episode_returns[self.controller.agent_names[i]]
            ui.text(canvas, f"Return {value:+.1f}", (card.x + 92, card.y + 72), 16, C.GREEN if value >= 0 else C.RED, bold=True)
            if reveal.identified == i:
                ui.text(canvas, "Identified by vote", (card.x + 92, card.y + 94), 12, C.AMBER)

    def _draw_hidden_action_table(self, canvas: pygame.Surface, rect: pygame.Rect, reveal: PostGameReveal) -> None:
        ui, view = self.ui, self.controller.public_view
        content = draw_panel(canvas, ui, rect, accent=C.RED, title="HIDDEN ACTION LOG  (resolved ACTION-phase choices)", glow=0.1)
        draw_chip(canvas, ui, (rect.right - 16, rect.y + 12), "SECRET DURING PLAY", C.RED, size=11, anchor="topright")
        num_agents = len(reveal.roles)
        round_col = 90
        public_col = int(content.w * 0.26)
        agent_col = (content.w - round_col - public_col) // num_agents
        headers = ["ROUND"] + [f"{agent_label(i)} ({reveal.roles[i].name})" for i in range(num_agents)] + ["PUBLIC RECORD"]
        widths = [round_col] + [agent_col] * num_agents + [public_col]
        x = content.x
        for header, w in zip(headers, widths):
            ui.text(canvas, ui.fit(header, 12, w - 8), (x, content.y), 12, C.TEXT_DIM, bold=True)
            x += w
        y = content.y + 22
        for r in range(reveal.rounds_played):
            row = pygame.Rect(content.x - 6, y, content.w + 12, 30)
            pygame.draw.rect(canvas, C.PANEL_LIGHT if r % 2 == 0 else C.PANEL, row, border_radius=6)
            ui.text(canvas, f"R{r + 1}", (content.x, row.centery), 14, C.CYAN, bold=True, anchor="midleft")
            x = content.x + round_col
            for agent in range(num_agents):
                code = int(reveal.hidden_action_type[r, agent])
                if code < 0:
                    text, color = "-", C.TEXT_FAINT
                else:
                    action = ActionType(code)
                    target = int(reveal.hidden_action_target[r, agent])
                    text = action.name + (f" {ui.arrow} {agent_label(target)}" if target >= 0 else "")
                    color = C.ACTION_COLORS.get(action.name, C.TEXT)
                ui.text(canvas, ui.fit(text, 13, agent_col - 10), (x, row.centery), 13, color, bold=True, anchor="midleft")
                x += agent_col
            public = (
                f"{view.task_attempts(r)} attempts, {view.tasks_completed(r)} done, {view.sabotage_events(r)} sabotage"
                if view.action_resolved(r)
                else "-"
            )
            ui.text(canvas, ui.fit(public, 12, public_col - 6), (x, row.centery), 12, C.TEXT_DIM, anchor="midleft")
            y += 34

    def _draw_clues(self, canvas: pygame.Surface, rect: pygame.Rect, reveal: PostGameReveal) -> None:
        ui = self.ui
        content = draw_panel(canvas, ui, rect, accent=C.BLUE, title="PRIVATE CLUES  (investigation results)", glow=0.1)
        draw_chip(canvas, ui, (rect.right - 16, rect.y + 12), "PRIVATE DURING PLAY", C.BLUE, size=11, anchor="topright")
        y = content.y
        for agent in range(len(reveal.roles)):
            if y + 20 > content.bottom:
                break
            ui.text(canvas, agent_label(agent), (content.x, y), 14, C.AGENT_COLORS[agent], bold=True)
            y += 20
            clue_rounds = [r for r in range(reveal.clue_target.shape[0]) if reveal.clue_target[r, agent] >= 0]
            if not clue_rounds:
                ui.text(canvas, "No investigations this episode", (content.x + 14, y), 13, C.TEXT_FAINT)
                y += 20
            for r in clue_rounds:
                if y + 18 > content.bottom:
                    break
                target = int(reveal.clue_target[r, agent])
                seen = ActionType(int(reveal.clue_action[r, agent])).name
                line = f"R{r + 1}: investigated {agent_label(target)} {ui.arrow} saw {seen}"
                ui.text(canvas, line, (content.x + 14, y), 13, C.ACTION_COLORS.get(seen, C.TEXT))
                y += 18
            y += 6

    def _draw_logging_notes(self, canvas: pygame.Surface, rect: pygame.Rect) -> None:
        ui = self.ui
        content = draw_panel(canvas, ui, rect, accent=C.TEXT_FAINT, title="DATA NOT RECORDED BY THE ENVIRONMENT", glow=0.0)
        notes = (
            "Rewards are summed per step; the cause of each reward (task, sabotage, identification, "
            "accusation penalty) is not logged. An env-side reward-components record is needed for a breakdown.",
            "Only resolved actions are stored. Raw choices replaced by the no-op fallback are not kept "
            "(the random agents follow their masks, so here they are identical).",
            "Agents' internal observations over time are not stored; only the final game history is available.",
        )
        y = content.y
        for note in notes:
            if y + 16 > content.bottom:
                return
            pygame.draw.circle(canvas, C.TEXT_FAINT, (content.x + 3, y + 8), 2)
            for line in ui.wrap(note, 12, content.w - 14):
                if y + 16 > content.bottom:
                    return
                ui.text(canvas, line, (content.x + 12, y), 12, C.TEXT_DIM)
                y += 16
            y += 8
