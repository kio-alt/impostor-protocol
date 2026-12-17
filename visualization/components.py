"""Reusable Pygame drawing components (panels, bars, buttons, cards, timeline).

Components only draw what they are given. They contain no game rules and do
not access the environment.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import pygame

from visualization import colors as C
from visualization.colors import Color, mix
from visualization.event_log import Event

FONT_FACES = "bahnschrift,segoeui,helveticaneue,helvetica,arial"
MONO_FACES = "consolas,cascadiamono,menlo,couriernew"
TEXT_CACHE_SIZE = 4000
GLOW_CACHE_SIZE = 300


class UI:
    """Fonts, cached text rendering and cached glow surfaces."""

    def __init__(self) -> None:
        self._fonts: dict[tuple[int, bool, bool], pygame.font.Font] = {}
        self._text_cache: OrderedDict[tuple, pygame.Surface] = OrderedDict()
        self._glow_cache: OrderedDict[tuple, pygame.Surface] = OrderedDict()
        # Font metrics report glyphs such as U+2192 as present even when the face
        # renders a placeholder box, so stick to ASCII/Latin-1 symbols.
        self.arrow = "->"
        self.dot = "\u00b7"

    def font(self, size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        key = (size, bold, mono)
        if key not in self._fonts:
            try:
                self._fonts[key] = pygame.font.SysFont(MONO_FACES if mono else FONT_FACES, size, bold=bold)
            except Exception:  # Fall back to the bundled default font.
                self._fonts[key] = pygame.font.Font(None, size)
        return self._fonts[key]

    def render(self, text: str, size: int, color: Color, bold: bool = False, mono: bool = False) -> pygame.Surface:
        key = (text, size, color, bold, mono)
        surface = self._text_cache.get(key)
        if surface is None:
            surface = self.font(size, bold, mono).render(text, True, color)
            self._text_cache[key] = surface
            if len(self._text_cache) > TEXT_CACHE_SIZE:
                self._text_cache.popitem(last=False)
        else:
            self._text_cache.move_to_end(key)
        return surface

    def text(
        self,
        surface: pygame.Surface,
        text: str,
        pos: tuple[float, float],
        size: int = 16,
        color: Color = C.TEXT,
        bold: bool = False,
        mono: bool = False,
        anchor: str = "topleft",
    ) -> pygame.Rect:
        rendered = self.render(text, size, color, bold, mono)
        rect = rendered.get_rect(**{anchor: (round(pos[0]), round(pos[1]))})
        surface.blit(rendered, rect)
        return rect

    def width(self, text: str, size: int, bold: bool = False, mono: bool = False) -> int:
        return self.font(size, bold, mono).size(text)[0]

    def fit(self, text: str, size: int, max_width: int, bold: bool = False) -> str:
        """Shorten ``text`` with an ellipsis so that it fits ``max_width``."""
        if self.width(text, size, bold) <= max_width:
            return text
        while text and self.width(text + "...", size, bold) > max_width:
            text = text[:-1]
        return text + "..."

    def wrap(self, text: str, size: int, max_width: int, bold: bool = False) -> list[str]:
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if self.width(candidate, size, bold) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines or [""]

    def glow(self, size: tuple[int, int], color: Color, radius: int, spread: int) -> pygame.Surface:
        """Soft outer glow for a rounded rectangle (cached)."""
        key = (size, color, radius, spread)
        surface = self._glow_cache.get(key)
        if surface is not None:
            return surface
        width, height = size
        surface = pygame.Surface((width + spread * 2, height + spread * 2), pygame.SRCALPHA)
        for i in range(spread, 0, -1):
            alpha = int(70 * (1 - i / (spread + 1)) ** 2.2)
            rect = pygame.Rect(spread - i, spread - i, width + i * 2, height + i * 2)
            pygame.draw.rect(surface, (*color, alpha), rect, width=2, border_radius=radius + i)
        self._glow_cache[key] = surface
        if len(self._glow_cache) > GLOW_CACHE_SIZE:
            self._glow_cache.popitem(last=False)
        return surface


# ---------------------------------------------------------------- primitives


def draw_glow(surface: pygame.Surface, ui: UI, rect: pygame.Rect, color: Color, strength: float, radius: int = 14) -> None:
    if strength <= 0.01:
        return
    spread = 12
    glow = ui.glow((rect.w, rect.h), color, radius, spread)
    glow.set_alpha(int(255 * min(1.0, strength)))
    surface.blit(glow, (rect.x - spread, rect.y - spread))


def draw_panel(
    surface: pygame.Surface,
    ui: UI,
    rect: pygame.Rect,
    accent: Color = C.BORDER,
    title: str | None = None,
    glow: float = 0.0,
    fill: Color = C.PANEL,
    radius: int = 14,
) -> pygame.Rect:
    """Rounded panel with optional glow and title. Returns the content rect."""
    draw_glow(surface, ui, rect, accent, glow, radius)
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    highlight = mix(fill, accent, 0.4)
    pygame.draw.line(surface, highlight, (rect.x + radius, rect.y + 2), (rect.right - radius, rect.y + 2), 1)
    pygame.draw.rect(surface, mix(fill, accent, 0.55), rect, width=1, border_radius=radius)
    if title is None:
        return rect.inflate(-28, -28)
    pygame.draw.rect(surface, accent, (rect.x + 16, rect.y + 16, 4, 16), border_radius=2)
    ui.text(surface, title, (rect.x + 28, rect.y + 14), 15, C.TEXT_DIM, bold=True)
    return pygame.Rect(rect.x + 16, rect.y + 44, rect.w - 32, rect.h - 58)


def draw_chip(
    surface: pygame.Surface,
    ui: UI,
    pos: tuple[float, float],
    text: str,
    color: Color,
    size: int = 13,
    anchor: str = "topleft",
    background: Color = C.PANEL,
) -> pygame.Rect:
    """Small rounded label ("pill")."""
    text_surface = ui.render(text, size, mix(color, C.WHITE, 0.15), bold=True)
    rect = pygame.Rect(0, 0, text_surface.get_width() + 20, text_surface.get_height() + 8)
    setattr(rect, anchor, (round(pos[0]), round(pos[1])))
    pygame.draw.rect(surface, mix(background, color, 0.2), rect, border_radius=rect.h // 2)
    pygame.draw.rect(surface, mix(background, color, 0.75), rect, width=1, border_radius=rect.h // 2)
    surface.blit(text_surface, text_surface.get_rect(center=rect.center))
    return rect


def draw_segment_bar(
    surface: pygame.Surface, ui: UI, rect: pygame.Rect, segments: int, value: float, color: Color, t: float
) -> None:
    """Segmented progress bar; ``value`` may be fractional for smooth animation."""
    gap = 10
    segment_width = (rect.w - gap * (segments - 1)) / segments
    for i in range(segments):
        segment = pygame.Rect(round(rect.x + i * (segment_width + gap)), rect.y, round(segment_width), rect.h)
        fill = max(0.0, min(1.0, value - i))
        pygame.draw.rect(surface, C.PANEL_DARK, segment, border_radius=7)
        pygame.draw.rect(surface, mix(C.PANEL_DARK, color, 0.35), segment, width=1, border_radius=7)
        if fill <= 0:
            continue
        filled = pygame.Rect(segment.x, segment.y, max(8, round(segment.w * fill)), segment.h)
        draw_glow(surface, ui, filled, color, 0.55 + 0.25 * math.sin(t * 3 + i), radius=7)
        pygame.draw.rect(surface, color, filled, border_radius=7)
        shine = mix(color, C.WHITE, 0.55)
        pygame.draw.line(surface, shine, (filled.x + 7, filled.y + 4), (filled.right - 7, filled.y + 4), 2)
        sweep_x = filled.x + (t * 90 + i * 40) % max(1, filled.w)
        pygame.draw.line(surface, mix(color, C.WHITE, 0.3), (sweep_x, filled.y + 6), (sweep_x, filled.bottom - 4), 2)


def draw_spinner(surface: pygame.Surface, center: tuple[float, float], radius: float, t: float, color: Color) -> None:
    """Rotating dot ring used as the 'agents are deciding' indicator."""
    dots = 10
    for i in range(dots):
        angle = t * 5.0 - i * (2 * math.pi / dots) * 0.75
        strength = 1 - i / dots
        x = center[0] + math.cos(angle) * radius
        y = center[1] + math.sin(angle) * radius
        pygame.draw.circle(surface, mix(C.PANEL, color, strength), (x, y), max(1.5, radius * 0.17 * (0.45 + strength)))


def draw_icon(surface: pygame.Surface, kind: str, center: tuple[float, float], size: float, color: Color) -> None:
    """Tiny vector icon for timeline events."""
    x, y = center
    s = size / 2
    if kind == "task":
        pygame.draw.lines(surface, color, False, [(x - s * 0.7, y), (x - s * 0.15, y + s * 0.6), (x + s * 0.8, y - s * 0.6)], 3)
    elif kind == "sabotage":
        points = [(x, y - s), (x + s, y + s * 0.8), (x - s, y + s * 0.8)]
        pygame.draw.polygon(surface, color, points, 2)
        pygame.draw.line(surface, color, (x, y - s * 0.3), (x, y + s * 0.25), 2)
        pygame.draw.circle(surface, color, (x, y + s * 0.55), 1.5)
    elif kind == "public_act":
        pygame.draw.polygon(surface, color, [(x, y - s), (x + s, y), (x, y + s), (x - s, y)], 2)
    elif kind == "communication":
        bubble = pygame.Rect(0, 0, s * 2, s * 1.4)
        bubble.center = (x, y - s * 0.15)
        pygame.draw.rect(surface, color, bubble, width=2, border_radius=4)
        pygame.draw.polygon(surface, color, [(x - s * 0.4, bubble.bottom - 1), (x - s * 0.7, y + s), (x, bubble.bottom - 1)])
    elif kind == "vote":
        box = pygame.Rect(0, 0, s * 1.7, s * 1.7)
        box.center = (x, y)
        pygame.draw.rect(surface, color, box, width=2, border_radius=3)
        pygame.draw.line(surface, color, (x - s * 0.45, y), (x + s * 0.45, y), 2)
    elif kind in ("outcome", "result"):
        points = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = s if i % 2 == 0 else s * 0.45
            points.append((x + math.cos(angle) * r, y + math.sin(angle) * r))
        pygame.draw.polygon(surface, color, points, 0 if kind == "outcome" else 2)
    elif kind == "progress":
        for i, h in enumerate((0.5, 0.9, 1.4)):
            pygame.draw.rect(surface, color, (x - s + i * s * 0.75, y + s * 0.8 - s * h, s * 0.5, s * h))
    elif kind == "round":
        pygame.draw.circle(surface, color, (x, y), s, 2)
        pygame.draw.circle(surface, color, (x, y), s * 0.35)
    else:
        pygame.draw.circle(surface, color, (x, y), s * 0.45)


def draw_avatar(
    surface: pygame.Surface,
    center: tuple[float, float],
    size: float,
    color: Color,
    t: float,
    phase_offset: float = 0.0,
    dim: bool = False,
) -> None:
    """Simple astronaut illustration. ``color`` is a neutral identity colour."""
    cx = center[0]
    cy = center[1] + math.sin(t * 2.0 + phase_offset) * size * 0.025
    s = size
    suit = mix(color, C.WHITE, 0.6)
    shade = mix(color, C.PANEL_DARK, 0.35)
    accent = color
    visor_color = (12, 26, 52)
    if dim:
        suit, shade, accent = mix(suit, C.PANEL, 0.6), mix(shade, C.PANEL, 0.6), mix(accent, C.PANEL, 0.6)

    pygame.draw.ellipse(surface, mix(C.PANEL, accent, 0.25), pygame.Rect(cx - s * 0.42, cy + s * 0.43, s * 0.84, s * 0.14))
    pygame.draw.rect(surface, shade, pygame.Rect(cx - s * 0.38, cy - s * 0.06, s * 0.2, s * 0.36), border_radius=int(s * 0.06))
    body = pygame.Rect(0, 0, s * 0.52, s * 0.46)
    body.midtop = (cx, cy - s * 0.06)
    pygame.draw.rect(surface, suit, body, border_radius=int(s * 0.16))
    leg_w, leg_h = s * 0.18, s * 0.16
    pygame.draw.rect(surface, suit, pygame.Rect(body.x + s * 0.04, body.bottom - s * 0.07, leg_w, leg_h), border_radius=int(s * 0.05))
    pygame.draw.rect(
        surface, suit, pygame.Rect(body.right - s * 0.04 - leg_w, body.bottom - s * 0.07, leg_w, leg_h), border_radius=int(s * 0.05)
    )
    pygame.draw.rect(surface, accent, pygame.Rect(cx - s * 0.09, body.y + s * 0.2, s * 0.18, s * 0.07), border_radius=3)
    helmet_center = (cx, cy - s * 0.2)
    pygame.draw.circle(surface, suit, helmet_center, s * 0.27)
    pygame.draw.circle(surface, accent, helmet_center, s * 0.27, 2)
    visor = pygame.Rect(0, 0, s * 0.38, s * 0.23)
    visor.center = (cx + s * 0.05, cy - s * 0.21)
    pygame.draw.ellipse(surface, visor_color, visor)
    pygame.draw.ellipse(surface, accent, visor, 2)
    glint = pygame.Rect(visor.x + visor.w * 0.56, visor.y + visor.h * 0.2, visor.w * 0.22, visor.h * 0.26)
    pygame.draw.ellipse(surface, mix(visor_color, C.WHITE, 0.75), glint)


# ---------------------------------------------------------------- widgets


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: str
    enabled: bool = True
    active: bool = False
    accent: Color = C.CYAN
    hotkey: str = ""

    def hit(self, pos: tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(pos)

    def draw(self, surface: pygame.Surface, ui: UI, mouse: tuple[int, int], t: float) -> None:
        hover = self.hit(mouse)
        if not self.enabled:
            fill, border, text_color = C.PANEL_DARK, mix(C.PANEL_DARK, C.BORDER, 0.5), C.TEXT_FAINT
        else:
            fill = mix(C.PANEL_LIGHT, self.accent, 0.38 if self.active else (0.2 if hover else 0.06))
            border = mix(C.PANEL_LIGHT, self.accent, 0.9 if (hover or self.active) else 0.5)
            text_color = C.WHITE if (hover or self.active) else C.TEXT
            if hover or self.active:
                draw_glow(surface, ui, self.rect, self.accent, 0.45 + 0.2 * math.sin(t * 4), radius=10)
        pygame.draw.rect(surface, fill, self.rect, border_radius=10)
        pygame.draw.rect(surface, border, self.rect, width=1, border_radius=10)
        ui.text(surface, self.label, self.rect.center, 15, text_color, bold=True, anchor="center")
        if self.hotkey:
            free_space = (self.rect.w - ui.width(self.label, 15, bold=True)) / 2
            if free_space > ui.width(self.hotkey, 11) + 18:
                ui.text(surface, self.hotkey, (self.rect.right - 10, self.rect.centery), 11, C.TEXT_FAINT, anchor="midright")


@dataclass
class AgentCardData:
    index: int
    color: Color
    status: str
    status_color: Color
    action_text: str
    action_color: Color
    signal_text: str
    signal_color: Color
    vote_text: str
    flash: float = 0.0  # 1.0 right after a public change, fades to 0.
    dim: bool = False


def draw_agent_card(surface: pygame.Surface, ui: UI, rect: pygame.Rect, data: AgentCardData, t: float) -> None:
    accent = data.color
    draw_panel(surface, ui, rect, accent=accent, glow=0.15 + 0.6 * data.flash, fill=C.PANEL_LIGHT, radius=16)

    text_block = 22 + 26 + 28 + 3 * 30 + 6  # name, status chip, three info rows
    avatar_size = max(44.0, min(rect.h - text_block, rect.w * 0.42, 110.0))
    avatar_center = (rect.centerx, rect.y + 14 + avatar_size * 0.55)
    draw_avatar(surface, avatar_center, avatar_size, accent, t, phase_offset=data.index * 1.7, dim=data.dim)

    y = rect.y + 22 + avatar_size
    ui.text(surface, f"AGENT {data.index}", (rect.centerx, y), 20, C.TEXT, bold=True, anchor="midtop")
    y += 26
    draw_chip(surface, ui, (rect.centerx, y), data.status, data.status_color, size=11, anchor="midtop", background=C.PANEL_LIGHT)
    y += 28

    rows = (
        ("PUBLIC ACTION", data.action_text, data.action_color),
        ("LATEST SIGNAL", data.signal_text, data.signal_color),
        ("LATEST VOTE", data.vote_text, C.TEXT),
    )
    row_height = max(30, min(38, (rect.bottom - 6 - y) // 3))
    for label, value, color in rows:
        if y + 29 > rect.bottom:
            break
        ui.text(surface, label, (rect.x + 14, y), 11, C.TEXT_FAINT, bold=True)
        ui.text(surface, ui.fit(value, 14, rect.w - 28), (rect.x + 14, y + 14), 14, color)
        y += row_height


def draw_message_card(
    surface: pygame.Surface,
    ui: UI,
    rect: pygame.Rect,
    sender: str,
    sender_color: Color,
    signal: str,
    signal_color: Color,
    target: str | None,
    flash: float,
) -> None:
    """Speech-bubble style card for one communication signal."""
    fill = mix(C.PANEL_LIGHT, signal_color, 0.08 + 0.15 * flash)
    pygame.draw.rect(surface, fill, rect, border_radius=10)
    pygame.draw.rect(surface, mix(fill, signal_color, 0.6), rect, width=1, border_radius=10)
    tail = [(rect.x + 18, rect.bottom - 1), (rect.x + 12, rect.bottom + 7), (rect.x + 28, rect.bottom - 1)]
    pygame.draw.polygon(surface, fill, tail)
    pygame.draw.rect(surface, sender_color, (rect.x, rect.y + 8, 4, rect.h - 16), border_radius=2)
    ui.text(surface, sender, (rect.x + 12, rect.y + 6), 12, sender_color, bold=True)
    chip = draw_chip(surface, ui, (rect.x + 10, rect.bottom - 6), signal, signal_color, size=12, anchor="bottomleft", background=fill)
    if target:
        ui.text(surface, ui.fit(f"{ui.arrow} {target}", 13, rect.right - chip.right - 14), (chip.right + 8, chip.centery), 13, C.TEXT, anchor="midleft")


class Timeline:
    """Scrollable list of events with fade/slide-in animation."""

    ROW_TEXT_SIZE = 14
    LINE_HEIGHT = 18

    def __init__(self) -> None:
        self.scroll = 0.0
        self.follow = True
        self._first_seen: dict[int, float] = {}
        self._wrap_cache: dict[tuple[int, int], list[str]] = {}
        self._max_scroll = 0.0

    def reset(self) -> None:
        self.scroll = 0.0
        self.follow = True
        self._first_seen.clear()
        self._wrap_cache.clear()

    def scroll_by(self, pixels: float) -> None:
        self.scroll = max(0.0, min(self._max_scroll, self.scroll + pixels))
        self.follow = self.scroll >= self._max_scroll - 2

    def draw(self, surface: pygame.Surface, ui: UI, rect: pygame.Rect, events: list[Event], t: float) -> None:
        text_width = rect.w - 56
        rows = []
        total = 0
        for event in events:
            key = (event.seq, text_width)
            if key not in self._wrap_cache:
                self._wrap_cache[key] = ui.wrap(event.text, self.ROW_TEXT_SIZE, text_width)
            lines = self._wrap_cache[key]
            height = 22 + self.LINE_HEIGHT * len(lines) + 10
            rows.append((event, lines, height))
            total += height
        self._max_scroll = max(0.0, total - rect.h)
        if self.follow:
            self.scroll += (self._max_scroll - self.scroll) * 0.25
        self.scroll = max(0.0, min(self._max_scroll, self.scroll))

        previous_clip = surface.get_clip()
        surface.set_clip(rect)
        y = rect.y - self.scroll
        for event, lines, height in rows:
            if y + height >= rect.y and y <= rect.bottom:
                self._draw_row(surface, ui, rect, y, event, lines, height, t)
            y += height
        surface.set_clip(previous_clip)
        self._draw_scrollbar(surface, rect, total)

    def _draw_row(self, surface, ui: UI, rect: pygame.Rect, y: float, event: Event, lines: list[str], height: int, t: float) -> None:
        age = t - self._first_seen.setdefault(event.seq, t)
        appear = min(1.0, age / 0.45)
        offset = (1 - appear) * 24
        color = C.EVENT_COLORS.get(event.kind.value, C.TEXT_DIM)
        strength = 0.25 + 0.75 * appear

        icon_x = rect.x + 14
        pygame.draw.line(surface, mix(C.PANEL, C.BORDER, 0.6), (icon_x, y), (icon_x, y + height), 1)
        pygame.draw.circle(surface, C.PANEL, (icon_x, y + 16), 11)
        draw_icon(surface, event.kind.value, (icon_x, y + 16), 13, mix(C.PANEL, color, strength))

        x = rect.x + 34 + offset
        if appear < 1:
            highlight = pygame.Rect(rect.x + 28, y + 2, rect.w - 30, height - 4)
            pygame.draw.rect(surface, mix(C.PANEL, color, 0.12 * (1 - appear)), highlight, border_radius=8)
        tag = f"R{event.round} {ui.dot} {event.phase}" if event.round else event.phase
        ui.text(surface, tag, (x, y + 6), 11, mix(C.PANEL, color, 0.85 * strength), bold=True)
        text_color = C.WHITE if event.kind.value == "outcome" else C.TEXT
        for i, line in enumerate(lines):
            ui.text(surface, line, (x, y + 22 + i * self.LINE_HEIGHT), self.ROW_TEXT_SIZE, mix(C.PANEL, text_color, strength))

    def _draw_scrollbar(self, surface: pygame.Surface, rect: pygame.Rect, total: float) -> None:
        if total <= rect.h:
            return
        track = pygame.Rect(rect.right - 4, rect.y, 4, rect.h)
        pygame.draw.rect(surface, C.PANEL_DARK, track, border_radius=2)
        thumb_h = max(30, rect.h * rect.h / total)
        thumb_y = rect.y + (rect.h - thumb_h) * (self.scroll / self._max_scroll if self._max_scroll else 0)
        pygame.draw.rect(surface, C.BORDER, (track.x, thumb_y, 4, thumb_h), border_radius=2)
