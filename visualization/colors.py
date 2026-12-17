"""Centralised colour palette for the spaceship control-room theme."""

from __future__ import annotations

Color = tuple[int, int, int]

BG_TOP: Color = (5, 9, 22)
BG_BOTTOM: Color = (9, 17, 38)
GRID: Color = (16, 30, 58)
PANEL: Color = (12, 21, 43)
PANEL_LIGHT: Color = (19, 33, 64)
PANEL_DARK: Color = (8, 14, 30)
BORDER: Color = (38, 72, 120)

CYAN: Color = (0, 214, 255)
BLUE: Color = (64, 132, 255)
GREEN: Color = (46, 232, 140)
RED: Color = (255, 72, 96)
AMBER: Color = (255, 178, 54)
VIOLET: Color = (168, 124, 255)

TEXT: Color = (226, 237, 255)
TEXT_DIM: Color = (134, 154, 190)
TEXT_FAINT: Color = (78, 96, 130)
WHITE: Color = (255, 255, 255)

# Neutral per-agent identity colours. They deliberately carry no role meaning.
AGENT_COLORS: tuple[Color, ...] = ((86, 196, 255), (176, 140, 255), (255, 138, 196))

PHASE_COLORS: dict[str, Color] = {"ACTION": CYAN, "COMMUNICATION": VIOLET, "VOTE": AMBER}

STATUS_COLORS: dict[str, Color] = {"READY": CYAN, "RUNNING": GREEN, "PAUSED": AMBER, "GAME OVER": RED}

SIGNAL_COLORS: dict[str, Color] = {
    "SHARE": CYAN,
    "ACCUSE": RED,
    "DEFEND": GREEN,
    "AGREE": (90, 220, 200),
    "DISAGREE": AMBER,
    "SILENT": TEXT_FAINT,
}

ACTION_COLORS: dict[str, Color] = {
    "COMPLETE_TASK": GREEN,
    "INVESTIGATE": BLUE,
    "SABOTAGE": RED,
    "SHARE_CLUE": CYAN,
    "ACCUSE": AMBER,
    "DEFEND": (90, 220, 200),
    "SKIP": TEXT_FAINT,
}

ROLE_COLORS: dict[str, Color] = {"CREWMATE": CYAN, "IMPOSTOR": RED}

EVENT_COLORS: dict[str, Color] = {
    "system": TEXT_DIM,
    "round": CYAN,
    "action": BLUE,
    "task": GREEN,
    "sabotage": RED,
    "public_act": AMBER,
    "communication": VIOLET,
    "vote": AMBER,
    "result": (255, 210, 120),
    "progress": GREEN,
    "outcome": WHITE,
}


def mix(a: Color, b: Color, t: float) -> Color:
    """Linear blend from ``a`` (t=0) to ``b`` (t=1)."""
    t = max(0.0, min(1.0, t))
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))
