"""Structured (categorical) communication for The Impostor Protocol.

Agents never exchange natural language. During the COMMUNICATION phase every
agent emits exactly one signal, optionally aimed at a target agent. Signals are
*cheap talk*: the environment records them in the public communication history
but never checks whether their content is true. A crewmate and the impostor can
emit exactly the same signals, so deception and deception detection have to be
learned from behaviour, not read off the message channel.
"""

from __future__ import annotations

from enum import IntEnum


class Signal(IntEnum):
    """Categorical communication signals.

    Meaning of each signal (claims are never verified by the environment):

    - SHARE(target):    "target completed a task this round" (target may be self).
    - ACCUSE(target):   "target is the impostor".
    - DEFEND(target):   "target is not the impostor" (target may be self).
    - AGREE(target):    "I agree with target's latest public statement".
    - DISAGREE(target): "I disagree with target's latest public statement".
    - SILENT:           no message (no target).
    """

    SHARE = 0
    ACCUSE = 1
    DEFEND = 2
    AGREE = 3
    DISAGREE = 4
    SILENT = 5


TARGETED_SIGNALS = frozenset(set(Signal) - {Signal.SILENT})
SELF_TARGET_SIGNALS = frozenset({Signal.SHARE, Signal.DEFEND})


def is_valid_signal(signal: Signal, target: int | None, speaker: int) -> bool:
    """Return True if ``speaker`` may emit ``signal`` aimed at ``target``."""
    if signal not in TARGETED_SIGNALS:
        return target is None
    if target is None:
        return False
    if target == speaker:
        return signal in SELF_TARGET_SIGNALS
    return True


def describe_signal(signal: Signal, target_name: str | None) -> str:
    """Human-readable representation of a signal, e.g. ``ACCUSE(agent_2)``."""
    if target_name is None:
        return signal.name
    return f"{signal.name}({target_name})"
