"""Roles, phases and the flat discrete action space.

Each round is split into three environment sub-phases, and one call to
``env.step`` resolves one sub-phase for all agents simultaneously:

    ACTION -> COMMUNICATION -> VOTE

All agents share one flat ``Discrete`` action space that contains the choices
of every phase. Each index maps to an :class:`ActionSpec` ``(phase, kind,
target)``. Only choices that belong to the current phase, and are permitted for
the agent's role, are valid. The environment exposes this as an
``action_mask`` in each agent's private observation and replaces any invalid
choice with the phase's no-op (see :func:`default_action`).

MARL design note: IPPO/MAPPO implementations usually expect one fixed
``Discrete`` space per agent plus an action mask. Giving crewmates and the
impostor the *same* space also guarantees that the structure of an agent's
policy output never reveals its role.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from environment.communication import TARGETED_SIGNALS, Signal, is_valid_signal


class Role(IntEnum):
    CREWMATE = 0
    IMPOSTOR = 1


class Phase(IntEnum):
    ACTION = 0
    COMMUNICATION = 1
    VOTE = 2


class ActionType(IntEnum):
    """Main action an agent takes in the ACTION phase of a round."""

    COMPLETE_TASK = 0  # Work on the mission (anonymous in public events).
    INVESTIGATE = 1  # Secretly observe the target's action this round.
    SABOTAGE = 2  # Impostor only. Blocks a task and raises the sabotage meter.
    SHARE_CLUE = 3  # Publicly disclose your most recent (verified) clue.
    ACCUSE = 4  # Formal, public accusation of the target.
    DEFEND = 5  # Formal, public defence of the target (may be self).
    SKIP = 6  # Do nothing.


class VoteType(IntEnum):
    VOTE = 0
    SKIP = 1


TARGETED_ACTIONS = frozenset({ActionType.INVESTIGATE, ActionType.ACCUSE, ActionType.DEFEND})
SELF_TARGET_ACTIONS = frozenset({ActionType.DEFEND})
# Actions whose actor (and target) are visible to every agent. All other actions
# are hidden; tasks and sabotage only show up as anonymous per-round counts.
PUBLIC_ACTIONS = frozenset({ActionType.SHARE_CLUE, ActionType.ACCUSE, ActionType.DEFEND})


@dataclass(frozen=True)
class ActionSpec:
    """Meaning of one index in the flat action space.

    ``kind`` is an :class:`ActionType`, :class:`Signal` or :class:`VoteType`
    depending on ``phase``. ``target`` is an agent index or ``None``.
    """

    phase: Phase
    kind: int
    target: int | None = None


def build_action_table(num_agents: int) -> list[ActionSpec]:
    """Enumerate every (phase, kind, target) choice. Index = flat action id."""
    table: list[ActionSpec] = []
    for action in ActionType:
        if action in TARGETED_ACTIONS:
            table.extend(ActionSpec(Phase.ACTION, action, t) for t in range(num_agents))
        else:
            table.append(ActionSpec(Phase.ACTION, action))
    for signal in Signal:
        if signal in TARGETED_SIGNALS:
            table.extend(ActionSpec(Phase.COMMUNICATION, signal, t) for t in range(num_agents))
        else:
            table.append(ActionSpec(Phase.COMMUNICATION, signal))
    table.extend(ActionSpec(Phase.VOTE, VoteType.VOTE, t) for t in range(num_agents))
    table.append(ActionSpec(Phase.VOTE, VoteType.SKIP))
    return table


def default_action(phase: Phase) -> ActionSpec:
    """No-op used for missing or invalid choices in ``phase``."""
    if phase == Phase.ACTION:
        return ActionSpec(Phase.ACTION, ActionType.SKIP)
    if phase == Phase.COMMUNICATION:
        return ActionSpec(Phase.COMMUNICATION, Signal.SILENT)
    return ActionSpec(Phase.VOTE, VoteType.SKIP)


def is_valid_action(spec: ActionSpec, phase: Phase, actor: int, role: Role, has_clue: bool) -> bool:
    """Return True if ``actor`` (with ``role``) may choose ``spec`` in ``phase``."""
    if spec.phase != phase:
        return False
    targets_self = spec.target == actor

    if phase == Phase.ACTION:
        action = ActionType(spec.kind)
        if action == ActionType.SABOTAGE:
            return role == Role.IMPOSTOR
        if action == ActionType.SHARE_CLUE:
            return has_clue
        if targets_self:
            return action in SELF_TARGET_ACTIONS
        return True

    if phase == Phase.COMMUNICATION:
        return is_valid_signal(Signal(spec.kind), spec.target, actor)

    return not targets_self  # Agents may vote for another agent or skip.


def describe_action(spec: ActionSpec, agent_names: list[str]) -> str:
    """Human-readable representation, e.g. ``INVESTIGATE(agent_2)``."""
    if spec.phase == Phase.ACTION:
        name = ActionType(spec.kind).name
    elif spec.phase == Phase.COMMUNICATION:
        name = Signal(spec.kind).name
    else:
        name = "VOTE" if spec.kind == VoteType.VOTE else "SKIP_VOTE"
    if spec.target is None:
        return name
    return f"{name}({agent_names[spec.target]})"
