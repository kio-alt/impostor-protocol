"""Heuristic Crewmate used to check game balance.

Uses only the agent's own observation:
- its own clues and the publicly shared (environment-verified) clues, and
- the public per-round sabotage counts.

Deduction (sound when the agent is a crewmate and there is one impostor):
a clue showing SABOTAGE identifies the impostor; a clue showing a non-sabotage
action in a round with a sabotage event clears that agent. If only one other
agent is left uncleared, it is the impostor.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from environment.actions import ActionSpec, ActionType, Phase, VoteType, build_action_table
from environment.communication import Signal
import numpy as np
Fact = tuple[int, int, int]  # (round, target, action type)


@dataclass(frozen=True)
class ScriptedCrewConfig:
    num_agents: int = 3
    # Investigate during the first N rounds while no impostor is known.
    investigate_rounds: int = 1


def known_facts(observation: dict[str, Any]) -> list[Fact]:
    """Verified (round, target, action) facts: own clues plus publicly shared clues."""
    facts: list[Fact] = []
    for r, (target, act) in enumerate(zip(observation["clue_target"], observation["clue_action"])):
        if target > 0:
            facts.append((r, int(target) - 1, int(act) - 1))
    rounds = observation["shared_clue_round"]
    targets, acts = observation["shared_clue_target"], observation["shared_clue_action"]
    for (r, a), clue_round in np.ndenumerate(rounds):
        if clue_round > 0:
            facts.append((int(clue_round) - 1, int(targets[r, a]) - 1, int(acts[r, a]) - 1))
    return facts


def deduce_impostor(observation: dict[str, Any], num_agents: int) -> int | None:
    """Return the impostor's index if the facts prove it, else None."""
    me = int(observation["self_id"])
    for _, target, act in known_facts(observation):
        if act == ActionType.SABOTAGE and target != me:
            return target
    suspects = set(range(num_agents)) - {me} - cleared_agents(observation)
    return suspects.pop() if len(suspects) == 1 else None


def cleared_agents(observation: dict[str, Any]) -> set[int]:
    """Agents seen doing a non-sabotage action in a round that had a sabotage event."""
    sabotage_rounds = {r for r, n in enumerate(observation["sabotage_events"]) if n > 0}
    return {
        target
        for r, target, act in known_facts(observation)
        if r in sabotage_rounds and act != ActionType.SABOTAGE
    }


def latest_unshared_clue_round(observation: dict[str, Any]) -> int | None:
    """Round of the agent's most recent clue if it has not shared it yet."""
    clue_rounds = np.flatnonzero(observation["clue_target"] > 0)
    current = int(observation["current_round"])
    clue_rounds = clue_rounds[clue_rounds < current]
    if clue_rounds.size == 0:
        return None
    latest = int(clue_rounds[-1])
    me = int(observation["self_id"])
    shared = (observation["public_action_type"][:, me] == ActionType.SHARE_CLUE + 1) & (
        observation["shared_clue_round"][:, me] == latest + 1
    )
    return None if shared.any() else latest


class TaskOnlyCrewAgent:
    """COMPLETE_TASK every round, SILENT in communication, SKIP every vote."""

    def __init__(self, num_agents: int = 3) -> None:
        self._table = build_action_table(num_agents)

    def act(self, observation: dict[str, Any]) -> int:
        phase = Phase(int(observation["phase"]))
        if phase == Phase.ACTION:
            spec = ActionSpec(phase, ActionType.COMPLETE_TASK)
        elif phase == Phase.COMMUNICATION:
            spec = ActionSpec(phase, Signal.SILENT)
        else:
            spec = ActionSpec(phase, VoteType.SKIP)
        index = self._table.index(spec)
        if not observation["action_mask"][index]:
            raise ValueError(f"Task-only crew chose a masked action: {spec}")
        return index


class ScriptedCrewAgent:
    """Investigate, share informative clues, accuse/vote the proven impostor, else do tasks."""

    def __init__(self, config: ScriptedCrewConfig | None = None, seed: int | None = None) -> None:
        self.config = config or ScriptedCrewConfig()
        self.rng = np.random.default_rng(seed)
        self._table = build_action_table(self.config.num_agents)

    def act(self, observation: dict[str, Any]) -> int:
        phase = Phase(int(observation["phase"]))
        suspect = deduce_impostor(observation, self.config.num_agents)
        if phase == Phase.ACTION:
            spec = self._main_action(observation, suspect)
        elif phase == Phase.COMMUNICATION:
            spec = ActionSpec(phase, Signal.SILENT) if suspect is None else ActionSpec(phase, Signal.ACCUSE, suspect)
        else:
            spec = ActionSpec(phase, VoteType.SKIP) if suspect is None else ActionSpec(phase, VoteType.VOTE, suspect)
        index = self._table.index(spec)
        if not observation["action_mask"][index]:
            raise ValueError(f"Scripted crew chose a masked action: {spec}")
        return index

    def _main_action(self, observation: dict[str, Any], suspect: int | None) -> ActionSpec:
        clue_round = latest_unshared_clue_round(observation)
        if clue_round is not None and observation["sabotage_events"][clue_round] > 0:
            return ActionSpec(Phase.ACTION, ActionType.SHARE_CLUE)
        target = self._investigation_target(observation, suspect)
        if target is not None:
            return ActionSpec(Phase.ACTION, ActionType.INVESTIGATE, target)
        return ActionSpec(Phase.ACTION, ActionType.COMPLETE_TASK)

    def _others(self, observation: dict[str, Any]) -> list[int]:
        me = int(observation["self_id"])
        return [a for a in range(self.config.num_agents) if a != me]

    def _investigation_target(self, observation: dict[str, Any], suspect: int | None) -> int | None:
        """Whom to INVESTIGATE this ACTION phase, or None to COMPLETE_TASK."""
        if suspect is None and int(observation["current_round"]) < self.config.investigate_rounds:
            return int(self.rng.choice(self._others(observation)))
        return None


@dataclass(frozen=True)
class SplitCrewConfig(ScriptedCrewConfig):
    """:class:`SplitCrewAgent` settings; ``investigate_rounds`` is the unconditional opening."""

    investigate_prob: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.investigate_prob <= 1.0:
            raise ValueError("investigate_prob must be in [0, 1]")


class SplitCrewAgent(ScriptedCrewAgent):
    """Like :class:`ScriptedCrewAgent`, but investigates randomly so the crew splits its work.

    Opening rounds: INVESTIGATE with ``investigate_prob``, else COMPLETE_TASK.
    Later: only once a sabotage event was seen and no impostor is proven, INVESTIGATE
    (preferring uncleared agents) with ``investigate_prob``, else COMPLETE_TASK.
    """

    config: SplitCrewConfig

    def __init__(self, config: SplitCrewConfig | None = None, seed: int | None = None) -> None:
        super().__init__(config or SplitCrewConfig(), seed)

    def _investigation_target(self, observation: dict[str, Any], suspect: int | None) -> int | None:
        if suspect is not None:
            return None
        opening = int(observation["current_round"]) < self.config.investigate_rounds
        if not opening and not (observation["sabotage_events"] > 0).any():
            return None
        if self.rng.random() >= self.config.investigate_prob:
            return None
        others = self._others(observation)
        cleared = cleared_agents(observation)
        candidates = [a for a in others if a not in cleared] or others
        return int(self.rng.choice(candidates))
