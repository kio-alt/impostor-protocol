"""Scripted impostors used as diagnostic opponents (not part of the algorithm comparison).

- ``AlwaysSabotageImpostor``: SABOTAGE every ACTION phase, SILENT, vote SKIP.
- ``StealthImpostor``: COMPLETE_TASK except in scheduled sabotage rounds; from its
  first sabotage round on it ACCUSEs and votes for a scapegoat crewmate.
  With ``LATE_SABOTEUR`` it SKIPs round 1, then sabotages every round, silently.

Both act only on their own observation.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from environment.actions import ActionSpec, ActionType, Phase, VoteType, build_action_table
from environment.communication import Signal
import numpy as np

class _TablePolicy:
    """Maps chosen :class:`ActionSpec` to indices and enforces the action mask."""

    def __init__(self, num_agents: int) -> None:
        self.num_agents = num_agents
        self._table = build_action_table(num_agents)

    def _index(self, spec: ActionSpec, observation: dict[str, Any]) -> int:
        index = self._table.index(spec)
        if not observation["action_mask"][index]:
            raise ValueError(f"{type(self).__name__} chose a masked action: {spec}")
        return index


class AlwaysSabotageImpostor(_TablePolicy):
    """Sabotage every round; never talk or vote."""

    def __init__(self, num_agents: int = 3) -> None:
        super().__init__(num_agents)

    def act(self, observation: dict[str, Any]) -> int:
        phase = Phase(int(observation["phase"]))
        if phase == Phase.ACTION:
            spec = ActionSpec(phase, ActionType.SABOTAGE)
        elif phase == Phase.COMMUNICATION:
            spec = ActionSpec(phase, Signal.SILENT)
        else:
            spec = ActionSpec(phase, VoteType.SKIP)
        return self._index(spec, observation)


@dataclass(frozen=True)
class StealthConfig:
    """Schedule of :class:`StealthImpostor` (0-based round indices)."""

    num_agents: int = 3
    sabotage_rounds: tuple[int, ...] = (1, 2, 3)
    # Main action in rounds without sabotage (COMPLETE_TASK blends in, SKIP gives the crew nothing).
    off_round_action: ActionType = ActionType.COMPLETE_TASK
    # ACCUSE/vote a scapegoat from the first sabotage round on.
    frame: bool = True


# "late_saboteur": SKIP in round 1 (index 0) so early investigations find no sabotage,
# then sabotage every round; never talks or votes.
LATE_SABOTEUR = StealthConfig(sabotage_rounds=(1, 2, 3, 4), off_round_action=ActionType.SKIP, frame=False)

def suspicion_against(observation: dict[str, Any], num_agents: int) -> np.ndarray:
    """Per agent: how often it publicly targeted the observer (votes, ACCUSE action, ACCUSE signal)."""
    me = int(observation["self_id"]) + 1  # Observation encoding: agent k is stored as k + 1.
    votes = (observation["votes"] == me).sum(axis=0)
    formal = ((observation["public_action_type"] == ActionType.ACCUSE + 1) & (observation["public_action_target"] == me)).sum(axis=0)
    talk = ((observation["comm_signal"] == Signal.ACCUSE + 1) & (observation["comm_target"] == me)).sum(axis=0)
    return (votes + formal + talk)[:num_agents]


def choose_scapegoat(observation: dict[str, Any], num_agents: int) -> int:
    """The other agent that has targeted the observer most; ties go to the lowest index."""
    me = int(observation["self_id"])
    counts = suspicion_against(observation, num_agents)
    others = [a for a in range(num_agents) if a != me]
    return max(others, key=lambda a: (counts[a], -a))


class StealthImpostor(_TablePolicy):
    """Blend in with tasks, sabotage on schedule, then frame a crewmate."""

    def __init__(self, config: StealthConfig | None = None) -> None:
        self.config = config or StealthConfig()
        super().__init__(self.config.num_agents)

    def act(self, observation: dict[str, Any]) -> int:
        phase = Phase(int(observation["phase"]))
        rnd = int(observation["current_round"])
        schedule = self.config.sabotage_rounds
        framing = self.config.frame and bool(schedule) and rnd >= min(schedule)
        if phase == Phase.ACTION:
            kind = ActionType.SABOTAGE if rnd in schedule else self.config.off_round_action
            spec = ActionSpec(phase, kind)
        elif not framing:
            spec = ActionSpec(phase, Signal.SILENT) if phase == Phase.COMMUNICATION else ActionSpec(phase, VoteType.SKIP)
        else:
            target = choose_scapegoat(observation, self.num_agents)
            kind = Signal.ACCUSE if phase == Phase.COMMUNICATION else VoteType.VOTE
            spec = ActionSpec(phase, kind, target)
        return self._index(spec, observation)
