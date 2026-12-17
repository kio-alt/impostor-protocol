"""Public (spectator) view decoded from an agent observation.

The viewer must only show information that every agent can see. All public
fields of an observation are identical for every agent, so the public view is
built from one observation by copying *only* the public keys. Private keys
(``own_role``, ``clue_*``, ``own_action_*``, ``action_mask``, ``self_id``) are
never copied.

Observation encoding (see ``environment/observations.py``): categorical
histories use ``0`` for "nothing recorded" and ``k + 1`` for category/agent
``k``. In ``votes``, ``num_agents + 1`` means "skip".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from environment.actions import ActionType, Phase
from environment.communication import Signal

PUBLIC_KEYS = (
    "phase",
    "current_round",
    "remaining_rounds",
    "mission_progress",
    "sabotage_meter",
    "task_attempts",
    "tasks_completed",
    "sabotage_events",
    "public_action_type",
    "public_action_target",
    "shared_clue_round",
    "shared_clue_target",
    "shared_clue_action",
    "comm_signal",
    "comm_target",
    "votes",
)

VOTE_SKIP = -1


@dataclass(frozen=True)
class PublicAct:
    """A publicly visible ACTION-phase act (SHARE_CLUE, ACCUSE or DEFEND)."""

    action: ActionType
    target: int | None
    clue_round: int | None = None
    clue_target: int | None = None
    clue_action: ActionType | None = None


@dataclass(frozen=True)
class Message:
    """One structured communication signal (unverified cheap talk)."""

    signal: Signal
    target: int | None


@dataclass(frozen=True)
class PublicView:
    """Snapshot of all public information after a reset or a step."""

    num_agents: int
    max_rounds: int
    tasks_to_win: int
    sabotage_threshold: int
    terminated: bool
    phase: Phase
    current_round: int
    remaining_rounds: int
    mission_progress: int
    sabotage_meter: int
    arrays: Mapping[str, np.ndarray]

    @classmethod
    def from_observation(
        cls,
        observation: Mapping[str, Any],
        *,
        num_agents: int,
        max_rounds: int,
        tasks_to_win: int,
        sabotage_threshold: int,
        terminated: bool,
    ) -> PublicView:
        public = {key: np.array(observation[key]).copy() for key in PUBLIC_KEYS}
        return cls(
            num_agents=num_agents,
            max_rounds=max_rounds,
            tasks_to_win=tasks_to_win,
            sabotage_threshold=sabotage_threshold,
            terminated=terminated,
            phase=Phase(int(public["phase"])),
            current_round=int(public["current_round"]),
            remaining_rounds=int(public["remaining_rounds"]),
            mission_progress=int(public["mission_progress"]),
            sabotage_meter=int(public["sabotage_meter"]),
            arrays={key: value for key, value in public.items() if value.ndim > 0},
        )

    # ------------------------------------------------------------ phases

    def action_resolved(self, round_index: int) -> bool:
        """True once the ACTION phase of ``round_index`` has been resolved.

        Task counts can legitimately be 0, so this is derived from the phase
        pointer. When the game ends during an ACTION phase the environment
        keeps ``phase == ACTION``, hence the ``terminated`` check.
        """
        if round_index < self.current_round:
            return True
        if round_index > self.current_round:
            return False
        return self.phase != Phase.ACTION or self.terminated

    def communication_resolved(self, round_index: int) -> bool:
        return bool(self.arrays["comm_signal"][round_index].any())

    def votes_resolved(self, round_index: int) -> bool:
        return bool(self.arrays["votes"][round_index].any())

    # ------------------------------------------------------------ decoding

    def task_attempts(self, round_index: int) -> int:
        return int(self.arrays["task_attempts"][round_index])

    def tasks_completed(self, round_index: int) -> int:
        return int(self.arrays["tasks_completed"][round_index])

    def sabotage_events(self, round_index: int) -> int:
        return int(self.arrays["sabotage_events"][round_index])

    def public_act(self, round_index: int, agent: int) -> PublicAct | None:
        code = int(self.arrays["public_action_type"][round_index, agent])
        if code == 0:
            return None
        action = ActionType(code - 1)
        target = _decode_agent(self.arrays["public_action_target"][round_index, agent])
        if action != ActionType.SHARE_CLUE:
            return PublicAct(action, target)
        return PublicAct(
            action,
            target,
            clue_round=_decode_agent(self.arrays["shared_clue_round"][round_index, agent]),
            clue_target=_decode_agent(self.arrays["shared_clue_target"][round_index, agent]),
            clue_action=ActionType(int(self.arrays["shared_clue_action"][round_index, agent]) - 1),
        )

    def message(self, round_index: int, agent: int) -> Message | None:
        code = int(self.arrays["comm_signal"][round_index, agent])
        if code == 0:
            return None
        return Message(Signal(code - 1), _decode_agent(self.arrays["comm_target"][round_index, agent]))

    def vote(self, round_index: int, agent: int) -> int | None:
        """Voted agent index, ``VOTE_SKIP`` for a skip, or ``None`` if not cast."""
        code = int(self.arrays["votes"][round_index, agent])
        if code == 0:
            return None
        if code == self.num_agents + 1:
            return VOTE_SKIP
        return code - 1

    def vote_tally(self, round_index: int) -> list[int]:
        """Number of votes each agent received in ``round_index``."""
        tally = [0] * self.num_agents
        for voter in range(self.num_agents):
            choice = self.vote(round_index, voter)
            if choice is not None and choice != VOTE_SKIP:
                tally[choice] += 1
        return tally

    def latest_public_act(self, agent: int) -> tuple[int, PublicAct | None] | None:
        """(round, act) of the agent's ACTION phase in the latest resolved round."""
        for round_index in range(self.current_round, -1, -1):
            if self.action_resolved(round_index):
                return round_index, self.public_act(round_index, agent)
        return None

    def latest_message(self, agent: int) -> tuple[int, Message] | None:
        for round_index in range(self.current_round, -1, -1):
            message = self.message(round_index, agent)
            if message is not None:
                return round_index, message
        return None

    def latest_vote(self, agent: int) -> tuple[int, int] | None:
        for round_index in range(self.current_round, -1, -1):
            choice = self.vote(round_index, agent)
            if choice is not None:
                return round_index, choice
        return None


def _decode_agent(code: Any) -> int | None:
    value = int(code)
    return None if value == 0 else value - 1
