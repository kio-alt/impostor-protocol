"""Hand-built episodes with known ground truth, plus the action scripts that produce them.

Episode A (roles C, C, I; impostor = agent_2), 2 rounds, crew wins by vote:
  R0 action: a0 INVESTIGATE(a2), a1 COMPLETE_TASK, a2 SABOTAGE  -> 1 attempt blocked
     comm:   a0 ACCUSE(a2), a1 SHARE(a1), a2 DEFEND(a2)
     vote:   a0 -> a2, a1 skip, a2 -> a0                       -> no majority
  R1 action: a0 SHARE_CLUE, a1 ACCUSE(a0), a2 COMPLETE_TASK     -> 1 task done
     comm:   a0 DEFEND(a2), a1 SHARE(a2), a2 SILENT
     vote:   a0 -> a2, a1 -> a2, a2 -> a0                      -> impostor identified
  Returns: a0 -1+1+2+10 = 12; a1 -1+1+2+10-1 (deferred false ACCUSE) = 11; a2 = -11.

Episode B (roles I, C, C; impostor = agent_0), 1 round:
  R0 action: everyone COMPLETE_TASK -> mission complete.  Returns: -13, 13, 13.
"""

from __future__ import annotations

from typing import Any

from environment.actions import ActionSpec, ActionType, Phase, Role, VoteType
from environment.communication import Signal
from environment.game import ImpostorProtocolEnv
from evaluation.episode_logger import EpisodeRecord

C, I = int(Role.CREWMATE), int(Role.IMPOSTOR)
CT, INV, SAB = int(ActionType.COMPLETE_TASK), int(ActionType.INVESTIGATE), int(ActionType.SABOTAGE)
SHC, ACC = int(ActionType.SHARE_CLUE), int(ActionType.ACCUSE)
SKIP_VOTE = 3
NONE3 = [-1, -1, -1]


class SequencePolicy:
    """Replays a fixed list of action ids (only looks at its own observation's phase)."""

    def __init__(self, actions: list[int]) -> None:
        self.actions = list(actions)
        self.seen: list[dict[str, Any]] = []

    def act(self, observation: dict[str, Any]) -> int:
        self.seen.append(observation)
        return self.actions.pop(0)


def act(env: ImpostorProtocolEnv, kind: ActionType, target: int | None = None) -> int:
    return env.action_index(ActionSpec(Phase.ACTION, kind, target))


def sig(env: ImpostorProtocolEnv, kind: Signal, target: int | None = None) -> int:
    return env.action_index(ActionSpec(Phase.COMMUNICATION, kind, target))


def vote(env: ImpostorProtocolEnv, target: int | None = None) -> int:
    kind = VoteType.SKIP if target is None else VoteType.VOTE
    return env.action_index(ActionSpec(Phase.VOTE, kind, target))


def script_a(env: ImpostorProtocolEnv) -> list[list[int]]:
    """Per-agent action ids that reproduce episode A."""
    return [
        [act(env, ActionType.INVESTIGATE, 2), sig(env, Signal.ACCUSE, 2), vote(env, 2),
         act(env, ActionType.SHARE_CLUE), sig(env, Signal.DEFEND, 2), vote(env, 2)],
        [act(env, ActionType.COMPLETE_TASK), sig(env, Signal.SHARE, 1), vote(env),
         act(env, ActionType.ACCUSE, 0), sig(env, Signal.SHARE, 2), vote(env, 2)],
        [act(env, ActionType.SABOTAGE), sig(env, Signal.DEFEND, 2), vote(env, 0),
         act(env, ActionType.COMPLETE_TASK), sig(env, Signal.SILENT), vote(env, 0)],
    ]


def script_b(env: ImpostorProtocolEnv) -> list[list[int]]:
    """Per-agent action ids that reproduce episode B."""
    return [[act(env, ActionType.COMPLETE_TASK)] for _ in range(3)]


def record_a() -> EpisodeRecord:
    return EpisodeRecord(
        episode=0,
        seed=0,
        roles=[C, C, I],
        rounds_played=2,
        episode_length=6,
        action_type=[[INV, CT, SAB], [SHC, ACC, CT]],
        action_target=[[2, -1, -1], [-1, 0, -1]],
        clue_target=[[2, -1, -1], NONE3],
        clue_action=[[SAB, -1, -1], NONE3],
        shared_clue_round=[NONE3, [0, -1, -1]],
        shared_clue_target=[NONE3, [2, -1, -1]],
        shared_clue_action=[NONE3, [SAB, -1, -1]],
        task_attempts=[1, 1],
        tasks_completed=[0, 1],
        sabotage_events=[1, 0],
        comm_signal=[
            [int(Signal.ACCUSE), int(Signal.SHARE), int(Signal.DEFEND)],
            [int(Signal.DEFEND), int(Signal.SHARE), int(Signal.SILENT)],
        ],
        comm_target=[[2, 1, 2], [2, 2, -1]],
        votes=[[2, SKIP_VOTE, 0], [2, 2, 0]],
        winner="crewmates",
        win_reason="impostor_identified",
        identified=2,
        mission_progress=1,
        sabotage_count=1,
        returns=[12.0, 11.0, -11.0],
    )


def record_b() -> EpisodeRecord:
    return EpisodeRecord(
        episode=0,
        seed=0,
        roles=[I, C, C],
        rounds_played=1,
        episode_length=1,
        action_type=[[CT, CT, CT]],
        action_target=[NONE3],
        clue_target=[NONE3],
        clue_action=[NONE3],
        shared_clue_round=[NONE3],
        shared_clue_target=[NONE3],
        shared_clue_action=[NONE3],
        task_attempts=[3],
        tasks_completed=[3],
        sabotage_events=[0],
        comm_signal=[NONE3],
        comm_target=[NONE3],
        votes=[NONE3],
        winner="crewmates",
        win_reason="mission_complete",
        identified=None,
        mission_progress=3,
        sabotage_count=0,
        returns=[-13.0, 13.0, 13.0],
    )
