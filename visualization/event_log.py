"""Turn real environment results into readable timeline events.

Events are derived only from :class:`StepResult` public snapshots, so the
timeline never contains anything the agents could not see themselves.
Anonymous events (tasks, sabotage) stay anonymous.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from environment.actions import ActionType, Phase
from environment.game import WIN_REASONS
from visualization.game_controller import StepResult
from visualization.public_view import VOTE_SKIP, PublicAct, PublicView

IDENTIFICATION_REASONS = ("impostor_identified", "crewmate_identified")


class EventKind(Enum):
    SYSTEM = "system"
    ROUND = "round"
    ACTION = "action"
    TASK = "task"
    SABOTAGE = "sabotage"
    PUBLIC_ACT = "public_act"
    COMMUNICATION = "communication"
    VOTE = "vote"
    RESULT = "result"
    PROGRESS = "progress"
    OUTCOME = "outcome"


@dataclass(frozen=True)
class Event:
    seq: int
    round: int  # 1-based, 0 for episode-level system events
    phase: str
    kind: EventKind
    text: str


def agent_label(index: int) -> str:
    return f"AGENT {index}"


def describe_public_act(act: PublicAct) -> str:
    if act.action == ActionType.SHARE_CLUE:
        clue_target = agent_label(act.clue_target) if act.clue_target is not None else "?"
        clue_action = act.clue_action.name if act.clue_action is not None else "?"
        clue_round = (act.clue_round or 0) + 1
        return f"SHARE_CLUE: R{clue_round} {clue_target} did {clue_action} (verified)"
    if act.target is None:
        return act.action.name
    return f"{act.action.name} -> {agent_label(act.target)}"


def identified_agent(view: PublicView, round_index: int, win_reason: str | None) -> int | None:
    """Agent removed by the vote of ``round_index``, using the env's own outcome.

    The environment reports identification through ``win_reason``; the
    identified agent is then the unique vote leader of that round.
    """
    if win_reason not in IDENTIFICATION_REASONS or not view.votes_resolved(round_index):
        return None
    tally = view.vote_tally(round_index)
    return max(range(len(tally)), key=tally.__getitem__)


class EventLog:
    """Chronological list of public events for one episode."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self._seq = 0

    def clear(self) -> None:
        self.events.clear()

    def record_episode_start(self, view: PublicView, seed: int, episode: int) -> None:
        self._add(0, "SYSTEM", EventKind.SYSTEM, f"Episode {episode} initialised (seed {seed}). Roles are hidden.")
        self._add(1, Phase.ACTION.name, EventKind.ROUND, f"Round 1 / {view.max_rounds} started.")

    def record_step(self, result: StepResult) -> None:
        if result.phase == Phase.ACTION:
            self._record_action_phase(result)
        elif result.phase == Phase.COMMUNICATION:
            self._record_communication_phase(result)
        else:
            self._record_vote_phase(result)

        after = result.after
        if result.terminated or result.truncated:
            winner = "CREWMATES WIN" if result.winner == "crewmates" else "IMPOSTOR WINS"
            reason = WIN_REASONS.get(result.win_reason or "", result.win_reason or "unknown reason")
            self._add(result.round_index + 1, result.phase.name, EventKind.OUTCOME, f"GAME OVER - {winner}: {reason}.")
        elif after.current_round > result.round_index:
            self._add(
                after.current_round + 1,
                Phase.ACTION.name,
                EventKind.ROUND,
                f"Round {after.current_round + 1} / {after.max_rounds} started.",
            )

    # ---------------------------------------------------------- phases

    def _record_action_phase(self, result: StepResult) -> None:
        r, before, after = result.round_index, result.before, result.after
        rnd, phase = r + 1, Phase.ACTION.name
        attempts, completed = after.task_attempts(r), after.tasks_completed(r)
        self._add(rnd, phase, EventKind.ACTION, "Action phase resolved (simultaneous, actors of tasks hidden).")
        kind = EventKind.TASK if completed > 0 else EventKind.ACTION
        self._add(rnd, phase, kind, f"{attempts} task attempt(s), {completed} completed (anonymous).")
        sabotages = after.sabotage_events(r)
        if sabotages:
            self._add(rnd, phase, EventKind.SABOTAGE, f"Sabotage detected x{sabotages} - saboteur unknown.")
        for agent in range(after.num_agents):
            act = after.public_act(r, agent)
            if act is not None:
                self._add(rnd, phase, EventKind.PUBLIC_ACT, f"{agent_label(agent)} {describe_public_act(act)}.")
        if after.mission_progress != before.mission_progress:
            self._add(
                rnd,
                phase,
                EventKind.PROGRESS,
                f"Mission progress {before.mission_progress} -> {after.mission_progress} / {after.tasks_to_win}.",
            )
        if after.sabotage_meter != before.sabotage_meter:
            self._add(
                rnd,
                phase,
                EventKind.SABOTAGE,
                f"Sabotage meter {before.sabotage_meter} -> {after.sabotage_meter} / {after.sabotage_threshold}.",
            )

    def _record_communication_phase(self, result: StepResult) -> None:
        r, after = result.round_index, result.after
        for agent in range(after.num_agents):
            message = after.message(r, agent)
            if message is None:
                continue
            if message.target is None:
                text = f"{agent_label(agent)} stays {message.signal.name}."
            else:
                text = f"{agent_label(agent)} says {message.signal.name} -> {agent_label(message.target)} (unverified)."
            self._add(r + 1, Phase.COMMUNICATION.name, EventKind.COMMUNICATION, text)

    def _record_vote_phase(self, result: StepResult) -> None:
        r, after = result.round_index, result.after
        rnd, phase = r + 1, Phase.VOTE.name
        for agent in range(after.num_agents):
            choice = after.vote(r, agent)
            if choice is None:
                continue
            text = "skipped the vote" if choice == VOTE_SKIP else f"voted for {agent_label(choice)}"
            self._add(rnd, phase, EventKind.VOTE, f"{agent_label(agent)} {text}.")

        identified = identified_agent(after, r, result.win_reason)
        if identified is not None:
            votes = after.vote_tally(r)[identified]
            self._add(rnd, phase, EventKind.RESULT, f"{agent_label(identified)} identified with {votes} votes.")
        else:
            self._add(rnd, phase, EventKind.RESULT, "Vote failed - nobody was identified.")

    def _add(self, round_number: int, phase: str, kind: EventKind, text: str) -> None:
        self._seq += 1
        self.events.append(Event(self._seq, round_number, phase, kind, text))
