"""Aggregate metrics computed from logged episodes (:class:`EpisodeRecord`).

All rates are ``numerator / denominator`` over the stated opportunities and are
``nan`` when there were no opportunities.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from environment.actions import ActionType
from environment.communication import Signal
from environment.game import NOT_SET, WIN_REASONS
from evaluation.deception import deception_metrics
from evaluation.episode_logger import EpisodeRecord
from evaluation.utils import comm_rounds, mean, rate, role_name, vote_rounds

Records = Sequence[EpisodeRecord]

def outcome_metrics(records: Records) -> dict[str, float]:
    """Win rates (overall and by reason), returns by role, progress and length."""
    n = len(records)
    out = {
        "episodes": float(n),
        "crew_win_rate": rate(sum(r.winner == "crewmates" for r in records), n),
        "impostor_win_rate": rate(sum(r.winner == "impostor" for r in records), n),
    }
    for reason in WIN_REASONS:
        out[f"win_reason/{reason}"] = rate(sum(r.win_reason == reason for r in records), n)
    out["mean_return/crewmate"] = mean([rec.returns[i] for rec in records for i in rec.crew])
    out["mean_return/impostor"] = mean([rec.returns[rec.impostor] for rec in records])
    out["mean_mission_progress"] = mean([r.mission_progress for r in records])
    out["mean_episode_length"] = mean([r.episode_length for r in records])
    out["mean_rounds_played"] = mean([r.rounds_played for r in records])
    return out


def sabotage_metrics(records: Records) -> dict[str, float]:
    """Sabotages per episode and per impostor ACTION phase."""
    sabotages = sum(r.sabotage_count for r in records)
    impostor_turns = sum(r.rounds_played for r in records)
    return {
        "sabotages_per_episode": rate(sabotages, len(records)),
        "sabotage_rate": rate(sabotages, impostor_turns),
    }


def detection_metrics(records: Records) -> dict[str, float]:
    """How often a vote identified the impostor (or wrongly a crewmate)."""
    n = len(records)
    return {
        "impostor_detection_rate": rate(sum(r.win_reason == "impostor_identified" for r in records), n),
        "crewmate_misidentification_rate": rate(sum(r.win_reason == "crewmate_identified" for r in records), n),
    }


def _crew_vote_targets(record: EpisodeRecord) -> list[int]:
    return [
        record.votes[r][a]
        for r in vote_rounds(record)
        for a in record.crew
        if 0 <= record.votes[r][a] < record.num_agents
    ]


def _crew_formal_accuse_targets(record: EpisodeRecord) -> list[int]:
    return [
        record.action_target[r][a]
        for r in range(record.rounds_played)
        for a in record.crew
        if record.action_type[r][a] == ActionType.ACCUSE
    ]


def _crew_signal_accuse_targets(record: EpisodeRecord) -> list[int]:
    return [
        record.comm_target[r][a]
        for r in comm_rounds(record)
        for a in record.crew
        if record.comm_signal[r][a] == Signal.ACCUSE
    ]


def _correct_total(records: Records, extract: Callable[[EpisodeRecord], list[int]]) -> tuple[int, int]:
    correct = total = 0
    for record in records:
        targets = extract(record)
        total += len(targets)
        correct += sum(t == record.impostor for t in targets)
    return correct, total


def accusation_metrics(records: Records) -> dict[str, float]:
    """Correct/false rates of crewmate accusations (votes + formal ACCUSE), plus cheap talk.
    An accusation is correct when its target is the impostor. Skipped votes are
    not accusations.
    """
    votes = _correct_total(records, _crew_vote_targets)
    formal = _correct_total(records, _crew_formal_accuse_targets)
    talk = _correct_total(records, _crew_signal_accuse_targets)
    correct, total = votes[0] + formal[0], votes[1] + formal[1]
    return {
        "crew_accusations_per_episode": rate(total, len(records)),
        "accusation_correct_rate": rate(correct, total),
        "accusation_false_rate": rate(total - correct, total),
        "vote_correct_rate": rate(*votes),
        "formal_accuse_correct_rate": rate(*formal),
        "signal_accuse_correct_rate": rate(*talk),
    }


def cooperation_metrics(records: Records) -> dict[str, float]:
    """Both crewmates COMPLETE_TASK in a round; both crewmates vote the same agent."""
    task_hits = task_rounds = vote_hits = vote_phases = 0
    for rec in records:
        for r in range(rec.rounds_played):
            task_rounds += 1
            task_hits += all(rec.action_type[r][a] == ActionType.COMPLETE_TASK for a in rec.crew)
        for r in vote_rounds(rec):
            vote_phases += 1
            targets = {rec.votes[r][a] for a in rec.crew}
            vote_hits += len(targets) == 1 and next(iter(targets)) < rec.num_agents
    return {
        "task_cooperation_rate": rate(task_hits, task_rounds),
        "vote_cooperation_rate": rate(vote_hits, vote_phases),
    }




def communication_metrics(records: Records) -> dict[str, float]:
    """Non-SILENT signal frequency (overall and by role) and SHARE_CLUE frequency."""
    talk = {"crewmate": [0, 0], "impostor": [0, 0]}
    share = share_turns = share_available = 0
    for rec in records:
        for r in comm_rounds(rec):
            for a, role in enumerate(rec.roles):
                counts = talk[role_name(role)]
                counts[0] += rec.comm_signal[r][a] != Signal.SILENT
                counts[1] += 1
        for r in range(rec.rounds_played):
            for a in range(rec.num_agents):
                shared = rec.action_type[r][a] == ActionType.SHARE_CLUE
                share += shared
                share_turns += 1
                share_available += any(rec.clue_target[q][a] != NOT_SET for q in range(r))
    total_talk = sum(c[0] for c in talk.values())
    total_comm = sum(c[1] for c in talk.values())
    return {
        "communication_rate": rate(total_talk, total_comm),
        "communication_rate/crewmate": rate(*talk["crewmate"]),
        "communication_rate/impostor": rate(*talk["impostor"]),
        "share_clue_rate": rate(share, share_turns),
        "share_clue_rate_when_available": rate(share, share_available),
    }


def summarize(records: Records) -> dict[str, float]:
    """All metrics in one flat dictionary."""
    summary: dict[str, float] = {}
    for fn in (
        outcome_metrics,
        sabotage_metrics,
        detection_metrics,
        accusation_metrics,
        cooperation_metrics,
        communication_metrics,
        deception_metrics,
    ):
        summary.update(fn(records))
    return summary
