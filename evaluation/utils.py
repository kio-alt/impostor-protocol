"""Small helpers shared by the metric modules."""

from __future__ import annotations
from collections.abc import Iterator
import numpy as np
from environment.actions import Role
from environment.game import NOT_SET
from evaluation.episode_logger import EpisodeRecord


def rate(numerator: float, denominator: float) -> float:
    """Safe ratio: ``nan`` when the denominator is zero."""
    return float(numerator) / denominator if denominator else float("nan")

def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")

def role_name(role: int) -> str:
    return Role(role).name.lower()

def comm_rounds(record: EpisodeRecord) -> Iterator[int]:
    """Rounds whose COMMUNICATION phase was resolved."""
    return (r for r in range(record.rounds_played) if record.comm_signal[r][0] != NOT_SET)

def vote_rounds(record: EpisodeRecord) -> Iterator[int]:
    """Rounds whose VOTE phase was resolved."""
    return (r for r in range(record.rounds_played) if record.votes[r][0] != NOT_SET)
