"""Reward calculation for The Impostor Protocol.

All functions return a NumPy array of rewards indexed by agent index. The game
is team-based and zero-sum between the teams: whatever the crewmates gain, the
impostor loses, and vice versa.

MARL design notes:
- Only outcomes are rewarded (completed tasks, sabotage, identification, the
  final result). Investigating, sharing, defending or talking are never rewarded
  directly, so agents cannot farm reward by repeating meaningless actions.
- Rewards can leak hidden information. For example, an immediate penalty for
  voting against a crewmate would tell the voter that the target is innocent.
  The environment therefore defers incorrect-accusation rewards until the
  episode ends (see ``ImpostorProtocolEnv``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from environment.actions import Role


@dataclass(frozen=True)
class RewardConfig:
    """Reward magnitudes. Crew-perspective sign; the impostor receives the negation."""

    win: float = 10.0
    task_completed: float = 1.0
    sabotage: float = 1.0
    correct_identification: float = 2.0
    incorrect_accusation: float = 1.0
    invalid_action: float = 0.0  # Penalty for a missing/invalid choice (off by default).


def team_rewards(roles: Sequence[Role], crew_value: float) -> np.ndarray:
    """``crew_value`` for every crewmate and ``-crew_value`` for the impostor."""
    return np.array([crew_value if role == Role.CREWMATE else -crew_value for role in roles], dtype=np.float64)


def mission_rewards(tasks_completed: int, sabotages: int, roles: Sequence[Role], config: RewardConfig) -> np.ndarray:
    """Per-round mission rewards for completed tasks and successful sabotage."""
    crew_value = config.task_completed * tasks_completed - config.sabotage * sabotages
    return team_rewards(roles, crew_value)


def identification_rewards(identified_role: Role, roles: Sequence[Role], config: RewardConfig) -> np.ndarray:
    """Bonus when a vote correctly identifies the impostor."""
    if identified_role == Role.IMPOSTOR:
        return team_rewards(roles, config.correct_identification)
    return np.zeros(len(roles))


def incorrect_accusation_rewards(accusers: Sequence[int], roles: Sequence[Role], config: RewardConfig) -> np.ndarray:
    """-1 to each crewmate accuser of a crewmate, +1 to the impostor, per accusation."""
    rewards = np.zeros(len(roles))
    for accuser in accusers:
        rewards[accuser] -= config.incorrect_accusation
        for agent, role in enumerate(roles):
            if role == Role.IMPOSTOR:
                rewards[agent] += config.incorrect_accusation
    return rewards


def terminal_rewards(winner: Role, roles: Sequence[Role], config: RewardConfig) -> np.ndarray:
    """Win/loss reward, paid exactly once when the episode terminates."""
    crew_value = config.win if winner == Role.CREWMATE else -config.win
    return team_rewards(roles, crew_value)


def invalid_action_rewards(invalid: Sequence[bool], config: RewardConfig) -> np.ndarray:
    """Optional penalty for agents whose choice was missing or invalid."""
    return -config.invalid_action * np.asarray(invalid, dtype=np.float64)
