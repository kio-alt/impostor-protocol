"""The Impostor Protocol: a round-based social-deduction MARL environment."""

from environment.actions import ActionSpec, ActionType, Phase, Role, VoteType
from environment.communication import Signal
from environment.game import GameConfig, ImpostorProtocolEnv, parallel_env
from environment.rewards import RewardConfig

__all__ = [
    "ActionSpec",
    "ActionType",
    "GameConfig",
    "ImpostorProtocolEnv",
    "Phase",
    "RewardConfig",
    "Role",
    "Signal",
    "VoteType",
    "parallel_env",
]
