"""Uniform random baseline agent."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces


class RandomAgent:
    """Samples uniformly among the actions marked valid in its own action mask.

    The mask is part of the agent's private observation, so this respects role
    restrictions without knowing anything hidden. The environment still
    validates every action independently.
    """

    def __init__(self, action_space: spaces.Discrete, seed: int | None = None) -> None:
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def act(self, observation: dict[str, Any]) -> int:
        mask = observation.get("action_mask")
        if mask is not None:
            valid_actions = np.flatnonzero(mask)
            if valid_actions.size > 0:
                return int(self.rng.choice(valid_actions))
        return int(self.rng.integers(self.action_space.n))
