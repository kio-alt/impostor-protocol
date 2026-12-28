"""Storage for played games until the next PPO update.

A *trajectory* is everything one agent did in one game: at every step its observation,
action mask, chosen action, log-probability, critic value and reward. A game lasts at
most 5 rounds x 3 phases = 15 steps, and every agent acts in every step.

When a game ends, each agent's trajectory is finished: GAE turns its rewards and values
into advantages and returns. It is then filed under the network that played it (for
example "crew" or "impostor"), so each network trains only on its own data.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from algorithms.ppo import compute_gae


@dataclass
class Trajectory:
    """One agent's steps in one game, played with the network ``policy_key``."""

    policy_key: str
    obs: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)

    def add_step(self, obs: np.ndarray, mask: np.ndarray, action: int, log_prob: float, value: float) -> None:
        """Record the agent's choice, before ``env.step``."""
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def add_outcome(self, reward: float, done: bool) -> None:
        """Record what ``env.step`` returned for that choice. ``done`` = the game ended (termination)."""
        self.rewards.append(reward)
        self.dones.append(done)

    def __len__(self) -> int:
        return len(self.actions)


class RolloutBuffer:
    """Finished trajectories with advantages and returns, grouped by network."""

    def __init__(self, gamma: float, gae_lambda: float) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self._data: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)

    def finish(self, trajectory: Trajectory, last_value: float = 0.0) -> None:
        """Compute GAE for ``trajectory`` and store it.

        ``last_value`` matters only if the trajectory was cut off before the game ended
        (truncation). After a termination the value of the next state is 0.
        """
        lengths = {len(trajectory), len(trajectory.rewards), len(trajectory.dones), len(trajectory.obs)}
        if len(lengths) != 1:
            raise ValueError(f"trajectory lists have different lengths: {sorted(lengths)}")
        if len(trajectory) == 0:
            return
        values = np.asarray(trajectory.values, dtype=np.float32)
        advantages, returns = compute_gae(
            np.asarray(trajectory.rewards, dtype=np.float32),
            values,
            np.asarray(trajectory.dones, dtype=np.float32),
            last_value,
            self.gamma,
            self.gae_lambda,
        )
        self._data[trajectory.policy_key].append(
            {
                "obs": np.stack(trajectory.obs).astype(np.float32),
                "masks": np.stack(trajectory.masks).astype(np.float32),
                "actions": np.asarray(trajectory.actions, dtype=np.int64),
                "log_probs": np.asarray(trajectory.log_probs, dtype=np.float32),
                "values": values,
                "advantages": advantages,
                "returns": returns,
            }
        )

    def policy_keys(self) -> list[str]:
        return sorted(self._data)

    def num_samples(self, policy_key: str) -> int:
        return sum(len(part["actions"]) for part in self._data.get(policy_key, []))

    def get(self, policy_key: str) -> dict[str, torch.Tensor]:
        """All stored steps of ``policy_key`` as tensors, ready for ``ppo_update``."""
        parts = self._data.get(policy_key)
        if not parts:
            raise KeyError(f"no data for policy {policy_key!r}")
        return {name: torch.as_tensor(np.concatenate([part[name] for part in parts])) for name in parts[0]}

    def clear(self) -> None:
        self._data.clear()
