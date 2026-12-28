"""Actor and critic networks for PPO.

Both networks read the agent's *own* observation, flattened into one vector with
``gymnasium.spaces.flatten`` (categorical parts become one-hot). The vector size is
read from ``spaces.flatdim``, never hard-coded.

- Actor:  observation -> one score (logit) per action. The action mask is applied to
  the logits, so invalid actions get probability 0 and are never sampled.
- Critic: observation -> one number, the reward the agent can expect from here on.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from torch.distributions import Categorical

# Logit given to invalid actions. Softmax turns it into probability exactly 0.
MASKED_LOGIT = -1e9


def flatten_observation(observation_space: spaces.Space, observation: dict[str, Any]) -> np.ndarray:
    """One observation dict -> flat float32 vector of length ``spaces.flatdim(observation_space)``."""
    return np.asarray(spaces.flatten(observation_space, observation), dtype=np.float32)


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set the logits of invalid actions (mask == 0) to a huge negative number.

    If a row has no valid action at all, it is left unmasked so the distribution is
    still well defined (no NaN). The environment turns any invalid choice into a no-op.
    """
    valid = mask.bool()
    no_valid_action = ~valid.any(dim=-1, keepdim=True)
    valid = valid | no_valid_action
    return logits.masked_fill(~valid, MASKED_LOGIT)


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    """Categorical distribution over actions in which invalid actions have probability 0."""
    return Categorical(logits=mask_logits(logits, mask))


def build_mlp(in_dim: int, out_dim: int, hidden_sizes: Sequence[int], output_gain: float) -> nn.Sequential:
    """Fully connected network: in_dim -> hidden layers (Tanh) -> out_dim.

    Orthogonal initialisation is the usual choice for PPO. A small ``output_gain`` for the
    actor makes the starting policy almost uniform over the valid actions.
    """
    layers: list[nn.Module] = []
    size = in_dim
    for hidden in hidden_sizes:
        linear = nn.Linear(size, hidden)
        nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        size = hidden
    output = nn.Linear(size, out_dim)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Policy network: observation -> masked logits over all actions."""

    def __init__(self, obs_dim: int, num_actions: int, hidden_sizes: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, num_actions, hidden_sizes, output_gain=0.01)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return mask_logits(self.net(obs), mask)


class Critic(nn.Module):
    """Value network: input vector -> expected future reward (one number per row)."""

    def __init__(self, input_dim: int, hidden_sizes: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.net = build_mlp(input_dim, 1, hidden_sizes, output_gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ActorCritic(nn.Module):
    """One actor and one critic.

    IPPO: the critic reads the same local observation as the actor.
    MAPPO (later): pass ``critic_dim`` and give the critic ``env.state()`` via
    ``critic_obs``; the actor still sees only the local observation.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int] = (128, 128),
        critic_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.actor = Actor(obs_dim, num_actions, hidden_sizes)
        self.critic = Critic(critic_dim or obs_dim, hidden_sizes)

    def value(self, obs: torch.Tensor, critic_obs: torch.Tensor | None = None) -> torch.Tensor:
        return self.critic(obs if critic_obs is None else critic_obs)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose actions while playing. Returns (action, log_prob, value)."""
        dist = Categorical(logits=self.actor(obs, mask))
        action = dist.probs.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), self.value(obs, critic_obs)

    def evaluate(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-score stored actions during the PPO update. Returns (log_prob, entropy, value)."""
        dist = Categorical(logits=self.actor(obs, mask))
        return dist.log_prob(actions), dist.entropy(), self.value(obs, critic_obs)
