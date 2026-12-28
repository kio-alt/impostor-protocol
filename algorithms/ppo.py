"""PPO core: advantages with GAE and the clipped PPO update.

The update is the same for IPPO and MAPPO; only what the critic sees differs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters (common default values from the PPO literature)."""

    learning_rate: float = 3e-4
    gamma: float = 0.99  # how much future rewards count
    gae_lambda: float = 0.95  # GAE smoothing between short and long-term estimates
    clip_eps: float = 0.2  # the policy may change at most about +/-20% per update
    epochs: int = 4  # passes over the collected data per update
    minibatch_size: int = 256
    entropy_coef: float = 0.01  # bonus for keeping some randomness (exploration)
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised Advantage Estimation for one trajectory.

    ``rewards[t]`` and ``values[t]`` belong to step t. ``dones[t]`` is 1 when the game
    ended right after step t. ``last_value`` is the critic's value of the observation
    after the final step; it is used only if the trajectory was cut off before the game
    ended. After a real ending nothing is bootstrapped: a finished game is worth 0.

    Returns ``(advantages, returns)``, where ``returns = advantages + values`` are the
    targets for the critic.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    advantages = np.zeros_like(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: PPOConfig,
) -> dict[str, float]:
    """Run ``config.epochs`` passes of clipped PPO over ``batch`` in shuffled minibatches.

    ``batch`` holds: obs, masks, actions, log_probs (when the actions were taken),
    advantages, returns, and optionally critic_obs (MAPPO). Returns mean training stats.
    """
    n = batch["actions"].shape[0]
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
    steps = 0
    for _ in range(config.epochs):
        order = torch.randperm(n)
        for start in range(0, n, config.minibatch_size):
            idx = order[start : start + config.minibatch_size]
            critic_obs = batch["critic_obs"][idx] if "critic_obs" in batch else None
            new_log_probs, entropy, values = model.evaluate(
                batch["obs"][idx], batch["masks"][idx], batch["actions"][idx], critic_obs
            )

            advantages = batch["advantages"][idx]
            if config.normalize_advantages and len(idx) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # How much more (or less) likely each stored action is now than when it was played.
            log_ratio = new_log_probs - batch["log_probs"][idx]
            ratio = log_ratio.exp()
            # Clipped objective: no gain from moving the ratio outside [1 - eps, 1 + eps].
            unclipped = ratio * advantages
            clipped = ratio.clamp(1.0 - config.clip_eps, 1.0 + config.clip_eps) * advantages
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * (batch["returns"][idx] - values).pow(2).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                totals["policy_loss"] += policy_loss.item()
                totals["value_loss"] += value_loss.item()
                totals["entropy"] += entropy_mean.item()
                totals["approx_kl"] += ((ratio - 1.0) - log_ratio).mean().item()
                totals["clip_fraction"] += ((ratio - 1.0).abs() > config.clip_eps).float().mean().item()
            steps += 1
    return {key: value / max(steps, 1) for key, value in totals.items()}
