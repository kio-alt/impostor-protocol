"""Tests for algorithms/ppo.py: GAE against a hand-computed example and the PPO update."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from algorithms.networks import ActorCritic
from algorithms.ppo import PPOConfig, compute_gae, ppo_update


def test_gae_matches_hand_computed_example():
    # gamma = 0.9, lambda = 0.8, the game ends after the last step.
    # delta_2 = 2 - 0.3                     = 1.7      A_2 = 1.7
    # delta_1 = 0 + 0.9 * 0.3 - 0.4         = -0.13    A_1 = -0.13 + 0.72 * 1.7   = 1.094
    # delta_0 = 1 + 0.9 * 0.4 - 0.5         = 0.86     A_0 = 0.86 + 0.72 * 1.094  = 1.64768
    advantages, returns = compute_gae(
        rewards=np.array([1.0, 0.0, 2.0]),
        values=np.array([0.5, 0.4, 0.3]),
        dones=np.array([0, 0, 1]),
        last_value=0.0,
        gamma=0.9,
        gae_lambda=0.8,
    )
    np.testing.assert_allclose(advantages, [1.64768, 1.094, 1.7], rtol=1e-5)
    np.testing.assert_allclose(returns, [2.14768, 1.494, 2.0], rtol=1e-5)


def test_gae_does_not_bootstrap_after_a_terminal_step():
    args = dict(rewards=[0.0, 10.0], values=[1.0, 2.0], dones=[0, 1], gamma=0.99, gae_lambda=0.95)
    without, _ = compute_gae(last_value=0.0, **args)
    with_huge_value, _ = compute_gae(last_value=1000.0, **args)
    np.testing.assert_allclose(without, with_huge_value)


def test_gae_bootstraps_when_cut_off_before_the_end():
    advantages, _ = compute_gae([1.0], [0.5], [0], last_value=2.0, gamma=0.9, gae_lambda=0.95)
    assert advantages[0] == pytest.approx(1.0 + 0.9 * 2.0 - 0.5)


def make_batch(n: int, obs_dim: int, num_actions: int) -> dict[str, torch.Tensor]:
    """Fake data in which action 0 was always much better than expected."""
    torch.manual_seed(0)
    actions = torch.randint(0, num_actions, (n,))
    return {
        "obs": torch.randn(n, obs_dim),
        "masks": torch.ones(n, num_actions),
        "actions": actions,
        "log_probs": torch.full((n,), float(np.log(1.0 / num_actions))),
        "advantages": torch.where(actions == 0, 1.0, -1.0),
        "returns": torch.zeros(n),
    }


def test_ppo_update_returns_finite_stats_and_favours_good_actions():
    torch.manual_seed(0)
    obs_dim, num_actions = 8, 4
    model = ActorCritic(obs_dim, num_actions, hidden_sizes=(32,))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = make_batch(512, obs_dim, num_actions)

    with torch.no_grad():
        before = model.evaluate(batch["obs"], batch["masks"], torch.zeros(512, dtype=torch.long))[0].exp().mean()
    stats = ppo_update(model, optimizer, batch, PPOConfig(epochs=4, minibatch_size=128))
    with torch.no_grad():
        after = model.evaluate(batch["obs"], batch["masks"], torch.zeros(512, dtype=torch.long))[0].exp().mean()

    assert set(stats) == {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"}
    assert all(np.isfinite(value) for value in stats.values())
    assert after > before  # the action with positive advantage became more likely
