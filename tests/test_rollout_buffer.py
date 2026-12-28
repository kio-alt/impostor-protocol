"""Tests for algorithms/rollout_buffer.py: per-agent trajectories and grouping by network."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.rollout_buffer import RolloutBuffer, Trajectory


def make_trajectory(key: str, rewards: list[float], last_done: bool = True) -> Trajectory:
    trajectory = Trajectory(key)
    for t, reward in enumerate(rewards):
        trajectory.add_step(np.full(4, t, dtype=np.float32), np.ones(3, dtype=np.float32), action=t % 3, log_prob=-1.0, value=0.0)
        trajectory.add_outcome(reward, done=last_done and t == len(rewards) - 1)
    return trajectory


def test_finished_trajectory_has_returns_without_bootstrap_at_the_end():
    buffer = RolloutBuffer(gamma=1.0, gae_lambda=1.0)
    buffer.finish(make_trajectory("crew", [0.0, 0.0, 10.0]), last_value=999.0)
    batch = buffer.get("crew")
    # gamma = lambda = 1 and values 0: every step's return is the total future reward.
    np.testing.assert_allclose(batch["returns"].numpy(), [10.0, 10.0, 10.0])
    assert batch["obs"].shape == (3, 4)
    assert batch["masks"].shape == (3, 3)


def test_samples_are_grouped_by_network():
    buffer = RolloutBuffer(gamma=0.99, gae_lambda=0.95)
    buffer.finish(make_trajectory("crew", [1.0, 1.0]))
    buffer.finish(make_trajectory("crew", [0.0]))
    buffer.finish(make_trajectory("impostor", [-1.0, -1.0, -1.0]))
    assert buffer.policy_keys() == ["crew", "impostor"]
    assert buffer.num_samples("crew") == 3
    assert buffer.num_samples("impostor") == 3
    assert set(buffer.get("crew")) == {"obs", "masks", "actions", "log_probs", "values", "advantages", "returns"}


def test_mismatched_lengths_are_rejected():
    trajectory = make_trajectory("crew", [1.0, 2.0])
    trajectory.rewards.pop()
    with pytest.raises(ValueError):
        RolloutBuffer(0.99, 0.95).finish(trajectory)


def test_clear_empties_the_buffer():
    buffer = RolloutBuffer(0.99, 0.95)
    buffer.finish(make_trajectory("crew", [1.0]))
    buffer.clear()
    assert buffer.policy_keys() == []
    with pytest.raises(KeyError):
        buffer.get("crew")
