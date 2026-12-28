"""Tests for algorithms/networks.py: shapes, input size and action masking."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces

from algorithms.networks import ActorCritic, flatten_observation, mask_logits, masked_categorical
from environment import GameConfig, ImpostorProtocolEnv

OBS_DIM, NUM_ACTIONS = 20, 7


def test_actor_and_critic_output_shapes():
    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_sizes=(16, 16))
    obs = torch.randn(5, OBS_DIM)
    mask = torch.ones(5, NUM_ACTIONS)
    assert model.actor(obs, mask).shape == (5, NUM_ACTIONS)
    assert model.value(obs).shape == (5,)
    action, log_prob, value = model.act(obs, mask)
    assert action.shape == log_prob.shape == value.shape == (5,)
    log_prob, entropy, value = model.evaluate(obs, mask, action)
    assert log_prob.shape == entropy.shape == value.shape == (5,)


def test_input_size_comes_from_the_observation_space():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    observations, _ = env.reset(seed=0)
    space = env.observation_space("agent_0")
    vector = flatten_observation(space, observations["agent_0"])
    assert vector.shape == (spaces.flatdim(space),)
    assert vector.dtype == np.float32


def test_invalid_actions_get_probability_zero():
    logits = torch.randn(3, NUM_ACTIONS)
    mask = torch.tensor([[1, 0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    probs = masked_categorical(logits, mask).probs
    assert torch.all(probs[mask == 0] == 0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3))


def test_invalid_actions_are_never_sampled():
    torch.manual_seed(0)
    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_sizes=(16,))
    mask = torch.tensor([[0, 1, 0, 0, 1, 0, 0]], dtype=torch.float32).repeat(2000, 1)
    action, _, _ = model.act(torch.randn(2000, OBS_DIM), mask)
    assert set(action.tolist()) <= {1, 4}


def test_all_masked_row_is_handled_safely():
    logits = torch.randn(2, NUM_ACTIONS)
    mask = torch.tensor([[0] * NUM_ACTIONS, [1] + [0] * (NUM_ACTIONS - 1)], dtype=torch.float32)
    dist = masked_categorical(logits, mask)
    assert torch.isfinite(dist.probs).all()
    assert torch.isfinite(dist.entropy()).all()
    assert torch.equal(mask_logits(logits, mask)[0], logits[0])  # left unmasked, not NaN
    assert dist.probs[1, 0] == 1.0


def test_same_seed_gives_same_initial_weights():
    torch.manual_seed(42)
    first = ActorCritic(OBS_DIM, NUM_ACTIONS)
    torch.manual_seed(42)
    second = ActorCritic(OBS_DIM, NUM_ACTIONS)
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)
