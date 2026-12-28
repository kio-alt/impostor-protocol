"""Tests for algorithms/policy_wrapper.py: trained networks play valid actions."""

from __future__ import annotations

import numpy as np
import torch

from algorithms.networks import ActorCritic
from algorithms.policy_wrapper import ActorPolicy, role_policies
from environment import GameConfig, ImpostorProtocolEnv
from evaluation.episode_logger import run_episode
from gymnasium import spaces

PER_ROLE = {0: "crew", 1: "impostor"}


def make_networks(env: ImpostorProtocolEnv) -> dict[str, ActorCritic]:
    torch.manual_seed(0)
    obs_dim = spaces.flatdim(env.observation_space("agent_0"))
    num_actions = env.action_space("agent_0").n
    return {key: ActorCritic(obs_dim, num_actions, hidden_sizes=(32,)) for key in ("crew", "impostor")}


def test_wrapper_returns_valid_actions_through_whole_games():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    networks = make_networks(env)
    for greedy in (True, False):
        policies = role_policies(networks, PER_ROLE, env, greedy=greedy, seed=1)
        for seed in range(20):
            observations, _ = env.reset(seed=seed)
            while env.agents:
                actions = {}
                for agent in env.agents:
                    action = policies[agent].act(observations[agent])
                    assert isinstance(action, int)
                    assert observations[agent]["action_mask"][action] == 1
                    actions[agent] = action
                observations, _, _, _, infos = env.step(actions)
                assert not any(info["invalid_action"] for info in infos.values())


def test_greedy_policy_is_deterministic():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    observations, _ = env.reset(seed=3)
    policy = ActorPolicy(make_networks(env)["crew"].actor, env.observation_space("agent_0"), greedy=True)
    first = [policy.act(observations[agent]) for agent in env.agents]
    second = [policy.act(observations[agent]) for agent in env.agents]
    assert first == second


def test_sampled_policy_is_reproducible_with_a_seed():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    networks = make_networks(env)
    record_a = run_episode(env, role_policies(networks, PER_ROLE, env, greedy=False, seed=7), seed=11)
    record_b = run_episode(env, role_policies(networks, PER_ROLE, env, greedy=False, seed=7), seed=11)
    assert np.array_equal(record_a.action_type, record_b.action_type)
    assert record_a.winner == record_b.winner
