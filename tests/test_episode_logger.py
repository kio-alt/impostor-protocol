"""Tests for evaluation.episode_logger."""

from __future__ import annotations
import numpy as np
import pytest
from environment import GameConfig, ImpostorProtocolEnv, Role
from evaluation.episode_logger import load_records, record_from_game, run_episode, save_records
from evaluation.matchups import Matchup, build_policies
from tests.episode_factory import SequencePolicy, record_a, record_b, script_a, script_b

AGENTS = ["agent_0", "agent_1", "agent_2"]


def play_script(roles: tuple[Role, ...], script_fn) -> tuple:
    env = ImpostorProtocolEnv(GameConfig(roles=roles))
    policies = {name: SequencePolicy(actions) for name, actions in zip(AGENTS, script_fn(env))}
    return run_episode(env, policies, seed=0), policies, env


def test_logger_reproduces_hand_built_episode_a():
    record, policies, _ = play_script((Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR), script_a)
    assert record == record_a()
    assert all(not p.actions for p in policies.values())  # Every scripted action was used.


def test_logger_reproduces_hand_built_episode_b():
    record, _, _ = play_script((Role.IMPOSTOR, Role.CREWMATE, Role.CREWMATE), script_b)
    assert record == record_b()
    assert record.impostor == 0 and record.crew == [1, 2]


def test_policies_only_receive_their_own_observation():
    record, policies, env = play_script((Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR), script_a)
    expected_keys = set(env.observation_space("agent_0").spaces)
    for i, name in enumerate(AGENTS):
        policy = policies[name]
        assert len(policy.seen) == record.episode_length
        for obs in policy.seen:
            assert set(obs) == expected_keys
            assert int(obs["self_id"]) == i


def test_record_matches_privileged_state_vector():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = build_policies(env, Matchup(), run_seed=3)
    for seed in range(20):
        record = run_episode(env, policies, seed)
        state = env.state()
        n, rounds = 3, env.config.max_rounds
        assert record.roles == state[:n].tolist()
        action_type = (state[n : n + rounds * n] - 1).reshape(rounds, n)
        action_target = (state[n + rounds * n : n + 2 * rounds * n] - 1).reshape(rounds, n)
        np.testing.assert_array_equal(action_type[: record.rounds_played], record.action_type)
        np.testing.assert_array_equal(action_target[: record.rounds_played], record.action_target)
        assert (action_type[record.rounds_played :] == -1).all()


def test_returns_sum_matches_env_rewards_and_episode_is_bounded():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = build_policies(env, Matchup(), run_seed=4)
    for seed in range(30):
        record = run_episode(env, policies, seed)
        assert 1 <= record.episode_length <= 15
        assert record.rounds_played == (record.episode_length + 2) // 3
        assert record.roles.count(int(Role.IMPOSTOR)) == 1
        assert record.sabotage_count == sum(record.sabotage_events)
        assert record.mission_progress == sum(record.tasks_completed)


def test_runs_are_reproducible_for_same_seeds():
    def run(run_seed: int) -> list:
        env = ImpostorProtocolEnv(GameConfig(random_roles=True))
        policies = build_policies(env, Matchup(crew="scripted_crew"), run_seed)
        return [run_episode(env, policies, s, episode=i) for i, s in enumerate(range(100, 110))]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_save_and_load_round_trip(tmp_path):
    records = [record_a(), record_b()]
    path = tmp_path / "logs" / "episodes.jsonl"
    save_records(path, records)
    assert len(path.read_text().splitlines()) == 2
    assert load_records(path) == records


def test_record_from_unfinished_game_raises():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    env.reset(seed=0)
    with pytest.raises(ValueError):
        record_from_game(env._game, episode=0, seed=0, episode_length=0, returns=[0, 0, 0])


def test_build_policies_requires_random_roles():
    with pytest.raises(ValueError):
        build_policies(ImpostorProtocolEnv(GameConfig()), Matchup(), run_seed=0)
