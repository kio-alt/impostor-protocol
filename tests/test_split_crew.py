"""Tests for the split crew (probabilistic investigate/task split)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.scripted_crew import SplitCrewAgent, SplitCrewConfig
from environment import ActionSpec, ActionType, GameConfig, ImpostorProtocolEnv, Phase, Role, Signal, VoteType
from evaluation.episode_logger import run_episode
from evaluation.matchups import IMPOSTOR_POLICIES, Matchup, build_policies, split_crew_factory
from tests.episode_factory import act, sig, vote

FIXED = GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR))


def step(env, *choices):
    return env.step(dict(zip(env.possible_agents, choices)))


def spec_of(env, index) -> ActionSpec:
    return env.action_table[index]


def first_round_obs(seed: int = 0):
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=seed)
    return env, obs["agent_0"]


@pytest.mark.parametrize("prob", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("impostor", sorted(IMPOSTOR_POLICIES))
def test_split_crew_only_chooses_unmasked_actions(prob, impostor):
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    registry = {"split": split_crew_factory(investigate_prob=prob)}
    policies = build_policies(env, Matchup("split", impostor), 3, registry)
    for seed in range(40):
        observations, _ = env.reset(seed=seed)
        while env.agents:
            actions = {}
            for a in env.agents:
                actions[a] = policies[a].act(observations[a])
                assert observations[a]["action_mask"][actions[a]] == 1
            observations, _, _, _, infos = env.step(actions)
            assert not any(info["invalid_action"] for info in infos.values())


def test_same_seed_gives_same_actions():
    env, obs = first_round_obs()
    a, b = SplitCrewAgent(seed=11), SplitCrewAgent(seed=11)
    assert [a.act(obs) for _ in range(200)] == [b.act(obs) for _ in range(200)]

    def episodes(run_seed: int) -> list:
        e = ImpostorProtocolEnv(GameConfig(random_roles=True))
        policies = build_policies(e, Matchup("split_crew", "random"), run_seed)
        return [run_episode(e, policies, s) for s in range(30)]

    assert episodes(5) == episodes(5)


@pytest.mark.parametrize("prob", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_first_round_split_follows_investigate_prob(prob):
    env, obs = first_round_obs()
    agent = SplitCrewAgent(SplitCrewConfig(investigate_prob=prob), seed=0)
    n = 4000
    specs = [spec_of(env, agent.act(obs)) for _ in range(n)]
    kinds = {s.kind for s in specs}
    assert kinds <= {ActionType.INVESTIGATE, ActionType.COMPLETE_TASK}
    share = sum(s.kind == ActionType.INVESTIGATE for s in specs) / n
    assert abs(share - prob) <= 4 * np.sqrt(prob * (1 - prob) / n) + 1e-9
    targets = [s.target for s in specs if s.kind == ActionType.INVESTIGATE]
    assert set(targets) <= {1, 2}
    if targets:
        assert abs(targets.count(1) / len(targets) - 0.5) < 0.1


def play_quiet_round(env, actions):
    step(env, *actions)
    step(env, *[sig(env, Signal.SILENT)] * len(actions))
    return step(env, *[vote(env)] * len(actions))[0]


def test_later_rounds_complete_tasks_until_sabotage_is_seen():
    env, _ = first_round_obs()
    agent = SplitCrewAgent(SplitCrewConfig(investigate_prob=1.0), seed=0)
    obs = play_quiet_round(env, [act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SKIP), act(env, ActionType.SKIP)])
    assert all(spec_of(env, agent.act(obs["agent_0"])).kind == ActionType.COMPLETE_TASK for _ in range(50))
    obs = play_quiet_round(env, [act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SKIP), act(env, ActionType.SABOTAGE)])
    assert spec_of(env, agent.act(obs["agent_0"])).kind == ActionType.INVESTIGATE  # Sabotage seen, nothing proven.


def test_prefers_uncleared_targets_with_four_agents():
    env = ImpostorProtocolEnv(GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR)))
    env.reset(seed=0)
    agent = SplitCrewAgent(SplitCrewConfig(num_agents=4, investigate_prob=1.0), seed=0)
    skip = act(env, ActionType.SKIP)
    obs = play_quiet_round(env, [act(env, ActionType.INVESTIGATE, 1), act(env, ActionType.COMPLETE_TASK), skip, act(env, ActionType.SABOTAGE)])
    # Inherited rule: the informative clue is shared first.
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.ACTION, ActionType.SHARE_CLUE)
    obs = play_quiet_round(env, [act(env, ActionType.SHARE_CLUE), skip, skip, skip])
    targets = {spec_of(env, agent.act(obs["agent_0"])).target for _ in range(200)}
    assert targets == {2, 3}  # agent_1 was cleared (task during a sabotage round).


def test_proven_impostor_is_accused_voted_and_clue_shared():
    env, _ = first_round_obs()
    agent = SplitCrewAgent(SplitCrewConfig(investigate_prob=1.0), seed=0)
    obs, *_ = step(env, act(env, ActionType.INVESTIGATE, 2), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SABOTAGE))
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.COMMUNICATION, Signal.ACCUSE, 2)
    obs, *_ = step(env, *[sig(env, Signal.SILENT)] * 3)
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.VOTE, VoteType.VOTE, 2)
    obs, *_ = step(env, *[vote(env)] * 3)
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.ACTION, ActionType.SHARE_CLUE)


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        SplitCrewConfig(investigate_prob=1.5)
