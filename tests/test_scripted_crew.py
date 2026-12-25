"""Tests for the heuristic Crewmate."""

from __future__ import annotations

import pytest

from agents.scripted_crew import ScriptedCrewAgent, TaskOnlyCrewAgent, deduce_impostor
from environment import ActionSpec, ActionType, GameConfig, ImpostorProtocolEnv, Phase, Role, Signal, VoteType
from evaluation.matchups import Matchup, build_policies
from tests.episode_factory import act, sig, vote

AGENTS = ["agent_0", "agent_1", "agent_2"]
FIXED = GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR))


def step(env, a0, a1, a2):
    return env.step(dict(zip(AGENTS, (a0, a1, a2))))


def spec_of(env, index) -> ActionSpec:
    return env.action_table[index]


def test_deduces_impostor_from_sabotage_clue():
    env = ImpostorProtocolEnv(FIXED)
    env.reset(seed=0)
    obs, *_ = step(env, act(env, ActionType.INVESTIGATE, 2), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SABOTAGE))
    assert deduce_impostor(obs["agent_0"], 3) == 2
    assert deduce_impostor(obs["agent_1"], 3) is None  # agent_1 has no clue.


def test_deduces_impostor_by_elimination():
    env = ImpostorProtocolEnv(FIXED)
    env.reset(seed=0)
    obs, *_ = step(env, act(env, ActionType.INVESTIGATE, 1), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SABOTAGE))
    assert deduce_impostor(obs["agent_0"], 3) == 2


def test_no_deduction_without_sabotage():
    env = ImpostorProtocolEnv(FIXED)
    env.reset(seed=0)
    obs, *_ = step(env, act(env, ActionType.INVESTIGATE, 1), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SKIP))
    assert deduce_impostor(obs["agent_0"], 3) is None


def test_accuses_votes_then_shares_clue():
    env = ImpostorProtocolEnv(FIXED)
    env.reset(seed=0)
    agent = ScriptedCrewAgent(seed=0)
    obs, *_ = step(env, act(env, ActionType.INVESTIGATE, 2), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SABOTAGE))
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.COMMUNICATION, Signal.ACCUSE, 2)
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.VOTE, VoteType.VOTE, 2)
    obs, *_ = step(env, vote(env), vote(env), vote(env))
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.ACTION, ActionType.SHARE_CLUE)
    # Once shared, the other crewmate can use the verified public clue too.
    obs, *_ = step(env, act(env, ActionType.SHARE_CLUE), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SKIP))
    assert deduce_impostor(obs["agent_1"], 3) == 2


def test_investigates_first_then_completes_tasks():
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=0)
    agent = ScriptedCrewAgent(seed=0)
    first = spec_of(env, agent.act(obs["agent_0"]))
    assert first.kind == ActionType.INVESTIGATE and first.target in (1, 2)
    step(env, act(env, ActionType.INVESTIGATE, 1), act(env, ActionType.COMPLETE_TASK), act(env, ActionType.SKIP))
    step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    obs, *_ = step(env, vote(env), vote(env), vote(env))
    assert spec_of(env, agent.act(obs["agent_0"])) == ActionSpec(Phase.ACTION, ActionType.COMPLETE_TASK)


@pytest.mark.parametrize("agent_name", ["agent_0", "agent_2"])  # crewmate and impostor observations
def test_task_only_actions_per_phase(agent_name):
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=0)
    agent = TaskOnlyCrewAgent()
    assert spec_of(env, agent.act(obs[agent_name])) == ActionSpec(Phase.ACTION, ActionType.COMPLETE_TASK)
    obs, *_ = step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.SKIP))
    assert spec_of(env, agent.act(obs[agent_name])) == ActionSpec(Phase.COMMUNICATION, Signal.SILENT)
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    assert spec_of(env, agent.act(obs[agent_name])) == ActionSpec(Phase.VOTE, VoteType.SKIP)


def test_scripted_crew_never_takes_invalid_actions():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = build_policies(env, Matchup(crew="scripted_crew"), run_seed=0)
    for seed in range(200):
        observations, _ = env.reset(seed=seed)
        while env.agents:
            observations, _, _, _, infos = env.step({a: policies[a].act(observations[a]) for a in env.agents})
            assert not any(info["invalid_action"] for info in infos.values())
