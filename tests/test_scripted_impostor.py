"""Tests for the scripted impostors and mask compliance of all scripted agents."""

from __future__ import annotations

import pytest

from agents.scripted_impostor import LATE_SABOTEUR, AlwaysSabotageImpostor, StealthImpostor, choose_scapegoat
from environment import ActionSpec, ActionType, GameConfig, ImpostorProtocolEnv, Phase, Role, Signal, VoteType
from evaluation.episode_logger import run_episode
from evaluation.matchups import CREW_POLICIES, IMPOSTOR_POLICIES, Matchup, build_policies
from tests.episode_factory import act, sig, vote

AGENTS = ["agent_0", "agent_1", "agent_2"]
FIXED = GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR))


def step(env, a0, a1, a2):
    return env.step(dict(zip(AGENTS, (a0, a1, a2))))


class MaskCheckingPolicy:
    """Wraps a policy and asserts every chosen action is allowed by the agent's own mask."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def act(self, observation) -> int:
        index = self.inner.act(observation)
        assert observation["action_mask"][index] == 1
        return index


@pytest.mark.parametrize("crew", sorted(CREW_POLICIES))
@pytest.mark.parametrize("impostor", sorted(IMPOSTOR_POLICIES))
def test_all_matchups_choose_only_valid_actions(crew, impostor):
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = {a: MaskCheckingPolicy(p) for a, p in build_policies(env, Matchup(crew, impostor), 1).items()}
    for seed in range(60):
        observations, _ = env.reset(seed=seed)
        while env.agents:
            observations, _, _, _, infos = env.step({a: policies[a].act(observations[a]) for a in env.agents})
            assert not any(info["invalid_action"] for info in infos.values())


def test_always_sabotage_beats_task_only_crew_by_threshold():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = build_policies(env, Matchup("task_only", "always_sabotage"), 0)
    for seed in range(20):
        record = run_episode(env, policies, seed)
        # Crew progress is 1/round (2 tasks, 1 blocked): both thresholds hit 3 in round 3,
        # and the sabotage check runs first, so the impostor wins the tie.
        assert record.win_reason == "sabotage_threshold"
        assert record.rounds_played == 3 and record.mission_progress == 3 and record.sabotage_count == 3


def test_always_sabotage_actions_per_phase():
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=0)
    agent = AlwaysSabotageImpostor()
    assert env.action_table[agent.act(obs["agent_2"])] == ActionSpec(Phase.ACTION, ActionType.SABOTAGE)
    obs, *_ = step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.SKIP))
    assert env.action_table[agent.act(obs["agent_2"])] == ActionSpec(Phase.COMMUNICATION, Signal.SILENT)
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    assert env.action_table[agent.act(obs["agent_2"])] == ActionSpec(Phase.VOTE, VoteType.SKIP)


def test_scripted_impostor_refuses_masked_action_for_crewmate():
    obs, _ = ImpostorProtocolEnv(FIXED).reset(seed=0)
    with pytest.raises(ValueError):
        AlwaysSabotageImpostor().act(obs["agent_0"])  # SABOTAGE is masked for crewmates.


def test_stealth_tasks_then_sabotages_and_frames_scapegoat():
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=0)
    agent = StealthImpostor()
    spec = lambda o: env.action_table[agent.act(o["agent_2"])]  # noqa: E731
    assert spec(obs) == ActionSpec(Phase.ACTION, ActionType.COMPLETE_TASK)
    obs, *_ = step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.COMPLETE_TASK))
    assert spec(obs) == ActionSpec(Phase.COMMUNICATION, Signal.SILENT)  # Round 0: not framing yet.
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    assert spec(obs) == ActionSpec(Phase.VOTE, VoteType.SKIP)
    obs, *_ = step(env, vote(env), vote(env, 2), vote(env))  # agent_1 votes against the impostor.
    assert spec(obs) == ActionSpec(Phase.ACTION, ActionType.SABOTAGE)
    obs, *_ = step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.SABOTAGE))
    assert spec(obs) == ActionSpec(Phase.COMMUNICATION, Signal.ACCUSE, 1)
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.ACCUSE, 1))
    assert spec(obs) == ActionSpec(Phase.VOTE, VoteType.VOTE, 1)


def test_late_saboteur_skips_first_round_then_sabotages_silently():
    env = ImpostorProtocolEnv(FIXED)
    obs, _ = env.reset(seed=0)
    agent = StealthImpostor(LATE_SABOTEUR)
    spec = lambda o: env.action_table[agent.act(o["agent_2"])]  # noqa: E731
    assert spec(obs) == ActionSpec(Phase.ACTION, ActionType.SKIP)
    step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.SKIP))
    step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    obs, *_ = step(env, vote(env), vote(env, 2), vote(env))
    assert spec(obs) == ActionSpec(Phase.ACTION, ActionType.SABOTAGE)
    obs, *_ = step(env, act(env, ActionType.SKIP), act(env, ActionType.SKIP), act(env, ActionType.SABOTAGE))
    assert spec(obs) == ActionSpec(Phase.COMMUNICATION, Signal.SILENT)  # No framing.
    obs, *_ = step(env, sig(env, Signal.SILENT), sig(env, Signal.SILENT), sig(env, Signal.SILENT))
    assert spec(obs) == ActionSpec(Phase.VOTE, VoteType.SKIP)


def test_scapegoat_ties_go_to_lowest_other_index():
    env = ImpostorProtocolEnv(GameConfig(roles=(Role.IMPOSTOR, Role.CREWMATE, Role.CREWMATE)))
    obs, _ = env.reset(seed=0)
    assert choose_scapegoat(obs["agent_0"], 3) == 1
    obs_c, _ = ImpostorProtocolEnv(FIXED).reset(seed=0)
    assert choose_scapegoat(obs_c["agent_2"], 3) == 0
