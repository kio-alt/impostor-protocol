"""Contracts the learning code relies on: state size/privacy and action masks."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from gymnasium import spaces

from agents import RandomAgent
from environment import ActionSpec, ActionType, GameConfig, ImpostorProtocolEnv, Phase, Role, Signal, VoteType

AGENTS = ["agent_0", "agent_1", "agent_2"]
N, ROUNDS = 3, 5

# roles + true action type/target + 4 scalars + 3 per-round counts + 8 per-round-per-agent public histories.
EXPECTED_STATE_LEN = N + 2 * ROUNDS * N + 4 + 3 * ROUNDS + 8 * ROUNDS * N
PRIVATE_KEYS = {"self_id", "own_role", "own_action_type", "own_action_target", "clue_target", "clue_action", "action_mask"}


def random_trajectories(seeds):
    """Yield (env, observations, infos) after reset and after every step."""
    for seed in seeds:
        env = ImpostorProtocolEnv(GameConfig(random_roles=True))
        observations, infos = env.reset(seed=seed)
        agents = {name: RandomAgent(env.action_space(name), seed=seed * 10 + i) for i, name in enumerate(AGENTS)}
        yield env, observations, infos
        while env.agents:
            observations, _, _, _, infos = env.step({a: agents[a].act(observations[a]) for a in env.agents})
            yield env, observations, infos


def test_state_has_expected_length_and_stays_in_state_space():
    assert EXPECTED_STATE_LEN == 172
    for env, _, _ in random_trajectories(range(20)):
        state = env.state()
        assert state.shape == (EXPECTED_STATE_LEN,) == env.state_space.shape
        assert env.state_space.contains(state)


def test_state_never_appears_in_observations_or_infos():
    for env, observations, infos in random_trajectories(range(20)):
        state = env.state()
        roles = state[:N]
        for agent in AGENTS:
            obs = observations[agent]
            assert set(obs) == set(env.observation_space(agent).spaces)
            assert "state" not in obs and not {k for k in obs if "role" in k} - {"own_role"}
            flat = spaces.flatten(env.observation_space(agent), obs)
            assert flat.shape != state.shape
            for value in obs.values():
                assert np.shape(value) != state.shape
            assert set(infos[agent]) <= {"round", "phase", "invalid_action", "winner", "win_reason"}
        assert roles.tolist().count(int(Role.IMPOSTOR)) == 1

def expected_valid_specs(phase: Phase, agent: int, role: Role, has_clue: bool) -> set[ActionSpec]:
    """Independent statement of the rules (does not call ``is_valid_action``)."""
    others = [t for t in range(N) if t != agent]
    everyone = list(range(N))
    if phase == Phase.ACTION:
        specs = {ActionSpec(phase, ActionType.COMPLETE_TASK), ActionSpec(phase, ActionType.SKIP)}
        specs |= {ActionSpec(phase, ActionType.INVESTIGATE, t) for t in others}
        specs |= {ActionSpec(phase, ActionType.ACCUSE, t) for t in others}
        specs |= {ActionSpec(phase, ActionType.DEFEND, t) for t in everyone}
        if role == Role.IMPOSTOR:
            specs.add(ActionSpec(phase, ActionType.SABOTAGE))
        if has_clue:
            specs.add(ActionSpec(phase, ActionType.SHARE_CLUE))
        return specs
    if phase == Phase.COMMUNICATION:
        specs = {ActionSpec(phase, Signal.SILENT)}
        specs |= {ActionSpec(phase, s, t) for s in (Signal.SHARE, Signal.DEFEND) for t in everyone}
        specs |= {ActionSpec(phase, s, t) for s in (Signal.ACCUSE, Signal.AGREE, Signal.DISAGREE) for t in others}
        return specs
    return {ActionSpec(phase, VoteType.SKIP)} | {ActionSpec(phase, VoteType.VOTE, t) for t in others}


def expected_mask(env: ImpostorProtocolEnv, agent: int) -> np.ndarray:
    game = env._game
    has_clue = bool((game.clue_target[:, agent] >= 0).any())
    valid = expected_valid_specs(env.phase, agent, game.roles[agent], has_clue)
    return np.array([spec in valid for spec in env.action_table], dtype=np.int8)


def test_action_space_has_33_actions():
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    assert all(env.action_space(a).n == 33 for a in AGENTS)


def test_action_masks_match_rules_in_every_phase_for_both_roles():
    seen = set()
    for env, observations, _ in random_trajectories(range(40)):
        if not env.agents:
            continue
        for i, agent in enumerate(AGENTS):
            mask = observations[agent]["action_mask"]
            np.testing.assert_array_equal(mask, expected_mask(env, i), err_msg=f"{agent} {env.phase.name}")
            seen.add((env.phase, env._game.roles[i]))
    assert seen == {(phase, role) for phase in Phase for role in Role}


def test_mask_counts_per_phase_and_role():
    env = ImpostorProtocolEnv(GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR)))
    observations, _ = env.reset(seed=0)
    assert [int(observations[a]["action_mask"].sum()) for a in AGENTS] == [9, 9, 10]
    observations, *_ = env.step({a: env.action_index(ActionSpec(Phase.ACTION, ActionType.SKIP)) for a in AGENTS})
    assert [int(observations[a]["action_mask"].sum()) for a in AGENTS] == [13, 13, 13]
    observations, *_ = env.step({a: env.action_index(ActionSpec(Phase.COMMUNICATION, Signal.SILENT)) for a in AGENTS})
    assert [int(observations[a]["action_mask"].sum()) for a in AGENTS] == [3, 3, 3]


@pytest.mark.parametrize("seed", range(3))
def test_every_masked_out_action_is_rejected_by_env(seed):
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    observations, _ = env.reset(seed=seed)
    agents = {name: RandomAgent(env.action_space(name), seed=seed + i) for i, name in enumerate(AGENTS)}
    while env.agents:
        valid = {a: agents[a].act(observations[a]) for a in AGENTS}
        for agent in AGENTS:
            for index in np.flatnonzero(observations[agent]["action_mask"] == 0):
                trial = copy.deepcopy(env)
                *_, infos = trial.step({**valid, agent: int(index)})
                assert infos[agent]["invalid_action"], (agent, env.action_table[index])
        observations, *_ = env.step(valid)
