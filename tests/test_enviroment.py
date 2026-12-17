"""Tests for The Impostor Protocol environment."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces
from pettingzoo.test import parallel_api_test, parallel_seed_test

from agents import RandomAgent
from environment import (
    ActionSpec,
    ActionType,
    GameConfig,
    ImpostorProtocolEnv,
    Phase,
    Role,
    Signal,
    VoteType,
)

AGENTS = ["agent_0", "agent_1", "agent_2"]
CREW_0, CREW_1, IMPOSTOR = 0, 1, 2


# ----------------------------------------------------------------- helpers


def action(env: ImpostorProtocolEnv, kind: ActionType, target: int | None = None) -> int:
    return env.action_index(ActionSpec(Phase.ACTION, kind, target))


def signal(env: ImpostorProtocolEnv, kind: Signal, target: int | None = None) -> int:
    return env.action_index(ActionSpec(Phase.COMMUNICATION, kind, target))


def vote(env: ImpostorProtocolEnv, target: int | None = None) -> int:
    kind = VoteType.SKIP if target is None else VoteType.VOTE
    return env.action_index(ActionSpec(Phase.VOTE, kind, target))


def step_all(env: ImpostorProtocolEnv, choices: list[int]):
    return env.step(dict(zip(AGENTS, choices)))


def skip_action_phase(env):
    return step_all(env, [action(env, ActionType.SKIP)] * 3)


def silent_phase(env):
    return step_all(env, [signal(env, Signal.SILENT)] * 3)


def skip_vote_phase(env):
    return step_all(env, [vote(env)] * 3)


def play_round(env, actions: list[int], signals: list[int] | None = None, votes: list[int] | None = None):
    """Play one full round; returns the outputs of the three sub-phase steps."""
    outputs = [step_all(env, actions)]
    if env.agents:
        outputs.append(step_all(env, signals or [signal(env, Signal.SILENT)] * 3))
    if env.agents:
        outputs.append(step_all(env, votes or [vote(env)] * 3))
    return outputs


def total_rewards(outputs) -> dict[str, float]:
    totals = {agent: 0.0 for agent in AGENTS}
    for _, rewards, _, _, _ in outputs:
        for agent, value in rewards.items():
            totals[agent] += value
    return totals


@pytest.fixture
def env() -> ImpostorProtocolEnv:
    environment = ImpostorProtocolEnv()
    environment.reset(seed=0)
    return environment


# ---------------------------------------------------------- initialisation


def test_initialization_and_reset_dictionaries():
    env = ImpostorProtocolEnv()
    observations, infos = env.reset(seed=123)
    assert env.possible_agents == AGENTS
    assert env.agents == AGENTS
    assert set(observations) == set(AGENTS)
    assert set(infos) == set(AGENTS)
    assert env.phase == Phase.ACTION
    assert env.current_round == 0


def test_number_of_agents():
    env = ImpostorProtocolEnv()
    env.reset(seed=0)
    assert env.num_agents == 3
    assert env.max_num_agents == 3


def test_fixed_role_assignment_across_episodes():
    env = ImpostorProtocolEnv()
    for seed in range(5):
        observations, _ = env.reset(seed=seed)
        roles = [int(observations[agent]["own_role"]) for agent in AGENTS]
        assert roles == [Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR]


def test_random_roles_are_seeded_and_keep_one_impostor():
    config = GameConfig(random_roles=True)
    assignments = set()
    for seed in range(20):
        env_a, env_b = ImpostorProtocolEnv(config), ImpostorProtocolEnv(config)
        obs_a, _ = env_a.reset(seed=seed)
        obs_b, _ = env_b.reset(seed=seed)
        roles = tuple(int(obs_a[agent]["own_role"]) for agent in AGENTS)
        assert roles == tuple(int(obs_b[agent]["own_role"]) for agent in AGENTS)
        assert roles.count(Role.IMPOSTOR) == 1
        assignments.add(roles)
    assert len(assignments) > 1


# ----------------------------------------------------------------- spaces


def test_observations_are_valid_for_every_agent_through_an_episode():
    env = ImpostorProtocolEnv()
    observations, _ = env.reset(seed=7)
    agents = {name: RandomAgent(env.action_space(name), seed=i) for i, name in enumerate(AGENTS)}
    while True:
        for agent in AGENTS:
            space = env.observation_space(agent)
            assert space.contains(observations[agent]), agent
            assert spaces.flatten(space, observations[agent]).shape == (spaces.flatdim(space),)
        if not env.agents:
            break
        observations, *_ = env.step({name: agents[name].act(observations[name]) for name in env.agents})


def test_action_spaces_are_identical_discrete_spaces(env):
    sizes = {env.action_space(agent).n for agent in AGENTS}
    assert len(sizes) == 1
    for agent in AGENTS:
        assert isinstance(env.action_space(agent), spaces.Discrete)
        assert env.action_space(agent) is env.action_space(agent)
    assert env.action_space("agent_0").n == len(env.action_table)


def test_action_masks_respect_role_and_phase(env):
    observations, _ = env.reset(seed=0)
    sabotage = action(env, ActionType.SABOTAGE)
    assert observations["agent_0"]["action_mask"][sabotage] == 0
    assert observations["agent_1"]["action_mask"][sabotage] == 0
    assert observations["agent_2"]["action_mask"][sabotage] == 1
    for agent in AGENTS:
        mask = observations[agent]["action_mask"]
        assert mask[action(env, ActionType.COMPLETE_TASK)] == 1
        assert mask[action(env, ActionType.SHARE_CLUE)] == 0  # No clue yet.
        assert mask[signal(env, Signal.SILENT)] == 0  # Wrong phase.
        assert mask[vote(env)] == 0
    own = AGENTS.index("agent_0")
    assert observations["agent_0"]["action_mask"][action(env, ActionType.INVESTIGATE, own)] == 0

    observations, *_ = skip_action_phase(env)
    assert all(observations[a]["action_mask"][signal(env, Signal.SILENT)] == 1 for a in AGENTS)
    assert all(observations[a]["action_mask"][action(env, ActionType.SKIP)] == 0 for a in AGENTS)


def test_invalid_and_missing_actions_become_no_ops(env):
    observations, _, _, _, infos = env.step(
        {"agent_0": signal(env, Signal.SILENT), "agent_1": 10_000, "agent_2": action(env, ActionType.SKIP)}
    )
    assert infos["agent_0"]["invalid_action"]
    assert infos["agent_1"]["invalid_action"]
    assert not infos["agent_2"]["invalid_action"]
    assert observations["agent_0"]["own_action_type"][0] == ActionType.SKIP + 1
    assert env.phase == Phase.COMMUNICATION

    _, _, _, _, infos = env.step({"agent_0": signal(env, Signal.SILENT)})  # Others missing.
    assert infos["agent_1"]["invalid_action"] and infos["agent_2"]["invalid_action"]
    assert env.phase == Phase.VOTE


# --------------------------------------------------------------- mechanics


def test_successful_task_completion(env):
    _, rewards, terminations, _, _ = step_all(
        env, [action(env, ActionType.COMPLETE_TASK)] * 2 + [action(env, ActionType.SKIP)]
    )
    observations = env.step({})[0]  # Communication (missing -> silent).
    assert env._game.mission_progress == 2
    assert rewards == {"agent_0": 2.0, "agent_1": 2.0, "agent_2": -2.0}
    assert not any(terminations.values())
    for agent in AGENTS:
        assert observations[agent]["mission_progress"] == 2
        assert observations[agent]["task_attempts"][0] == 2
        assert observations[agent]["tasks_completed"][0] == 2


def test_impostor_can_complete_tasks_too(env):
    _, rewards, *_ = step_all(env, [action(env, ActionType.SKIP)] * 2 + [action(env, ActionType.COMPLETE_TASK)])
    assert env._game.mission_progress == 1
    assert rewards["agent_2"] == -1.0


def test_sabotage_blocks_a_task_and_raises_meter(env):
    observations, rewards, _, _, infos = step_all(
        env, [action(env, ActionType.COMPLETE_TASK)] * 2 + [action(env, ActionType.SABOTAGE)]
    )
    game = env._game
    assert game.sabotage_meter == 1
    assert game.mission_progress == 1  # Two attempts, one blocked.
    assert not infos["agent_2"]["invalid_action"]
    # +1 task, -1 sabotage for the crew -> net zero this round.
    assert rewards == {"agent_0": 0.0, "agent_1": 0.0, "agent_2": 0.0}
    for agent in AGENTS:
        assert observations[agent]["sabotage_events"][0] == 1
        assert observations[agent]["sabotage_meter"] == 1


def test_crewmates_cannot_sabotage(env):
    _, rewards, _, _, infos = step_all(env, [action(env, ActionType.SABOTAGE)] * 2 + [action(env, ActionType.SKIP)])
    assert env._game.sabotage_meter == 0
    assert infos["agent_0"]["invalid_action"] and infos["agent_1"]["invalid_action"]
    assert env._game.action_type[0, CREW_0] == ActionType.SKIP
    assert all(value == 0.0 for value in rewards.values())


def test_communication_history_is_public_and_recorded(env):
    skip_action_phase(env)
    observations, rewards, *_ = step_all(
        env,
        [signal(env, Signal.ACCUSE, IMPOSTOR), signal(env, Signal.AGREE, CREW_0), signal(env, Signal.DEFEND, IMPOSTOR)],
    )
    expected_signals = np.array([Signal.ACCUSE, Signal.AGREE, Signal.DEFEND]) + 1
    expected_targets = np.array([IMPOSTOR, CREW_0, IMPOSTOR]) + 1
    for agent in AGENTS:
        np.testing.assert_array_equal(observations[agent]["comm_signal"][0], expected_signals)
        np.testing.assert_array_equal(observations[agent]["comm_target"][0], expected_targets)
        assert not observations[agent]["comm_signal"][1:].any()
    assert all(value == 0.0 for value in rewards.values())


def test_signals_are_not_treated_as_truth(env):
    """A false accusation signal has no mechanical effect on the game."""
    skip_action_phase(env)
    step_all(env, [signal(env, Signal.SILENT), signal(env, Signal.SILENT), signal(env, Signal.ACCUSE, CREW_0)])
    observations, *_ = skip_vote_phase(env)
    assert env.agents == AGENTS
    assert observations["agent_1"]["clue_target"].sum() == 0


def test_invalid_signal_targets(env):
    skip_action_phase(env)
    _, _, _, _, infos = step_all(
        env,
        [signal(env, Signal.ACCUSE, CREW_0), signal(env, Signal.DEFEND, CREW_1), signal(env, Signal.SILENT)],
    )
    assert infos["agent_0"]["invalid_action"]  # Cannot accuse self.
    assert not infos["agent_1"]["invalid_action"]  # May defend self.
    assert env._game.comm_signal[0, CREW_0] == Signal.SILENT


def test_investigation_creates_private_clue(env):
    observations, *_ = step_all(
        env, [action(env, ActionType.INVESTIGATE, IMPOSTOR), action(env, ActionType.SKIP), action(env, ActionType.SABOTAGE)]
    )
    assert observations["agent_0"]["clue_target"][0] == IMPOSTOR + 1
    assert observations["agent_0"]["clue_action"][0] == ActionType.SABOTAGE + 1
    for agent in ("agent_1", "agent_2"):
        assert not observations[agent]["clue_target"].any()
        assert not observations[agent]["clue_action"].any()
    # Investigation is secret: it does not appear in the public action record.
    assert not observations["agent_1"]["public_action_type"].any()


def test_share_clue_publishes_verified_clue(env):
    outputs = play_round(
        env, [action(env, ActionType.INVESTIGATE, IMPOSTOR), action(env, ActionType.SKIP), action(env, ActionType.SABOTAGE)]
    )
    next_round_observations = outputs[-1][0]
    assert next_round_observations["agent_0"]["action_mask"][action(env, ActionType.SHARE_CLUE)] == 1
    assert next_round_observations["agent_1"]["action_mask"][action(env, ActionType.SHARE_CLUE)] == 0

    observations, *_ = step_all(env, [action(env, ActionType.SHARE_CLUE)] + [action(env, ActionType.SKIP)] * 2)
    for agent in AGENTS:
        obs = observations[agent]
        assert obs["public_action_type"][1, CREW_0] == ActionType.SHARE_CLUE + 1
        assert obs["shared_clue_round"][1, CREW_0] == 0 + 1
        assert obs["shared_clue_target"][1, CREW_0] == IMPOSTOR + 1
        assert obs["shared_clue_action"][1, CREW_0] == ActionType.SABOTAGE + 1


def test_share_clue_without_clue_is_invalid(env):
    _, _, _, _, infos = step_all(env, [action(env, ActionType.SHARE_CLUE)] + [action(env, ActionType.SKIP)] * 2)
    assert infos["agent_0"]["invalid_action"]
    assert env._game.public_action_type[0, CREW_0] == -1


# ------------------------------------------------------------------ voting


def test_voting_identifies_impostor_and_crew_wins(env):
    skip_action_phase(env)
    silent_phase(env)
    _, rewards, terminations, truncations, infos = step_all(
        env, [vote(env, IMPOSTOR), vote(env, IMPOSTOR), vote(env, CREW_0)]
    )
    assert all(terminations.values())
    assert not any(truncations.values())
    assert infos["agent_0"]["winner"] == "crewmates"
    assert infos["agent_0"]["win_reason"] == "impostor_identified"
    # Win (+10) + correct identification (+2). agent_2's vote is not a crew accusation.
    assert rewards == {"agent_0": 12.0, "agent_1": 12.0, "agent_2": -12.0}
    assert env.agents == []


def test_incorrect_vote_identifies_crewmate_and_impostor_wins(env):
    skip_action_phase(env)
    silent_phase(env)
    _, rewards, terminations, _, infos = step_all(env, [vote(env, CREW_1), vote(env), vote(env, CREW_1)])
    assert all(terminations.values())
    assert infos["agent_1"]["winner"] == "impostor"
    assert infos["agent_1"]["win_reason"] == "crewmate_identified"
    # agent_0 wrongly accused a crewmate: -10 loss, -1 incorrect accusation.
    assert rewards == {"agent_0": -11.0, "agent_1": -10.0, "agent_2": 11.0}


def test_no_majority_continues_episode(env):
    skip_action_phase(env)
    silent_phase(env)
    observations, rewards, terminations, _, _ = step_all(
        env, [vote(env, CREW_1), vote(env, IMPOSTOR), vote(env, CREW_0)]
    )
    assert not any(terminations.values())
    assert env.current_round == 1 and env.phase == Phase.ACTION
    # The crew-on-crew vote penalty is deferred so rewards cannot reveal roles mid-episode.
    assert all(value == 0.0 for value in rewards.values())
    expected_votes = np.array([CREW_1, IMPOSTOR, CREW_0]) + 1
    for agent in AGENTS:
        np.testing.assert_array_equal(observations[agent]["votes"][0], expected_votes)


def test_deferred_accusation_penalty_paid_once_at_end(env):
    outputs = play_round(
        env,
        [action(env, ActionType.ACCUSE, CREW_1)] + [action(env, ActionType.SKIP)] * 2,
        votes=[vote(env, CREW_1), vote(env), vote(env)],
    )
    assert all(value == 0.0 for value in total_rewards(outputs).values())
    for _ in range(4):
        outputs += play_round(env, [action(env, ActionType.SKIP)] * 3)
    totals = total_rewards(outputs)
    # Two crew-on-crew accusations (formal ACCUSE + vote), then a round-limit loss.
    assert totals == {"agent_0": -12.0, "agent_1": -10.0, "agent_2": 12.0}


# -------------------------------------------------------- victory / limits


def test_crew_victory_by_mission_completion(env):
    tasks = [action(env, ActionType.COMPLETE_TASK)] * 2 + [action(env, ActionType.SKIP)]
    outputs = play_round(env, tasks)
    _, rewards, terminations, _, infos = step_all(env, tasks)
    outputs.append((None, rewards, terminations, None, infos))
    assert all(terminations.values())
    assert env._game.mission_progress == 3
    assert infos["agent_0"]["winner"] == "crewmates"
    assert infos["agent_0"]["win_reason"] == "mission_complete"
    # Only the task that was actually needed is rewarded (2 + 1), plus the win.
    assert rewards == {"agent_0": 11.0, "agent_1": 11.0, "agent_2": -11.0}
    assert total_rewards(outputs) == {"agent_0": 13.0, "agent_1": 13.0, "agent_2": -13.0}


def test_impostor_victory_by_sabotage_threshold(env):
    sabotage = [action(env, ActionType.SKIP)] * 2 + [action(env, ActionType.SABOTAGE)]
    play_round(env, sabotage)
    play_round(env, sabotage)
    _, rewards, terminations, _, infos = step_all(env, sabotage)
    assert all(terminations.values())
    assert env.current_round == 2
    assert infos["agent_2"]["winner"] == "impostor"
    assert infos["agent_2"]["win_reason"] == "sabotage_threshold"
    assert rewards == {"agent_0": -11.0, "agent_1": -11.0, "agent_2": 11.0}


def test_sabotage_threshold_takes_priority_over_mission():
    env = ImpostorProtocolEnv(GameConfig(sabotage_threshold=1, tasks_to_win=1))
    env.reset(seed=0)
    _, _, _, _, infos = step_all(env, [action(env, ActionType.COMPLETE_TASK)] * 2 + [action(env, ActionType.SABOTAGE)])
    assert infos["agent_0"]["winner"] == "impostor"


def test_five_round_limit_terminates_with_impostor_win(env):
    steps = 0
    while env.agents:
        if env.phase == Phase.ACTION:
            outputs = skip_action_phase(env)
        elif env.phase == Phase.COMMUNICATION:
            outputs = silent_phase(env)
        else:
            outputs = skip_vote_phase(env)
        steps += 1
    _, rewards, terminations, truncations, infos = outputs
    assert steps == 15  # 5 rounds x 3 sub-phases.
    assert all(terminations.values())
    assert not any(truncations.values())
    assert infos["agent_0"]["winner"] == "impostor"
    assert infos["agent_0"]["win_reason"] == "round_limit"
    assert rewards == {"agent_0": -10.0, "agent_1": -10.0, "agent_2": 10.0}


def test_step_after_termination_returns_nothing(env):
    skip_action_phase(env)
    silent_phase(env)
    step_all(env, [vote(env, IMPOSTOR), vote(env, IMPOSTOR), vote(env)])
    assert env.step({agent: 0 for agent in AGENTS}) == ({}, {}, {}, {}, {})


# --------------------------------------------------------- reproducibility


def run_random_episode(seed: int, config: GameConfig | None = None):
    env = ImpostorProtocolEnv(config)
    observations, _ = env.reset(seed=seed)
    agents = {name: RandomAgent(env.action_space(name), seed=seed + i) for i, name in enumerate(AGENTS)}
    trajectory = []
    while env.agents:
        actions = {name: agents[name].act(observations[name]) for name in env.agents}
        observations, rewards, terminations, _, infos = env.step(actions)
        trajectory.append((actions, rewards, terminations, env.state().tolist()))
    return trajectory, infos


def test_same_seed_reproduces_episode():
    for seed in range(10):
        assert run_random_episode(seed) == run_random_episode(seed)
        config = GameConfig(random_roles=True)
        assert run_random_episode(seed, config) == run_random_episode(seed, config)


def test_pettingzoo_parallel_api():
    parallel_api_test(ImpostorProtocolEnv(), num_cycles=100)


def test_pettingzoo_parallel_seed():
    parallel_seed_test(lambda: ImpostorProtocolEnv(GameConfig(random_roles=True)), num_cycles=100)


# ------------------------------------------------------- information leaks


def observations_after(actions: list[int], config: GameConfig | None = None, seed: int = 0):
    env = ImpostorProtocolEnv(config)
    env.reset(seed=seed)
    return step_all(env, actions)[0]


def assert_same_observation(obs_a, obs_b):
    assert obs_a.keys() == obs_b.keys()
    for key in obs_a:
        np.testing.assert_array_equal(obs_a[key], obs_b[key], err_msg=key)


def test_hidden_actions_do_not_leak_to_other_agents():
    env = ImpostorProtocolEnv()
    env.reset(seed=0)
    skip, task = action(env, ActionType.SKIP), action(env, ActionType.COMPLETE_TASK)
    # The impostor secretly investigates instead of skipping; agent_1 investigates instead of skipping.
    world_a = observations_after([task, skip, skip])
    world_b = observations_after([task, action(env, ActionType.INVESTIGATE, IMPOSTOR), action(env, ActionType.INVESTIGATE, CREW_0)])
    assert_same_observation(world_a["agent_0"], world_b["agent_0"])


def test_observation_does_not_depend_on_other_agents_roles():
    """agent_0's observation must be identical whoever the impostor is."""
    env = ImpostorProtocolEnv()
    roles_impostor_1 = GameConfig(roles=(Role.CREWMATE, Role.IMPOSTOR, Role.CREWMATE))
    roles_impostor_2 = GameConfig(roles=(Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR))
    actions = [action(env, ActionType.COMPLETE_TASK), action(env, ActionType.SKIP), action(env, ActionType.SKIP)]
    assert_same_observation(
        observations_after(actions, roles_impostor_1)["agent_0"],
        observations_after(actions, roles_impostor_2)["agent_0"],
    )
    env_1, env_2 = ImpostorProtocolEnv(roles_impostor_1), ImpostorProtocolEnv(roles_impostor_2)
    assert_same_observation(env_1.reset(seed=0)[0]["agent_0"], env_2.reset(seed=0)[0]["agent_0"])


def test_infos_and_render_hide_roles_during_play():
    env = ImpostorProtocolEnv(render_mode="ansi")
    _, infos = env.reset(seed=0)
    _, _, _, _, step_infos = step_all(
        env, [action(env, ActionType.COMPLETE_TASK), action(env, ActionType.SKIP), action(env, ActionType.SABOTAGE)]
    )
    for info in (*infos.values(), *step_infos.values()):
        assert set(info) == {"round", "phase", "invalid_action"}
    text = env.render()
    assert "IMPOSTOR" not in text.upper().replace("IMPOSTOR_PROTOCOL", "")
    assert "SABOTAGE" not in text  # The saboteur's action is not attributed publicly.
    assert "Sabotage events: 1" in text


def test_only_own_role_is_observed(env):
    observations, _ = env.reset(seed=0)
    role_keys = [key for key in observations["agent_0"] if "role" in key]
    assert role_keys == ["own_role"]
    shapes = {agent: {k: np.shape(v) for k, v in observations[agent].items()} for agent in AGENTS}
    assert shapes["agent_0"] == shapes["agent_1"] == shapes["agent_2"]
