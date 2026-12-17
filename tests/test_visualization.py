"""Tests for the visualization layer (controller, event log, headless renderer)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from environment import Phase
from environment.actions import ActionType
from visualization import EventKind, EventLog, GameController
from visualization.public_view import PUBLIC_KEYS, VOTE_SKIP

PRIVATE_KEYS = {"self_id", "own_role", "own_action_type", "own_action_target", "clue_target", "clue_action", "action_mask"}


def play_to_end(controller: GameController, log: EventLog | None = None) -> None:
    while not controller.is_over:
        result = controller.step_phase()
        if log is not None:
            log.record_step(result)


def test_next_phase_executes_exactly_one_env_step():
    controller = GameController(seed=1)
    assert controller.env.phase == Phase.ACTION
    result = controller.step_phase()
    assert result.phase == Phase.ACTION
    assert controller.step_count == 1
    assert controller.env.phase == Phase.COMMUNICATION or controller.is_over


def test_each_agent_only_receives_its_own_pre_step_observation(monkeypatch):
    controller = GameController(seed=2)
    seen: list[tuple[str, int, int]] = []

    for name, agent in controller._agents.items():
        original = agent.act

        def recording_act(observation, _name=name, _original=original):
            seen.append((_name, int(observation["self_id"]), int(observation["phase"])))
            return _original(observation)

        monkeypatch.setattr(agent, "act", recording_act)

    phase_before = int(controller.env.phase)
    controller.step_phase()
    assert sorted(seen) == [(f"agent_{i}", i, phase_before) for i in range(3)]


def test_public_view_contains_only_public_keys_and_matches_every_agent():
    controller = GameController(seed=3)
    for _ in range(4):
        if controller.is_over:
            break
        controller.step_phase()
        view = controller.public_view
        assert not PRIVATE_KEYS & set(view.arrays)
        for observation in controller._observations.values():
            for key in view.arrays:
                np.testing.assert_array_equal(view.arrays[key], observation[key])
    assert set(PUBLIC_KEYS).isdisjoint(PRIVATE_KEYS)


def test_hidden_information_is_locked_until_the_game_ends():
    controller = GameController(seed=4)
    with pytest.raises(RuntimeError):
        controller.reveal()
    with pytest.raises(RuntimeError):
        controller.episode_returns()
    play_to_end(controller)
    reveal = controller.reveal()
    assert reveal.winner in ("crewmates", "impostor")
    assert len(reveal.roles) == 3
    assert reveal.episode_returns == controller.episode_returns()
    with pytest.raises(RuntimeError):
        controller.step_phase()


def test_restart_resets_episode_and_same_seed_reproduces_events():
    def event_texts(seed: int) -> list[str]:
        controller = GameController(seed=seed)
        log = EventLog()
        log.record_episode_start(controller.public_view, controller.seed, controller.episode_index)
        play_to_end(controller, log)
        return [event.text for event in log.events]

    assert event_texts(11) == event_texts(11)

    controller = GameController(seed=5)
    play_to_end(controller)
    first_seed = controller.seed
    controller.restart()
    assert controller.step_count == 0 and not controller.is_over
    assert controller.seed != first_seed
    assert controller.public_view.mission_progress == 0
    assert controller.last_result is None


@pytest.mark.parametrize("seed", range(8))
def test_event_log_matches_environment_history(seed):
    controller = GameController(seed=seed)
    log = EventLog()
    play_to_end(controller, log)
    game = controller.env._game  # Test-only cross-check against the true state.
    events = log.events

    comm_events = [e for e in events if e.kind == EventKind.COMMUNICATION]
    played_comm = int((game.comm_signal[:, 0] >= 0).sum())
    assert len(comm_events) == played_comm * 3

    vote_events = [e for e in events if e.kind == EventKind.VOTE]
    assert len(vote_events) == int((game.votes[:, 0] >= 0).sum()) * 3

    sabotage_rounds = int((game.sabotage_events > 0).sum())
    assert sum("Sabotage detected" in e.text for e in events) == sabotage_rounds

    public_acts = sum(int(t) in (ActionType.SHARE_CLUE, ActionType.ACCUSE, ActionType.DEFEND) for t in game.action_type.ravel())
    assert sum(e.kind == EventKind.PUBLIC_ACT for e in events) == public_acts

    outcomes = [e for e in events if e.kind == EventKind.OUTCOME]
    assert len(outcomes) == 1 and outcomes[0] is events[-1]
    assert ("CREWMATES WIN" in outcomes[0].text) == (controller.winner == "crewmates")


def test_vote_decoding_matches_environment():
    controller = GameController(seed=6)
    play_to_end(controller)
    view, game = controller.public_view, controller.env._game
    for r in range(view.current_round + 1):
        for agent in range(3):
            raw = int(game.votes[r, agent])
            decoded = view.vote(r, agent)
            if raw == -1:
                assert decoded is None
            elif raw == 3:
                assert decoded == VOTE_SKIP
            else:
                assert decoded == raw


def test_renderer_runs_full_episode_without_leaking_roles():
    pygame = pytest.importorskip("pygame")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from visualization.renderer import Screen, SimulationApp

    app = SimulationApp(seed=3)
    app.init_display()
    try:
        app.run(max_frames=3)
        app.perform("next")
        assert app.controller.step_count == 1 and app.status == "PAUSED"
        app.perform("autoplay")
        app.perform("speed:FAST")
        assert app.status == "RUNNING"
        app.perform("pause")
        steps = app.controller.step_count
        app.run(max_frames=60)
        assert app.controller.step_count == steps

        app.perform("resume")
        for _ in range(400):
            if app.controller.is_over:
                break
            app.step_timer = 0.0
            app.run(max_frames=1)
        assert app.controller.is_over and app.status == "GAME OVER"

        rendered_before_reveal = {key[0] for key in app.ui._text_cache}
        forbidden = {"CREWMATE", "IMPOSTOR", "EPISODE RETURN"}
        assert not forbidden & rendered_before_reveal
        assert not any("investigated" in text or "Return" in text for text in rendered_before_reveal)

        app.perform("results")
        app.run(max_frames=2)
        assert {"CREWMATE", "IMPOSTOR"} <= {key[0] for key in app.ui._text_cache}  # Revealed post-game only.
        app.perform("analysis")
        assert app.screen == Screen.ANALYSIS
        app.run(max_frames=2)
        app.perform("restart")
        assert app.status == "READY" and app.controller.step_count == 0 and app.screen == Screen.MAIN
    finally:
        pygame.quit()
