"""Observation construction (partial observability) for The Impostor Protocol.

Every agent receives a ``gymnasium.spaces.Dict`` observation with identical
keys and fixed shapes regardless of role, so the observation's *structure*
never reveals who the impostor is. Values are built only from:

- public information shared by all agents, and
- the observing agent's own private information.

Hidden information (other agents' roles, other agents' clues, who completed a
task, who sabotaged, who investigated whom) is never copied into an
observation.

Encoding convention: categorical histories are ``MultiDiscrete`` arrays where
``0`` means "nothing recorded" (e.g. a future round) and ``k + 1`` encodes
category/agent ``k``. ``gymnasium.spaces.flatten`` turns the whole observation
into a fixed-length one-hot vector, which suits future neural-network policies.

The global state for a centralised critic (MAPPO) is built separately by
:func:`build_global_state` and must never be given to the agents' actors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces

from environment.actions import ActionType, Phase, Role
from environment.communication import Signal

if TYPE_CHECKING:
    from environment.game import GameConfig, GameState


def build_observation_space(config: GameConfig, num_agents: int, num_actions: int) -> spaces.Dict:
    """Observation space shared by every agent."""
    rounds = config.max_rounds
    num_action_types = len(ActionType)

    def per_round(n: int) -> spaces.MultiDiscrete:
        return spaces.MultiDiscrete(np.full(rounds, n, dtype=np.int64))

    def per_round_per_agent(n: int) -> spaces.MultiDiscrete:
        return spaces.MultiDiscrete(np.full((rounds, num_agents), n, dtype=np.int64))

    return spaces.Dict(
        {
            # --- Private information (only about the observing agent) ---
            "self_id": spaces.Discrete(num_agents),
            "own_role": spaces.Discrete(len(Role)),
            "own_action_type": per_round(num_action_types + 1),
            "own_action_target": per_round(num_agents + 1),
            "clue_target": per_round(num_agents + 1),
            "clue_action": per_round(num_action_types + 1),
            # --- Public information ---
            "phase": spaces.Discrete(len(Phase)),
            "current_round": spaces.Discrete(rounds),
            "remaining_rounds": spaces.Discrete(rounds),
            "mission_progress": spaces.Discrete(config.tasks_to_win + 1),
            "sabotage_meter": spaces.Discrete(config.sabotage_threshold + 1),
            "task_attempts": per_round(num_agents + 1),
            "tasks_completed": per_round(num_agents + 1),
            "sabotage_events": per_round(num_agents + 1),
            "public_action_type": per_round_per_agent(num_action_types + 1),
            "public_action_target": per_round_per_agent(num_agents + 1),
            "shared_clue_round": per_round_per_agent(rounds + 1),
            "shared_clue_target": per_round_per_agent(num_agents + 1),
            "shared_clue_action": per_round_per_agent(num_action_types + 1),
            "comm_signal": per_round_per_agent(len(Signal) + 1),
            "comm_target": per_round_per_agent(num_agents + 1),
            "votes": per_round_per_agent(num_agents + 2),  # 0 none, 1..n target, n+1 skip
            # Valid flat actions for this agent in the current phase.
            "action_mask": spaces.Box(0, 1, shape=(num_actions,), dtype=np.int8),
        }
    )


def build_observation(game: GameState, agent: int, action_mask: np.ndarray, config: GameConfig) -> dict[str, Any]:
    """Build ``agent``'s observation from the internal game state."""
    return {
        # Private: own role, own actions and own investigation results only.
        "self_id": np.int64(agent),
        "own_role": np.int64(game.roles[agent]),
        "own_action_type": game.action_type[:, agent] + 1,
        "own_action_target": game.action_target[:, agent] + 1,
        "clue_target": game.clue_target[:, agent] + 1,
        "clue_action": game.clue_action[:, agent] + 1,
        # Public.
        "phase": np.int64(game.phase),
        "current_round": np.int64(game.round),
        "remaining_rounds": np.int64(config.max_rounds - 1 - game.round),
        "mission_progress": np.int64(min(game.mission_progress, config.tasks_to_win)),
        "sabotage_meter": np.int64(min(game.sabotage_meter, config.sabotage_threshold)),
        **_public_histories(game),
        "action_mask": action_mask.astype(np.int8),
    }


def _public_histories(game: GameState) -> dict[str, np.ndarray]:
    """Public per-round records, identical for every agent."""
    return {
        "task_attempts": game.task_attempts.copy(),
        "tasks_completed": game.tasks_completed.copy(),
        "sabotage_events": game.sabotage_events.copy(),
        "public_action_type": game.public_action_type + 1,
        "public_action_target": game.public_action_target + 1,
        "shared_clue_round": game.shared_clue_round + 1,
        "shared_clue_target": game.shared_clue_target + 1,
        "shared_clue_action": game.shared_clue_action + 1,
        "comm_signal": game.comm_signal + 1,
        "comm_target": game.comm_target + 1,
        "votes": game.votes + 1,
    }


def build_global_state(game: GameState) -> np.ndarray:
    """Full-information state vector for a centralised critic (CTDE / MAPPO).

    Contains hidden roles and every agent's true actions. It is exposed only via
    ``env.state()`` and must never be fed to decentralised actors.
    """
    scalars = np.array([game.phase, game.round, game.mission_progress, game.sabotage_meter], dtype=np.int64)
    parts = [
        np.asarray(game.roles, dtype=np.int64),
        (game.action_type + 1).ravel(),
        (game.action_target + 1).ravel(),
        scalars,
        *(history.ravel() for history in _public_histories(game).values()),
    ]
    return np.concatenate(parts).astype(np.int64)


def build_state_space(config: GameConfig, num_agents: int, state_size: int) -> spaces.Box:
    """Box space bounding :func:`build_global_state`."""
    high = max(
        config.max_rounds,
        num_agents + 1,
        len(ActionType),
        len(Signal),
        config.tasks_to_win,
        config.sabotage_threshold,
    )
    return spaces.Box(0, high, shape=(state_size,), dtype=np.int64)
