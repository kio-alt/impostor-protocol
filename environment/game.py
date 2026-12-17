"""Core game logic and PettingZoo ``ParallelEnv`` for The Impostor Protocol.

Round structure
---------------
A round consists of three simultaneous-move sub-phases, and each call to
``step(actions)`` resolves exactly one of them for all agents:

1. ACTION: every agent picks a main action (task, investigate, sabotage, ...).
   All choices are collected first, then resolved together.
2. COMMUNICATION: every agent emits one structured signal (cheap talk).
3. VOTE: every agent votes for another agent or skips.

A full round therefore takes three ``step`` calls, and an episode takes at most
``3 * max_rounds`` steps. Agents always know the current sub-phase from the
``phase`` entry of their observation and from their ``action_mask``.

Resolution order inside the ACTION phase (deterministic):
    sabotage blocks tasks -> progress and meter update -> clues are generated ->
    sabotage threshold check (impostor win) -> mission check (crew win).
The sabotage check runs first, so the impostor wins if both thresholds are
reached in the same round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from environment import rewards as reward_fns
from environment.actions import (
    PUBLIC_ACTIONS,
    ActionSpec,
    ActionType,
    Phase,
    Role,
    VoteType,
    build_action_table,
    default_action,
    describe_action,
    is_valid_action,
)
from environment.communication import Signal, describe_signal
from environment.observations import (
    build_global_state,
    build_observation,
    build_observation_space,
    build_state_space,
)
from environment.rewards import RewardConfig

NOT_SET = -1


@dataclass(frozen=True)
class GameConfig:
    """Configurable game rules. Defaults match the project specification."""

    # Role per agent index. agent_0/agent_1 are crewmates, agent_2 is the impostor.
    roles: tuple[Role, ...] = (Role.CREWMATE, Role.CREWMATE, Role.IMPOSTOR)
    # If True, the roles above are shuffled with the seeded RNG at every reset.
    random_roles: bool = False
    max_rounds: int = 5
    tasks_to_win: int = 3
    sabotage_threshold: int = 3
    sabotage_blocks_tasks: int = 1  # Task completions cancelled per sabotage.
    votes_to_identify: int = 2
    rewards: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if Role.IMPOSTOR not in self.roles or Role.CREWMATE not in self.roles:
            raise ValueError("roles must contain at least one crewmate and one impostor")
        if min(self.max_rounds, self.tasks_to_win, self.sabotage_threshold, self.votes_to_identify) < 1:
            raise ValueError("max_rounds, tasks_to_win, sabotage_threshold and votes_to_identify must be >= 1")


@dataclass
class GameState:
    """Complete internal state, including hidden information. Never given to agents.

    Per-round arrays have shape ``(max_rounds, num_agents)`` (or ``(max_rounds,)``)
    and use ``NOT_SET`` (-1) for "nothing recorded". In ``votes`` a skip is
    stored as ``num_agents``.
    """

    roles: tuple[Role, ...]
    # Hidden: every agent's resolved main action.
    action_type: np.ndarray
    action_target: np.ndarray
    # Private: clue obtained by investigator (column) in each round.
    clue_target: np.ndarray
    clue_action: np.ndarray
    # Public.
    task_attempts: np.ndarray
    tasks_completed: np.ndarray
    sabotage_events: np.ndarray
    public_action_type: np.ndarray
    public_action_target: np.ndarray
    shared_clue_round: np.ndarray
    shared_clue_target: np.ndarray
    shared_clue_action: np.ndarray
    comm_signal: np.ndarray
    comm_target: np.ndarray
    votes: np.ndarray
    round: int = 0
    phase: Phase = Phase.ACTION
    mission_progress: int = 0
    sabotage_meter: int = 0
    # Crewmates who accused/voted against a crewmate; paid out at episode end.
    pending_accusers: list[int] = field(default_factory=list)
    winner: Role | None = None
    win_reason: str | None = None
    identified: int | None = None


def new_game_state(roles: tuple[Role, ...], max_rounds: int) -> GameState:
    """Create the initial internal state for one episode."""
    shape = (max_rounds, len(roles))

    def unset() -> np.ndarray:
        return np.full(shape, NOT_SET, dtype=np.int64)

    def counts() -> np.ndarray:
        return np.zeros(max_rounds, dtype=np.int64)

    return GameState(
        roles=tuple(roles),
        action_type=unset(),
        action_target=unset(),
        clue_target=unset(),
        clue_action=unset(),
        task_attempts=counts(),
        tasks_completed=counts(),
        sabotage_events=counts(),
        public_action_type=unset(),
        public_action_target=unset(),
        shared_clue_round=unset(),
        shared_clue_target=unset(),
        shared_clue_action=unset(),
        comm_signal=unset(),
        comm_target=unset(),
        votes=unset(),
    )


def assign_roles(config: GameConfig, rng: np.random.Generator) -> tuple[Role, ...]:
    """Role assignment hook: fixed by default, shuffled if ``random_roles``."""
    if config.random_roles:
        return tuple(Role(int(r)) for r in rng.permutation(np.array(config.roles)))
    return tuple(config.roles)


WIN_REASONS = {
    "impostor_identified": "the impostor was identified by vote",
    "crewmate_identified": "a crewmate was wrongly identified by vote",
    "mission_complete": "the mission was completed",
    "sabotage_threshold": "the sabotage meter reached the failure threshold",
    "round_limit": "the round limit was reached without mission success",
}


class ImpostorProtocolEnv(ParallelEnv):
    """Three-agent social-deduction environment (PettingZoo Parallel API)."""

    metadata = {"name": "impostor_protocol_v0", "render_modes": ["human", "ansi"], "is_parallelizable": True}

    def __init__(self, config: GameConfig | None = None, render_mode: str | None = None) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.config = config or GameConfig()
        self.render_mode = render_mode

        self.possible_agents = [f"agent_{i}" for i in range(len(self.config.roles))]
        self.agents: list[str] = []
        self._num_players = len(self.possible_agents)

        self.action_table = build_action_table(self._num_players)
        self._default_index = {phase: self.action_table.index(default_action(phase)) for phase in Phase}

        # One space object per agent, created once (PettingZoo requires the
        # same object on every call so that space seeding works).
        self.observation_spaces = {
            agent: build_observation_space(self.config, self._num_players, len(self.action_table))
            for agent in self.possible_agents
        }
        self.action_spaces = {agent: spaces.Discrete(len(self.action_table)) for agent in self.possible_agents}
        state_size = build_global_state(new_game_state(self.config.roles, self.config.max_rounds)).size
        self.state_space = build_state_space(self.config, self._num_players, state_size)

        self._rng: np.random.Generator | None = None
        self._game: GameState | None = None
        self._last_round = 0

    # ------------------------------------------------------------------ API

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        return self.action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        roles = assign_roles(self.config, self._rng)
        self._game = new_game_state(roles, self.config.max_rounds)
        self.agents = list(self.possible_agents)
        self._last_round = 0

        observations = {agent: self._observe(i) for i, agent in enumerate(self.possible_agents)}
        infos = {agent: self._info(invalid=False) for agent in self.possible_agents}
        return observations, infos

    def step(self, actions: dict[str, Any]) -> tuple[dict, dict, dict, dict, dict]:
        """Resolve the current sub-phase using every agent's simultaneous choice."""
        if not self.agents:
            # Episode already over: nothing to resolve and no reward to pay twice.
            return {}, {}, {}, {}, {}

        game = self._game
        phase = game.phase
        self._last_round = game.round

        choices: list[ActionSpec] = []
        invalid: list[bool] = []
        for i, agent in enumerate(self.possible_agents):
            spec, valid = self._resolve_choice(i, actions.get(agent), phase)
            choices.append(spec)
            invalid.append(not valid)

        rewards = reward_fns.invalid_action_rewards(invalid, self.config.rewards)
        if phase == Phase.ACTION:
            rewards += self._resolve_action_phase(choices)
        elif phase == Phase.COMMUNICATION:
            self._resolve_communication_phase(choices)
        else:
            rewards += self._resolve_vote_phase(choices)

        terminated = game.winner is not None
        if terminated:
            # Terminal rewards are added exactly once: afterwards ``self.agents``
            # is empty and further ``step`` calls return empty dictionaries.
            rewards += reward_fns.terminal_rewards(game.winner, game.roles, self.config.rewards)
            rewards += reward_fns.incorrect_accusation_rewards(game.pending_accusers, game.roles, self.config.rewards)
            game.pending_accusers.clear()

        observations = {agent: self._observe(i) for i, agent in enumerate(self.possible_agents)}
        reward_dict = {agent: float(rewards[i]) for i, agent in enumerate(self.possible_agents)}
        # The round limit is a rule of the game (the impostor wins), so it is a
        # true termination, not a truncation. Value targets should not bootstrap.
        terminations = {agent: terminated for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}
        infos = {agent: self._info(invalid[i]) for i, agent in enumerate(self.possible_agents)}

        if terminated:
            self.agents = []
        if self.render_mode == "human":
            self.render()
        return observations, reward_dict, terminations, truncations, infos

    def render(self) -> str | None:
        """Render the *public* view of the most recent round (no hidden info)."""
        if self.render_mode is None:
            gymnasium.logger.warn("render() called without a render_mode; nothing to render.")
            return None
        text = self.public_round_summary(self._last_round)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self) -> None:
        pass

    def state(self) -> np.ndarray:
        """Privileged global state for centralised critics (MAPPO). Not for actors."""
        return build_global_state(self._game)

    # ------------------------------------------------------------ helpers

    @property
    def phase(self) -> Phase:
        """Current public sub-phase."""
        return self._game.phase

    @property
    def current_round(self) -> int:
        """Current public round index (0-based)."""
        return self._game.round

    def action_index(self, spec: ActionSpec) -> int:
        """Flat action id of ``spec`` (useful for scripted agents and tests)."""
        return self.action_table.index(spec)

    def _has_clue(self, agent: int) -> bool:
        return bool((self._game.clue_target[:, agent] != NOT_SET).any())

    def _action_mask(self, agent: int) -> np.ndarray:
        game = self._game
        role = game.roles[agent]
        has_clue = self._has_clue(agent)
        return np.array(
            [is_valid_action(spec, game.phase, agent, role, has_clue) for spec in self.action_table],
            dtype=np.int8,
        )

    def _observe(self, agent: int) -> dict[str, Any]:
        return build_observation(self._game, agent, self._action_mask(agent), self.config)

    def _info(self, invalid: bool) -> dict[str, Any]:
        """Per-agent info. Contains only public data and the agent's own validity flag."""
        game = self._game
        info: dict[str, Any] = {"round": game.round + 1, "phase": game.phase.name, "invalid_action": invalid}
        if game.winner is not None:
            info["winner"] = "crewmates" if game.winner == Role.CREWMATE else "impostor"
            info["win_reason"] = game.win_reason
        return info

    def _resolve_choice(self, agent: int, raw_action: Any, phase: Phase) -> tuple[ActionSpec, bool]:
        """Map a raw action to a valid spec. Missing/invalid choices become the phase no-op."""
        fallback = self.action_table[self._default_index[phase]]
        if raw_action is None:
            return fallback, False
        try:
            index = int(raw_action)
        except (TypeError, ValueError):
            return fallback, False
        if not 0 <= index < len(self.action_table):
            return fallback, False
        spec = self.action_table[index]
        if not is_valid_action(spec, phase, agent, self._game.roles[agent], self._has_clue(agent)):
            return fallback, False
        return spec, True

    def _resolve_action_phase(self, choices: list[ActionSpec]) -> np.ndarray:
        game, config = self._game, self.config
        r = game.round

        for i, spec in enumerate(choices):
            game.action_type[r, i] = spec.kind
            game.action_target[r, i] = NOT_SET if spec.target is None else spec.target

        # Mission resolution. Tasks are public only as anonymous counts.
        attempts = sum(spec.kind == ActionType.COMPLETE_TASK for spec in choices)
        sabotages = sum(spec.kind == ActionType.SABOTAGE for spec in choices)
        blocked = min(attempts, sabotages * config.sabotage_blocks_tasks)
        completed = min(attempts - blocked, config.tasks_to_win - game.mission_progress)
        game.task_attempts[r] = attempts
        game.tasks_completed[r] = completed
        game.sabotage_events[r] = sabotages
        game.mission_progress += completed
        game.sabotage_meter += sabotages

        for i, spec in enumerate(choices):
            if spec.kind == ActionType.INVESTIGATE:
                # Private, truthful clue: the target's resolved action this round.
                game.clue_target[r, i] = spec.target
                game.clue_action[r, i] = choices[spec.target].kind
            if spec.kind in PUBLIC_ACTIONS:
                game.public_action_type[r, i] = spec.kind
                game.public_action_target[r, i] = NOT_SET if spec.target is None else spec.target
            if spec.kind == ActionType.SHARE_CLUE:
                # Costly but verifiable: the environment publishes the real clue,
                # unlike cheap-talk signals in the communication phase.
                clue_round = int(np.flatnonzero(game.clue_target[:r, i] != NOT_SET)[-1])
                game.shared_clue_round[r, i] = clue_round
                game.shared_clue_target[r, i] = game.clue_target[clue_round, i]
                game.shared_clue_action[r, i] = game.clue_action[clue_round, i]
            if spec.kind == ActionType.ACCUSE and self._is_crew_on_crew(i, spec.target):
                game.pending_accusers.append(i)

        rewards = reward_fns.mission_rewards(completed, sabotages, game.roles, config.rewards)

        if game.sabotage_meter >= config.sabotage_threshold:
            self._end_game(Role.IMPOSTOR, "sabotage_threshold")
        elif game.mission_progress >= config.tasks_to_win:
            self._end_game(Role.CREWMATE, "mission_complete")
        else:
            game.phase = Phase.COMMUNICATION
        return rewards

    def _resolve_communication_phase(self, choices: list[ActionSpec]) -> None:
        game = self._game
        for i, spec in enumerate(choices):
            game.comm_signal[game.round, i] = spec.kind
            game.comm_target[game.round, i] = NOT_SET if spec.target is None else spec.target
        game.phase = Phase.VOTE

    def _resolve_vote_phase(self, choices: list[ActionSpec]) -> np.ndarray:
        game, config = self._game, self.config
        r = game.round
        vote_counts = np.zeros(self._num_players, dtype=np.int64)

        for i, spec in enumerate(choices):
            if spec.kind == VoteType.SKIP:
                game.votes[r, i] = self._num_players
                continue
            game.votes[r, i] = spec.target
            vote_counts[spec.target] += 1
            if self._is_crew_on_crew(i, spec.target):
                game.pending_accusers.append(i)

        rewards = np.zeros(self._num_players)
        top_votes = vote_counts.max()
        leaders = np.flatnonzero(vote_counts == top_votes)
        if top_votes >= config.votes_to_identify and len(leaders) == 1:
            identified = int(leaders[0])
            game.identified = identified
            identified_role = game.roles[identified]
            rewards += reward_fns.identification_rewards(identified_role, game.roles, config.rewards)
            if identified_role == Role.IMPOSTOR:
                self._end_game(Role.CREWMATE, "impostor_identified")
            else:
                self._end_game(Role.IMPOSTOR, "crewmate_identified")
        elif r + 1 >= config.max_rounds:
            self._end_game(Role.IMPOSTOR, "round_limit")
        else:
            game.round += 1
            game.phase = Phase.ACTION
        return rewards

    def _is_crew_on_crew(self, accuser: int, target: int) -> bool:
        roles = self._game.roles
        return roles[accuser] == Role.CREWMATE and roles[target] == Role.CREWMATE

    def _end_game(self, winner: Role, reason: str) -> None:
        self._game.winner = winner
        self._game.win_reason = reason

    # ------------------------------------------------------- public view

    def public_round_summary(self, round_index: int) -> str:
        """Describe one round using public information only."""
        game, names = self._game, self.possible_agents
        lines = [f"=== Round {round_index + 1}/{self.config.max_rounds} ==="]

        if game.action_type[round_index, 0] == NOT_SET:
            lines.append("No actions resolved yet.")
            return "\n".join(lines)

        lines.append(
            f"Task events: {game.task_attempts[round_index]} attempted, "
            f"{game.tasks_completed[round_index]} completed | "
            f"Sabotage events: {game.sabotage_events[round_index]}"
        )
        public_acts = []
        for i, name in enumerate(names):
            act = game.public_action_type[round_index, i]
            if act == NOT_SET:
                continue
            if act == ActionType.SHARE_CLUE:
                clue_round = game.shared_clue_round[round_index, i]
                clue_target = names[game.shared_clue_target[round_index, i]]
                clue_action = ActionType(game.shared_clue_action[round_index, i]).name
                public_acts.append(f"{name} SHARE_CLUE [round {clue_round + 1}: {clue_target} did {clue_action}]")
            else:
                target = game.public_action_target[round_index, i]
                spec = ActionSpec(Phase.ACTION, int(act), None if target == NOT_SET else int(target))
                public_acts.append(f"{name} {describe_action(spec, names)}")
        lines.append("Public actions: " + ("; ".join(public_acts) if public_acts else "none"))
        lines.append(
            f"Mission progress: {game.mission_progress}/{self.config.tasks_to_win} | "
            f"Sabotage meter: {game.sabotage_meter}/{self.config.sabotage_threshold}"
        )

        if game.comm_signal[round_index, 0] != NOT_SET:
            messages = []
            for i, name in enumerate(names):
                target = game.comm_target[round_index, i]
                target_name = None if target == NOT_SET else names[target]
                messages.append(f"{name}: {describe_signal(Signal(game.comm_signal[round_index, i]), target_name)}")
            lines.append("Communication: " + " | ".join(messages))

        if game.votes[round_index, 0] != NOT_SET:
            votes = []
            for i, name in enumerate(names):
                vote = game.votes[round_index, i]
                votes.append(f"{name} -> {'skip' if vote == self._num_players else names[vote]}")
            lines.append("Votes: " + ", ".join(votes))
            if game.identified is not None and round_index == game.round:
                lines.append(f"Vote result: {names[game.identified]} was identified")
            else:
                lines.append("Vote result: nobody received enough votes")

        if game.winner is not None and round_index == game.round:
            winner = "CREWMATES win" if game.winner == Role.CREWMATE else "IMPOSTOR wins"
            lines.append(f"GAME OVER: {winner} - {WIN_REASONS[game.win_reason]}.")
        return "\n".join(lines)


def parallel_env(**kwargs: Any) -> ImpostorProtocolEnv:
    """PettingZoo-style factory."""
    return ImpostorProtocolEnv(**kwargs)
