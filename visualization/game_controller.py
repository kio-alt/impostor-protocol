"""Connects the visualization to the real ``ImpostorProtocolEnv``.

The controller owns the environment and the random agents. It never decides
anything on its own: every action comes from a ``RandomAgent`` acting on its
own observation, and every result comes from ``env.step``.

Information boundaries:
- Each agent only ever receives its own observation.
- All agents choose from observations produced *before* the step, so no agent
  can see another agent's choice from the same phase (simultaneous moves).
- The renderer only gets :class:`PublicView` snapshots during play. Rewards are
  kept here and only shown after termination, because crewmates and the
  impostor always receive opposite rewards, which would reveal roles.
- :meth:`GameController.reveal` exposes hidden history only after termination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agents import RandomAgent
from environment import GameConfig, ImpostorProtocolEnv, Phase, Role
from visualization.public_view import PublicView

MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class StepResult:
    """Public outcome of one ``env.step`` (one sub-phase)."""

    phase: Phase
    round_index: int
    before: PublicView
    after: PublicView
    terminated: bool
    truncated: bool
    winner: str | None
    win_reason: str | None


@dataclass(frozen=True)
class PostGameReveal:
    """Hidden information, available only after the episode has terminated."""

    roles: tuple[Role, ...]
    hidden_action_type: np.ndarray  # (rounds, agents), -1 = not played
    hidden_action_target: np.ndarray  # (rounds, agents), -1 = no target
    clue_target: np.ndarray  # (rounds, investigators), -1 = no clue
    clue_action: np.ndarray
    identified: int | None
    episode_returns: dict[str, float]
    winner: str
    win_reason: str
    rounds_played: int
    seed: int


class GameController:
    """Environment lifecycle, action collection, stepping and returns."""

    def __init__(self, seed: int | None = None, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()
        self.env = ImpostorProtocolEnv(self.config)
        self.agent_names: list[str] = list(self.env.possible_agents)
        # Episode seeds come from this generator, so a base seed reproduces the
        # whole sequence of episodes (including restarts).
        self._seed_sequence_rng = np.random.default_rng(seed)
        self._next_seed: int | None = seed
        self.episode_index = 0
        self.restart()

    # ---------------------------------------------------------- lifecycle

    def restart(self, seed: int | None = None) -> None:
        """Reset the environment and create fresh, independently seeded agents."""
        if seed is None:
            seed = self._next_seed if self._next_seed is not None else self._draw_seed()
        self._next_seed = None
        self.seed = int(seed)
        self.episode_index += 1

        observations, _ = self.env.reset(seed=self.seed)
        agent_seeds = np.random.SeedSequence(self.seed).spawn(len(self.agent_names))
        self._agents = {
            name: RandomAgent(self.env.action_space(name), seed=int(child.generate_state(1)[0]))
            for name, child in zip(self.agent_names, agent_seeds)
        }
        self._observations: dict[str, dict[str, Any]] = observations
        self._returns = {name: 0.0 for name in self.agent_names}
        self._terminated = False
        self._truncated = False
        self._winner: str | None = None
        self._win_reason: str | None = None
        self.step_count = 0
        self.last_result: StepResult | None = None
        self.public_view = self._make_public_view()

    def step_phase(self) -> StepResult:
        """Run exactly one ``env.step``: one simultaneous sub-phase."""
        if self.is_over:
            raise RuntimeError("The episode is over; restart to play again.")

        before = self.public_view
        phase, round_index = self.env.phase, self.env.current_round
        # Every agent decides from its own pre-step observation before anything
        # is resolved, so decisions are simultaneous and private.
        actions = {name: self._agents[name].act(self._observations[name]) for name in self.env.agents}
        observations, rewards, terminations, truncations, infos = self.env.step(actions)

        self._observations = observations
        for name, reward in rewards.items():
            self._returns[name] += reward
        self._terminated = any(terminations.values())
        self._truncated = any(truncations.values())
        if self._terminated or self._truncated:
            final_info = infos[self.agent_names[0]]
            self._winner = final_info.get("winner")
            self._win_reason = final_info.get("win_reason")

        self.step_count += 1
        self.public_view = self._make_public_view()
        self.last_result = StepResult(
            phase=phase,
            round_index=round_index,
            before=before,
            after=self.public_view,
            terminated=self._terminated,
            truncated=self._truncated,
            winner=self._winner,
            win_reason=self._win_reason,
        )
        return self.last_result

    # ---------------------------------------------------------- queries

    @property
    def is_over(self) -> bool:
        return self._terminated or self._truncated

    @property
    def active_agents(self) -> list[str]:
        return list(self.env.agents)

    @property
    def winner(self) -> str | None:
        return self._winner

    @property
    def win_reason(self) -> str | None:
        return self._win_reason

    def episode_returns(self) -> dict[str, float]:
        """Cumulative returns. Only meant for post-game screens (they reveal roles)."""
        if not self.is_over:
            raise RuntimeError("Episode returns reveal roles and are only available after the game.")
        return dict(self._returns)

    def reveal(self) -> PostGameReveal:
        """Hidden roles, secret actions and private clues, after termination only."""
        if not self.is_over:
            raise RuntimeError("Hidden information is only revealed after the episode ends.")
        # The environment exposes no public accessor for its history, so the
        # post-game screen reads the internal state, and only at this point.
        game = self.env._game
        return PostGameReveal(
            roles=tuple(game.roles),
            hidden_action_type=game.action_type.copy(),
            hidden_action_target=game.action_target.copy(),
            clue_target=game.clue_target.copy(),
            clue_action=game.clue_action.copy(),
            identified=game.identified,
            episode_returns=dict(self._returns),
            winner=self._winner or "unknown",
            win_reason=self._win_reason or "unknown",
            rounds_played=self.public_view.current_round + 1,
            seed=self.seed,
        )

    # ---------------------------------------------------------- helpers

    def _draw_seed(self) -> int:
        return int(self._seed_sequence_rng.integers(0, MAX_SEED))

    def _make_public_view(self) -> PublicView:
        # Public fields are identical in every agent's observation; any one works.
        observation = self._observations[self.agent_names[0]]
        return PublicView.from_observation(
            observation,
            num_agents=len(self.agent_names),
            max_rounds=self.config.max_rounds,
            tasks_to_win=self.config.tasks_to_win,
            sabotage_threshold=self.config.sabotage_threshold,
            terminated=self.is_over,
        )
