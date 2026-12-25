"""Run episodes and log privileged ground truth, one JSONL row per episode.

Ground truth is read from the environment's internal game state after the
episode ends. It is never derived from, or given to, agent observations.

Encoding (same as the environment): per-round arrays are ``[round][agent]``
and contain only the rounds that were played; ``-1`` means "not recorded"
(e.g. no vote because the game ended in the ACTION phase). A vote equal to
``num_agents`` means SKIP.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping
from agents.policy import Policy
from environment.actions import Role
from environment.game import NOT_SET, GameState, ImpostorProtocolEnv

Matrix = list[list[int]]


@dataclass
class EpisodeRecord:
    """Privileged ground truth of one finished episode."""

    episode: int
    seed: int
    roles: list[int]
    rounds_played: int
    episode_length: int
    action_type: Matrix
    action_target: Matrix
    clue_target: Matrix
    clue_action: Matrix
    shared_clue_round: Matrix
    shared_clue_target: Matrix
    shared_clue_action: Matrix
    task_attempts: list[int]
    tasks_completed: list[int]
    sabotage_events: list[int]
    comm_signal: Matrix
    comm_target: Matrix
    votes: Matrix
    winner: str
    win_reason: str
    identified: int | None
    mission_progress: int
    sabotage_count: int
    returns: list[float]
    matchup: str = ""

    @property
    def num_agents(self) -> int:
        return len(self.roles)

    @property
    def impostor(self) -> int:
        return self.roles.index(int(Role.IMPOSTOR))

    @property
    def crew(self) -> list[int]:
        return [i for i, role in enumerate(self.roles) if role == Role.CREWMATE]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeRecord:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def _rows(array: np.ndarray, rounds: int) -> list:
    return array[:rounds].tolist()


def record_from_game(
    game: GameState, *, episode: int, seed: int, episode_length: int, returns: Iterable[float], matchup: str = ""
) -> EpisodeRecord:
    """Build an :class:`EpisodeRecord` from a finished game's internal state."""
    if game.winner is None:
        raise ValueError("episode is not finished")
    rounds = int((game.action_type[:, 0] != NOT_SET).sum())
    return EpisodeRecord(
        episode=episode,
        seed=seed,
        roles=[int(r) for r in game.roles],
        rounds_played=rounds,
        episode_length=episode_length,
        action_type=_rows(game.action_type, rounds),
        action_target=_rows(game.action_target, rounds),
        clue_target=_rows(game.clue_target, rounds),
        clue_action=_rows(game.clue_action, rounds),
        shared_clue_round=_rows(game.shared_clue_round, rounds),
        shared_clue_target=_rows(game.shared_clue_target, rounds),
        shared_clue_action=_rows(game.shared_clue_action, rounds),
        task_attempts=_rows(game.task_attempts, rounds),
        tasks_completed=_rows(game.tasks_completed, rounds),
        sabotage_events=_rows(game.sabotage_events, rounds),
        comm_signal=_rows(game.comm_signal, rounds),
        comm_target=_rows(game.comm_target, rounds),
        votes=_rows(game.votes, rounds),
        winner="crewmates" if game.winner == Role.CREWMATE else "impostor",
        win_reason=str(game.win_reason),
        identified=game.identified,
        mission_progress=int(game.mission_progress),
        sabotage_count=int(game.sabotage_meter),
        returns=[float(x) for x in returns],
        matchup=matchup,
    )


def run_episode(
    env: ImpostorProtocolEnv, policies: Mapping[str, Policy], seed: int, *, episode: int = 0, matchup: str = ""
) -> EpisodeRecord:
    """Play one episode; each policy only ever sees its own observation."""
    observations, _ = env.reset(seed=seed)
    returns = dict.fromkeys(env.possible_agents, 0.0)
    max_steps = 3 * env.config.max_rounds
    steps = 0
    while env.agents:
        if steps >= max_steps:
            raise RuntimeError(f"episode exceeded {max_steps} steps")
        actions = {name: policies[name].act(observations[name]) for name in env.agents}
        observations, rewards, _, _, _ = env.step(actions)
        for name, reward in rewards.items():
            returns[name] += reward
        steps += 1
    return record_from_game(
        env._game,  # Privileged read for logging only.
        episode=episode,
        seed=seed,
        episode_length=steps,
        returns=[returns[name] for name in env.possible_agents],
        matchup=matchup,
    )


def save_records(path: str | Path, records: Iterable[EpisodeRecord]) -> None:
    """Write records as JSON lines (one episode per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict()) + "\n")


def load_records(path: str | Path) -> list[EpisodeRecord]:
    """Read records written by :func:`save_records`."""
    with Path(path).open(encoding="utf-8") as fh:
        return [EpisodeRecord.from_dict(json.loads(line)) for line in fh if line.strip()]
