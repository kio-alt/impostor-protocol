"""Balance diagnostics: every crew strategy against every impostor strategy.

Usage (from the repository root):
    python -m scripts.run_matrix --episodes 10000 --seed 0

All cells use ``GameConfig(random_roles=True)`` and the same evaluation-split
env seeds (common random numbers), so cells differ only in the strategies.
Scripted agents are diagnostic opponents, not part of the algorithm comparison.
"""

from __future__ import annotations
import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from environment.game import GameConfig, ImpostorProtocolEnv
from evaluation.episode_logger import run_episode, save_records
from evaluation.matchups import CREW_POLICIES, IMPOSTOR_POLICIES, Matchup, PolicyFactory, build_policies
from evaluation.matrix import Row, dominant_strategies, format_matrix, matrix_row, save_matrix_csv
from evaluation.seeds import episode_seeds


@dataclass(frozen=True)
class MatrixConfig:

    episodes: int = 10_000
    seed: int = 0
    crews: tuple[str, ...] = ("random", "task_only", "scripted_crew", "split_crew")
    impostors: tuple[str, ...] = ("random", "always_sabotage", "stealth", "late_saboteur")
    out_dir: Path = Path("runs/matrix")
    save_logs: bool = False


def run_cell(
    config: MatrixConfig,
    crew: str,
    impostor: str,
    seeds: list[int],
    crew_registry: Mapping[str, PolicyFactory] = CREW_POLICIES,
) -> Row:
    """Play one (crew, impostor) cell and summarise it."""
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    matchup = Matchup(crew=crew, impostor=impostor)
    policies = build_policies(env, matchup, config.seed, crew_registry)
    records = [run_episode(env, policies, s, episode=i, matchup=matchup.name) for i, s in enumerate(seeds)]
    if config.save_logs:
        save_records(config.out_dir / f"{matchup.name}_seed{config.seed}.jsonl", records)
    return matrix_row(crew, impostor, records)


def run_matrix(config: MatrixConfig) -> list[Row]:
    seeds = episode_seeds(config.seed, config.episodes, "eval")
    return [run_cell(config, c, i, seeds) for c in config.crews for i in config.impostors]


def parse_args(argv: Sequence[str] | None = None) -> MatrixConfig:
    d = MatrixConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=d.episodes)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--crews", nargs="+", choices=sorted(CREW_POLICIES), default=list(d.crews))
    parser.add_argument("--impostors", nargs="+", choices=sorted(IMPOSTOR_POLICIES), default=list(d.impostors))
    parser.add_argument("--out-dir", type=Path, default=d.out_dir)
    parser.add_argument("--save-logs", action="store_true", help="also write per-cell JSONL episode logs")
    a = parser.parse_args(argv)
    return MatrixConfig(a.episodes, a.seed, tuple(a.crews), tuple(a.impostors), a.out_dir, a.save_logs)


def main(argv: Sequence[str] | None = None) -> list[Row]:
    config = parse_args(argv)
    rows = run_matrix(config)
    path = config.out_dir / f"matrix_seed{config.seed}.csv"
    save_matrix_csv(path, rows)
    print(f"episodes per cell={config.episodes} | seed={config.seed}\n")
    print(format_matrix(rows))
    print(f"\nDominant crew strategy: {dominant_strategies(rows, 'crew') or 'none'}")
    print(f"Dominant impostor strategy: {dominant_strategies(rows, 'impostor') or 'none'}")
    print(f"\nCSV: {path}")
    return rows


if __name__ == "__main__":
    main()
