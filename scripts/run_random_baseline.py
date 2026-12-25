"""Evaluate a baseline matchup (default: random vs random) and summarise it.

Usage (from the repository root):
    python -m scripts.run_random_baseline --episodes 10000 --seed 0
    python -m scripts.run_random_baseline --crew scripted_crew --seed 0

Episodes use ``GameConfig(random_roles=True)`` and env seeds from the
evaluation split, which is disjoint from the training split.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from environment.game import GameConfig, ImpostorProtocolEnv
from evaluation.episode_logger import EpisodeRecord, run_episode, save_records
from evaluation.matchups import CREW_POLICIES, IMPOSTOR_POLICIES, Matchup, build_policies
from evaluation.metrics import summarize
from evaluation.seeds import episode_seeds
from evaluation.summary import format_summary, save_summary_csv


@dataclass(frozen=True)
class BaselineConfig:
    episodes: int = 10_000
    seed: int = 0
    crew: str = "random"
    impostor: str = "random"
    out_dir: Path = Path("runs/baselines")


def run_baseline(config: BaselineConfig) -> list[EpisodeRecord]:
    """Play ``config.episodes`` evaluation episodes and return their records."""
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    matchup = Matchup(crew=config.crew, impostor=config.impostor)
    policies = build_policies(env, matchup, config.seed)
    seeds = episode_seeds(config.seed, config.episodes, "eval")
    return [run_episode(env, policies, s, episode=i, matchup=matchup.name) for i, s in enumerate(seeds)]


def parse_args(argv: Sequence[str] | None = None) -> BaselineConfig:
    defaults = BaselineConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--crew", choices=sorted(CREW_POLICIES), default=defaults.crew)
    parser.add_argument("--impostor", choices=sorted(IMPOSTOR_POLICIES), default=defaults.impostor)
    parser.add_argument("--out-dir", type=Path, default=defaults.out_dir)
    args = parser.parse_args(argv)
    return BaselineConfig(args.episodes, args.seed, args.crew, args.impostor, args.out_dir)


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    config = parse_args(argv)
    records = run_baseline(config)
    stem = config.out_dir / f"{Matchup(config.crew, config.impostor).name}_seed{config.seed}"
    save_records(stem.with_suffix(".jsonl"), records)
    summary = summarize(records)
    save_summary_csv(f"{stem}_summary.csv", summary)
    title = f"{Matchup(config.crew, config.impostor).name} | episodes={config.episodes} | seed={config.seed}"
    print(format_summary(summary, title))
    print(f"\nLog: {stem.with_suffix('.jsonl')}\nSummary: {stem}_summary.csv")
    return summary


if __name__ == "__main__":
    main()
