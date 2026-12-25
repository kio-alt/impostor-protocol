"""Sweep ``investigate_prob`` of the split crew against selected impostors.

Usage (from the repository root):
    python -m scripts.run_split_sweep --episodes 10000 --seed 0

Uses the same evaluation seeds and settings as ``scripts.run_matrix``.
"""

from __future__ import annotations
import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from evaluation.matchups import IMPOSTOR_POLICIES, split_crew_factory
from evaluation.matrix import Row, format_matrix, save_matrix_csv
from evaluation.seeds import episode_seeds
from scripts.run_matrix import MatrixConfig, run_cell


@dataclass(frozen=True)
class SweepConfig:
    episodes: int = 10_000
    seed: int = 0
    probs: tuple[float, ...] = (0.25, 0.5, 0.75)
    impostors: tuple[str, ...] = ("always_sabotage", "late_saboteur")
    out_dir: Path = Path("runs/matrix")


def crew_name(prob: float) -> str:
    return f"split_crew_p{prob:g}"


def run_sweep(config: SweepConfig) -> list[Row]:
    cell_config = MatrixConfig(episodes=config.episodes, seed=config.seed, out_dir=config.out_dir)
    registry = {crew_name(p): split_crew_factory(investigate_prob=p) for p in config.probs}
    seeds = episode_seeds(config.seed, config.episodes, "eval")
    return [run_cell(cell_config, crew, imp, seeds, registry) for crew in registry for imp in config.impostors]


def parse_args(argv: Sequence[str] | None = None) -> SweepConfig:
    d = SweepConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=d.episodes)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--probs", type=float, nargs="+", default=list(d.probs))
    parser.add_argument("--impostors", nargs="+", choices=sorted(IMPOSTOR_POLICIES), default=list(d.impostors))
    parser.add_argument("--out-dir", type=Path, default=d.out_dir)
    a = parser.parse_args(argv)
    return SweepConfig(a.episodes, a.seed, tuple(a.probs), tuple(a.impostors), a.out_dir)


def main(argv: Sequence[str] | None = None) -> list[Row]:
    config = parse_args(argv)
    rows = run_sweep(config)
    path = config.out_dir / f"split_sweep_seed{config.seed}.csv"
    save_matrix_csv(path, rows)
    print(f"episodes per cell={config.episodes} | seed={config.seed}\n")
    print(format_matrix(rows))
    print(f"\nCSV: {path}")
    return rows


if __name__ == "__main__":
    main()
