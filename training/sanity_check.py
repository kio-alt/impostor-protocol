"""Sanity check for the PPO core: on an easy game, trained agents must clearly beat random play.

Easy game: tasks_to_win=1 and sabotage_threshold=5. The crew can win in the very first
round: if both crewmates do a task, one sabotage cannot block both. A working PPO should
find this; random agents rarely do.

All three are evaluated on the same evaluation seeds (never used for training):
  1. random agents
  2. IPPO networks before training (freshly initialised)
  3. IPPO networks after training

Usage (from the repository root):
    python -m training.sanity_check
    python -m training.sanity_check --updates 60 --eval-episodes 2000 --seed 0
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence

from agents.policy import Policy
from algorithms.policy_wrapper import load_trained_policies, role_policies
from environment.game import GameConfig, ImpostorProtocolEnv
from evaluation.episode_logger import run_episode
from evaluation.matchups import Matchup, build_policies
from evaluation.metrics import outcome_metrics
from evaluation.seeds import episode_seeds
from training.train_ippo import POLICY_STRUCTURES, IPPOConfig, build_networks, make_env, set_seed, train

EASY_GAME = GameConfig(random_roles=True, tasks_to_win=1, sabotage_threshold=5)
REQUIRED_GAIN = 0.20  # trained crew must win at least 20 percentage points more often than random


def win_rates(env: ImpostorProtocolEnv, policies: Mapping[str, Policy], seeds: Sequence[int]) -> dict[str, float]:
    records = [run_episode(env, policies, seed, episode=i) for i, seed in enumerate(seeds)]
    return outcome_metrics(records)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--structure", choices=sorted(POLICY_STRUCTURES), default="per_role")
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--episodes-per-update", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=2000)
    parser.add_argument("--out-dir", default="runs/sanity")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> bool:
    args = parse_args(argv)
    config = IPPOConfig(
        run_seed=args.seed,
        policy_structure=args.structure,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        game=EASY_GAME,
        log_every=10,
        checkpoint_every=args.updates + 1,  # only final.pt
        out_dir=args.out_dir,
    )
    env = make_env(config)
    eval_seeds = episode_seeds(args.seed, args.eval_episodes, "eval")
    role_to_key = POLICY_STRUCTURES[config.policy_structure]

    random_stats = win_rates(env, build_policies(env, Matchup("random", "random"), args.seed), eval_seeds)
    set_seed(args.seed)  # same starting networks as the training run below
    untrained = role_policies(build_networks(env, config), role_to_key, env, greedy=False, seed=args.seed)
    before_stats = win_rates(env, untrained, eval_seeds)

    run_dir = train(config)
    trained = load_trained_policies(run_dir / "final.pt", env, greedy=False, seed=args.seed)
    after_stats = win_rates(env, trained, eval_seeds)

    print()
    print(f"Easy game (tasks_to_win=1, sabotage_threshold=5), {args.eval_episodes} evaluation games")
    print(f"{'':24s}{'crew win':>10s}{'impostor win':>14s}{'mean length':>13s}")
    for name, stats in (
        ("random agents", random_stats),
        ("IPPO before training", before_stats),
        ("IPPO after training", after_stats),
    ):
        print(
            f"{name:24s}{stats['crew_win_rate']:>10.3f}{stats['impostor_win_rate']:>14.3f}"
            f"{stats['mean_episode_length']:>13.2f}"
        )
    gain = after_stats["crew_win_rate"] - random_stats["crew_win_rate"]
    passed = gain >= REQUIRED_GAIN
    verdict = "PASSED" if passed else "FAILED"
    print(f"\n{verdict}: trained crew wins {gain:+.3f} more often than random crew (needed {REQUIRED_GAIN:+.2f}).")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
