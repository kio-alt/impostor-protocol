"""Train IPPO agents on The Impostor Protocol.

IPPO (Independent PPO): every agent plays with an actor and a critic that see only that
agent's own observation, never ``env.state()``. Roles are shuffled every game
(``random_roles=True``) and the environment seeds come from the *training* range of
``evaluation.seeds`` (evaluation uses a separate range).

Policy structures (``--structure``):
  per_role                 one network for the crewmates (shared by both), one for the impostor
  shared_role_conditioned  one network for everybody; it reads its role from ``own_role``

Output (in runs/ippo/<structure>_seed<N>/, which git ignores):
  config.json, train_log.csv (one row every --log-every updates),
  checkpoint_<update>.pt every --checkpoint-every updates, and final.pt

Usage (from the repository root):
  python -m training.train_ippo --updates 300 --seed 0
  python -m training.train_ippo --structure shared_role_conditioned --seed 1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces

from algorithms.networks import ActorCritic, flatten_observation
from algorithms.ppo import PPOConfig, ppo_update
from algorithms.rollout_buffer import RolloutBuffer, Trajectory
from environment.actions import Role
from environment.game import GameConfig, ImpostorProtocolEnv
from evaluation.seeds import episode_seeds

# Which network each role plays with, for every policy structure.
POLICY_STRUCTURES: dict[str, dict[int, str]] = {
    "per_role": {int(Role.CREWMATE): "crew", int(Role.IMPOSTOR): "impostor"},
    "shared_role_conditioned": {int(Role.CREWMATE): "shared", int(Role.IMPOSTOR): "shared"},
}
PPO_STATS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")


@dataclass(frozen=True)
class IPPOConfig:
    """Everything that defines one training run."""

    run_seed: int = 0
    policy_structure: str = "per_role"
    updates: int = 300  # number of PPO updates
    episodes_per_update: int = 64  # games played between two updates
    hidden_sizes: tuple[int, ...] = (128, 128)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    game: GameConfig = field(default_factory=lambda: GameConfig(random_roles=True))
    log_every: int = 10
    checkpoint_every: int = 100
    out_dir: str = "runs/ippo"

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / f"{self.policy_structure}_seed{self.run_seed}"

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=int))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(config: IPPOConfig) -> ImpostorProtocolEnv:
    if not config.game.random_roles:
        raise ValueError("IPPO must train with GameConfig(random_roles=True)")
    return ImpostorProtocolEnv(config.game)


def build_networks(env: ImpostorProtocolEnv, config: IPPOConfig) -> dict[str, ActorCritic]:
    """One ActorCritic per policy key. Input size comes from the observation space."""
    if config.policy_structure not in POLICY_STRUCTURES:
        raise ValueError(f"unknown policy structure: {config.policy_structure}")
    agent = env.possible_agents[0]
    obs_dim = spaces.flatdim(env.observation_space(agent))
    num_actions = int(env.action_space(agent).n)
    keys = sorted(set(POLICY_STRUCTURES[config.policy_structure].values()))
    return {key: ActorCritic(obs_dim, num_actions, config.hidden_sizes) for key in keys}


def play_episode(
    env: ImpostorProtocolEnv,
    networks: dict[str, ActorCritic],
    role_to_key: dict[int, str],
    seed: int,
    buffer: RolloutBuffer,
) -> dict[str, Any]:
    """Play one game with the current networks and store every agent's trajectory."""
    observations, _ = env.reset(seed=seed)
    space = env.observation_space(env.possible_agents[0])
    roles = {agent: int(observations[agent]["own_role"]) for agent in env.agents}
    trajectories = {agent: Trajectory(role_to_key[roles[agent]]) for agent in env.agents}
    returns = dict.fromkeys(env.agents, 0.0)
    infos: dict[str, dict[str, Any]] = {}
    steps = 0

    while env.agents:
        # Agents that use the same network choose their actions in one batch.
        groups: dict[str, list[str]] = defaultdict(list)
        for agent in env.agents:
            groups[trajectories[agent].policy_key].append(agent)

        actions = {}
        for key, agents in groups.items():
            obs = np.stack([flatten_observation(space, observations[a]) for a in agents])
            masks = np.stack([observations[a]["action_mask"] for a in agents]).astype(np.float32)
            action, log_prob, value = networks[key].act(torch.as_tensor(obs), torch.as_tensor(masks))
            for i, agent in enumerate(agents):
                trajectories[agent].add_step(obs[i], masks[i], int(action[i]), float(log_prob[i]), float(value[i]))
                actions[agent] = int(action[i])

        observations, rewards, terminations, _, infos = env.step(actions)
        for agent, trajectory in trajectories.items():
            trajectory.add_outcome(float(rewards[agent]), bool(terminations[agent]))
            returns[agent] += float(rewards[agent])
        steps += 1

    for agent, trajectory in trajectories.items():
        last_value = 0.0
        if not trajectory.dones[-1]:  # cut off without a real ending: bootstrap from the last observation
            obs = torch.as_tensor(flatten_observation(space, observations[agent])).unsqueeze(0)
            with torch.no_grad():
                last_value = float(networks[trajectory.policy_key].value(obs))
        buffer.finish(trajectory, last_value)

    return {"winner": infos[env.possible_agents[0]]["winner"], "steps": steps, "returns": returns, "roles": roles}


def save_checkpoint(
    path: Path, networks: dict[str, ActorCritic], config: IPPOConfig, role_to_key: dict[int, str], update: int
) -> None:
    """Save only plain data and tensors, so it loads with ``torch.load(weights_only=True)``."""
    first = next(iter(networks.values()))
    torch.save(
        {
            "update": update,
            "policy_structure": config.policy_structure,
            "role_to_key": dict(role_to_key),
            "obs_dim": first.obs_dim,
            "num_actions": first.num_actions,
            "hidden_sizes": list(config.hidden_sizes),
            "state_dicts": {key: network.state_dict() for key, network in networks.items()},
            "config_json": json.dumps(config.to_dict()),
        },
        path,
    )


def log_columns(keys: Sequence[str]) -> list[str]:
    columns = [
        "update",
        "episodes",
        "env_steps",
        "crew_win_rate",
        "impostor_win_rate",
        "mean_return_crewmate",
        "mean_return_impostor",
        "mean_episode_length",
    ]
    columns += [f"{key}/{stat}" for key in keys for stat in PPO_STATS]
    return columns + ["seconds"]


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def train(config: IPPOConfig, verbose: bool = True) -> Path:
    """Run one IPPO training. Returns the folder with the log and checkpoints."""
    set_seed(config.run_seed)
    env = make_env(config)
    networks = build_networks(env, config)
    role_to_key = POLICY_STRUCTURES[config.policy_structure]
    optimizers = {
        key: torch.optim.Adam(network.parameters(), lr=config.ppo.learning_rate, eps=1e-5)
        for key, network in networks.items()
    }
    buffer = RolloutBuffer(config.ppo.gamma, config.ppo.gae_lambda)
    seeds = episode_seeds(config.run_seed, config.updates * config.episodes_per_update, "train")

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    columns = log_columns(sorted(networks))
    window: dict[str, list[float]] = defaultdict(list)  # stats since the last log row
    episodes = env_steps = 0
    start = time.time()

    with (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=columns)
        writer.writeheader()
        for update in range(1, config.updates + 1):
            # 1) Play games with the current networks.
            buffer.clear()
            for _ in range(config.episodes_per_update):
                result = play_episode(env, networks, role_to_key, seeds[episodes], buffer)
                episodes += 1
                env_steps += result["steps"]
                window["crew_win"].append(float(result["winner"] == "crewmates"))
                window["episode_length"].append(result["steps"])
                for agent, role in result["roles"].items():
                    role_name = "crewmate" if role == Role.CREWMATE else "impostor"
                    window[f"return_{role_name}"].append(result["returns"][agent])

            # 2) Improve every network with PPO, each on the games it played.
            for key, network in networks.items():
                if buffer.num_samples(key) == 0:
                    continue
                stats = ppo_update(network, optimizers[key], buffer.get(key), config.ppo)
                for stat, value in stats.items():
                    window[f"{key}/{stat}"].append(value)

            # 3) Log and save.
            if update % config.log_every == 0 or update == config.updates:
                crew_win_rate = mean_or_nan(window["crew_win"])
                row = {
                    "update": update,
                    "episodes": episodes,
                    "env_steps": env_steps,
                    "crew_win_rate": crew_win_rate,
                    "impostor_win_rate": 1.0 - crew_win_rate,
                    "mean_return_crewmate": mean_or_nan(window["return_crewmate"]),
                    "mean_return_impostor": mean_or_nan(window["return_impostor"]),
                    "mean_episode_length": mean_or_nan(window["episode_length"]),
                    "seconds": round(time.time() - start, 1),
                }
                for key in sorted(networks):
                    for stat in PPO_STATS:
                        row[f"{key}/{stat}"] = mean_or_nan(window[f"{key}/{stat}"])
                writer.writerow(row)
                log_file.flush()
                window.clear()
                if verbose:
                    entropies = " ".join(f"{k}={row[f'{k}/entropy']:.2f}" for k in sorted(networks))
                    print(
                        f"update {update:4d}/{config.updates} | episodes {episodes:6d} | "
                        f"crew win {row['crew_win_rate']:.2f} | return crew {row['mean_return_crewmate']:+.2f} "
                        f"impostor {row['mean_return_impostor']:+.2f} | entropy {entropies} | {row['seconds']:.0f}s"
                    )
            if update % config.checkpoint_every == 0:
                save_checkpoint(run_dir / f"checkpoint_{update:05d}.pt", networks, config, role_to_key, update)

    save_checkpoint(run_dir / "final.pt", networks, config, role_to_key, config.updates)
    if verbose:
        print(f"Saved log and checkpoints in {run_dir}")
    return run_dir


def parse_args(argv: Sequence[str] | None = None) -> IPPOConfig:
    defaults = IPPOConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=defaults.run_seed)
    parser.add_argument("--structure", choices=sorted(POLICY_STRUCTURES), default=defaults.policy_structure)
    parser.add_argument("--updates", type=int, default=defaults.updates)
    parser.add_argument("--episodes-per-update", type=int, default=defaults.episodes_per_update)
    parser.add_argument("--hidden", type=int, nargs="+", default=list(defaults.hidden_sizes))
    parser.add_argument("--lr", type=float, default=defaults.ppo.learning_rate)
    parser.add_argument("--entropy-coef", type=float, default=defaults.ppo.entropy_coef)
    parser.add_argument("--tasks-to-win", type=int, default=defaults.game.tasks_to_win)
    parser.add_argument("--sabotage-threshold", type=int, default=defaults.game.sabotage_threshold)
    parser.add_argument("--max-rounds", type=int, default=defaults.game.max_rounds)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--out-dir", default=defaults.out_dir)
    args = parser.parse_args(argv)
    return IPPOConfig(
        run_seed=args.seed,
        policy_structure=args.structure,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        hidden_sizes=tuple(args.hidden),
        ppo=replace(defaults.ppo, learning_rate=args.lr, entropy_coef=args.entropy_coef),
        game=GameConfig(
            random_roles=True,
            max_rounds=args.max_rounds,
            tasks_to_win=args.tasks_to_win,
            sabotage_threshold=args.sabotage_threshold,
        ),
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        out_dir=args.out_dir,
    )


def main(argv: Sequence[str] | None = None) -> Path:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
