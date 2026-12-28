"""Tests for training/train_ippo.py: short runs, outputs, seeding and checkpoints."""

from __future__ import annotations

import csv

import pytest
import torch
from gymnasium import spaces

from algorithms.policy_wrapper import load_trained_policies
from environment import GameConfig, ImpostorProtocolEnv
from evaluation.episode_logger import run_episode
from training.train_ippo import IPPOConfig, build_networks, make_env, train


def tiny_config(tmp_path, structure: str = "per_role", seed: int = 0) -> IPPOConfig:
    return IPPOConfig(
        run_seed=seed,
        policy_structure=structure,
        updates=2,
        episodes_per_update=4,
        hidden_sizes=(16,),
        log_every=1,
        checkpoint_every=2,
        out_dir=str(tmp_path),
    )


def read_log(run_dir) -> list[dict[str, str]]:
    with (run_dir / "train_log.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("structure, keys", [("per_role", {"crew", "impostor"}), ("shared_role_conditioned", {"shared"})])
def test_short_run_writes_log_config_and_checkpoints(tmp_path, structure, keys):
    run_dir = train(tiny_config(tmp_path, structure), verbose=False)
    rows = read_log(run_dir)
    assert [row["update"] for row in rows] == ["1", "2"]
    assert all(f"{key}/entropy" in rows[0] for key in keys)
    assert (run_dir / "config.json").exists()
    assert (run_dir / "checkpoint_00002.pt").exists()
    checkpoint = torch.load(run_dir / "final.pt", weights_only=True)
    assert set(checkpoint["state_dicts"]) == keys


def test_same_seed_gives_the_same_training_start(tmp_path):
    first = read_log(train(tiny_config(tmp_path / "a", seed=5), verbose=False))
    second = read_log(train(tiny_config(tmp_path / "b", seed=5), verbose=False))
    columns = [c for c in first[0] if c != "seconds"]
    assert [row[c] for c in columns for row in first] == [row[c] for c in columns for row in second]


def test_networks_see_only_the_local_observation(tmp_path):
    config = tiny_config(tmp_path)
    env = make_env(config)
    network = build_networks(env, config)["crew"]
    local_size = spaces.flatdim(env.observation_space("agent_0"))
    assert network.actor.net[0].in_features == local_size
    assert network.critic.net[0].in_features == local_size  # IPPO critic: no env.state()


def test_training_requires_random_roles(tmp_path):
    config = IPPOConfig(game=GameConfig(random_roles=False), out_dir=str(tmp_path))
    with pytest.raises(ValueError):
        make_env(config)


def test_checkpoint_plays_through_the_evaluation_code(tmp_path):
    run_dir = train(tiny_config(tmp_path), verbose=False)
    env = ImpostorProtocolEnv(GameConfig(random_roles=True))
    policies = load_trained_policies(run_dir / "final.pt", env, greedy=True)
    record = run_episode(env, policies, seed=123)
    assert record.winner in {"crewmates", "impostor"}
