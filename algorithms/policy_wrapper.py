"""Let trained networks play like any other agent (the ``agents.policy.Policy`` interface).

``ActorPolicy`` wraps one trained actor. ``load_trained_policies`` reads a checkpoint
written by ``training/train_ippo.py`` and returns one policy per agent that picks the
crew or impostor network from the agent's own role, so ``evaluation/`` can run it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from gymnasium import spaces

from algorithms.networks import Actor, ActorCritic, flatten_observation
from environment.actions import Role
from environment.game import ImpostorProtocolEnv
from evaluation.matchups import RoleDispatchPolicy


class ActorPolicy:
    """Plays with a trained actor, using only the agent's own observation.

    greedy=True always picks the most likely valid action (good for evaluation);
    greedy=False samples from the policy (seeded, so runs are reproducible).
    """

    def __init__(
        self,
        actor: Actor,
        observation_space: spaces.Space,
        greedy: bool = True,
        seed: int | None = None,
    ) -> None:
        self.actor = actor.eval()
        self.observation_space = observation_space
        self.greedy = greedy
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def act(self, observation: dict[str, Any]) -> int:
        obs = torch.as_tensor(flatten_observation(self.observation_space, observation)).unsqueeze(0)
        mask = torch.as_tensor(observation["action_mask"]).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(obs, mask)
            if self.greedy:
                return int(logits.argmax(dim=-1).item())
            probs = torch.softmax(logits, dim=-1)
            return int(torch.multinomial(probs, 1, generator=self.generator).item())


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a checkpoint saved by ``training/train_ippo.py`` (plain data only)."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def networks_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, ActorCritic]:
    """Rebuild the trained networks, one per policy key (e.g. "crew" and "impostor")."""
    networks = {}
    for key, state_dict in checkpoint["state_dicts"].items():
        network = ActorCritic(checkpoint["obs_dim"], checkpoint["num_actions"], checkpoint["hidden_sizes"])
        network.load_state_dict(state_dict)
        networks[key] = network
    return networks


def role_policies(
    networks: dict[str, ActorCritic],
    role_to_key: dict[int, str],
    env: ImpostorProtocolEnv,
    greedy: bool = True,
    seed: int | None = None,
) -> dict[str, RoleDispatchPolicy]:
    """One policy per agent: the crew network when crewmate, the impostor network when impostor."""
    policies = {}
    for i, agent in enumerate(env.possible_agents):
        space = env.observation_space(agent)
        agent_seed = None if seed is None else seed * 1000 + 2 * i
        crew = ActorPolicy(networks[role_to_key[int(Role.CREWMATE)]].actor, space, greedy, agent_seed)
        impostor_seed = None if agent_seed is None else agent_seed + 1
        impostor = ActorPolicy(networks[role_to_key[int(Role.IMPOSTOR)]].actor, space, greedy, impostor_seed)
        policies[agent] = RoleDispatchPolicy(crew=crew, impostor=impostor)
    return policies


def load_trained_policies(
    path: str | Path,
    env: ImpostorProtocolEnv,
    greedy: bool = True,
    seed: int | None = None,
) -> dict[str, RoleDispatchPolicy]:
    """Checkpoint file -> one ready-to-play policy per agent."""
    checkpoint = load_checkpoint(path)
    role_to_key = {int(role): key for role, key in checkpoint["role_to_key"].items()}
    return role_policies(networks_from_checkpoint(checkpoint), role_to_key, env, greedy, seed)
