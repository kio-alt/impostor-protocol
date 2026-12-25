"""Crew-vs-impostor matchups with role-conditioned policy selection.

With ``random_roles=True`` any agent may be the impostor, so every agent slot
holds one crew policy and one impostor policy and picks between them using
``own_role`` from *its own* observation (information the agent legitimately has).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any
from agents.policy import Policy
from agents.random_agent import RandomAgent
from agents.scripted_crew import ScriptedCrewAgent,ScriptedCrewConfig,SplitCrewAgent,SplitCrewConfig,TaskOnlyCrewAgent
from agents.scripted_impostor import LATE_SABOTEUR, AlwaysSabotageImpostor, StealthConfig, StealthImpostor
from environment.actions import Role
from environment.game import ImpostorProtocolEnv
from evaluation.seeds import policy_seeds

PolicyFactory = Callable[[ImpostorProtocolEnv, str, int], Policy]


class RoleDispatchPolicy:
    """Routes the agent's own observation to its crew or impostor policy."""

    def __init__(self, crew: Policy, impostor: Policy) -> None:
        self.crew = crew
        self.impostor = impostor

    def act(self, observation: dict[str, Any]) -> int:
        policy = self.impostor if int(observation["own_role"]) == Role.IMPOSTOR else self.crew
        return policy.act(observation)


def _random(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return RandomAgent(env.action_space(agent), seed=seed)


def _scripted_crew(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return ScriptedCrewAgent(ScriptedCrewConfig(num_agents=len(env.possible_agents)), seed=seed)


def split_crew_factory(investigate_prob: float = 0.5, investigate_rounds: int = 1) -> PolicyFactory:
    """Factory for :class:`SplitCrewAgent` with the given settings."""

    def make(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
        config = SplitCrewConfig(
            num_agents=len(env.possible_agents),
            investigate_rounds=investigate_rounds,
            investigate_prob=investigate_prob,
        )
        return SplitCrewAgent(config, seed=seed)

    return make


def _task_only(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return TaskOnlyCrewAgent(len(env.possible_agents))


def _always_sabotage(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return AlwaysSabotageImpostor(len(env.possible_agents))


def _stealth(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return StealthImpostor(StealthConfig(num_agents=len(env.possible_agents)))


def _late_saboteur(env: ImpostorProtocolEnv, agent: str, seed: int) -> Policy:
    return StealthImpostor(replace(LATE_SABOTEUR, num_agents=len(env.possible_agents)))


# Scripted policies are diagnostic opponents only, not part of the algorithm comparison.
CREW_POLICIES: dict[str, PolicyFactory] = {
    "random": _random,
    "task_only": _task_only,
    "scripted_crew": _scripted_crew,
    "split_crew": split_crew_factory(),
}
IMPOSTOR_POLICIES: dict[str, PolicyFactory] = {
    "random": _random,
    "always_sabotage": _always_sabotage,
    "stealth": _stealth,
    "late_saboteur": _late_saboteur,
}
POLICY_FACTORIES: dict[str, PolicyFactory] = {**CREW_POLICIES, **IMPOSTOR_POLICIES}


@dataclass(frozen=True)
class Matchup:
    """Which policy family plays each role."""

    crew: str = "random"
    impostor: str = "random"

    @property
    def name(self) -> str:
        return f"{self.crew}_vs_{self.impostor}"


def build_policies(
    env: ImpostorProtocolEnv,
    matchup: Matchup,
    run_seed: int,
    crew_registry: Mapping[str, PolicyFactory] = CREW_POLICIES,
) -> dict[str, Policy]:
    """One :class:`RoleDispatchPolicy` per agent, seeded deterministically from ``run_seed``."""
    if not env.config.random_roles:
        raise ValueError("evaluation requires GameConfig(random_roles=True)")
    if matchup.crew not in crew_registry or matchup.impostor not in IMPOSTOR_POLICIES:
        raise ValueError(f"unknown matchup: {matchup}")
    agents = env.possible_agents
    seeds = policy_seeds(run_seed, 2 * len(agents))
    return {
        agent: RoleDispatchPolicy(
            crew=crew_registry[matchup.crew](env, agent, seeds[2 * i]),
            impostor=IMPOSTOR_POLICIES[matchup.impostor](env, agent, seeds[2 * i + 1]),
        )
        for i, agent in enumerate(agents)
    }
