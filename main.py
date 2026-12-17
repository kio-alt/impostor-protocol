"""Run one episode of The Impostor Protocol with three random agents.

Only the public view of each round is printed; roles, clues and secret actions
are never shown while the game is in progress.
"""

from __future__ import annotations

from agents import RandomAgent
from environment import ImpostorProtocolEnv, Phase




def main() -> None:
    env = ImpostorProtocolEnv()
    observations, infos = env.reset()
    agents = {
        name: RandomAgent(env.action_space(name),) for i, name in enumerate(env.possible_agents)
    }
    episode_returns = {name: 0.0 for name in env.possible_agents}

    print("The Impostor Protocol - one episode with random agents")
    print(f"Agents: {', '.join(env.possible_agents)} (roles are hidden)\n")

    while env.agents:
        round_index, phase = env.current_round, env.phase
        actions = {name: agents[name].act(observations[name]) for name in env.agents}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        for name, reward in rewards.items():
            episode_returns[name] += reward

        episode_over = all(terminations.values()) or all(truncations.values())
        if phase == Phase.VOTE or episode_over:
            print(env.public_round_summary(round_index))
            print()

    final_info = infos[env.possible_agents[0]]
    print(f"Winner: {final_info['winner']} ({final_info['win_reason']})")
    print("Post-game episode returns:", {name: round(value, 2) for name, value in episode_returns.items()})
    env.close()


if __name__ == "__main__":
    main()
