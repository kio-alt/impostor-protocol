# The Impostor Protocol: Game Design (v1)

## Roles
- 3 agents: 2 crewmates, 1 impostor (assigned randomly each game)
- Each agent knows only its own role

## Goal
- Crewmates: finish the mission and vote out the impostor
- Impostor: stop the mission and avoid getting voted out

## One game
- 3 rounds. Each round has:
  1. Action phase: each agent picks one action
  2. Communication phase: each agent sends one signal
- After round 3: voting phase, everyone votes for one agent

## Actions
- Do task / Sabotage / Investigate another agent / ...

## Communication signals
- Accuse X / Defend self / Share clue / Stay silent

## What each agent sees (observations)
- Own role, mission progress, public actions, signals, clues from investigating

## Rewards
| Event | Crewmate | Impostor |
|---|---|---|
| Mission completed | +10 | -10 |
| Impostor voted out | +5 | -5 |
| Impostor survives | -5 | +10 |
| Wrong accusation | -2 | +1 |

## Open questions
- What exactly does "Sabotage" do?
Example: Mission progress -1. No one sees who sabotaged.
---
- What does "Investigate" reveal?
No clue how we would implement this. 
---
- How do ties in voting work?
Example: No one is voted out and the impostor survives.
Also, agents can't vote for themselves.
