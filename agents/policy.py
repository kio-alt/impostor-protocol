from __future__ import annotations
from typing import Any, Protocol


class Policy(Protocol):
    """A decentralised actor: maps the agent's *own* observation to a flat action id.
    Policies never receive ``env.state()``, other agents' observations or infos.
    """

    def act(self, observation: dict[str, Any]) -> int: ...
