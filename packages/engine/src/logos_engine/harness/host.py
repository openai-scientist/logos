"""What the workspace, the journal and the action pipeline use from their host.

``RunContext`` is the host of a stage. A service that runs the harness without a stage run (the
oversight PI) supplies its own host with these six members."""

from typing import Any, Protocol

from ..context import Answer, AskOption


class HarnessHost(Protocol):
    engine_key: str

    def write(self, name: str, value: Any) -> None:
        """Save an output of the step under ``name``."""
        ...

    def load_step_state(self, name: str) -> dict[str, Any] | None:
        """The state saved under ``name`` before the step stopped, or ``None``."""
        ...

    def save_agent_state(self, agent: str, state: dict[str, Any]) -> None: ...

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        """An activity event; the type starts with ``<engine_key>.``."""
        ...

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        sealed: bool = False,
        header: str = "",
        data: dict[str, Any] | None = None,
        yours: bool = False,
        preserve_prompt: bool = False,
    ) -> Answer: ...
