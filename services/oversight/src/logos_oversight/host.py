"""The harness host of one consultation: its outputs, journal and events live in the
consultation's folder, so they outlast the job."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_engine import Answer, AskOption

ENGINE_KEY = "oversight"
EVENTS = "events.jsonl"


class PiCannotAsk(RuntimeError):
    """The PI opens no gate: nobody waits for an answer, so an action that must ask is a defect
    of the permission table."""


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class ConsultationHost:
    engine_key = ENGINE_KEY

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, value: Any) -> None:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=1)
        _atomic(self.folder / "outputs" / name, text)

    def save_agent_state(self, agent: str, state: dict[str, Any]) -> None:
        _atomic(self.folder / f"{agent}.state.json", json.dumps(state, ensure_ascii=False))

    def load_step_state(self, name: str) -> dict[str, Any] | None:
        try:
            state = json.loads((self.folder / f"{name}.state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return state if isinstance(state, dict) else None

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        if not activity_type.startswith(ENGINE_KEY + "."):
            raise ValueError(f"activity type must start with {ENGINE_KEY + '.'!r}")
        line = json.dumps(
            {
                "type": activity_type,
                "summary": summary,
                "payload": payload,
                "ts": datetime.now(UTC).isoformat(),
            },
            ensure_ascii=False,
            default=str,
        )
        with (self.folder / EVENTS).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
    ) -> Answer:
        raise PiCannotAsk(f"the PI cannot ask the researcher: {question[:120]}")
