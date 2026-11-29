"""The ``note`` tool: a small named-entry object the agent keeps for itself.

It lives in the step's saved state (``save_agent_state``), so it outlives the agent's context: a
compaction puts it back in front of the model, and a rerun of the step finds it again. Each entry
has a name the agent chooses; the whole object is bounded.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from .agent import Tool

NOTE_TOOL = "note"
#: The name of the saved state that holds the entries.
NOTE_STATE = "notes"
NOTE_LIMIT_CHARS = 12_000
NAME_LIMIT_CHARS = 80


class _NoteArgs(BaseModel):
    action: Literal["read", "set", "delete"]
    name: str = ""
    text: str = ""


def read_note(host: Any) -> dict[str, str]:
    """The entries of the agent's note; empty when the host keeps no saved state or none was
    written."""
    load = getattr(host, "load_step_state", None)
    state = load(NOTE_STATE) if callable(load) else None
    entries = state.get("entries") if isinstance(state, dict) else None
    return {str(k): str(v) for k, v in entries.items()} if isinstance(entries, dict) else {}


def _size(entries: dict[str, str]) -> int:
    return len(json.dumps(entries, ensure_ascii=False))


def _run(host: Any, args: _NoteArgs) -> dict[str, Any]:
    if not callable(getattr(host, "save_agent_state", None)):
        return {"error": "this run keeps no notes"}
    entries = read_note(host)
    if args.action == "read":
        return {"entries": entries}
    name = args.name.strip()
    if not name or len(name) > NAME_LIMIT_CHARS:
        return {"error": f"give the entry a name of 1 to {NAME_LIMIT_CHARS} characters"}
    if args.action == "delete":
        if entries.pop(name, None) is None:
            return {"error": f"no entry named {name!r}", "entries": sorted(entries)}
    else:
        entries[name] = args.text
        if _size(entries) > NOTE_LIMIT_CHARS:
            return {
                "error": f"the note may hold {NOTE_LIMIT_CHARS} characters in all; shorten or "
                "delete entries first",
                "size": _size(entries),
            }
    host.save_agent_state(NOTE_STATE, {"entries": entries})
    return {"saved": name, "size": _size(entries), "entries": sorted(entries)}


def note_tool() -> Tool[Any]:
    """The tool an agent keeps its working state in: what it tried, what it decided, the ids of
    what it computed, what is still open. The note is shown again after its context is compacted."""
    from .agent import Tool  # agent.py reads this module's constants

    return Tool(
        NOTE_TOOL,
        "Keep notes that survive when old turns are folded away: what you tried and found, the ids "
        "of computations and results, assumptions, what is still open. action=set writes the "
        "entry `name` with `text` (replacing it); delete removes it; read returns all entries. "
        f"The note holds at most {NOTE_LIMIT_CHARS} characters, so keep it short.",
        _NoteArgs,
        _run,
        memo=False,
    )
