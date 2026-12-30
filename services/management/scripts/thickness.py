"""How thick the harness is, by Workspace: what its assistant is handed on every call (tools, the
characters of their definitions, the characters of its instructions) and the places that refuse.
To compare two versions; no number here is a limit.

    python scripts/thickness.py            # a table
    python scripts/thickness.py --json     # the same as JSON, to keep beside a version
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from agents.function_schema import function_schema
from logos_agent.events import with_why

import management.workspace.every_kind  # noqa: F401 - registers the kinds
from management.core.config import get_settings
from management.workspace import kinds, turns
from management.workspace.models import AgentSession, Workspace

WORKSPACE = Path(turns.__file__).parent
REFUSES = re.compile(r"\braise (?:Refused|APIError|[A-Za-z]*Refused)\(")


def measured(name: str) -> dict[str, int]:
    """What the assistant of one kind is handed in a Run, with no sandbox and no Skill."""
    turns.memory_of = lambda *_args: None  # no database is read
    state = SimpleNamespace(settings=get_settings(), workspace_toolkits=None, session_factory=None)
    ids = {"id": uuid4(), "project_id": uuid4()}
    workspace = Workspace(kind=name, name=name, **ids)
    session = AgentSession(id=uuid4(), workspace_id=workspace.id, role="assistant")
    runtime = turns.build_runtime(
        state, workspace, session, uuid4(), model=None, in_run=True, min_cell=5
    )  # fmt: skip
    schemas = [function_schema(spec.fn, name_override=n) for n, spec in runtime.specs.items()]
    # as the model reads them: without pydantic's titles, with the ``why`` each call gives
    defined = [(s.name, s.description or "", with_why(s.params_json_schema)) for s in schemas]
    return {
        "tools": len(defined),
        "tool_characters": sum(len(json.dumps(d, ensure_ascii=False)) for d in defined),
        "instruction_characters": len(runtime.instructions),
        "refusals": sum(
            len(REFUSES.findall(p.read_text(encoding="utf-8")))
            for p in (WORKSPACE / name).rglob("*.py")
        ),
    }


def main() -> None:
    found = {name: measured(name) for name in kinds.MAKING}
    if "--json" in sys.argv[1:]:
        print(json.dumps(found, indent=1))
        return
    fields = list(next(iter(found.values())))
    print("".join(f"{x:>24}" for x in ["workspace", *fields]))
    for name, row in found.items():
        print("".join(f"{x:>24}" for x in [name, *row.values()]))


if __name__ == "__main__":
    main()
