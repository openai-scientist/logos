"""What an agent's context holds: a manifest of every source it may read, each with what was
given, what it has not read, what cannot be read and why.

The manifest is the contract between the platform and the agent: an item marked ``provided`` was
put in front of the model in full; every other item says why not and how to read it. Nothing is
cut without the manifest saying so, so the agent never takes a part for the whole."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field

Status = Literal[
    "provided", "available_not_read", "unavailable", "restricted", "stale", "conflicting"
]
Source = Literal[
    "workspace", "run", "phase", "project_document", "dsw_input", "input", "paper", "evidence",
    "finding", "limitation", "decision", "prior_result", "user_confirmed", "unverified",
]  # fmt: skip


class ContextItem(BaseModel):
    """One source the agent may read."""

    id: str  # what ``context_read`` takes: "doc:<sha256[:12]>", "input:<object>@<version>", ...
    source: Source
    title: str
    status: Status
    reason: str = ""  # why it is not ``provided``, in plain words
    #: how much of it there is: pages, characters, rows, items
    size: dict[str, int] = Field(default_factory=dict)
    #: the parts that cannot be read, e.g. {"pages": [9, 10]}
    gaps: dict[str, list[int]] = Field(default_factory=dict)
    how: str = ""  # the tool that reads it further
    provenance: dict[str, str] = Field(default_factory=dict)  # sha256, version, record seq


class ContextManifest(BaseModel):
    items: list[ContextItem]

    def digest(self) -> str:
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def counts(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for item in self.items:
            found[item.status] = found.get(item.status, 0) + 1
        return found


def index_text(manifest: ContextManifest) -> str:
    """The manifest as the agent's instructions show it: every item, one line each, with its
    status and how to read it. An item not ``provided`` is not something you read: say so when
    you speak of it."""
    if not manifest.items:
        return "## Your context\nNo source beside this Workspace's own objects yet."
    lines = [
        "## Your context (manifest)",
        "Every source you may read, with its status. Only `provided` was given to you in full; "
        "read the others with the tool named before you rely on them, and never say you read "
        "what you did not. `unavailable` and `restricted` say why; `stale` has a newer version "
        "that the researcher has not pinned.",
    ]
    for item in manifest.items:
        size = ", ".join(f"{v} {k}" for k, v in item.size.items())
        gaps = "; ".join(f"no {k} {', '.join(map(str, v))}" for k, v in item.gaps.items() if v)
        parts = [f"- `{item.id}` {item.title} [{item.source}] {item.status}"]
        parts += [f"({size})"] if size else []
        parts += [f"— {item.reason}"] if item.reason else []
        parts += [f"— {gaps}"] if gaps else []
        parts += [f"— read with {item.how}"] if item.how else []
        lines.append(" ".join(parts))
    return "\n".join(lines)
