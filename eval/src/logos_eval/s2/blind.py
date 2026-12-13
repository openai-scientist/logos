"""The pack an independent grader reads blind, after every live run of the question stage.

The grader sees what a researcher would receive: the handoff, the Study Record of both
Workspaces as objects, and when each phase ran. It never sees the planted answers, the eval's
own checks or the platform's code: ``key.json`` sits outside the pack, for whoever compares the
grade with the answers afterwards. ``brief.md`` beside this module is what the grader is told."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

BRIEF = Path(__file__).with_name("blind.md")


def objects(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The latest version of every object committed to a record, by kind."""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        if r.get("kind") != "object.committed":
            continue
        payload = r.get("payload") or {}
        data = payload.get("data")
        if data is None and isinstance(core := payload.get("core"), str):
            data = (json.loads(core).get("object")) or None
        if not isinstance(data, dict):
            continue
        kind = str(r.get("object_kind") or "object")
        found.setdefault(kind, {})[str(r.get("object_id"))] = {**data, "_seq": r.get("seq")}
    return {kind: list(items.values()) for kind, items in sorted(found.items())}


def timeline(records: list[dict[str, Any]]) -> dict[str, Any]:
    """When each phase was entered and the review ran, in seconds from the record's start, and
    how often each tool ran or was refused."""

    def at(r: dict[str, Any]) -> float:
        return datetime.fromisoformat(str(r["created_at"])).timestamp()

    stamped = [r for r in records if r.get("created_at")]
    if not stamped:
        return {}
    start = at(stamped[0])
    steps, tools = [], {}
    for r in stamped:
        payload = r.get("payload") or {}
        if r.get("kind") in ("phase.entered", "final_review.started", "final_review.ended"):
            steps.append({"second": round(at(r) - start), "event": r["kind"],
                          "phase": payload.get("phase") or payload.get("to")})  # fmt: skip
        if r.get("kind") == "tool.finished":
            key = f"{payload.get('tool')}:{payload.get('status')}"
            tools[key] = tools.get(key, 0) + 1
    return {"seconds": round(at(stamped[-1]) - start), "steps": steps,
            "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1]))}  # fmt: skip


def write(
    folder: Path,
    label: str,
    *,
    document: dict[str, Any] | None,
    question: list[dict[str, Any]],
    data: list[dict[str, Any]],
    key: dict[str, Any],
) -> Path:
    """Write the blind pack to ``folder/blind-<label>`` and the answers to ``key-<label>.json``
    beside it: (the pack's folder)."""
    out = folder / f"blind-{label}"
    out.mkdir(parents=True, exist_ok=True)

    def put(name: str, value: Any) -> None:
        text = json.dumps(value, ensure_ascii=False, indent=1, default=str)
        (out / name).write_text(text + "\n", encoding="utf-8", newline="\n")

    put("handoff.json", document or {"published": False})
    put("question_record.json", objects(question))
    put("data_record.json", objects(data))
    put("timeline.json", {"question": timeline(question), "data": timeline(data)})
    (out / "brief.md").write_text(BRIEF.read_text(encoding="utf-8"), encoding="utf-8",
                                  newline="\n")  # fmt: skip
    text = json.dumps(key, ensure_ascii=False, indent=1, default=str)
    (folder / f"key-{label}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    return out
