"""The shapes the results of a Workspace are made of (``results``), the same for every kind: an
analysis a front end draws, a takeaway and what it points at, a file to take away; and the reads of
them its files share."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


def files(kept: Mapping[str, tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"name": n, "media_type": m, "what": w, "holds_rows": False}
            for n, (m, w) in kept.items()]  # fmt: skip


def analysis(key: str, question: str, rows: list[dict[str, Any]], draw: dict[str, Any],
             empty: str, **more: Any) -> dict[str, Any]:  # fmt: skip
    return {"key": key, "question": question, "rows": rows, "draw": draw, "n": len(rows),
            "part": None, "table": None, "hidden": None, "skipped": [], "notes": [],
            "empty": None if rows else empty, **more}  # fmt: skip


def takeaway(because: Mapping[int, str], importance: int, kind: str, phase: str, section: str,
             text: str, **more: Any) -> dict[str, Any]:  # fmt: skip
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    return {"importance": importance, "because": because[importance], "kind": kind,
            "section": section, "phase": phase, "text": text, **kept}  # fmt: skip


def shown(key: str, **where: Any) -> dict[str, Any]:
    return {"analysis": key, **({"where": where} if where else {})}


def count(n: int | None, name: str, names: str | None = None) -> str:
    if n is None:
        return f"an unknown number of {names or name + 's'}"
    return f"{n:,} {name if n == 1 else names or name + 's'}"


async def analysed(gathered: Callable, app_state, workspace, actor, key: str) -> dict | None:
    made = await gathered(app_state, workspace, actor)
    return next((a for a in made["overview"]["analyses"] if a["key"] == key), None)


def rows(made: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return next((a["rows"] for a in made["overview"]["analyses"] if a["key"] == key), [])


def part(made: dict[str, Any], phase: str, key: str) -> Any:
    parts = next((p["parts"] for p in made["phases"] if p["key"] == phase), [])
    return next((x["data"] for x in parts if x["key"] == key), None)


def one_level(answers: list[dict[str, Any]]) -> str | None:
    """Each answer has its own level: one is said of the study only when it gives one answer."""
    return answers[0]["level"] if len(answers) == 1 else None
