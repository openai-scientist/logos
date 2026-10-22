"""Differences between two stored artifacts of one schema: a unified diff for text, a list of
changed JSON pointers for JSON. Both are capped, and the output is the same for the same input."""

import difflib
import json
from typing import Any

MAX_CHANGES = 200
MAX_BYTES = 200 * 1024


def _pointer(path: str, key: str | int) -> str:
    return f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"


def _walk(before: Any, after: Any, path: str, out: list[dict[str, Any]]) -> None:
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(set(before) | set(after)):
            child = _pointer(path, key)
            if key not in before:
                out.append({"path": child, "before": None, "after": after[key]})
            elif key not in after:
                out.append({"path": child, "before": before[key], "after": None})
            else:
                _walk(before[key], after[key], child, out)
    elif isinstance(before, list) and isinstance(after, list):
        for index in range(max(len(before), len(after))):
            child = _pointer(path, index)
            if index >= len(before):
                out.append({"path": child, "before": None, "after": after[index]})
            elif index >= len(after):
                out.append({"path": child, "before": before[index], "after": None})
            else:
                _walk(before[index], after[index], child, out)
    elif before != after or type(before) is not type(after):
        out.append({"path": path, "before": before, "after": after})


def json_changes(before: Any, after: Any) -> tuple[list[dict[str, Any]], bool]:
    """The changes from `before` to `after` and whether the cap cut the list. A key or item that
    is added has `before: null`; one that is removed has `after: null`."""
    found: list[dict[str, Any]] = []
    _walk(before, after, "", found)
    kept: list[dict[str, Any]] = []
    size = 0
    for change in found[:MAX_CHANGES]:
        size += len(json.dumps(change, ensure_ascii=False, default=str).encode())
        if size > MAX_BYTES:
            break
        kept.append(change)
    return kept, len(kept) < len(found)


def unified_text(before: str, after: str, before_name: str, after_name: str) -> tuple[str, bool]:
    """A unified diff from `before` to `after`, cut at the byte cap."""
    lines = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=before_name,
        tofile=after_name,
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    encoded = text.encode()
    if len(encoded) <= MAX_BYTES:
        return text, False
    return encoded[:MAX_BYTES].decode(errors="ignore"), True
