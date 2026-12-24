"""One part of a Workspace's results failing never takes the rest down.

``call`` runs one piece (an analysis, a part, a group of takeaways, a read of the record): when it
raises, the error is logged and named in ``failed``, and its ``fallback`` stands in. ``analysis``
is the empty analysis that stands for one that could not be made, with what failed in its notes.
The kind then says, in a takeaway, which pieces failed: none is dropped silently."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("management.workspace")


def call[T](
    what: str, make: Callable[[], T], fallback: T, failed: list[dict[str, str]] | None = None
) -> T:
    try:
        return make()
    except Exception as error:  # noqa: BLE001 - one piece failing must leave the rest readable
        logger.exception("results: %s could not be made", what)
        if failed is not None:
            failed.append({"what": what, "error": f"{type(error).__name__}: {error}"})
        return fallback


def analysis(key: str, question: str, error: str) -> dict[str, Any]:
    """The analysis ``key`` that could not be made: no rows, and why."""
    return {
        "key": key, "question": question, "rows": [], "draw": {"kind": "table"}, "n": 0,
        "part": None, "table": None, "hidden": None, "skipped": [],
        "notes": [f"could not be made: {error}"], "empty": f"could not be made: {error}",
        "failed": error,
    }  # fmt: skip
