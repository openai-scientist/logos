"""The 0s of an outcome that may stand for a value nobody measured.

The screening finds an outcome that is 0 on rows where a column of its own measurement group, taken
earlier, is above 0 (``outcome_zero_missing``). Code cannot tell a lowest score from a measure that
was never taken, so the researcher says: keep the 0s as real values, or read them as missing. An
outcome keeps its values in the table either way; what the answer changes is what later stages are
told. A 0 nobody ruled on, and a 0 the researcher reads as missing, are a limit of the question and
a request to analyse the outcome with and without the rows that hold 0.

This module reads the workspace only, so the verdict and the sensitivity requests can use it."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_dataset.workspace import findings_of, question_columns

CHECK = "outcome_zero_missing"
#: The kind of the recorded answer, and the two things the researcher can say.
KIND = "outcome_floor"
KEEP = "keep"
EXCLUDE = "exclude"
#: The code the doubted rows hold, as a sensitivity request names it.
ZERO = "0"
_CONFIRMATIONS = "confirmations"


def due(ws: Workspace) -> list[dict[str, Any]]:
    """One item per outcome of the question that the screening found 0 where an earlier column of
    its group is above 0: ``column``, the ``earlier`` columns, and ``n_zero`` of ``n_rows`` (None
    when the count is hidden under the minimum cell)."""
    asked = set(question_columns(ws))
    found: dict[str, dict[str, Any]] = {}
    for f in findings_of(ws):
        if f["check_id"] != CHECK or len(f["columns"]) != 2 or f["columns"][0] not in asked:
            continue
        outcome, earlier = f["columns"]
        counts = f.get("counts") or {}
        item = found.setdefault(
            outcome,
            {"column": outcome, "earlier": [], "n_zero": None, "n_rows": counts.get("n_rows")},
        )
        item["earlier"].append(earlier)
        n_zero = counts.get("n_zero")
        if n_zero is not None and (item["n_zero"] is None or n_zero > item["n_zero"]):
            item["n_zero"] = n_zero
    return list(found.values())


def answers(ws: Workspace) -> dict[str, str]:
    """What the researcher said about each outcome, ``keep`` or ``exclude``; the last answer
    wins."""
    held = (ws.get(_CONFIRMATIONS) or {}).get("answers") or []
    return {a["column"]: a["answer"]["status"] for a in held if a["kind"] == KIND}


def counted(item: dict[str, Any]) -> str:
    """The rows of the item in words, whether or not the count is shown. The screening that
    relates a column to an outcome reads the exploration part only, so the count is of that part."""
    if item["n_zero"] is None or item["n_rows"] is None:
        return "some rows of the exploration part"
    return f"{item['n_zero']} of {item['n_rows']} rows of the exploration part"


def _where(item: dict[str, Any]) -> str:
    earlier = " and ".join(item["earlier"])
    return f"{item['column']} is 0 on {counted(item)} where {earlier}, measured earlier, is above 0"


def doubted(ws: Workspace) -> list[dict[str, Any]]:
    """The items whose 0s stay a doubt: the researcher has not ruled on them, or reads them as
    missing. Each carries the ``status`` (``open`` or ``exclude``)."""
    said = answers(ws)
    return [
        {**i, "status": said.get(i["column"], "open")}
        for i in due(ws)
        if said.get(i["column"]) != KEEP
    ]


def limit_of(item: dict[str, Any]) -> str:
    """The limit a doubted item states for the question."""
    if item["status"] == EXCLUDE:
        return (
            f"{_where(item)}, and you read those 0s as missing: the table keeps them, because an "
            f"outcome keeps its values, so the main analysis of {item['column']} still counts them "
            "and a second analysis leaves them out"
        )
    return (
        f"{_where(item)}; nobody has said whether those 0s are real scores, so they stay as real "
        f"0s and the analysis of {item['column']} is also run without them"
    )


def reason_of(item: dict[str, Any]) -> str:
    """The reason of the sensitivity request of a doubted item."""
    if item["status"] == EXCLUDE:
        return (
            f"{_where(item)}; the researcher reads those 0s as missing, so a later stage analyses "
            f"{item['column']} without the rows that hold 0"
        )
    return (
        f"{_where(item)}; such a 0 may stand for a measure that was never taken, so a later "
        f"stage analyses {item['column']} with and without the rows that hold 0"
    )
