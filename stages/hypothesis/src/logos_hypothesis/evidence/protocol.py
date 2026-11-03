"""The review protocol: the question, the criteria and the search strings.

Each edit is a new version. Locking is the acceptance of the protocol; search and screening read
only a locked version. An edit after screening is an amendment, and every version stays in the
record. The records are screened again only when the amendment changes the eligibility criteria;
new sources or search strings keep the screening done so far."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.models import Concept, Peco, Protocol

DRAFT_PROTOCOL = ActionType(name="hypothesis.draft_protocol", group=ActionGroup.object_drafting)
ACCEPT_PROTOCOL = "hypothesis.accept_protocol"


def names_cell(query: str, exposure: Concept, outcome: Concept) -> bool:
    """Whether a search string names the cell: it holds the label of the exposure and the label
    of the outcome, in any case."""
    text = " ".join(query.lower().split())
    return " ".join(exposure.label.lower().split()) in text and (
        " ".join(outcome.label.lower().split()) in text
    )


def cells_to_search(
    exposures: list[Concept], outcomes: list[Concept], with_dataset: bool
) -> list[tuple[Concept, Concept]]:
    """The cells that need a search string of their own: every exposure x outcome pair, and with a
    dataset only the pairs whose concepts both list a column (the testable ones)."""
    return [
        (e, o) for e in exposures for o in outcomes if not with_dataset or (e.columns and o.columns)
    ]


class WriteProtocolArgs(BaseModel):
    question: str
    peco: Peco
    exposures: list[Concept] = Field(min_length=1)
    outcomes: list[Concept] = Field(min_length=1)
    inclusion: list[str] = Field(min_length=1)
    exclusion: list[str] = Field(min_length=1)
    sources: list[str] = Field(min_length=1)
    search_strings: list[str] = Field(min_length=1)
    year_min: int = 0
    amendment_reason: str = Field(
        "",
        description="Why this version differs from the one before, in a plain sentence. Required "
        "for any edit made after screening began; leave empty for the first version.",
    )


class NoArgs(BaseModel):
    pass


def _snapshot_columns(snapshot: dict[str, Any]) -> set[str]:
    return {str(row["column"]) for row in snapshot.get("dictionary") or [] if "column" in row}


def _refusal(ws: Workspace, ctx: RunContext, args: WriteProtocolArgs) -> str | None:
    empty = [name for name, text in args.peco.model_dump().items() if not text.strip()]
    if empty:
        return (
            "these PECO elements are empty: "
            + ", ".join(empty)
            + "; write a phrase for each (who is studied, what exposes them, what they are "
            "compared with, what is measured)"
        )
    if ws.get("screening") and not args.amendment_reason.strip():
        return (
            "screening has begun, so this edit is an amendment: say in amendment_reason why the "
            "protocol changes (what the screening showed and what the change fixes)"
        )
    concepts = [*args.exposures, *args.outcomes]
    keys = [c.key for c in concepts]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        return "concept keys must be unique across exposures and outcomes; repeated: " + ", ".join(
            repeated
        )
    snapshot = ws.get("snapshot")
    if snapshot is None:
        with_columns = [c.key for c in concepts if c.columns]
        if with_columns:
            return (
                "there is no dataset, so a concept cannot list columns; empty the columns of: "
                + ", ".join(with_columns)
            )
    else:
        known = _snapshot_columns(snapshot)
        unknown = sorted({col for c in concepts for col in c.columns if col not in known})
        if unknown:
            return "these columns are not in the dataset dictionary: " + ", ".join(unknown)
    missing = [
        f"{e.label} x {o.label}"
        for e, o in cells_to_search(args.exposures, args.outcomes, snapshot is not None)
        if not any(names_cell(q, e, o) for q in args.search_strings)
    ]
    if missing:
        return (
            "every exposure x outcome cell needs a search string that holds the label of its "
            "exposure and the label of its outcome; no string names: " + "; ".join(missing)
        )
    allowed = set(ctx.settings.literature_sources)
    bad = sorted({s for s in args.sources if s not in allowed})
    if bad:
        return f"these sources are not enabled: {', '.join(bad)}; use: {', '.join(sorted(allowed))}"
    return None


def _write_protocol(ctx: RunContext, args: WriteProtocolArgs) -> dict[str, Any]:
    ws = current_workspace()
    reason = _refusal(ws, ctx, args)
    if reason:
        return {"error": reason}
    previous = ws.get("protocol")
    version = (previous["version"] if previous else 0) + 1
    protocol = Protocol(**dict(args), version=version, locked=False)
    ws.put("protocol", protocol.model_dump(mode="json"), Actor.agent)
    result: dict[str, Any] = {"ok": True, "version": version, "locked": False}
    if ws.get("screening"):
        result["note"] = (
            "an amendment: lock it, then screen the new records; a change of the eligibility "
            "criteria screens every record again"
        )
    return result


def _lock_protocol(ctx: RunContext, args: NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    previous = ws.get("protocol")
    if previous is None:
        return {"error": "there is no protocol to lock; write it first"}
    ws.put("protocol", {**previous, "locked": True}, Actor.agent)
    return {"ok": True, "version": previous["version"], "locked": True}


def check_protocol(ws: Workspace) -> CheckResult:
    protocol = ws.get("protocol")
    if protocol is None:
        return CheckResult(False, "the protocol is not written yet")
    if not protocol.get("locked"):
        return CheckResult(False, "the protocol is written but not locked")
    return CheckResult(True)


def protocol_tools() -> list[HarnessTool]:
    write = Tool(
        "write_protocol",
        "Write the review protocol as a new version: question, PECO, exposure and outcome "
        "concepts (with dataset columns when a dataset is given), inclusion and exclusion "
        "criteria, sources and search strings. After screening it is an amendment: once it is "
        "locked, new search strings or sources keep the screening done so far, and a change of "
        "the eligibility criteria screens every record again.",
        WriteProtocolArgs,
        _write_protocol,
        mutates=True,
    )
    lock = Tool(
        "lock_protocol",
        "Lock the latest protocol version. Search and screening start only on a locked protocol.",
        NoArgs,
        _lock_protocol,
        mutates=True,
    )
    return [HarnessTool(write, DRAFT_PROTOCOL.name), HarnessTool(lock, ACCEPT_PROTOCOL)]
