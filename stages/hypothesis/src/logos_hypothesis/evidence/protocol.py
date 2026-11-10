"""The review protocol: the question, the criteria and the search strings.

The agent names the concepts (a label and up to two other terms each); code composes the search
strings from them: every exposure term with every outcome term of each cell, in a fixed order.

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


def _terms(concept: Concept) -> list[str]:
    """The label and the other terms of a concept, without repeats (case and spacing ignored)."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in [concept.label, *concept.terms]:
        term = " ".join(raw.split())
        if term and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms


def compose_queries(
    exposures: list[Concept], outcomes: list[Concept], with_dataset: bool
) -> list[str]:
    """The search strings of a protocol, composed from its concepts: for each cell, in the order
    of the concepts, every exposure term followed by every outcome term. A dataset whose concepts
    list no testable cell searches every pair instead. The same concepts give the same list."""
    cells = cells_to_search(exposures, outcomes, with_dataset) or cells_to_search(
        exposures, outcomes, False
    )
    queries: list[str] = []
    seen: set[str] = set()
    for exposure, outcome in cells:
        for e_term in _terms(exposure):
            for o_term in _terms(outcome):
                query = f"{e_term} {o_term}"
                if query.lower() not in seen:
                    seen.add(query.lower())
                    queries.append(query)
    return queries


def query_cells(protocols: list[dict[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    """The cells each search string was composed for, over every protocol version: the string
    in lower case -> the (exposure key, outcome key) pairs, in the order of the versions and their
    concepts. A string that two cells compose belongs to both."""
    cells: dict[str, list[tuple[str, str]]] = {}
    for protocol in protocols:
        exposures = [Concept.model_validate(c) for c in protocol.get("exposures") or []]
        outcomes = [Concept.model_validate(c) for c in protocol.get("outcomes") or []]
        for exposure in exposures:
            for outcome in outcomes:
                cell = (exposure.key, outcome.key)
                for e_term in _terms(exposure):
                    for o_term in _terms(outcome):
                        found = cells.setdefault(f"{e_term} {o_term}".lower(), [])
                        if cell not in found:
                            found.append(cell)
    return cells


class WriteProtocolArgs(BaseModel):
    question: str
    peco: Peco
    exposures: list[Concept] = Field(min_length=1)
    outcomes: list[Concept] = Field(min_length=1)
    inclusion: list[str] = Field(min_length=1)
    exclusion: list[str] = Field(min_length=1)
    sources: list[str] = Field(min_length=1)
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
    queries = compose_queries(args.exposures, args.outcomes, ws.get("snapshot") is not None)
    protocol = Protocol(**dict(args), search_strings=queries, version=version, locked=False)
    ws.put("protocol", protocol.model_dump(mode="json"), Actor.agent)
    result: dict[str, Any] = {
        "ok": True,
        "version": version,
        "locked": False,
        "search_strings": queries,
    }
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
        "concepts (a label, up to two other terms, and dataset columns when a dataset is given), "
        "inclusion and exclusion criteria and sources. Code composes the search strings from the "
        "labels and terms of the concepts and returns them. After screening it is an amendment: "
        "once it is locked, new terms or sources keep the screening done so far, and a change of "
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
