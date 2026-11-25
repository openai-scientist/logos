"""The research leads tool: the agent records what it found in the data that bears on the
researcher's question (a possible selection, an effect modifier, a second structure), each with why
it matters and how uncertain it is.

The numbers of a lead come from the operation ``lead_scan`` on the exploration rows, run here for
the columns the agent names; the agent writes only the reasons. A lead never changes the question,
the roles or a value. Recording none is a valid end of the stage.

``scan_relations`` gives the agent the relations before it decides: code computes them with the
operations ``exposure_scan``, ``balance`` and ``collinearity`` over the exploration rows, and the
agent reads them to choose its leads and questions. It adds no operation and never reads another
part of the split."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted, describe
from pydantic import BaseModel, Field

from logos_dataset import derived, screen, tables
from logos_dataset.tools.common import refuse
from logos_dataset.workspace import (
    PRIMARY,
    declared_outcomes,
    limits_of,
    put,
    question_columns,
)

RECORD_LEADS = ActionType(name="dataset.record_leads", group=ActionGroup.read_compute)
SCAN_RELATIONS = ActionType(name="dataset.scan_relations", group=ActionGroup.read_compute)
LEADS = "research_leads"
_MOST = 8
_SUMMARY = (
    "Record research leads: columns whose relation with a column of the question, on the "
    "exploration rows, a later stage should know before it forms hypotheses (for example a "
    "difference between the exposure groups that may be selection, or a column that may modify an "
    "effect). Name the target column and, for each lead, the column, why it matters for the "
    "question and what is uncertain. Code computes the relation and the noise bar of chance for "
    "all the columns of the call together; you write only the reasons. A lead changes nothing in "
    "the question. Call it once with every lead you hold; none is a valid answer."
)
_EXAMPLE = (
    'record_leads(target="<a column of the question>", leads=[{"column": "<another column>", '
    '"why": "the groups differ on it, so the comparison may be selected", '
    '"uncertainty": "an association on exploration rows only; its direction is not known"}])'
)


_SCAN_SUMMARY = (
    "See how columns relate to one column of the question, on the exploration rows, before you "
    "decide on leads or questions. Name the target and the other columns. 'association' fits the "
    "target on each column, 'balance' compares the groups of the target on each column, "
    "'collinearity' shows which columns repeat one another. Code computes every number; nothing "
    "is recorded and no other row is read."
)
_SCAN_EXAMPLE = (
    'scan_relations(target="<a column of the question>", columns=["<another column>"], '
    'reads=["association", "balance"])'
)
_SCAN_MOST = 20


class ScanRelationsArgs(BaseModel):
    target: str = Field(description="A column of the question the relations are measured with.")
    columns: list[str] = Field(min_length=1, max_length=_SCAN_MOST)
    reads: list[Literal["association", "balance", "collinearity"]] = Field(
        default_factory=lambda: ["association"], min_length=1
    )


class LeadNote(BaseModel):
    column: str
    why: str = Field(min_length=1, max_length=400, description="Why it matters for the question.")
    uncertainty: str = Field(min_length=1, max_length=400, description="What is not known.")


class RecordLeadsArgs(BaseModel):
    target: str = Field(description="A column of the question the relations are measured with.")
    leads: list[LeadNote] = Field(max_length=_MOST)


def _enabled(ws: Workspace) -> str | None:
    return None if limits_of(ws).outcome_tasks else "recording leads is off in this run"


def _kinds(ws: Workspace) -> dict[str, str]:
    return {
        v["name"]: "numeric" if v.get("type") == "numeric" else "categorical"
        for v in derived.cleaned_card(ws).get("variables", [])
    }


def _seed(target: str, columns: list[str]) -> int:
    text = "\x1f".join([target, *columns])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def _refusal(ws: Workspace, args: RecordLeadsArgs, kinds: dict[str, str]) -> str | None:
    if off := _enabled(ws):
        return off
    if not question_columns(ws):
        return "the question is not mapped to columns yet; map it first"
    if screen.exploration_rows(ws) is None:
        return "the rows are not split yet, and a lead is read on the exploration rows only"
    named = [args.target, *(n.column for n in args.leads)]
    if unknown := [c for c in named if c not in kinds]:
        return f"not columns of the table: {', '.join(dict.fromkeys(unknown))}"
    if args.target in {n.column for n in args.leads}:
        return "a lead is another column than the target"
    if len({n.column for n in args.leads}) != len(args.leads):
        return "name each column once"
    return None


def _scan_refusal(ws: Workspace, args: ScanRelationsArgs, kinds: dict[str, str]) -> str | None:
    if not limits_of(ws).outcome_tasks:
        return "scanning relations is off in this run"
    if not question_columns(ws):
        return "the question is not mapped to columns yet; map it first"
    if screen.exploration_rows(ws) is None:
        return (
            "the rows are not split yet, so there are no exploration rows to read: the split "
            "comes after the question is mapped and its outcome is set; scan again then"
        )
    named = [args.target, *args.columns]
    if unknown := [c for c in named if c not in kinds]:
        return f"not columns of the table: {', '.join(dict.fromkeys(unknown))}"
    if args.target in args.columns or len(set(args.columns)) != len(args.columns):
        return "name each column once, and the target apart from the others"
    if {"balance", "collinearity"} & set(args.reads) and not declared_outcomes(ws):
        return "balance and collinearity need the outcome of the question named first"
    return None


def _scan_calls(ws: Workspace, args: ScanRelationsArgs, kinds: dict[str, str]) -> list[Any]:
    limits = limits_of(ws)
    rows = screen.exploration_rows(ws)
    codes = derived.declared_codes(ws, {args.target, *args.columns})
    outcomes = declared_outcomes(ws)

    def column(name: str) -> dict[str, Any]:
        return {"name": name, "kind": kinds[name], "missing": codes.get(name, [])}

    made = {
        "association": lambda: tables.call(
            "exposure_scan",
            outcomes=[args.target],
            exposures=args.columns,
            min_rows=max(3, limits.min_cell),
            min_cell=limits.min_cell,
            max_levels=limits.max_levels,
            rows=rows,
        ),
        "balance": lambda: tables.call(
            "balance",
            outcomes=outcomes,
            exposure=args.target,
            covariates=args.columns,
            min_cell=limits.min_cell,
            max_levels=limits.max_levels,
            rows=rows,
        ),
        "collinearity": lambda: tables.call(
            "collinearity",
            exposure=column(args.target),
            covariates=[column(c) for c in args.columns],
            min_cell=limits.min_cell,
            max_levels=limits.max_levels,
            rows=rows,
            outcomes=outcomes,
        ),
    }
    return [made[r]() for r in dict.fromkeys(args.reads)]


def _scan_relations(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ScanRelationsArgs) else ScanRelationsArgs.model_validate(raw)
    ws = current_workspace()
    kinds = _kinds(ws)
    if why_not := _scan_refusal(ws, args, kinds):
        return refuse(why_not)
    calls = _scan_calls(ws, args, kinds)
    answers = tables.ask(ctx, ws, PRIMARY, calls, derived.recipe_of(ws))
    return accepted(
        rows="exploration",
        **{
            c.op: a.get(c.op, {"error": a.get("error", "no answer")})
            for c, a in zip(calls, answers, strict=True)
        },
    )


def _record_leads(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, RecordLeadsArgs) else RecordLeadsArgs.model_validate(raw)
    ws = current_workspace()
    kinds = _kinds(ws)
    if why_not := _refusal(ws, args, kinds):
        return refuse(why_not)
    if not args.leads:
        put(ws, LEADS, [])
        return accepted(recorded=0)
    columns = [n.column for n in args.leads]
    limits = limits_of(ws)
    codes = derived.declared_codes(ws, {args.target, *columns})

    def column(name: str) -> dict[str, Any]:
        return {"name": name, "kind": kinds[name], "missing": codes.get(name, [])}

    call = tables.call(
        "lead_scan",
        target=column(args.target),
        candidates=[column(c) for c in columns],
        rows=screen.exploration_rows(ws),
        min_cell=limits.min_cell,
        max_levels=limits.max_levels,
        seed=_seed(args.target, columns),
    )
    (answer,) = tables.ask(ctx, ws, PRIMARY, [call], derived.recipe_of(ws))
    scan = answer.get("lead_scan")
    if scan is None:
        return refuse(f"the lead scan could not run: {answer.get('error', 'no answer')}")
    tested = {t["column"]: t for t in scan["tests"]}
    skipped = {s["column"]: s["reason"] for s in scan["skipped"]}
    bar = scan["noise_bar"]["p_value"]
    stored: list[dict[str, Any]] = []
    for note in args.leads:
        test = tested.get(note.column)
        if test is None or test["p_value"] is None or bar is None:
            continue
        stored.append(
            {
                "id": f"lead:{args.target}:{note.column}",
                "target": args.target,
                "column": note.column,
                "p_value": test["p_value"],
                "noise_bar": bar,
                "n": test["n"],
                "candidates": len(tested),
                "call": call.model_dump(mode="json"),
                "why": note.why,
                "uncertainty": note.uncertainty,
            }
        )
    put(ws, LEADS, stored)
    return accepted(
        recorded=len(stored),
        beyond_noise=[s["column"] for s in stored if s["p_value"] < s["noise_bar"]],
        **({"not_recorded": skipped} if skipped else {}),
    )


def lead_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "scan_relations",
                describe(_SCAN_SUMMARY, (), [_SCAN_EXAMPLE]),
                ScanRelationsArgs,
                _scan_relations,
            ),
            SCAN_RELATIONS.name,
        ),
        HarnessTool(
            Tool(
                "record_leads",
                describe(_SUMMARY, (), [_EXAMPLE]),
                RecordLeadsArgs,
                _record_leads,
                mutates=True,
            ),
            RECORD_LEADS.name,
            writes=(LEADS,),
        ),
    ]
