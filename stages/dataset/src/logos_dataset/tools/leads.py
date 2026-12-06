"""The research leads tool: the agent records what it found in the data that bears on the
researcher's question (a possible selection, an effect modifier, a second structure), each with why
it matters and how uncertain it is.

The numbers of a lead come from the operation ``lead_scan`` on the exploration rows, run here for
the columns the agent names; the agent writes only the reasons. A lead never changes the question,
the roles or a value. Recording none is a valid end of the stage.

``scan_relations`` gives the agent the relations before it decides: code computes them with the
operations ``exposure_scan``, ``balance``, ``collinearity``, ``marginals``, ``missing_by`` and
``partial_association`` over the exploration rows, and the agent reads them to choose its leads,
its meanings and its questions. A value the agent wants read as missing is added to the recipe of
that one call, so the run's recipe never changes. It adds no operation, no output key and no read
of another part of the split: every answer passes the output firewall as an aggregate."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from logos_contract import TableRecipe
from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.ask_text import agent_text_problems, citable_ids
from logos_engine.context import RunContext
from logos_engine.harness import (
    VISUALS_HELP,
    CheckResult,
    HarnessTool,
    VisualChoice,
    Workspace,
    current_workspace,
    keep_visuals,
)
from logos_engine.harness.tool_rules import accepted, describe
from pydantic import BaseModel, Field

from logos_dataset import derived, screen, tables
from logos_dataset.tools.common import refuse
from logos_dataset.workspace import (
    PRIMARY,
    current_leads,
    declared_outcomes,
    is_exploring,
    limits_of,
    put,
    question_columns,
    question_rows,
)

RECORD_LEADS = ActionType(name="dataset.record_leads", group=ActionGroup.read_compute)
SCAN_RELATIONS = ActionType(name="dataset.scan_relations", group=ActionGroup.read_compute)
LEADS = "research_leads"
_MOST = 8
_SUMMARY = (
    "Record research leads (in an open case, whose outcome may still await the researcher, any "
    "column of the table can be the target): columns whose relation with a column of the "
    "question, on the "
    "exploration rows, a later stage should know before it forms hypotheses (for example a "
    "difference between the exposure groups that may be selection, or a column that may modify an "
    "effect). Name the target column and, for each lead, the column, why it matters for the "
    "question and what is uncertain. Code computes the relation and the noise bar of chance for "
    "all the columns of the call together; you write only the reasons. A lead changes nothing in "
    "the question. Code reads each lead against the other end of the question's pair too (the "
    "exposure when the target is the outcome, the outcome otherwise): a column that relates to "
    "both ends is the one that can confound the comparison. A call adds or replaces the leads of "
    "the columns it names and keeps the other leads of that target, so a later call never wipes "
    "an earlier one; leads=[] clears the target. When a relation holds only once other columns "
    "are held fixed (weak alone, strong within each level of another column), name them in "
    "'given': code then computes the relation of the column with the target given those columns, "
    "on the exploration rows, and stores it with the lead."
)
_EXAMPLE = (
    'record_leads(target="<a column of the question>", leads=[{"column": "<another column>", '
    '"why": "the groups differ on it, so the comparison may be selected", '
    '"uncertainty": "an association on exploration rows only; its direction is not known"}])'
)


_SCAN_SUMMARY = (
    "Ask the exploration rows a question before you decide on a meaning, a rule or a lead. Name "
    "the target and the other columns. 'association' fits the target on each column, 'balance' "
    "compares the groups of the target on each column, 'collinearity' shows which columns repeat "
    "one another, 'distribution' shows each column alone (its empty cells, statistics and "
    "levels), 'missingness' shows the share of empty cells of each column in each group of the "
    "target and of each column of given, and 'partial' tests the target with each column given "
    "the columns of given (a column that carries the effect of another, or is part of the "
    "outcome's definition, loses its association once that other is given). treat_as_missing "
    "reads a value as an empty cell in this scan only, to test whether a 0 or a code is a "
    "missing value: nothing is changed. A column that may confound the question "
    "relates to both the exposure and the outcome, so scan the same columns once with the "
    "exposure as target and once with the outcome. When a scan shows what a later stage should "
    "know, put its column in keep with why it matters and what is uncertain: code stores it as a "
    "research lead with the numbers of this scan (add given to a keep to store the relation with "
    "other columns held fixed). Code computes every number and the firewall "
    "that guards each answer holds aggregates only, never a row; no confirmation row is read."
)
_SCAN_EXAMPLE = (
    'scan_relations(target="<a column of the question>", columns=["<another column>"], '
    'reads=["distribution", "missingness"], treat_as_missing={"<another column>": ["0"]})'
)
_SCAN_MOST = 20
_READS = Literal["association", "balance", "collinearity", "distribution", "missingness", "partial"]
_WHAT_IF = "what_if"


class LeadNote(BaseModel):
    column: str
    why: str = Field(min_length=1, max_length=400, description="Why it matters for the question.")
    uncertainty: str = Field(min_length=1, max_length=400, description="What is not known.")
    given: list[str] = Field(
        default_factory=list,
        max_length=_SCAN_MOST,
        description="Columns to hold fixed: code computes the relation of the column with the "
        "target given them and stores it next to the plain relation.",
    )


class ScanRelationsArgs(BaseModel):
    target: str = Field(
        description="The column the relations are measured with: a column of the question, or, in "
        "an open case, the column you explore as its outcome or any other you chose."
    )
    columns: list[str] = Field(min_length=1, max_length=_SCAN_MOST)
    reads: list[_READS] = Field(default_factory=lambda: ["association"], min_length=1)
    given: list[str] = Field(
        default_factory=list,
        max_length=_SCAN_MOST,
        description="Columns that group the rows for 'missingness' and are held fixed for "
        "'partial'.",
    )
    treat_as_missing: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Per column, the values this scan reads as empty cells.",
    )
    keep: list[LeadNote] = Field(
        default_factory=list,
        max_length=_MOST,
        description="Columns of this scan to keep as research leads for the stages after this "
        "one: for each, why it matters and what is uncertain. Code computes its numbers.",
    )


class RecordLeadsArgs(BaseModel):
    target: str = Field(
        description="The column the relations are measured with: a column of the question, or, in "
        "an open case, the column you explore as its outcome or any other you chose."
    )
    leads: list[LeadNote] = Field(max_length=_MOST)
    visuals: list[VisualChoice] = Field(
        default_factory=list,
        max_length=12,
        description=f"{VISUALS_HELP} Ids: row_flow, missing_map, columns, label_provenance, "
        "dictionary, data_checks, repairs, timeline, pair_fitness, research_leads_plot, "
        "research_leads.",
    )


def check_research_leads(ws: Workspace) -> CheckResult:
    """In an open case, the agent has handed over its leads, or none: leads are part of its work,
    so a run that never reached ``record_leads`` shows a red row. It has no boundary: unmet, it is
    left as a stated limit and never stops the stage."""
    if not is_exploring(ws) or _enabled(ws) is not None:
        return CheckResult(
            True, "leads belong to an open case; this run records none", not_applicable=True
        )
    if (stored := ws.get(LEADS)) is not None and len(current_leads(ws)) == len(stored):
        return CheckResult(True)
    if stored:
        return CheckResult(False, "the split or cleaning recipe changed; recompute the stale leads")
    return CheckResult(
        False,
        "no lead is recorded yet: read relations with scan_relations, then hand over what matters "
        "with record_leads; recording none is a valid answer when the data show none",
    )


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
    if not is_exploring(ws) and not question_columns(ws):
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
    held = {c for n in args.leads for c in n.given}
    if unknown := [c for c in held if c not in kinds]:
        return f"given names columns not in the table: {', '.join(sorted(unknown))}"
    if bad := [n.column for n in args.leads if {args.target, n.column} & set(n.given)]:
        return f"given holds the target or the lead's own column: {', '.join(bad)}"
    return None


def _scan_refusal(ws: Workspace, args: ScanRelationsArgs, kinds: dict[str, str]) -> str | None:
    if not limits_of(ws).outcome_tasks:
        return "scanning relations is off in this run"
    if not is_exploring(ws) and not question_columns(ws):
        return "the question is not mapped to columns yet; map it first"
    if screen.exploration_rows(ws) is None:
        return (
            "the rows are not split yet, so there are no exploration rows to read: the split "
            "comes after the outcome is set; scan again then"
        )
    named = [args.target, *args.columns, *args.given, *args.treat_as_missing]
    if unknown := [c for c in named if c not in kinds]:
        return f"not columns of the table: {', '.join(dict.fromkeys(unknown))}"
    if not args.columns:
        return f"name at least one column other than the target {args.target}"
    if any(not codes for codes in args.treat_as_missing.values()):
        return "treat_as_missing names at least one value for each column it lists"
    return None


def _tidied(args: ScanRelationsArgs) -> tuple[ScanRelationsArgs, list[str]]:
    """The call with the slips that leave no doubt about what was asked put right, and what was
    changed: a column named twice or in two places, and a partial read with nothing to hold
    fixed. The scan then answers the rest instead of refusing it all."""
    columns = [c for c in dict.fromkeys(args.columns) if c != args.target]
    given = [c for c in dict.fromkeys(args.given) if c != args.target and c not in columns]
    reads = [r for r in args.reads if r != "partial" or given]
    notes = []
    if columns != args.columns:
        notes.append("columns is read without the target and without repeats")
    if given != args.given:
        notes.append("given is read without the target, the columns already read and repeats")
    if reads != args.reads:
        notes.append("partial is skipped: given names no other column to hold fixed")
    update = {"columns": columns, "given": given, "reads": reads or ["association"]}
    return args.model_copy(update=update), notes


def what_if(ws: Workspace, treat_as_missing: dict[str, list[str]]) -> TableRecipe:
    """The recipe of the run with the values the agent wants read as empty cells added at its end:
    the scan sees the table as it would be if those values were missing, and the run's recipe
    stays as it is."""
    recipe = derived.recipe_of(ws)
    steps = [
        {"kind": "set_missing_codes", "column": column, "cites": _WHAT_IF, "codes": codes}
        for column, codes in treat_as_missing.items()
    ]
    return recipe.model_copy(update={"steps": [*recipe.steps, *steps]})


def _scan_calls(ws: Workspace, args: ScanRelationsArgs, kinds: dict[str, str]) -> list[Any]:
    limits = limits_of(ws)
    rows = screen.exploration_rows(ws)
    codes = derived.declared_codes(ws, {args.target, *args.columns})
    # a scan reads the exploration rows, where an outcome is free to read: no column is held back
    # as an outcome, whatever the run has declared
    outcomes: list[str] = []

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
        "distribution": lambda: tables.call(
            "marginals",
            columns=[args.target, *args.columns],
            outcomes=outcomes,
            min_cell=limits.min_cell,
            rows=rows,
        ),
        "missingness": lambda: tables.call(
            "missing_by",
            exposure=args.target,
            columns=args.columns,
            by=args.given,
            outcomes=outcomes,
            min_cell=limits.min_cell,
            max_levels=limits.max_levels,
            rows=rows,
        ),
        "partial": lambda: tables.call(
            "partial_association",
            column=args.target,
            anchors=args.columns,
            given=args.given,
            max_levels=limits.max_levels,
            rows=rows,
        ),
    }
    return [made[r]() for r in dict.fromkeys(args.reads)]


_HAND_OVER = (
    "A scan only informs you. What you saw reaches the stages after this one only when you record "
    "it: name the columns that matter in keep=[{column, why, uncertainty}] of a scan (or later in "
    "record_leads), and code stores each relation with its noise bar. Recording none is a valid "
    "answer."
)
_HAND_OVER_OPEN = (
    " The case is open and its outcome may still await the researcher: that does not stop you. "
    "Any column of the table can be the target, and what you write only in your finish note does "
    "not reach the stages after this one."
)


def _recordable(ws: Workspace, target: str) -> bool:
    """Whether the agent can still record leads for ``target`` and has recorded none for it."""
    return _enabled(ws) is None and not any(
        lead.get("target") == target for lead in current_leads(ws)
    )


def _keep_from_scan(ctx: RunContext, ws: Workspace, args: ScanRelationsArgs) -> dict[str, Any]:
    """What a scan keeps as leads: the columns it names in ``keep``, stored by the same path as
    ``record_leads`` with the numbers code computes on the exploration rows. A keep that cannot be
    stored is reported next to the scan, which has answered all the same."""
    if not args.keep:
        return {}
    if outside := [n.column for n in args.keep if n.column not in args.columns]:
        return {"error": f"keep names columns this scan did not read: {', '.join(outside)}"}
    return _store_leads(ctx, ws, RecordLeadsArgs(target=args.target, leads=args.keep))


def _scan_relations(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ScanRelationsArgs) else ScanRelationsArgs.model_validate(raw)
    ws = current_workspace()
    kinds = _kinds(ws)
    args, notes = _tidied(args)
    if why_not := _scan_refusal(ws, args, kinds):
        return refuse(why_not)
    if set(args.reads) - {"association"} and not declared_outcomes(ws):
        notes.append(
            "no outcome is declared yet (an outcome proposed to the researcher awaits approval): "
            "these reads ran on the exploration rows with no column held back as the outcome"
        )
    calls = _scan_calls(ws, args, kinds)
    answers = tables.ask(
        ctx,
        ws,
        PRIMARY,
        calls,
        what_if(ws, args.treat_as_missing),
        (ws.get("split") or {}).get("mask_digest"),  # a changed table never redraws the rows
    )
    kept = _keep_from_scan(ctx, ws, args)
    return accepted(
        rows="exploration",
        **({"read_as": notes} if notes else {}),
        **({"kept": kept} if kept else {}),
        **(
            {"to_hand_over": _HAND_OVER + (_HAND_OVER_OPEN if is_exploring(ws) else "")}
            if _recordable(ws, args.target)
            else {}
        ),
        **{
            c.op: a.get(c.op, {"error": a.get("error", "no answer")})
            for c, a in zip(calls, answers, strict=True)
        },
    )


def _other_end(ws: Workspace, target: str, kinds: dict[str, str]) -> str | None:
    """The other column of the question's pair: a column that bears on a comparison relates to
    both its exposure and its outcome, so a lead on one end is read against the other too."""
    pair = {
        k: next(
            (r["column"] for r in question_rows(ws) if r["kind"] == k and r.get("column")), None
        )
        for k in ("exposure", "outcome")
    }
    other = pair["outcome"] if target == pair["exposure"] else pair["exposure"]
    return other if other in kinds and other != target else None


def _scan_other_end(
    ctx: RunContext,
    ws: Workspace,
    other: str,
    columns: list[str],
    kinds: dict[str, str],
    limits: Any,
) -> tuple[dict[str, Any], float | None]:
    """The relation of each lead column with the other end of the pair, by the same lead scan on
    the same exploration rows; nothing when it cannot run (the lead then states one end only)."""
    names = [c for c in columns if c != other]
    if not names:
        return {}, None
    codes = derived.declared_codes(ws, {other, *names})

    def column(name: str) -> dict[str, Any]:
        return {"name": name, "kind": kinds[name], "missing": codes.get(name, [])}

    call = tables.call(
        "lead_scan",
        target=column(other),
        candidates=[column(c) for c in names],
        rows=screen.exploration_rows(ws),
        min_cell=limits.min_cell,
        max_levels=limits.max_levels,
        seed=_seed(other, names),
    )
    (answer,) = tables.ask(
        ctx, ws, PRIMARY, [call], derived.recipe_of(ws), (ws.get("split") or {}).get("mask_digest")
    )
    scan = answer.get("lead_scan")
    if scan is None:
        return {}, None
    return {t["column"]: t for t in scan["tests"]}, scan["noise_bar"]["p_value"]


def _exposure_smd(
    ctx: RunContext, ws: Workspace, columns: list[str], kinds: dict[str, str]
) -> dict[str, float]:
    """For each lead column, the largest standardised difference of it between the arms of the
    question's exposure: the balance of a candidate confounder across the exposure. Empty when the
    question has no exposure column or the balance cannot be read (the lead states no balance)."""
    exposure = next(
        (r["column"] for r in question_rows(ws) if r["kind"] == "exposure" and r.get("column")),
        None,
    )
    outcomes = declared_outcomes(ws)
    names = [c for c in columns if c != exposure and c not in outcomes]
    if exposure not in kinds or not names:
        return {}
    call = tables.call(
        "balance",
        outcomes=outcomes,
        exposure=exposure,
        covariates=names,
        min_cell=limits_of(ws).min_cell,
        max_levels=limits_of(ws).max_levels,
        rows=screen.exploration_rows(ws),
    )
    (answer,) = tables.ask(
        ctx, ws, PRIMARY, [call], derived.recipe_of(ws), (ws.get("split") or {}).get("mask_digest")
    )
    held = ((answer.get("balance") or {}).get("covariates")) or {}
    return {n: e["smd"] for n, e in held.items() if e.get("smd") is not None}


def _of_other_targets(ws: Workspace, target: str) -> list[dict[str, Any]]:
    """The leads held for every target but ``target``; an empty call clears its own target with
    this, and a call with leads keeps those of its target it does not name too."""
    return [lead for lead in ws.get(LEADS) or [] if lead.get("target") != target]


def _kept_of_target(ws: Workspace, target: str, named: set[str]) -> list[dict[str, Any]]:
    """The leads held for ``target`` on columns this call does not name: a call replaces the
    leads of the columns it names and keeps the others."""
    return [
        lead
        for lead in ws.get(LEADS) or []
        if lead.get("target") == target and lead.get("column") not in named
    ]


def _given_reads(
    ctx: RunContext, ws: Workspace, args: RecordLeadsArgs, limits: Any
) -> dict[str, dict[str, Any]]:
    """For each lead that names columns to hold fixed, the relation of its column with the target
    given them, by ``partial_association`` on the exploration rows (the read of ``scan_relations``
    'partial'): the answer's test for the column, the call that made it, or the reason it was
    skipped."""
    found: dict[str, dict[str, Any]] = {}
    for note in args.leads:
        if not note.given:
            continue
        call = tables.call(
            "partial_association",
            column=args.target,
            anchors=[note.column],
            given=list(dict.fromkeys(note.given)),
            min_rows=max(3, limits.min_cell),
            max_levels=limits.max_levels,
            rows=screen.exploration_rows(ws),
        )
        (answer,) = tables.ask(
            ctx,
            ws,
            PRIMARY,
            [call],
            derived.recipe_of(ws),
            (ws.get("split") or {}).get("mask_digest"),
        )
        read = answer.get("partial_association") or {}
        test = next(iter(read.get("tests") or []), None)
        skip = next(iter(read.get("skipped") or []), None)
        found[note.column] = {
            "call": call.model_dump(mode="json"),
            "test": test,
            "reason": (skip or {}).get("reason") or answer.get("error") or read.get("reason"),
        }
    return found


def _record_leads(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, RecordLeadsArgs) else RecordLeadsArgs.model_validate(raw)
    # imported here: the story reads the snapshot, whose builder reads the leads of this module
    from logos_dataset.story import build_story

    ws = current_workspace()
    stored = _store_leads(ctx, ws, args)
    return {**stored, **keep_visuals(ws, args.visuals, build_story)}


def _store_leads(ctx: RunContext, ws: Workspace, args: RecordLeadsArgs) -> dict[str, Any]:
    """Compute the numbers of the named leads and merge them into the stored ones by (target,
    column): the one path of ``record_leads`` and of a scan that keeps columns as leads."""
    kinds = _kinds(ws)
    if why_not := _refusal(ws, args, kinds):
        return refuse(why_not)
    held = [json.dumps(ws.get(n), ensure_ascii=False, default=str) for n in ws.names()]
    if found := agent_text_problems(
        [t for n in args.leads for t in (n.why, n.uncertainty)],
        held,
        language=ctx.language,
        cite_ids=citable_ids(ws),
    ):
        return refuse("; ".join(found))
    if not args.leads:
        put(ws, LEADS, _of_other_targets(ws, args.target))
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
    mask = (ws.get("split") or {}).get("mask_digest")
    recipe_hash = (ws.get("cleaning_recipe") or {}).get("hash")
    (answer,) = tables.ask(ctx, ws, PRIMARY, [call], derived.recipe_of(ws), mask)
    scan = answer.get("lead_scan")
    if scan is None:
        return refuse(f"the lead scan could not run: {answer.get('error', 'no answer')}")
    tested = {t["column"]: t for t in scan["tests"]}
    skipped = {s["column"]: s["reason"] for s in scan["skipped"]}
    bar = scan["noise_bar"]["p_value"]
    other = _other_end(ws, args.target, kinds)
    other_tested, other_bar = (
        _scan_other_end(ctx, ws, other, columns, kinds, limits) if other else ({}, None)
    )
    smd = _exposure_smd(ctx, ws, columns, kinds)
    conditional = _given_reads(ctx, ws, args, limits)
    stored: list[dict[str, Any]] = []
    given_missing: dict[str, str] = {}
    for note in args.leads:
        test = tested.get(note.column)
        if test is None or test["p_value"] is None or bar is None:
            continue
        far = other_tested.get(note.column)
        held = conditional.get(note.column)
        if held and held["test"] is None:
            given_missing[note.column] = str(held["reason"] or "no answer")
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
                "mask_digest": mask,
                "recipe_hash": recipe_hash,
                "why": note.why,
                "uncertainty": note.uncertainty,
                **(
                    {
                        "other_end": other,
                        "other_p_value": far["p_value"],
                        "other_noise_bar": other_bar,
                        "other_n": far["n"],
                    }
                    if other and far and far["p_value"] is not None and other_bar is not None
                    else {}
                ),
                **({"exposure_smd": smd[note.column]} if note.column in smd else {}),
                **(
                    {
                        "given": list(dict.fromkeys(note.given)),
                        "given_call": held["call"],
                        **(
                            {
                                "given_p_value": held["test"]["p_value"],
                                "given_partial_r2": held["test"]["partial_r2"],
                                "given_n": held["test"]["n"],
                            }
                            if held["test"]
                            else {"given_not_computed": given_missing[note.column]}
                        ),
                    }
                    if held
                    else {}
                ),
            }
        )
    named = {s["column"] for s in stored}
    if stored:
        kept = [*_of_other_targets(ws, args.target), *_kept_of_target(ws, args.target, named)]
        put(ws, LEADS, [*kept, *stored])
    return accepted(
        recorded=len(stored),
        beyond_noise=[s["column"] for s in stored if s["p_value"] < s["noise_bar"]],
        **({"not_recorded": skipped} if skipped else {}),
        **({"given_not_computed": given_missing} if given_missing else {}),
    )


_SHOWN_LEADS = 5


def review_lines(ws: Workspace) -> list[str]:
    """The block of the stage review that shows the leads the agent recorded: each with its
    relation as code computed it and the agent's reasons, the ones beyond the noise bar first. It
    renders the stored fields and states nothing more."""
    found = sorted(
        current_leads(ws), key=lambda lead: lead["p_value"] / max(lead["noise_bar"], 1e-12)
    )
    if not found:
        return []
    # the reasons are the agent's words, in the run's language; every number is the stored one
    return [_review_line(lead) for lead in found[:_SHOWN_LEADS]]


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?" else f"{text}."


def _against_noise(p: float, bar: float, n: int) -> str:
    side = "beyond" if p < bar else "within"
    return f"p = {p:.3g}, {side} the noise bar of {bar:.3g}, on {n:,} rows"


def _review_line(lead: dict[str, Any]) -> str:
    """One lead for the researcher: the relation, the agent's reason and doubt, then what code
    computed, each number with what it is compared with."""
    computed = [
        f"with {lead['target']}: {_against_noise(lead['p_value'], lead['noise_bar'], lead['n'])}"
    ]
    if lead.get("other_end"):
        computed.append(
            f"with {lead['other_end']}: "
            + _against_noise(lead["other_p_value"], lead["other_noise_bar"], lead["other_n"])
        )
    if "exposure_smd" in lead:
        computed.append(f"standardised difference across the exposure {lead['exposure_smd']:.3g}")
    if lead.get("given_p_value") is not None:
        computed.append(
            f"given {', '.join(lead['given'])}: p = {lead['given_p_value']:.3g}, partial R² "
            f"{lead['given_partial_r2']:.3g}, on {lead['given_n']:,} rows"
        )
    return (
        f"- {lead['column']} and {lead['target']}: {_sentence(lead['why'])} "
        f"Doubt: {_sentence(lead['uncertainty'])} Computed {'; '.join(computed)}."
    )


def lead_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "scan_relations",
                describe(_SCAN_SUMMARY, (), [_SCAN_EXAMPLE]),
                ScanRelationsArgs,
                _scan_relations,
                mutates=True,
            ),
            SCAN_RELATIONS.name,
            writes=(LEADS,),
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
