"""The questions that only the researcher can answer about what the stage read: when each column was
recorded, whether the 0s of an outcome are real scores, and where the data came from. The agent
decides when to put each one, after the question is mapped; code writes the card, reads the
documentation and records the answer. A question nobody asked stays what an away researcher leaves:
the time is a proposal, the 0s stay real 0s with their limit, and the data card says the origin is
not stated by the researcher. The contract item ``confirmations`` lists what is still unasked."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_engine import Tool
from logos_engine.ask_text import agent_text_problems, citable_ids
from logos_engine.context import RunContext
from logos_engine.harness import CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset import confirmations, dating, derived, screen, tables, time_reading
from logos_dataset.tools import provenance_words
from logos_dataset.tools.common import refuse
from logos_dataset.tools.leads import what_if
from logos_dataset.tools.provenance import PROVENANCE_ASKED, ask_provenance
from logos_dataset.workspace import (
    PRIMARY,
    declared_outcomes,
    is_exploring,
    limits_of,
    question_columns,
    short_list,
)

CONFIRM_TIMING = ActionType(name="dataset.confirm_timing", group=ActionGroup.read_compute)
CONFIRM_FLOOR = ActionType(name="dataset.confirm_floor", group=ActionGroup.read_compute)
CONFIRM_CODES = ActionType(name="dataset.confirm_codes", group=ActionGroup.read_compute)
CONFIRM_PROVENANCE = ActionType(name="dataset.confirm_provenance", group=ActionGroup.read_compute)


def _mapped(ws: Workspace) -> str | None:
    exposure, outcome = time_reading.anchors(ws)
    if exposure and outcome:
        return None
    return "the question has no exposure and outcome yet: map the question first"


def _timing_open(ws: Workspace) -> str | None:
    return None if confirmations.timing_open(ws) else "every column's time was asked already"


def _floor_open(ws: Workspace) -> str | None:
    if confirmations.floor_open(ws):
        return None
    return "no outcome has 0s that may be missing values that the researcher was not asked about"


def _codes_open(ws: Workspace) -> str | None:
    if confirmations.codes_open(ws):
        return None
    return "no value of a column of the question that may be a missing code is unasked"


TIMING_RULES = (
    ToolRule(
        "The question names its exposure and its outcome.",
        _mapped,
        "map the question and define the outcome first",
    ),
    ToolRule(
        "A column's time has not been put to the researcher yet.",
        _timing_open,
        "ask nothing: the times stay as they are",
    ),
)
FLOOR_RULES = (
    ToolRule(
        "An outcome has 0s that the screening found where an earlier column of its own "
        "measurement is above 0, and the researcher was not asked about them.",
        _floor_open,
        "ask nothing: the 0s stay as they are",
    ),
)

CODES_RULES = (
    ToolRule(
        "A column of the question holds a value far from the rest of the column (a suspect code, "
        "such as 0) and the researcher was not asked about it.",
        _codes_open,
        "ask nothing: the values stay as they are, with their limit",
    ),
)

_TIMING_SUMMARY = (
    "Put to the researcher when each column was recorded, relative to the exposure: code dates the "
    "columns from the documentation, reads the passages it cites a second time, then asks the "
    "outcome's order against the exposure and one grouped card of the other times. Call it once "
    "the question is mapped and the outcome defined. Without an answer the times stay proposals "
    "and a stated limit."
)
_FLOOR_SUMMARY = (
    "Ask the researcher whether the 0s of an outcome are real scores or missing values, for an "
    "outcome the screening found 0 where an earlier column of its own measurement is above 0. The "
    "values never change; the answer is the researcher's reading. Without an answer the 0s stay "
    "real 0s, with their limit."
)
_CODES_SUMMARY = (
    "Ask the researcher, on one card for all the columns, whether the values code found far from "
    "the rest of a column of the question (a 0 where 0 cannot be measured, 999) stand for a "
    "missing answer or are real values. Changing what a value means is theirs to say, so scan it "
    "first with scan_relations and treat_as_missing, then put what you found. Their reading is "
    "kept with the file and a later run on the same file does not ask again; the values never "
    "change here. Without an answer the values stay, with their limit, and a later stage "
    "analyses the column both ways. The n_zero of a column's summary on the card counts its cells "
    "equal to 0 among the n_zero_of filled cells of the exploration rows; whether those are real "
    "values is your reading and the researcher's to confirm: "
    "name the value in `values` to ask."
)
_PROVENANCE_SUMMARY = (
    "Ask the researcher where the data came from, on one card that code prefills from the "
    "documentation you read, your quoted notes and the source attributes you stated. Use it when "
    "you have nothing to add that set_provenance would carry. Only the researcher's approval "
    "records it; without it the data card says the origin is not stated by the researcher."
)


class AskArgs(BaseModel):
    question: str = Field(
        default="",
        max_length=600,
        description="The question for the researcher in your own words, in the run's language: "
        "what you found in the data, what you are unsure of and what their answer changes. "
        "Code adds the facts it holds after your words (the passages, the counts); write no "
        "number that is not a value of the workspace. Empty: code writes a fixed question.",
    )


class TimingArgs(AskArgs):
    columns: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Columns whose time you judge the researcher should answer, even when this "
        "run asks only what it owes: a column that relates strongly to both the exposure and "
        "the outcome and whose time is only a proposal with no passage behind it can change "
        "what the comparison means. Leave it empty to ask what the run owes.",
    )


class CodeValue(BaseModel):
    column: str
    value: str = Field(min_length=1, max_length=40, description="The value as it is written.")


class CodesArgs(AskArgs):
    values: list[CodeValue] = Field(
        default_factory=list,
        max_length=10,
        description="Values of a column of the question that screening did not flag but that "
        "you found, by scan_relations with treat_as_missing, to change the sample or the "
        "association (a 0 of a measure that may never have been taken). Code counts the rows "
        "that hold each one and puts both readings to the researcher with the counts.",
    )
    recommend: Literal["missing", "keep"] | None = Field(
        default=None,
        description="Your reading of the values, from the facts you scanned (for example whether "
        "0 is a plausible value of this measure): 'missing' when they look like a measure nobody "
        "took, 'keep' when they look real. Say why in your question. When you cannot tell, leave "
        "it empty: the researcher is offered 'not known', which keeps the values as recorded "
        "and has the analyses run both ways.",
    )


def _words(ctx: RunContext, ws: Workspace, args: AskArgs) -> str | dict[str, Any]:
    """The agent's question when it passes the one gate of text written for the researcher
    (numbers of the workspace only, the run's language), else the observation that refuses it."""
    if not args.question.strip():
        return ""
    held = [json.dumps(ws.get(n), ensure_ascii=False, default=str) for n in ws.names()]
    found = agent_text_problems(
        [args.question], held, language=ctx.language, cite_ids=citable_ids(ws)
    )
    return refuse("; ".join(found)) if found else args.question.strip()


def _timing(ctx: RunContext, args: TimingArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(TIMING_RULES[:1], ws):
        return observation(found)
    dating.date(ctx, ws)
    time_reading.read(ctx, ws)
    if found := violations(TIMING_RULES[1:], ws):
        return observation(found)
    said = _words(ctx, ws, args)
    if isinstance(said, dict):
        return said
    asked = confirmations.timing_open(ws)
    if unknown := [c for c in args.columns if c not in asked]:
        return refuse(
            f"not columns whose time is open: {', '.join(unknown)}; open now: {short_list(asked)}"
        )
    confirmations.ask_timing(ctx, ws, said, tuple(args.columns))
    left = confirmations.timing_open(ws)
    return accepted(asked=[c for c in asked if c not in left], not_asked=left)


def _floor(ctx: RunContext, args: AskArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(FLOOR_RULES, ws):
        return observation(found)
    said = _words(ctx, ws, args)
    if isinstance(said, dict):
        return said
    asked = confirmations.floor_open(ws)
    confirmations.ask_floor(ctx, ws, said)
    left = confirmations.floor_open(ws)
    return accepted(asked=[c for c in asked if c not in left], not_asked=left)


def _rows_holding(ctx: RunContext, ws: Workspace, column: str, value: str) -> int | None:
    """The exploration rows that hold ``value`` in ``column``: the empty cells a scan finds when
    that value is read as missing, less those it finds without. Code counts; the firewall guards
    each answer like any scan. The difference is a count of its own, so it is named only when it
    reaches the floor of a cell: a value held by none and by a few rows are both None, and the
    count of a small cell never leaves."""

    def empty(read: dict[str, list[str]]) -> int | None:
        call = tables.call(
            "marginals",
            columns=[column],
            outcomes=declared_outcomes(ws),
            min_cell=limits_of(ws).min_cell,
            rows=screen.exploration_rows(ws),
        )
        mask = (ws.get("split") or {}).get("mask_digest")  # a changed table never redraws the rows
        (answer,) = tables.ask(ctx, ws, PRIMARY, [call], what_if(ws, read), mask)
        if "error" in answer:  # the rows are not those of the stored mask
            return None
        return int(((answer.get("marginals") or {}).get(column) or {}).get("missing") or 0)

    with_value, without = empty({column: [value]}), empty({})
    if with_value is None or without is None:
        return None
    held = with_value - without
    return held if held >= limits_of(ws).min_cell else None


def _named_codes(ctx: RunContext, ws: Workspace, args: CodesArgs) -> list[dict[str, Any]] | str:
    """The values the agent named as items of the card, with the rows that hold each, or why one
    cannot be asked."""
    # an open case has no question column until its outcome is approved: any column may carry a code
    allowed = set(question_columns(ws))
    if is_exploring(ws):
        allowed |= {v["name"] for v in derived.cleaned_card(ws).get("variables", [])}
    if screen.exploration_rows(ws) is None:
        return "the rows are not split yet, so no value can be counted; ask again after the split"
    if bad := [v.column for v in args.values if v.column not in allowed]:
        return f"not columns of the question: {', '.join(dict.fromkeys(bad))}"
    counted = {(v.column, v.value): _rows_holding(ctx, ws, v.column, v.value) for v in args.values}
    if none := [f"{c} = {v}" for (c, v), n in counted.items() if n is None]:
        return f"not enough exploration rows hold {', '.join(none)} to name it"
    return confirmations.named_code_items(ws, {k: n for k, n in counted.items() if n is not None})


def _codes(ctx: RunContext, args: CodesArgs) -> dict[str, Any]:
    ws = current_workspace()
    named: list[dict[str, Any]] = []
    if args.values:
        found = _named_codes(ctx, ws, args)
        if isinstance(found, str):
            return refuse(found)
        named = found
    elif found := violations(CODES_RULES, ws):
        return observation(found)
    said = _words(ctx, ws, args)
    if isinstance(said, dict):
        return said
    before = [*confirmations.codes_open(ws), *named]
    asked = [f"{i['column']} = {i['value']}" for i in before]
    confirmations.ask_codes(ctx, ws, said, args.recommend or "", named)
    left = [f"{i['column']} = {i['value']}" for i in confirmations.codes_open(ws)]
    return accepted(asked=[c for c in asked if c not in left], not_asked=left)


def _provenance(ctx: RunContext, args: AskArgs) -> dict[str, Any]:
    ws = current_workspace()
    said = _words(ctx, ws, args)
    if isinstance(said, dict):
        return said
    provenance_words.read_documents(ctx, ws)
    put_to_researcher = ask_provenance(ctx, ws, said)
    recorded = ws.get("provenance") is not None
    if put_to_researcher or recorded:
        return accepted(recorded=recorded, put_to_researcher=put_to_researcher)
    if (ws.get(PROVENANCE_ASKED) or {}).get("asked"):
        return accepted(
            recorded=False,
            put_to_researcher=False,
            note="the question was put to the researcher before and nothing is recorded: the "
            "data card says the origin is not stated by the researcher.",
        )
    return accepted(
        recorded=False,
        put_to_researcher=False,
        note="no question was put to the researcher: this run asks only what it owes them, or "
        "the researcher is away. They have not refused or left it unanswered; the data card "
        "says the origin is not stated by the researcher and what the documents state stays a "
        "proposal.",
    )


def check_confirmations(ws: Workspace) -> CheckResult:
    """What the stage would still put to the researcher and nobody has: a feedback row, never a
    block. A researcher who is away is asked nothing, so nothing is open then."""
    if policy_for(ws.ctx.request).presence is Presence.away:
        return CheckResult(True, "the researcher is away: nothing is asked", not_applicable=True)
    problems = []
    if _mapped(ws) is None and (columns := confirmations.timing_open(ws)):
        problems.append(
            f"when {short_list(columns)} were recorded is not asked yet: call confirm_timing"
        )
    if columns := confirmations.floor_open(ws):
        problems.append(
            f"whether the 0s of {short_list(columns)} are real scores is not asked yet: call "
            "confirm_floor"
        )
    if codes := confirmations.codes_open(ws):
        problems.append(
            f"whether the values {short_list([f'{i["column"]} = {i["value"]}' for i in codes])} "
            "stand for a missing answer is not asked yet: call confirm_codes"
        )
    if ws.get("provenance") is None and ws.get(PROVENANCE_ASKED) is None:
        problems.append(
            "where the data came from is not asked yet: call confirm_provenance, or "
            "set_provenance with what you know"
        )
    if problems:
        return CheckResult(False, "; ".join(problems))
    return CheckResult(True, empty="; ".join(_unasked(ws)))


def _unasked(ws: Workspace) -> list[str]:
    """What stands met but was never put to the researcher: the facts a green item must not hide.
    A time the model proposed with no passage behind it and no answer of theirs, and an origin
    nobody asked."""
    found = []
    guessed = [
        i["column"]
        for i in confirmations.time_items(ws)
        if i["tier"] != "unknown" and not i["quote"]
    ]
    if guessed:
        found.append(
            f"timing of {len(guessed)} columns ({short_list(guessed)}) proposed by the model with "
            "no evidence; not put to the researcher"
        )
    if ws.get("provenance") is None and not (ws.get(PROVENANCE_ASKED) or {}).get("asked"):
        found.append("provenance not put to the researcher: the origin is not stated")
    return found


def confirm_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_timing",
                describe(
                    _TIMING_SUMMARY,
                    TIMING_RULES,
                    ['confirm_timing(question="<your question, in the run\'s language>")'],
                ),
                TimingArgs,
                _timing,
                mutates=True,
            ),
            CONFIRM_TIMING.name,
        ),
        HarnessTool(
            Tool(
                "confirm_floor",
                describe(
                    _FLOOR_SUMMARY,
                    FLOOR_RULES,
                    ['confirm_floor(question="<your question, in the run\'s language>")'],
                ),
                AskArgs,
                _floor,
                mutates=True,
            ),
            CONFIRM_FLOOR.name,
        ),
        HarnessTool(
            Tool(
                "confirm_codes",
                describe(
                    _CODES_SUMMARY,
                    CODES_RULES,
                    [
                        'confirm_codes(question="<your question, in the run\'s language>", '
                        'recommend="missing" or "keep")'
                    ],
                ),
                CodesArgs,
                _codes,
                mutates=True,
            ),
            CONFIRM_CODES.name,
        ),
        HarnessTool(
            Tool(
                "confirm_provenance",
                describe(
                    _PROVENANCE_SUMMARY,
                    (),
                    ['confirm_provenance(question="<your question, in the run\'s language>")'],
                ),
                AskArgs,
                _provenance,
                mutates=True,
            ),
            CONFIRM_PROVENANCE.name,
        ),
    ]
