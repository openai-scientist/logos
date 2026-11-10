"""confirm_timing: the researcher says which columns of the plan came before the exposure.

Data alone cannot tell a confounder from a mediator, a collider or a proxy. The plan adjusts for
the columns the dictionary marks ``before``, and that mark is a reading, not a fact. A claim that
depends on an unconfirmed mark must not read as settled, so the execution stage limits its verdict
by the comparison sets (``judge.limit_by_adjustment_sets``) unless the timing is confirmed.

Only the researcher's recorded reply, or a time axis that the data file or a codebook gave, confirms
the timing. A model's reply confirms nothing. A typed reply names the columns the exposure may have
changed; code takes them out of the planned set. Before the lock the question must be settled."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace, frame
from pydantic import BaseModel

from logos_experiment_design import adjustment, covariates
from logos_experiment_design.timing import (
    KEY,
    NOT_CONFIRMED,
    RESEARCHER,
    adjusting_ids,
    planned_set,
)
from logos_experiment_design.tools.common import refuse
from logos_experiment_design.tools.dag import _variables_of_claim, limitations
from logos_experiment_design.tools.decision import ACCEPT, DECLINE
from logos_experiment_design.workspace import (
    hypotheses_of,
    hypothesis_of,
    mapping,
    put,
    variables_of,
)

#: The tool puts the question itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
CONFIRM_TIMING = ActionType(name="experiment_design.confirm_timing", group=ActionGroup.read_compute)
#: How many columns the question names in one list.
SHOWN = 12
QUESTION_ASKED = "Could the exposure have changed any of these columns?"
WHY = "Only you know which of these columns the exposure can change."


class TimingArgs(BaseModel):
    pass


def timing_pending(ws: Workspace) -> str | None:
    """Why the plan cannot be locked yet, or None once the researcher's question is settled."""
    if ws.get(KEY) is not None:
        return None
    return (
        "the researcher has not said which columns the exposure could have changed: call "
        "confirm_timing, then lock_plan"
    )


def _listed(names: list[str]) -> str:
    if not names:
        return "nothing"
    more = f" and {len(names) - SHOWN} more" if len(names) > SHOWN else ""
    return ", ".join(names[:SHOWN]) + more


def others_of(ws: Workspace, hid: str) -> list[str]:
    """The columns the wide comparison adds to the planned set of ``hid``."""
    program = mapping(ws, "programs")[hid]
    wide = adjustment.wide_set(ws, program)
    return wide[len(program.get("covariates") or []) :]


def question_words(ws: Workspace) -> str:
    """The question, built by code from names only: it holds no estimate, p value or relation with
    an outcome."""
    lines = []
    for hid in adjusting_ids(ws):
        exposure = ", ".join((hypothesis_of(ws, hid) or {}).get("exposure") or []) or "the exposure"
        lines.append(
            f"{hid}: the exposure is {exposure}. "
            f"The plan adjusts for {_listed(planned_set(ws, hid))}. "
            f"The wide comparison also adjusts for {_listed(others_of(ws, hid))}."
        )
    return frame(
        QUESTION_ASKED,
        "\n".join(lines),
        "Answer No only if you know that the columns the plan adjusts for came first. If you are "
        "not sure, skip. If the exposure could have changed some of them, type their names "
        "separated by commas.",
        "If you skip, the plan says that the timing is not confirmed, and a verdict that another "
        "choice of columns does not bear out becomes inconclusive. If you type names, code takes "
        "them out of the planned set.",
        "A column that the exposure changed is part of its effect. Adjusting for it hides that "
        "effect, and the data cannot tell which columns came first.",
    )


def match_columns(text: str, known: list[str]) -> tuple[list[str], list[str]]:
    """The dictionary columns that ``text`` names, and the pieces of it that name none. A piece is
    split off at a comma, a semicolon, a new line or ``and``; it names a column by the whole of it
    or by a column name that stands in it as a word, ignoring case."""
    by_fold = {name.casefold(): name for name in known}
    matched: list[str] = []
    unmatched: list[str] = []
    for raw in re.split(r"[,;\n]|\band\b", text):
        piece = raw.strip().strip("\"'`.:()[] ")
        if not piece:
            continue
        found = [by_fold[piece.casefold()]] if piece.casefold() in by_fold else []
        if not found:
            found = [
                name
                for name in known
                if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", piece, re.IGNORECASE)
            ]
        if not found:
            unmatched.append(piece)
        matched += [name for name in found if name not in matched]
    return matched, unmatched


def _drop(ws: Workspace, hid: str, names: list[str]) -> None:
    """Take ``names`` out of the planned set of ``hid``: the program, the default the screen chose
    and, for a causal claim, the adjustment set of its diagram."""
    gone = set(names)
    program = dict(mapping(ws, "programs")[hid])
    program["covariates"] = [c for c in program.get("covariates") or [] if c not in gone]
    put(ws, "programs", {**mapping(ws, "programs"), hid: program})
    put(
        ws,
        "hypotheses",
        [
            {**h, "covariates": [c for c in h.get("covariates") or [] if c not in gone]}
            if h["id"] == hid
            else h
            for h in ws.get("hypotheses") or []
        ],
        Actor.code,
    )
    record = covariates.record_of(ws, hid)
    if record:
        record["chosen"] = [c for c in record.get("chosen") or [] if c not in gone]
        record["removed_by_researcher"] = [*(record.get("removed_by_researcher") or []), *names]
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)
    dag = mapping(ws, "dags").get(hid)
    hypothesis = hypothesis_of(ws, hid)
    if dag is not None and hypothesis is not None:
        dag = {**dag, "adjustment_set": [c for c in dag["adjustment_set"] if c not in gone]}
        exposure, outcome = _variables_of_claim(ws, hid, hypothesis)
        dag["limitations"] = limitations(ws, hid, dag, exposure, outcome)
        put(ws, "dags", {**mapping(ws, "dags"), hid: dag})


def _store(ws: Workspace, status: str, actor: Actor, **fields: Any) -> dict[str, Any]:
    put(ws, KEY, {"status": status, "text": "", "reason": "", **fields}, actor)
    return {"ok": True, "status": status}


def _record(ctx: RunContext, args: TimingArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the timing is recorded already")
    if missing := [h["id"] for h in hypotheses_of(ws) if h["id"] not in mapping(ws, "programs")]:
        return refuse(f"set the program of {', '.join(missing)} first; the question names its set")
    if not adjusting_ids(ws):
        return _store(ws, NOT_CONFIRMED, Actor.code, reason="no hypothesis adjusts for covariates")
    options = [
        AskOption(id=ACCEPT, label="No, the listed columns came first"),
        AskOption(id=DECLINE, label="Skip: the plan will say timing is not confirmed"),
    ]
    # The lock waits for this question, so the limit on an agent's own questions never applies.
    answer = ctx.ask(question_words(ws), options, DECLINE, WHY, counted=False)
    if answer.by != "researcher":
        return _store(ws, NOT_CONFIRMED, Actor.code, reason="no researcher answered the question")
    if answer.option_id == ACCEPT:
        return _store(ws, RESEARCHER, Actor.user)
    text = answer.text.strip()
    if answer.option_id == DECLINE or not text:
        reason = "the researcher chose not to say" if answer.option_id == DECLINE else "empty reply"
        return _store(ws, NOT_CONFIRMED, Actor.user, reason=reason)
    matched, unmatched = match_columns(text, list(variables_of(ws)))
    if not matched:
        return _store(
            ws,
            NOT_CONFIRMED,
            Actor.user,
            text=text,
            unmatched=unmatched,
            reason="the reply named no column of the dictionary",
        )
    removed: dict[str, list[str]] = {}
    for hid in adjusting_ids(ws):
        if names := [c for c in matched if c in planned_set(ws, hid)]:
            _drop(ws, hid, names)
            removed[hid] = names
    return _store(
        ws, RESEARCHER, Actor.user, text=text, matched=matched, unmatched=unmatched, removed=removed
    )


def timing_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_timing",
                "Ask the researcher whether the exposure could have changed any column of the "
                "plan, and record their reply. You pass no text: your own reading is never the "
                "reply. Call it once, after set_program for every hypothesis and before "
                "run_diagnosis and lock_plan. A typed reply takes the columns it names out of the "
                "planned set; a skip or an answer of a model leaves the timing unconfirmed, and "
                "the plan then says so and a verdict that another set of columns does not bear "
                "out becomes inconclusive.",
                TimingArgs,
                _record,
                mutates=True,
            ),
            CONFIRM_TIMING.name,
        )
    ]
