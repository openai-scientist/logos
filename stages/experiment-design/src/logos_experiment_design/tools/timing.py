"""confirm_timing: the researcher says, column by column, which columns came before the exposure.

Data alone cannot tell a confounder from a mediator, a collider or a proxy. The plan adjusts for
the columns the dictionary marks ``before``, and that mark is a reading, not a fact. A claim that
depends on an unconfirmed mark must not read as settled, so the plan states whether the timing is
confirmed and, when it is not, carries a limitation that says so.

Code asks only about the columns that matter: those of the wide set that no file or codebook dated
and whose relation with the exposure passed the screen. They are ranked by that relation, the
strongest first, and the researcher is asked about every one that a verdict can flip on (a column
outside the planned set) and at most ``max_questions`` of the others, one column at a time. Every
other column keeps the code default and is listed in the plan with its reason.

Only the researcher's recorded reply, or a time axis that the data file or a codebook gave,
confirms the timing. A model's reply confirms nothing. Before the lock the question must be
settled."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace, frame
from pydantic import BaseModel

from logos_experiment_design import answer_findings, covariates
from logos_experiment_design.timing import (
    DECISION_KINDS,
    KEY,
    NOT_CONFIRMED,
    REOPEN,
    RESEARCHER,
    TIMING_FORK,
    Ranked,
    adjusting_ids,
    after_related,
    candidates_of,
    default_in,
    impact_of,
    planned_set,
    ranked_columns,
    unconfirmed_columns,
)
from logos_experiment_design.tools.common import refuse
from logos_experiment_design.tools.dag import _variables_of_claim, limitations
from logos_experiment_design.tools.decision import ACCEPT, DECLINE
from logos_experiment_design.workspace import (
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    variables_of,
)

#: The tool puts the questions itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
CONFIRM_TIMING = ActionType(name="experiment_design.confirm_timing", group=ActionGroup.read_compute)
#: The option that takes the other side of the code default; the other two are ``ACCEPT`` (agree)
#: and ``DECLINE`` (I do not know).
ALTERNATIVE = "alternative"
WHY = "Only you know whether the exposure can change this column."
IDEA = (
    "A column that the exposure changed is part of its effect, not a confounder. Adjusting for it "
    "hides that effect, and the data cannot tell which columns came first (Hernan and Robins, "
    "2020)."
)
RISK = (
    "If the timing is wrong, the result is biased by the column: by adjusting for a column the "
    "exposure changed, or by leaving out a confounder."
)
#: How many names a line of the page lists before it counts the rest.
SHOWN = 12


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


def _causal_with_diagram(ws: Workspace, hid: str) -> bool:
    hypothesis = hypothesis_of(ws, hid)
    return (
        hypothesis is not None
        and hypothesis["claim_type"] == "causal"
        and hid in mapping(ws, "dags")
    )


def _exposures(ws: Workspace, ranked: Ranked) -> str:
    names: list[str] = []
    for hid in ranked.hypotheses:
        names += [n for n in (hypothesis_of(ws, hid) or {}).get("exposure") or [] if n not in names]
    return " or ".join(names) or "the exposure"


def question_words(ws: Workspace, ranked: Ranked) -> str:
    """The question about one column, built by code from names only: it holds no estimate, p value
    or relation with an outcome. It is sealed: it states neither the dictionary's reading of the
    column nor the code default, so the answer is the researcher's own. The decision kind fixes
    that it is a domain question."""
    kind = DECISION_KINDS["timing_label"]
    assert kind.domain, "only a domain decision is put to the researcher"
    column = ranked.column
    row = variables_of(ws).get(column) or {}
    meaning = f" ({row['meaning']})" if row.get("meaning") else ""
    hids = ", ".join(ranked.hypotheses)
    return "\n".join(
        [
            frame(
                f"Could {_exposures(ws, ranked)} have changed {column}{meaning}?",
                f"{column} is a candidate for adjustment in {hids}.",
                "Answer from what you know of how and when the column was recorded.",
                "If you do not know: that is a fair answer; code adds a comparison "
                f"{TIMING_FORK}{column} that moves only this column, and the plan says its "
                "timing is not confirmed. A column measured before the exposure is adjusted for; "
                "one that the exposure could have changed is not. Type your own words to give a "
                "reason; it is recorded and treated as not knowing.",
                WHY,
            ),
            f"Idea: {IDEA}",
            f"Risk: {RISK}",
            f"Expert view: {kind.expert_view}",
        ]
    )


def _options(ws: Workspace, ranked: Ranked) -> list[AskOption]:
    """The same three choices in the same order for every column. Which of the first two is the
    agent's mark, the code default, shows only in the option id that code reads."""
    column, exposure = ranked.column, _exposures(ws, ranked)
    before = AskOption(id=ACCEPT, label=f"Measured before {exposure}: {column} came first")
    after = AskOption(
        id=ALTERNATIVE, label=f"Measured with or after {exposure}: it could have changed {column}"
    )
    if not default_in(ws, column):
        before, after = (
            before.model_copy(update={"id": ALTERNATIVE}),
            after.model_copy(update={"id": ACCEPT}),
        )
    return [before, after, AskOption(id=DECLINE, label="I don't know")]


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


def _take_in(ws: Workspace, hid: str, name: str) -> None:
    """Add ``name`` to the planned set of ``hid``: the program, the hypothesis and the default the
    screen chose. A causal claim with a diagram never comes here: its diagram has no node for the
    column, and code does not invent one."""
    program = dict(mapping(ws, "programs")[hid])
    program["covariates"] = [*(program.get("covariates") or []), name]
    put(ws, "programs", {**mapping(ws, "programs"), hid: program})
    put(
        ws,
        "hypotheses",
        [
            {**h, "covariates": [*(h.get("covariates") or []), name]} if h["id"] == hid else h
            for h in ws.get("hypotheses") or []
        ],
        Actor.code,
    )
    record = covariates.record_of(ws, hid)
    if record:
        record["chosen"] = [*(record.get("chosen") or []), name]
        record["added_by_researcher"] = [*(record.get("added_by_researcher") or []), name]
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)


def _line(
    kind: str, column: str, hypotheses: list[str], decision: str, reason: str
) -> dict[str, Any]:
    return {
        "kind": kind,
        "column": column,
        "hypotheses": hypotheses,
        "decision": decision,
        "reason": reason,
        "reopen": REOPEN,
    }


def _under_bar_lines(ws: Workspace) -> list[dict[str, Any]]:
    """One line per hypothesis for the columns code kept as labelled without asking, because the
    screen found no relation with the exposure (or could not test the column)."""
    lines = []
    for hid in adjusting_ids(ws):
        impact = impact_of(ws, hid)
        names = [n for n in candidates_of(ws, hid) if n not in impact]
        if names:
            lines.append(
                _line(
                    "under_bar",
                    _listed(names),
                    [hid],
                    f"Kept as the dictionary labels them: {_listed(names)}.",
                    "No relation with the exposure was found, so the timing cannot change what "
                    "the plan adjusts for in a way that matters.",
                )
            )
    return lines


def _after_lines(ws: Workspace) -> list[dict[str, Any]]:
    """One line per hypothesis for the columns a model labelled ``after`` the exposure that the
    screen found related to it: code keeps them out of the planned set and adds a comparison fork
    that holds each one in, because the label alone decides that they do not adjust."""
    lines = []
    for hid in adjusting_ids(ws):
        names = after_related(ws, hid)
        if names:
            lines.append(
                _line(
                    "after_label",
                    _listed(names),
                    [hid],
                    f"Kept out of the planned set as the dictionary labels them: {_listed(names)}. "
                    f"Added one comparison fork for each, named {TIMING_FORK} and the column.",
                    "The label says the column was measured after the exposure, and the data "
                    "cannot confirm it. The column is related to the exposure, so a wrong label "
                    "leaves a confounder out.",
                )
            )
    return lines


def _mismatch(ws: Workspace, column: str) -> dict[str, Any]:
    """The finding for a column the researcher labelled the other way from the agent's mark."""
    agent = "before" if default_in(ws, column) else "after"
    researcher = "after" if agent == "before" else "before"
    return {
        "kind": "timing",
        "column": column,
        "agent": agent,
        "researcher": researcher,
        "text": (
            f"The agent marked {column} as {agent} the exposure and the researcher labelled it "
            f"{researcher}; the researcher's label is the one used."
        ),
    }


def _record(ctx: RunContext, args: TimingArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the timing is recorded already")
    if missing := [h["id"] for h in hypotheses_of(ws) if h["id"] not in mapping(ws, "programs")]:
        return refuse(f"set the program of {', '.join(missing)} first; the question names its set")
    if not adjusting_ids(ws):
        put(
            ws,
            KEY,
            {"status": NOT_CONFIRMED, "reason": "no hypothesis adjusts for covariates"},
            Actor.code,
        )
        return {"ok": True, "status": NOT_CONFIRMED}
    ranked = ranked_columns(ws)
    budget = limits_of(ws).max_questions
    lines = [*_under_bar_lines(ws), *_after_lines(ws)]
    answers: dict[str, dict[str, str]] = {}
    confirmed: dict[str, list[str]] = {}
    unconfirmed: dict[str, list[str]] = {}
    removed: dict[str, list[str]] = {}
    added: dict[str, list[str]] = {}
    mismatches: dict[str, list[dict[str, Any]]] = {}
    by_researcher = False

    def keep(item: Ranked, kind: str, why: str) -> None:
        for hid in item.hypotheses:
            unconfirmed.setdefault(hid, []).append(item.column)
        where = "in" if default_in(ws, item.column) else "out of"
        lines.append(
            _line(
                kind,
                item.column,
                item.hypotheses,
                f"Kept {item.column} {where} the planned set and added the comparison "
                f"{TIMING_FORK}{item.column}; its timing is not confirmed.",
                why,
            )
        )

    # A column that a verdict can flip on is always asked; the budget bounds the other questions.
    owed = {name for hid in adjusting_ids(ws) for name in unconfirmed_columns(ws, hid)}
    asked: list[str] = []
    others = 0
    for item in ranked:
        if item.column not in owed:
            if others >= budget:
                keep(
                    item,
                    "over_budget",
                    f"The researcher is asked about at most {budget} columns besides those a "
                    "verdict can flip on, and this one ranked lower.",
                )
                continue
            others += 1
        asked.append(item.column)
        # The lock waits for these questions, so the limit on an agent's own questions never
        # applies.
        # sealed: the recommendation (skip, as in an auto run) stays hidden; the researcher's label
        # is compared afterwards with the agent's mark, the code default for the column
        answer = ctx.ask(
            question_words(ws, item),
            _options(ws, item),
            DECLINE,
            WHY,
            counted=False,
            sealed=True,
        )
        text = answer.text.strip()
        if answer.by != "researcher":
            answers[item.column] = {"by": answer.by, "choice": "no_researcher"}
            keep(item, "no_answer", "No researcher answered the question.")
            continue
        by_researcher = True
        if answer.option_id == ACCEPT:
            answers[item.column] = {"by": answer.by, "choice": "agree"}
            for hid in item.hypotheses:
                confirmed.setdefault(hid, []).append(item.column)
        elif answer.option_id == ALTERNATIVE:
            answers[item.column] = {"by": answer.by, "choice": "alternative"}
            for hid in item.hypotheses:
                mismatches.setdefault(hid, []).append(_mismatch(ws, item.column))
            stuck = []
            for hid in item.hypotheses:
                if default_in(ws, item.column):
                    _drop(ws, hid, [item.column])
                    removed.setdefault(hid, []).append(item.column)
                elif _causal_with_diagram(ws, hid):
                    stuck.append(hid)
                    continue
                elif item.column not in planned_set(ws, hid):
                    _take_in(ws, hid, item.column)
                    added.setdefault(hid, []).append(item.column)
                confirmed.setdefault(hid, []).append(item.column)
            if stuck:
                keep(
                    Ranked(item.column, item.p_value, stuck),
                    "diagram",
                    "The claim is causal and its diagram has no node for the column; the "
                    "diagram is drawn by the agent, so code does not add one.",
                )
        else:
            reason = text or "the researcher did not know"
            answers[item.column] = {"by": answer.by, "choice": "unknown", "text": text}
            keep(item, "unknown", f"The researcher did not say: {reason}")
    for hid in adjusting_ids(ws):
        answer_findings.replace(ws, hid, "timing", mismatches.get(hid, []))
    put(
        ws,
        KEY,
        {
            "status": RESEARCHER if by_researcher else NOT_CONFIRMED,
            "reason": "" if by_researcher else "no researcher answered the question",
            "asked": asked,
            "answers": answers,
            "confirmed": confirmed,
            "unconfirmed": unconfirmed,
            "removed": removed,
            "added": added,
            "decided_by_code": lines,
        },
        Actor.user if by_researcher else Actor.code,
    )
    return {"ok": True, "status": RESEARCHER if by_researcher else NOT_CONFIRMED}


def timing_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_timing",
                "Ask the researcher, column by column, whether the exposure could have changed "
                "the few columns whose timing matters, and record their replies. You pass no "
                "text: your own reading is never the reply. Call it once, after set_program for "
                "every hypothesis and before run_diagnosis and lock_plan. An answer that the "
                "exposure could have changed a column takes it out of the planned set, and an "
                "answer that it did not adds a column that was left out; a not-knowing, an auto "
                "answer and a column over the question limit leave the timing unconfirmed, and "
                "code adds a comparison fork for it and lists the decision in the plan.",
                TimingArgs,
                _record,
                mutates=True,
            ),
            CONFIRM_TIMING.name,
        )
    ]
