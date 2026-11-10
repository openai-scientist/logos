"""confirm_timing: the researcher says, in one question over the columns, which columns came before
the exposure.

Data alone cannot tell a confounder from a mediator, a collider or a proxy. The plan adjusts for
the columns the dictionary marks ``before``, and that mark is a reading, not a fact. A claim that
depends on an unconfirmed mark must not read as settled, so the plan states whether the timing is
confirmed and, when it is not, carries a limitation that says so.

Code asks only about the columns that matter: those of the wide set that no file or codebook dated
and whose relation with the exposure passed the screen. They are ranked by that relation, the
strongest first. One question lists every one that a verdict can flip on (a column outside the
planned set) and at most ``max_questions`` of the others, and the researcher answers each listed
column with one word. Every other column keeps the code default and is listed in the plan with its
reason.

Only the researcher's recorded reply, or a time axis that the data file or a codebook gave,
confirms the timing. A model's reply confirms nothing. Before the lock the question must be
settled.

On a snapshot with a timeline the same question also asks the order of each exposure and outcome
of a selected hypothesis that the timeline leaves open, ahead of the columns. An order nobody
confirms holds the claim at an association. A line shows a passage only when a document backs it:
without evidence the researcher gets no hint."""

from __future__ import annotations

from itertools import product
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace, frame
from pydantic import BaseModel

from logos_experiment_design import answer_findings, covariates
from logos_experiment_design.timing import (
    BEFORE,
    CHANGED,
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
    open_orders,
    order_key,
    planned_set,
    ranked_columns,
    unconfirmed_columns,
    unplaced_problems,
    unscreened_columns,
    untested_columns,
)
from logos_experiment_design.tools.common import refuse
from logos_experiment_design.tools.dag import _variables_of_claim, limitations
from logos_experiment_design.tools.decision import DECLINE
from logos_experiment_design.workspace import (
    dataset_timeline,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    timeline_of,
    variables_of,
)

#: The tool puts the questions itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
CONFIRM_TIMING = ActionType(name="experiment_design.confirm_timing", group=ActionGroup.read_compute)
#: The recorded choice of a column the researcher placed on the other side of the code default;
#: the others are ``agree``, ``unknown`` and ``no_researcher``.
ALTERNATIVE = "alternative"
#: The option that answers column by column, with one word per column in the params; the other
#: option is ``DECLINE``, "I don't know any of them".
ANSWER = "answer"
UNKNOWN = "unknown"
WORDS = (BEFORE, CHANGED, UNKNOWN)
#: How many times the question is put again after an answer code cannot read; then every listed
#: column reads ``unknown``.
REASKS = 1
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


def _exposures(ws: Workspace, listed: list[Ranked]) -> str:
    names: list[str] = []
    for hid in dict.fromkeys(h for item in listed for h in item.hypotheses):
        names += [n for n in (hypothesis_of(ws, hid) or {}).get("exposure") or [] if n not in names]
    return " or ".join(names) or "the exposure"


def _evidence(ws: Workspace, name: str) -> str:
    """The passage behind a proposed tier of ``name`` and the tier it suggests, or nothing: without
    a passage the researcher gets no hint. The suggestion confirms nothing; the answer does."""
    timeline = dataset_timeline(ws)
    claim = timeline.columns.get(name) if timeline else None
    if timeline is None or claim is None or claim.status != "proposed" or claim.evidence is None:
        return ""
    return (
        f' On {name}, {claim.evidence.locator} says: "{claim.evidence.quote}". That passage '
        f"suggests the tier {claim.value}, of {' then '.join(timeline.tiers)}; only your answer "
        "confirms it."
    )


def _order_pair(ws: Workspace, item: Ranked) -> tuple[str, str]:
    """The exposure and the outcome that the line ``item`` asks about."""
    hypothesis = hypothesis_of(ws, item.hypotheses[0]) or {}
    return next(
        (e, o)
        for e, o in product(hypothesis["exposure"], hypothesis["outcome"])
        if order_key(e, o) == item.column
    )


def _order_row(ws: Workspace, item: Ranked) -> str:
    """The line that asks the order of one exposure and outcome, with what each word means."""
    exposure, outcome = _order_pair(ws, item)
    return (
        f"- {item.column}: the order of the exposure and the outcome in "
        f"{', '.join(item.hypotheses)}. {BEFORE}: {exposure} came first; {CHANGED}: {outcome} "
        f"could have changed {exposure}; {UNKNOWN}: you cannot say. If nobody confirms this "
        f"order, the claim stands as an association at most."
        f"{_evidence(ws, exposure)}{_evidence(ws, outcome)}"
    )


def question_words(ws: Workspace, listed: list[Ranked], refusal: str = "") -> str:
    """The one question over the listed columns, built by code from names only: it holds no
    estimate, p value or relation with an outcome. It is sealed: it states neither the
    dictionary's reading of a column nor the code default, so each answer is the researcher's
    own; the only hint is a proposed tier shown with its passage. ``refusal`` says why the last
    answer was refused. The decision kind fixes that it is a domain question."""
    kind = DECISION_KINDS["timing_label"]
    assert kind.domain, "only a domain decision is put to the researcher"
    rows = variables_of(ws)
    orders = {item.column for item in open_orders(ws)}
    plain = [item for item in listed if item.column not in orders]
    columns = []
    for item in listed:
        if item.column in orders:
            columns.append(_order_row(ws, item))
            continue
        meaning = (rows.get(item.column) or {}).get("meaning")
        columns.append(
            f"- {item.column}{f' ({meaning})' if meaning else ''}: a candidate for adjustment in "
            f"{', '.join(item.hypotheses)}.{_evidence(ws, item.column)}"
        )
    refused = f"Your last answer was refused: {refusal}.\n" if refusal else ""
    headline = f"Could {_exposures(ws, plain)} have changed each of these columns?"
    intro = "The columns, ranked by their relation with the exposure:\n"
    if len(plain) != len(listed):
        first = "Did each exposure come before its outcome?"
        headline = f"{first} {headline}" if plain else first
        intro = (
            "Each exposure and outcome whose order is open comes first, then the columns, ranked "
            "by their relation with the exposure:\n"
        )
    return "\n".join(
        [
            frame(
                headline,
                f"{refused}{intro}" + "\n".join(columns),
                "Answer from what you know of how and when each column was recorded: send each "
                f"column with one word, {BEFORE} (measured before the exposure), {CHANGED} (the "
                f"exposure could have changed it) or {UNKNOWN}. A column you leave out reads "
                f"{UNKNOWN}.",
                "If you do not know: that is a fair answer; for each column you do not know, "
                f"code adds a comparison named {TIMING_FORK} and the column that moves only that "
                "column, and the plan says its timing is not confirmed. A column measured before "
                "the exposure is adjusted for; one that the exposure could have changed is not. "
                "Type your own words to give a reason; it is recorded and treated as not knowing "
                "any of them.",
                WHY,
            ),
            f"Idea: {IDEA}",
            f"Risk: {RISK}",
            f"Expert view: {kind.expert_view}",
        ]
    )


#: The same two choices whatever the columns: the agent's mark, the code default, shows in
#: neither.
OPTIONS = [
    AskOption(
        id=ANSWER,
        label=f"I answer column by column: each column with {BEFORE}, {CHANGED} or {UNKNOWN}",
    ),
    AskOption(id=DECLINE, label="I don't know any of them"),
]


def _read(params: dict[str, Any], names: list[str]) -> tuple[dict[str, str], str]:
    """The word of every listed column in ``params`` and, when code cannot read them, the plain
    reason. A listed column left out reads ``unknown``."""
    strange = [c for c in params if c not in names]
    if strange:
        return {}, (
            f"{', '.join(map(str, strange))} is not a listed column; answer only {', '.join(names)}"
        )
    words = {c: w.strip().lower() if isinstance(w, str) else w for c, w in params.items()}
    if bad := [c for c, w in words.items() if w not in WORDS]:
        return {}, f"the answer for {', '.join(bad)} is not one of {BEFORE}, {CHANGED} or {UNKNOWN}"
    return {c: words.get(c, UNKNOWN) for c in names}, ""


def _ask(
    ctx: RunContext, ws: Workspace, listed: list[Ranked]
) -> tuple[str, dict[str, str], str, str]:
    """Who answered, the word of every listed column, what the researcher typed, and the reason
    of a refusal that still stands. An answer that code cannot read is refused once with its
    reason and the question put again; then every column reads ``unknown``."""
    names = [item.column for item in listed]
    refusal = ""
    for _ in range(REASKS + 1):
        # The lock waits for this question, so the limit on an agent's own questions never applies.
        # sealed: the recommendation (I don't know any, as in an auto run) stays hidden; each
        # label is compared afterwards with the agent's mark, the code default for the column
        answer = ctx.ask(
            question_words(ws, listed, refusal),
            OPTIONS,
            DECLINE,
            WHY,
            counted=False,
            sealed=True,
        )
        if answer.by != "researcher":
            return answer.by, {}, "", ""
        if answer.option_id != ANSWER:
            return "researcher", dict.fromkeys(names, UNKNOWN), answer.text.strip(), ""
        words, refusal = _read(answer.params, names)
        if not refusal:
            return "researcher", words, "", ""
    return "researcher", dict.fromkeys(names, UNKNOWN), "", refusal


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


def _in_set(ws: Workspace, hid: str, name: str) -> bool:
    """Whether the plan of ``hid`` adjusts for ``name`` before the answer: on a snapshot with a
    timeline, the program as it stands; without one, the dictionary's label."""
    if timeline_of(ws) is not None:
        return name in planned_set(ws, hid)
    return default_in(ws, name)


def _where(ws: Workspace, name: str, hids: list[str]) -> str:
    """Where the planned sets of ``hids`` hold ``name``, in words."""
    inside = [hid for hid in hids if _in_set(ws, hid, name)]
    if len(inside) == len(hids):
        return "in the planned set"
    if not inside:
        return "out of the planned set"
    outside = [hid for hid in hids if hid not in inside]
    return f"in the planned set of {', '.join(inside)} and out of that of {', '.join(outside)}"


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
        impact, untested = impact_of(ws, hid), untested_columns(ws, hid)
        unscreened = unscreened_columns(ws, hid)
        names = [
            n
            for n in candidates_of(ws, hid)
            if n not in impact and n not in untested and n not in unscreened
        ]
        kept = "Kept as the dictionary labels them"
        if timeline_of(ws) is not None:
            kept = "Left out of the planned set, because the timeline does not place them"
        if untested:
            lines.append(
                _line(
                    "untested",
                    _listed(list(untested)),
                    [hid],
                    f"{kept}: {_listed(list(untested))}.",
                    "The screen of these columns could not run "
                    f"({'; '.join(dict.fromkeys(untested.values()))}), so whether they relate to "
                    "the exposure is not known, and the claim stays an association.",
                )
            )
        if unscreened:
            why = "; ".join(f"{name}: {reason}" for name, reason in unscreened.items())
            lines.append(
                _line(
                    "not_tested",
                    _listed(list(unscreened)),
                    [hid],
                    f"{kept}: {_listed(list(unscreened))}.",
                    f"These columns could not be tested ({why}), so whether they relate to the "
                    "exposure is not known.",
                )
            )
        if names:
            lines.append(
                _line(
                    "under_bar",
                    _listed(names),
                    [hid],
                    f"{kept}: {_listed(names)}.",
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
    # a family changed after the answer would leave a related column that was never asked
    if problems := unplaced_problems(ws):
        return refuse("; ".join(problems))
    orders = open_orders(ws)
    if not adjusting_ids(ws) and not orders:
        put(
            ws,
            KEY,
            {"status": NOT_CONFIRMED, "reason": "no hypothesis adjusts for covariates"},
            Actor.code,
        )
        return {"ok": True, "status": NOT_CONFIRMED}
    order_names = {item.column for item in orders}
    ranked = ranked_columns(ws)
    budget = limits_of(ws).max_questions
    lines = [*_under_bar_lines(ws), *_after_lines(ws)]
    answers: dict[str, dict[str, str]] = {}
    placed: list[list[str]] = []
    given: dict[str, dict[str, str]] = {}
    removed: dict[str, list[str]] = {}
    added: dict[str, list[str]] = {}
    mismatches: dict[str, list[dict[str, Any]]] = {}
    by_researcher = False

    def keep(item: Ranked, kind: str, why: str) -> None:
        where = _where(ws, item.column, item.hypotheses)
        lines.append(
            _line(
                kind,
                item.column,
                item.hypotheses,
                f"Kept {item.column} {where} and added the comparison "
                f"{TIMING_FORK}{item.column}; its timing is not confirmed.",
                why,
            )
        )

    # An order and a column that a verdict can flip on are always listed; the budget bounds the
    # other columns.
    owed = {name for hid in adjusting_ids(ws) for name in unconfirmed_columns(ws, hid)}
    owed |= order_names
    listed: list[Ranked] = []
    others = 0
    for item in ranked:
        if item.column not in owed:
            if others >= budget:
                continue
            others += 1
        listed.append(item)
    asked = [item.column for item in listed]
    by, words, text, refusal = _ask(ctx, ws, listed) if listed else ("agent", {}, "", "")
    unread = f"the answer could not be read ({refusal})" if refusal else ""
    not_known = text or unread or "the researcher did not know"
    for item in orders:
        if by != "researcher":
            answers[item.column] = {"by": by, "choice": "no_researcher"}
            why = "No researcher answered the question."
        else:
            by_researcher = True
            word = words[item.column]
            answers[item.column] = {"by": by, "choice": word}
            if word == BEFORE:
                placed.append(list(_order_pair(ws, item)))
                continue
            why = (
                "The researcher said the outcome could have changed the exposure."
                if word == CHANGED
                else f"The researcher did not say: {not_known}"
            )
        lines.append(
            _line(
                "order",
                item.column,
                item.hypotheses,
                f"Held the claim at an association at most: the order {item.column} is not "
                "confirmed.",
                why,
            )
        )
    for item in ranked:
        if item.column in order_names:
            continue
        if item.column not in asked:
            keep(
                item,
                "over_limit",
                f"The question lists at most {budget} columns besides those a verdict can flip "
                "on, and this one ranked lower.",
            )
            continue
        if by != "researcher":
            answers[item.column] = {"by": by, "choice": "no_researcher"}
            keep(item, "no_answer", "No researcher answered the question.")
            continue
        by_researcher = True
        word = words[item.column]
        if word == BEFORE:
            placed += [
                [item.column, exposure]
                for hid in item.hypotheses
                for exposure in (hypothesis_of(ws, hid) or {}).get("exposure") or []
            ]
        if word == UNKNOWN:
            answers[item.column] = {"by": by, "choice": "unknown", "text": text}
            keep(item, "unknown", f"The researcher did not say: {not_known}")
            continue
        timed = timeline_of(ws) is not None
        inside = {hid: _in_set(ws, hid, item.column) for hid in item.hypotheses}
        agreed = all(held == (word == BEFORE) for held in inside.values())
        answers[item.column] = {"by": by, "choice": "agree" if agreed else ALTERNATIVE}
        if not agreed and not timed:  # a timeline leaves no mark of the agent to compare with
            for hid in item.hypotheses:
                mismatches.setdefault(hid, []).append(_mismatch(ws, item.column))
        for hid in item.hypotheses:
            given.setdefault(hid, {})[item.column] = word
            if inside[hid] == (word == BEFORE):
                pass
            elif inside[hid]:
                _drop(ws, hid, [item.column])
                removed.setdefault(hid, []).append(item.column)
            elif _causal_with_diagram(ws, hid):
                pass  # the diagram decides the set of a causal claim; code adds no node to it
            elif item.column not in planned_set(ws, hid):
                _take_in(ws, hid, item.column)
                added.setdefault(hid, []).append(item.column)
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
            "placed": placed,
            "words": given,
            "removed": removed,
            "added": added,
            "decided_by_code": lines,
        },
        Actor.user if by_researcher else Actor.code,
    )
    # A diagram written before the answer still says the order is not shown.
    for hid in dict.fromkeys(h for item in orders for h in item.hypotheses):
        dag, hypothesis = mapping(ws, "dags").get(hid), hypothesis_of(ws, hid)
        if dag is not None and hypothesis is not None:
            exposure, outcome = _variables_of_claim(ws, hid, hypothesis)
            dag = {**dag, "limitations": limitations(ws, hid, dag, exposure, outcome)}
            put(ws, "dags", {**mapping(ws, "dags"), hid: dag})
    return {"ok": True, "status": RESEARCHER if by_researcher else NOT_CONFIRMED}


def timing_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_timing",
                "Ask the researcher, in one question over the columns, whether the exposure "
                "could have changed each of the few columns whose timing matters, and record "
                "the reply. You pass no text: your own reading is never the reply. Call it once, "
                "after set_program for every hypothesis and before run_diagnosis and lock_plan. "
                "An answer that the exposure could have changed a column takes it out of the "
                "planned set, and an answer that it did not adds a column that was left out; a "
                "not-knowing, an auto answer and a column over the question's limit leave the "
                "timing unconfirmed, and code adds a comparison fork for it and lists the "
                "decision in the plan. On a snapshot with a timeline it also asks the order of "
                "each exposure and outcome the timeline leaves open; an order nobody confirms "
                "holds the claim at an association. A recorded answer binds your diagram: when it "
                "draws, as a cause of the exposure, a column the exposure could have changed, or "
                "the exposure as a cause of a column placed before it, call set_dag again before "
                "lock_plan.",
                TimingArgs,
                _record,
                mutates=True,
            ),
            CONFIRM_TIMING.name,
        )
    ]
