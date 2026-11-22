"""ask_margin: ask the researcher the smallest effect that matters."""

from __future__ import annotations

import math
import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import carried_from, carried_ref
from logos_contract.handoff_decisions import MARGIN
from logos_engine import AskOption, Tool
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.decisions import researcher_answer
from logos_engine.harness import (
    Ask,
    HarnessTool,
    QuestionRefused,
    current_workspace,
    frame,
    keep_answer,
    same_question,
)
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel

from logos_experiment_design import ledger, releases
from logos_experiment_design.earlier import earlier_margins, where_of
from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.decision import (
    MARGIN_MATTERS,
    NUMBER,
    _release_spread,
    _sealed_margin_lines,
    _spread_columns,
    _typed_margin,
)
from logos_experiment_design.tools.workbench_rules import MARGIN_RULES, call_of
from logos_experiment_design.workbench import build, outlook, state
from logos_experiment_design.workspace import hypotheses_of, hypothesis_of, mapping

ASK_MARGIN = ActionType(name="experiment_design.ask_margin", group=ActionGroup.read_compute)
MEASURE_POWER = ActionType(name="experiment_design.measure_power", group=ActionGroup.read_compute)
NOT_KNOWN = "unknown"
DIRECTION_ONLY = "direction_only"
SUGGESTED = (
    "Type one number, in the units the question names, if you can say why a change of that size "
    "would matter to a reader. If you cannot, say that you do not know yet. Do not pick a number "
    "to get a result."
)
OTHERWISE = (
    "With no value the result says only the direction of the difference, never whether it is "
    "large enough to matter, and the plan says so. A larger value makes it easier to conclude "
    "that no effect matters and harder to conclude that one does; a smaller value does the "
    "reverse."
)


POINTS = "percentage points"


def event_share(ctx: RunContext | None, ws: Any, hid: str) -> tuple[str, float] | None:
    """The label that counts as the event of ``hid`` and its share among the rows a design may
    read before the lock; None when the design has no event or its labels cannot be released.
    Without ``ctx`` nothing is released: only labels released before count."""
    program = mapping(ws, "programs").get(hid) or {}
    event = program.get("event_level")
    if event is None or len(program.get("outcome") or []) != 1:
        return None
    outcome = program["outcome"][0]
    wanted = releases.levels_args(ws, outcome)
    missing = (
        releases.release_missing(ctx, ws, [wanted])
        if ctx is not None
        else (None if releases.find_release(ws, wanted) is not None else "not released")
    )
    if missing:
        return None
    levels = (releases.shown_levels(ws, outcome) or {}).get("levels") or []
    counts = {str(x["label"]): int(x["count"]) for x in levels}
    total = sum(counts.values())
    if total <= 0 or not 0 < counts.get(str(event), 0) < total:
        return None
    return str(event), counts[str(event)] / total


def points_to_log_odds(share: float, points: float) -> float | None:
    """The log odds ratio that moves an event share by ``points`` percentage points: upward when
    the share has that much room, else downward; None when it has room neither way."""
    step = points / 100.0

    def logit(p: float) -> float:
        return math.log(p / (1.0 - p))

    if step <= 0:
        return None
    if share + step < 1.0:
        return logit(share + step) - logit(share)
    if share - step > 0.0:
        return logit(share) - logit(share - step)
    return None


def _points_lines(ws: Any, hid: str, event: str, share: float) -> list[str]:
    """The margin question of an event in words a novice can answer: a change of its share."""
    program = mapping(ws, "programs")[hid]
    outcome, exposure = program["outcome"][0], program["exposure"][0]
    contrast = ((mapping(ws, "estimands").get(hid) or {}).get("exposure") or {}).get("contrast")
    between = (
        f"between {contrast[1]} and {contrast[0]} on {exposure}"
        if isinstance(contrast, list) and len(contrast) == 2
        else f"for each extra unit of {exposure}"
    )
    return [
        f"For {hid}: what is the smallest change in the share of rows with {outcome} = {event}, "
        f"in {POINTS}, worth acting on {between}?",
        f"For scale: {100 * share:.3g}% of the rows read so far have {outcome} = {event}.",
    ]


class MarginArgs(BaseModel):
    hypothesis_id: str


def pair_of(ws: Any, hid: str) -> str | None:
    """The ``exposure|outcome`` columns of the program of ``hid``: what a margin is about across
    runs, since a hypothesis id follows the order of a run's hypotheses."""
    program = mapping(ws, "programs").get(hid) or {}
    exposure, outcome = program.get("exposure") or [], program.get("outcome") or []
    if not exposure or not outcome:
        return None
    return f"{'+'.join(map(str, exposure))}|{'+'.join(map(str, outcome))}"


def _question_lines(
    ctx: RunContext, ws: Any, hid: str, event: tuple[str, float] | None
) -> list[str]:
    """The margin question of ``hid``: its decision line first, in the units the test reads."""
    if event is not None:
        lines = _points_lines(ws, hid, *event)
        # "each extra unit" of a numeric exposure means little without its spread
        if not _release_spread(ctx, ws, hid):
            for name in _spread_columns(ws, hid):
                if spread := releases.released_sd(ws, name):
                    lines.append(f"For scale: {name} has a standard deviation of {spread:.3g}.")
        return lines
    return _sealed_margin_lines(ctx, ws, hid)


def _unnamed(question: str) -> str:
    """The question without the hypothesis id it starts with (``For H1: ...``): an id follows the
    order of a run's hypotheses, the rest of the question names the columns and the units."""
    return re.sub(r"^For [^:\s]+: ", "", question)


def _asked_about(question: str) -> str:
    """What a margin question asks, for telling whether an earlier answer replied to it: without
    the hypothesis id and without the words for the unit of the exposure. Those words are a
    model's reading of the dictionary and change from run to run; the answers are matched on one
    file, where a unit of the column is the same step of the same stored numbers."""
    return re.sub(r" \(one unit is [^)]*\)", "", _unnamed(question))


def as_test_reads(
    ws: Any, hid: str, typed: float, event: tuple[str, float] | None
) -> dict[str, Any] | None:
    """The margin the researcher typed for ``hid``, in the units of its question, as the test
    reads it: ``{"sesoi", "stated"}``, ``stated`` being what they typed when code converted it.
    None when the value states no margin (zero, negative, or a share with no room)."""
    if typed <= 0:
        return None
    stated = None
    value: float | None = typed
    if event is not None:
        # the researcher answered in percentage points; the test reads a log odds ratio
        stated = {"value": typed, "unit": POINTS, "event": event[0], "share": event[1]}
        # a margin "for each extra unit" of a numeric exposure, across one standard deviation
        for name in _spread_columns(ws, hid):
            if spread := releases.released_sd(ws, name):
                stated["per_sd"] = {"column": name, "sd": spread, "value": typed * spread}
        converted = points_to_log_odds(event[1], typed)
        value = None if converted is None else float(f"{converted:.4g}")
    if value is None or value <= 0:
        return None
    return {"sesoi": value, "stated": stated}


def read(ws: Any, hid: str, ctx: RunContext | None = None) -> dict[str, Any] | None:
    """What the ledger holds as the researcher's margin of ``hid``, as the test reads it
    (``as_test_reads``), with ``carried``, where they gave it when it is an answer of an earlier
    run used again. None when they gave no positive number. Nothing is stored: every reader
    derives it from the record. With ``ctx`` the labels and the spread it needs are released."""
    found = ledger.researcher_margin(ws, hid)
    if found is None:
        return None
    event = event_share(ctx, ws, hid)
    if ctx is not None and event is not None:
        _release_spread(ctx, ws, hid)
    read_as = as_test_reads(ws, hid, float(found.value), event)
    if read_as is None:
        return None
    return {**read_as, "carried": where_of(ws, found) if carried_from(found) else None}


def _write(ws: Any, hid: str, value: float | None, quote: str) -> bool:
    """The researcher's answer to the margin question of ``hid`` as the one record of it: the
    number they typed in the units of the question, or no value when they said they do not know.
    The question is the evidence and their words are the reason."""
    written = ledger.write(
        ws,
        kind=MARGIN,
        subject=hid,
        value=value,
        by="researcher",
        reason=quote if value is not None else "not known",
        evidence_refs=[f"said:{MARGIN}:{hid}"],
    )
    return written is not None


def _rebuild(ctx: RunContext, ws: Any, hid: str) -> None:
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)


def carry_margins(ctx: RunContext, ws: Any) -> list[str]:
    """Take the researcher's earlier margin as their answer for each hypothesis that has none,
    when it answered the same question about the same pair of columns on this file; ask nothing.
    Returns the hypotheses that got one."""
    earlier = earlier_margins(ctx)
    done = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        if hid not in mapping(ws, "programs") or (
            researcher_answer(ledger.records(ws), MARGIN, hid) is not None
        ):
            continue
        found = earlier.get(pair_of(ws, hid) or "")
        if found is None or not NUMBER.fullmatch(found.word.strip()):
            continue
        event = event_share(ctx, ws, hid)
        question = _asked_about(_question_lines(ctx, ws, hid, event)[0])
        if not same_question(_asked_about(found.question or ""), question):
            continue
        written = ledger.write(
            ws,
            kind=MARGIN,
            subject=hid,
            value=float(found.word),
            by="researcher",
            reason=found.word,
            evidence_refs=[carried_ref(found.run_id, found.record_id)],
        )
        if written is not None and as_test_reads(ws, hid, float(found.word), event) is not None:
            _rebuild(ctx, ws, hid)
            done.append(hid)
    return done


def _ask(ctx: RunContext, args: MarginArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(MARGIN_RULES, call_of(ws, args)):
        return observation(found)
    hid = args.hypothesis_id
    held = researcher_answer(ledger.records(ws), MARGIN, hid)
    # the researcher's answer stands wherever it was given; it is asked again only when they
    # objected to its record at the lock question
    if held is not None and not ledger.objected(ws, MARGIN, hid):
        return accepted(
            hypothesis_id=hid,
            stated=held.value is not None,
            note="the researcher answered this already; it is not asked again",
            **{"from": held.evidence_refs},
        )
    event = event_share(ctx, ws, hid)
    decision, *data = _question_lines(ctx, ws, hid, event)
    ask = Ask(
        header="Margin",
        text=frame(decision, " ".join(data), SUGGESTED, OTHERWISE, MARGIN_MATTERS),
        options=(
            AskOption(
                id=NOT_KNOWN,
                label="I do not know yet",
                description="The plan says no smallest effect that matters was set.",
            ),
            AskOption(
                id=DIRECTION_ONLY,
                label="Only the direction matters for my question",
                description="The plan says the question is about the direction, not the size.",
            ),
        ),
        recommended=NOT_KNOWN,
        why="Only you can say what size of difference would matter to a reader.",
        sealed=True,
    )
    try:
        answer = ask_researcher(ctx, f"margin:{hid}", lambda _: ask, ("decision_rules",))
    except QuestionRefused as exc:
        return refuse(f"{hid}: {exc}")
    typed = _typed_margin(ctx, ws, hid, answer)
    applied = typed is not None and as_test_reads(ws, hid, typed, event) is not None
    if applied:
        assert typed is not None
        _write(ws, hid, typed, answer.text.strip())
        ledger.settle_objection(ws, MARGIN, hid)
        _rebuild(ctx, ws, hid)
    elif held is not None:
        ledger.settle_objection(ws, MARGIN, hid)
        return accepted(
            hypothesis_id=hid,
            stated=held.value is not None,
            note="the researcher typed no new value, so their earlier answer stays; a typed "
            "value replaces it",
            **{"from": held.evidence_refs},
        )
    else:
        said = answer.text.strip() if answer.option_id == OTHER_OPTION.id else ""
        if said and not NUMBER.fullmatch(said):
            # words that gave no one margin: the researcher did state something, so the
            # question is not closed as "no value stated"
            return accepted(
                hypothesis_id=hid,
                stated=False,
                note="the researcher typed words that gave no one margin and none was recorded; "
                "the question stays open, so call ask_margin again",
            )
        if answer.by == "researcher":
            _write(ws, hid, None, "")
        return accepted(
            hypothesis_id=hid,
            stated=False,
            note="the researcher stated no value; the plan keeps the gap and the result will "
            "say a direction only",
        )
    if (pair := pair_of(ws, hid)) is not None:
        keep_answer(ctx, MARGIN, pair, f"{typed:g}", decision)
    return accepted(
        hypothesis_id=hid,
        stated=True,
        decision_rule=mapping(ws, "decision_rules").get(hid),
        gaps=[g["text"] for g in state.gaps_of(ws) if g["field"] == hid],
    )


class MeasureArgs(BaseModel):
    pass


def _measure(ctx: RunContext, args: MeasureArgs) -> dict[str, Any]:
    """Measure the power of every design with a stated smallest effect that is not measured yet,
    and answer each measured power with the label it allows and each power that could not be
    measured with the reason."""
    ws = current_workspace()
    due = build.unmeasured(ws)
    build.measure_powers(ctx, ws, due)
    rules = mapping(ws, "decision_rules")
    power = {
        hid: {
            "value": entry["power"]["value"],
            "mcse": entry["power"]["mcse"],
            "label": rules[hid]["label"],
            "label_reason": rules[hid]["label_reason"],
        }
        for hid, entry in mapping(ws, "diagnosis").items()
        if not entry.get(build.LIGHT) and hid in rules
    }
    failed = {g["field"]: g["text"] for g in state.gaps_of(ws) if g["kind"] == "power_not_measured"}
    low = [line for hid in power if (line := outlook.power_line(ws, hid))]
    return accepted(
        measured=[hid for hid in due if hid in power],
        power=power,
        not_measured=failed,
        **(
            {
                "low_power": low,
                "note": "before lock_plan, act on a low power or say why not: change the form of "
                "the exposure or the rows if the question allows it, or tell the researcher the "
                "test is unlikely to settle the question at this margin",
            }
            if low
            else {}
        ),
    )


def margin_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "measure_power",
                (
                    "Measure, on simulated tables, what each design with a stated smallest "
                    "effect can detect at that effect: its power, false-positive rate, coverage "
                    "and bias. Code measures the design as it stands now and only once; a design "
                    "that changes after it is measured again. It takes up to several minutes for "
                    "each design. lock_plan does not wait for it; call it when the designs are "
                    "final. The answer gives each power with the "
                    "label it allows: tell the researcher what a low one means before the lock."
                ),
                MeasureArgs,
                _measure,
                memo=False,
                mutates=True,
            ),
            MEASURE_POWER.name,
        ),
        HarnessTool(
            Tool(
                "ask_margin",
                describe(
                    "Ask the researcher, before the lock, the smallest "
                    "effect of one hypothesis that would matter, in the units of its effect "
                    "measure. You pass no value: the researcher types one number or says they do "
                    "not know yet. With a value code writes the decision rule and builds the "
                    "design again; with none the plan keeps the gap. Each hypothesis is asked "
                    "once.",
                    MARGIN_RULES,
                ),
                MarginArgs,
                _ask,
                memo=False,
                mutates=True,
            ),
            ASK_MARGIN.name,
        ),
    ]
