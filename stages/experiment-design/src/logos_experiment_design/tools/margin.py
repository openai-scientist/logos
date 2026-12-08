"""set_margin: the agent proposes the smallest effect that matters of each hypothesis, with its
reason, as its own record; the researcher changes any at the lock. ask_margin stays for a
researcher who wants to type one before it."""

from __future__ import annotations

import math
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import carried_from
from logos_contract.handoff_decisions import MARGIN
from logos_engine import AskOption, Tool
from logos_engine.answering import under_answer
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.decisions import researcher_answer
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    current_workspace,
    frame,
)
from logos_engine.harness.questions import OPTIONS_MAX
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_experiment_design import ledger, releases, sesoi_points
from logos_experiment_design.earlier import where_of
from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.decision import (
    LOG_ODDS,
    MARGIN_MATTERS,
    NUMBER,
    _metric,
    _release_spread,
    _sealed_margin_lines,
    _spread_columns,
    _typed_margin,
)
from logos_experiment_design.tools.workbench_rules import MARGIN_RULES, call_of
from logos_experiment_design.workbench import build, outlook, state
from logos_experiment_design.workspace import hypothesis_of, mapping

ASK_MARGIN = ActionType(name="experiment_design.ask_margin", group=ActionGroup.read_compute)
#: Not a drafting action of the permission table: a proposal asks nothing of the researcher in
#: any preset, and the lock question is where they read and change it.
SET_MARGIN = ActionType(name="experiment_design.set_margin", group=ActionGroup.read_compute)
MEASURE_POWER = ActionType(name="experiment_design.measure_power", group=ActionGroup.read_compute)
NOT_KNOWN = "unknown"
DIRECTION_ONLY = "direction_only"
LITERATURE = "literature"
CONVENTION = "convention"
SUGGESTED = (
    "Pick one of the values below if its size would matter to a reader, or type your own number "
    "in the units the question names. If you cannot say, choose that you do not know yet. Do not "
    "pick a number to get a result."
)
OTHERWISE = (
    "With no value the result is still read at each size listed: the plan keeps them with the "
    "power at each, the label stays exploratory, and the result says only the direction, never "
    "that one size matters. A larger value makes it easier to conclude "
    "that no effect matters and harder to conclude that one does; a smaller value does the "
    "reverse."
)


POINTS = "percentage points"
#: The other unit an agent may state its own margin in when the question reads the share of an
#: event: the scale the plan's ``sesoi_range`` lists, which code turns into points.
LOG_ODDS_UNIT = "log odds ratio"


def event_share(ctx: RunContext | None, ws: Any, hid: str) -> tuple[str, float] | None:
    """The label that counts as the event of ``hid`` and its share among the rows a design may
    read before the lock; None when the design has no event or its labels cannot be released.
    Without ``ctx`` nothing is released: only labels released before count."""
    program = mapping(ws, "programs").get(hid) or {}
    event = program.get("event_level")
    if event is None or len(program.get("outcome") or []) != 1:
        return None
    outcome, named = event_source(program)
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
    labels = named if named is not None else [str(event)]
    if compared := _against(program):
        # the event is read against some labels only: its share is among the rows compared
        counts = {k: v for k, v in counts.items() if k in {*labels, *compared}}
    total = sum(counts.values())
    hit = sum(counts.get(label, 0) for label in labels)
    if total <= 0 or not 0 < hit < total:
        return None
    return " or ".join(labels), hit / total


def _against(program: dict[str, Any]) -> list[str]:
    """The labels the event of ``program`` is read against when a binarize transform names them;
    empty when it is read against all the others."""
    outcome = program["outcome"][0]
    for t in program.get("transforms") or []:
        if t.get("kind") == "binarize" and t.get("into") == outcome:
            return [str(label) for label in t.get("against") or []]
    return []


def event_source(program: dict[str, Any]) -> tuple[str, list[str] | None]:
    """The column of the data that holds the event of ``program`` and, when a binarize transform
    makes the program's outcome from it, the labels of that column that count as the event (the
    outcome is then a column no dictionary holds, and its event level is "1"); None otherwise."""
    outcome = program["outcome"][0]
    for t in program.get("transforms") or []:
        if t.get("kind") == "binarize" and t.get("into") == outcome and t.get("variables"):
            return str(t["variables"][0]), [str(label) for label in t.get("levels") or []]
    return outcome, None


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


def _points_of_log_odds(share: float, log_odds: float) -> float | None:
    """The change of an event share, in percentage points, that a log odds ratio makes."""
    shifted = 1.0 / (1.0 + math.exp(-(math.log(share / (1.0 - share)) + log_odds)))
    points = 100.0 * (shifted - share)
    return float(f"{points:.2g}") if points > 0 else None


def choices(
    ctx: RunContext | None, ws: Any, hid: str, event: tuple[str, float] | None = None
) -> dict[str, tuple[float, str]]:
    """The values code can compute for the margin of ``hid`` (``sesoi_points.sesoi_range``), as an
    option id and the value in the units of the margin question with the words that say where it
    comes from: shares of the spread of the outcome, the smallest effect the cited cards report
    and the conventional small effect. A value that cannot be computed, or that the test could not
    read, is not offered. Only the researcher picks one."""
    found: dict[str, tuple[float, str]] = {}
    for point in sesoi_points.sesoi_range(ws, hid):
        value: float | None = point["value"]
        if event is not None:
            # a share of the spread of the outcome has no meaning for the share of an event
            if point["kind"] == sesoi_points.SD_SHARE_KIND or _metric(ws, hid) != LOG_ODDS:
                continue
            value = _points_of_log_odds(event[1], point["value"])
            if value is None:
                continue
        if value is not None and as_test_reads(ws, hid, float(value), event) is not None:
            found[point["id"]] = (float(value), point["source"])
    if LITERATURE in found and CONVENTION in found and found[LITERATURE][0] == found[CONVENTION][0]:
        del found[CONVENTION]
    return found


def pick_options(offered: dict[str, tuple[float, str]]) -> dict[str, tuple[float, str]]:
    """The sizes of ``offered`` that stand as options of the question: the question holds the
    options of ``OPTIONS_MAX`` less the two that say the researcher does not know or that only the
    direction matters. A size a source states (the cited cards, then the field's convention) goes
    first; with none, the share of the spread nearest the middle of the range. The rest stay in
    the question text, in the plan's range and in its power curve."""
    room = OPTIONS_MAX - 2
    rest = sorted(
        (i for i in offered if i not in (LITERATURE, CONVENTION)), key=lambda i: offered[i][0]
    )
    middle = rest[len(rest) // 2 :] + rest[: len(rest) // 2][::-1]
    order = [i for i in (LITERATURE, CONVENTION) if i in offered] + middle
    kept = set(order[:room])
    return {i: v for i, v in offered.items() if i in kept}


def _range_line(offered: dict[str, tuple[float, str]], powers: dict[str, str], unit: str) -> str:
    """Every size code computed, with its source and power, for the text of the question."""
    if len(offered) < 2:
        return ""
    parts = [
        f"{value:g}{unit} ({words}{powers.get(i, '')})" for i, (value, words) in offered.items()
    ]
    return "Sizes code computed, for you to read against: " + "; ".join(parts) + "."


def _points_lines(ws: Any, hid: str, event: str, share: float) -> list[str]:
    """The margin question of an event in words a novice can answer: a change of its share."""
    program = mapping(ws, "programs")[hid]
    outcome, exposure = event_source(program)[0], program["exposure"][0]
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
    explanation: str = Field(
        "",
        description="Two or three plain sentences for the researcher, written before the sizes "
        "are shown: what the smallest effect that matters is, why only they can say, and how to "
        "pick among the sizes (what a reader could do with a difference of that size). Type no "
        "number; code lists the sizes with their sources and their power.",
    )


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
    """What the ledger holds as the margin of ``hid``, as the test reads it (``as_test_reads``),
    with ``by`` (the researcher, or the agent whose proposal stands until they answer),
    ``reason`` and ``carried``, where they gave it when it is an answer of an earlier run used
    again. None when no one gave a positive number. Nothing is stored: every reader derives it
    from the record. With ``ctx`` the labels and the spread it needs are released."""
    found = ledger.margin_in_force(ws, hid)
    if found is None:
        return None
    event = event_share(ctx, ws, hid)
    if ctx is not None and event is not None:
        _release_spread(ctx, ws, hid)
    read_as = as_test_reads(ws, hid, float(found.value), event)
    if read_as is None:
        return None
    return {
        **read_as,
        "by": found.by,
        "reason": found.reason,
        "carried": where_of(ws, found) if carried_from(found) else None,
    }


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
        evidence_refs=[f"said:{MARGIN}:{hid}", *ledger.pair_ref(hypothesis_of(ws, hid))],
    )
    return written is not None


def _rebuild(ctx: RunContext, ws: Any, hid: str) -> None:
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)


def sync(ctx: RunContext, ws: Any, hid: str) -> None:
    """Build the decision rule of ``hid`` again when it does not hold the margin the researcher's
    record gives: a margin typed anywhere is the one margin of the plan."""
    statement = read(ws, hid) or {}
    found = statement.get("sesoi")
    rule = mapping(ws, "decision_rules").get(hid) or {}
    # an answer of "unknown" changes no number but does change what the plan says was asked; the
    # researcher's answer of the agent's own number changes who set it
    stale = (
        found != rule.get("sesoi")
        or ledger.margin_state(ws, hid) != rule.get("sesoi_state")
        or (found is not None and statement.get("by") != rule.get("sesoi_set_by"))
    )
    if stale and hypothesis_of(ws, hid) is not None:
        _rebuild(ctx, ws, hid)


def _ask(ctx: RunContext, args: MarginArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(MARGIN_RULES, call_of(ws, args)):
        return observation(found)
    hid = args.hypothesis_id
    held = researcher_answer(ledger.records(ws), MARGIN, hid)
    # the researcher's answer stands wherever it was given; it is asked again only when they
    # objected to its record at the lock question
    if held is not None and not ledger.objected(ws, MARGIN, hid):
        sync(ctx, ws, hid)
        return accepted(
            hypothesis_id=hid,
            stated=held.value is not None,
            note="the researcher answered this already; it is not asked again",
            **{"from": held.evidence_refs},
        )
    event = event_share(ctx, ws, hid)
    decision, *data = _question_lines(ctx, ws, hid, event)
    offered = choices(ctx, ws, hid, event)
    powers = _powers(ws, hid, offered, event)
    reference = _reference_line(ws, hid, event)
    in_text = _range_line(offered, powers, f" {POINTS}" if event is not None else "")
    standing = pick_options(offered)
    ask = Ask(
        header="Margin",
        action=ASK_MARGIN.name,
        text=frame(
            decision,
            " ".join([*data, args.explanation.strip(), in_text, reference]).strip(),
            SUGGESTED,
            OTHERWISE,
            MARGIN_MATTERS,
        ),
        options=(
            *(
                AskOption(
                    id=option_id,
                    label=f"{value:g}" + (f" {POINTS}" if event is not None else ""),
                    description=f"{words}, computed by code{powers.get(option_id, '')}; you decide "
                    "whether it matters.",
                )
                for option_id, (value, words) in standing.items()
            ),
            AskOption(
                id=NOT_KNOWN,
                label="I do not know yet",
                description="The plan says no smallest effect that matters was set, keeps the "
                "sizes above with their power, and reads the result at each of them.",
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
        # the size that matters is a fact only the researcher knows: a light run asks it too
        answer = ask_researcher(ctx, f"margin:{hid}", lambda _: ask, ("decision_rules",))
    except QuestionRefused as exc:
        return refuse(f"{hid}: {exc}")
    pending = list(ws.get(state.PENDING_MARGINS) or [])
    if answer.by != "researcher":
        if hid not in pending:
            ws.put(state.PENDING_MARGINS, [*pending, hid], Actor.code)
        return accepted(
            hypothesis_id=hid,
            stated=held is not None and held.value is not None,
            awaiting_researcher=True,
            note="There is no new researcher answer. An unset threshold stays unknown.",
        )
    if hid in pending:
        ws.put(state.PENDING_MARGINS, [key for key in pending if key != hid], Actor.code)
    picked = standing.get(answer.option_id)
    typed = picked[0] if picked else _typed_margin(ctx, ws, hid, answer)
    applied = typed is not None and as_test_reads(ws, hid, typed, event) is not None
    if applied:
        assert typed is not None
        said = f"{answer.option_id}: {picked[1]}" if picked else answer.text.strip()
        with under_answer(answer.ref(f"margin:{hid}")):
            _write(ws, hid, typed, said)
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
            with under_answer(answer.ref(f"margin:{hid}")):
                _write(ws, hid, None, "")
            sync(ctx, ws, hid)
        return accepted(
            hypothesis_id=hid,
            stated=False,
            note="the researcher stated no value; the plan keeps the gap and the result will "
            "say a direction only",
        )
    return accepted(
        hypothesis_id=hid,
        stated=True,
        decision_rule=mapping(ws, "decision_rules").get(hid),
        gaps=[g["text"] for g in state.gaps_of(ws) if g["field"] == hid],
    )


def _powers(
    ws: Any, hid: str, offered: dict[str, tuple[float, str]], event: tuple[str, float] | None
) -> dict[str, str]:
    """For each offered size, the sentence that gives the power of the plan at it, or nothing when
    it cannot be computed (a share of an event, or a design that is not a slope)."""
    if event is not None:
        return {}
    points = [p for p in sesoi_points.sesoi_range(ws, hid) if p["id"] in offered]
    curve = sesoi_points.power_curve(ws, hid, points) or {}
    return {
        entry["id"]: f"; power {entry['power']:.2f} at {curve['n']} rows"
        for entry in curve.get("points", [])
        if "power" in entry
    }


def _reference_line(ws: Any, hid: str, event: tuple[str, float] | None) -> str:
    """A line that names the smallest slope the design detects: a reference, never an option."""
    if event is not None:
        return ""
    points = sesoi_points.sesoi_range(ws, hid)
    mde = (sesoi_points.power_curve(ws, hid, points) or {}).get("mde_reference")
    if not mde:
        return ""
    return (
        f"For reference only, not a choice: the design detects a size of {mde['value']:g} with "
        f"power {mde['power']:g}."
    )


OWN = "own"


class Proposal(BaseModel):
    hypothesis_id: str
    source: str = Field(
        description="The size to take: the id of one of the sizes the plan lists for the "
        f"hypothesis (read 'decision_rules' sesoi_range: sd_0.1, sd_0.2, sd_0.5, {LITERATURE}, "
        f"{CONVENTION}), or '{OWN}' with a value in the units of the question.",
    )
    value: float | None = Field(
        None, description=f"With '{OWN}': the size, in the unit given below. Else empty."
    )
    unit: Literal["percentage points", "log odds ratio"] | None = Field(
        None,
        description=f"With '{OWN}' on a hypothesis whose outcome is the share of an event (a "
        f"logistic test): the unit of value, '{POINTS}' of that share or '{LOG_ODDS_UNIT}', the "
        "scale 'decision_rules' sesoi_range lists; code converts a log odds ratio to points. A "
        "value from another hypothesis's range is per unit of that hypothesis's exposure. Empty "
        "for any other test, which reads the value in the units of its effect measure.",
    )
    reason: str = Field(
        min_length=20,
        description="Why a reader of this field would act on a difference of that size: the "
        "scale of the outcome, the convention of the field, the literature or the cost of acting "
        "on it, in one plain sentence. Never a reason drawn from an estimate on the exploration "
        "rows.",
    )


class SetMarginArgs(BaseModel):
    proposals: list[Proposal] = Field(
        min_length=1,
        description="One entry for each hypothesis whose smallest effect that matters you set, "
        "all in one call.",
    )


def _is_an_exploration_estimate(ws: Any, hid: str, size: float) -> bool:
    """Whether ``size`` is, to the digits shown, the size of an estimate the exploration rows gave
    for ``hid`` (the first answer or a design tried): a margin copied from the data."""
    seen = [(ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}]
    seen += list((ws.get(state.TRIED) or {}).get(hid) or [])
    return any(
        isinstance(e.get("estimate"), int | float)
        and math.isclose(abs(e["estimate"]), size, rel_tol=1e-3)
        for e in seen
    )


def _propose(ctx: RunContext, ws: Any, p: Proposal) -> dict[str, Any]:
    """The agent's own smallest effect that matters for one hypothesis, as one record of the
    agent's with its reason; the result of that entry only, so one that fails leaves the others."""
    hid = p.hypothesis_id
    if found := violations(MARGIN_RULES, call_of(ws, p)):
        return observation(found)
    held = researcher_answer(ledger.records(ws), MARGIN, hid)
    if held is not None and not ledger.objected(ws, MARGIN, hid):
        return {
            "hypothesis_id": hid,
            "kept": "the researcher's answer",
            "note": "the researcher gave this one; their answer outranks a proposal",
        }
    event = event_share(ctx, ws, hid)
    offered = choices(ctx, ws, hid, event)
    if p.source == OWN:
        typed, words = p.value, "the agent's own value"
        if event is None and p.unit is not None:
            return {
                "error": f"{hid}: this test reads the value in the units of its effect measure; "
                "leave unit empty"
            }
        if event is not None and p.unit is None:
            # a log odds ratio from sesoi_range read as points makes a margin far smaller than meant
            return {
                "error": f"{hid}: the question reads the share of {event[0]}; say whether the "
                f"value is in '{POINTS}' of that share or a '{LOG_ODDS_UNIT}'"
            }
        if event is not None and p.unit == LOG_ODDS_UNIT and typed is not None:
            typed = _points_of_log_odds(event[1], typed) if typed > 0 else None
    elif p.source in offered:
        typed, words = offered[p.source]
    else:
        listed = ", ".join(offered) or "none can be computed for this design"
        return {"error": f"{hid}: {p.source} is not a size code computed; the sizes are {listed}"}
    read_as = None if typed is None else as_test_reads(ws, hid, typed, event)
    if typed is None or read_as is None:
        return {"error": f"{hid}: the value is not a positive size the test can read"}
    if p.source == OWN and _is_an_exploration_estimate(ws, hid, read_as["sesoi"]):
        return {
            "error": f"{hid}: that size is an estimate computed on the exploration rows; a size "
            "that matters comes from the scale, the field or the literature, never from the data"
        }
    written = ledger.write(
        ws,
        kind=MARGIN,
        subject=hid,
        value=typed,
        by="agent",
        reason=f"{words}: {p.reason.strip()}",
        evidence_refs=[f"sesoi_range:{p.source}", *ledger.pair_ref(hypothesis_of(ws, hid))],
    )
    if written is None:
        return {"error": f"{hid}: a stronger record of the margin stands; nothing changed"}
    _rebuild(ctx, ws, hid)
    unit = f" {POINTS}" if event is not None else ""
    return {
        "hypothesis_id": hid,
        "set": f"{typed:g}{unit}",
        **({"test_reads": f"{read_as['sesoi']:g} {LOG_ODDS_UNIT}"} if event is not None else {}),
        "decided_by": "agent",
        "power": _powers(ws, hid, {p.source: (typed, words)}, event).get(p.source, "").lstrip("; "),
    }


def _set_margins(ctx: RunContext, args: SetMarginArgs) -> dict[str, Any]:
    ws = current_workspace()
    results = [_propose(ctx, ws, p) for p in args.proposals]
    if any("set" in r for r in results):
        # the lock question lists each proposal; the researcher changes one by writing its line
        ws.put("light_decided", True, Actor.code)
    return accepted(
        results=results,
        note="each size stands as the agent's proposal, set before any confirmation number and "
        "never read from an exploration estimate. The researcher sees all of them at the lock and "
        "changes any one there; a researcher who says they do not know leaves the plan reading "
        "the result at each size it lists.",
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
                "set_margin",
                describe(
                    "Set, before the lock, the smallest effect that matters of every hypothesis "
                    "you can ground, in one call with a separate result for each. Take one of "
                    "the sizes code computed (a share of the spread of the outcome, the "
                    "literature, the field's convention) or give your own with its reason; "
                    "code reports the power at each. The sizes are your proposal and are "
                    "recorded as yours: the researcher reads them at the lock and changes any "
                    "one there. Never pick a size from an estimate on the exploration rows. A "
                    "researcher who does not know leaves the plan reading the result at each "
                    "size it lists.",
                    MARGIN_RULES,
                ),
                SetMarginArgs,
                _set_margins,
                memo=False,
                mutates=True,
            ),
            SET_MARGIN.name,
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
