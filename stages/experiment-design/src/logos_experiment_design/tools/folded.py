"""What a light run puts on the lock question instead of asking it apart: the margin and the
forecast the agent decided. The lock question lists each, and the researcher changes one by
writing ``margin H1: 0.3`` or ``forecast H1: 0.7`` in the lock note. Code reads those lines with
fixed patterns, checks each value by the rule of the question it replaces, and records it as the
researcher's. A line that does not hold is refused with its reason, so the lock waits and none is
dropped unseen."""

from __future__ import annotations

import re

from logos_contract.handoff_decisions import CHOSEN_EXPLORATION_ONLY, MARGIN
from logos_engine import typed_words
from logos_engine.answering import under_answer
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.stage_review import AGENT_CHANGES

from logos_experiment_design import ledger, plan, timing
from logos_experiment_design.tools import margin, prior, student_forecast
from logos_experiment_design.workbench import build
from logos_experiment_design.workspace import (
    dated_before,
    floor_dated,
    hypotheses_of,
    mapping,
    prior_knowledge_of,
    put,
    timeline_of,
    variables_of,
    whole_hypothesis,
)

#: Set when a light run decided a question for the agent: only then does the lock list the parts.
DECIDED = "light_decided"
HEAD = (
    "Proposed by the agent and not yet your answers. To change one, write its line in the lock "
    "note, for example 'margin H1: 0.3':"
)
_CANDIDATE = re.compile(
    r"^\s*(margin|forecast|assignment|prior_look|floor|exploration)\b[^\n]*:",
    re.IGNORECASE | re.MULTILINE,
)
#: ``floor G3: G1 G2`` (typed in Vietnamese as ``cột sàn G3: G1 G2``): the columns, measured
#: before the outcome, where a 0 of the outcome is read as missing; ``none`` reads every 0 as real.
_FLOOR = re.compile(r"^\s*floor\s+(\w+)\s*:\s*(.*?)\s*$", re.IGNORECASE)
_NO_COLUMNS = ("none", "no", "nothing", "khong", "khong co")
_JOINERS = ("and", "or", "va", "hoac")
#: A short ``words: value`` line, the shape of a typed line, whether or not its key is one.
_SHAPED = re.compile(r"^\s*\w+(?:\s+\w+){0,2}\s*:\s*\S.{0,40}$")
_PRIOR_LOOK = re.compile(r"^\s*prior_look\s*:\s*(yes|no|unknown)\s*$", re.IGNORECASE)
#: The line the lock shows for what the researcher said of having looked at the outcome, by what
#: the plan holds: not stated, looked, or did not look.
_PRIOR_SHOWN = {"not_recorded": "chưa khai báo", "recorded": "có", "none_seen": "chưa"}
_ASSIGNMENT = re.compile(r"^\s*assignment(?:\s+(\w+))?\s*:\s*by_measured\s*$", re.IGNORECASE)
_KEYED = re.compile(r"^\s*(margin|forecast)\s+(\w+)\s*:\s*(\S.*?)\s*$", re.IGNORECASE)
_EXPLORATION = re.compile(r"^\s*exploration\s+([\w.-]+)\s*:\s*(\S.*?)\s*$", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def lines(ws: Workspace) -> list[str]:
    """One line for each part the researcher has not given and the agent settled, then the line of
    what they said of having looked at the outcome, which the lock always shows."""
    return [*_decided_lines(ws), *_prior_look_lines(ws)]


def _prior_look_lines(ws: Workspace) -> list[str]:
    shown = _PRIOR_SHOWN.get(prior_knowledge_of(ws)["status"], "chưa khai báo")
    return [
        f"{typed_words.SHOWN_KEYS[0]}: {shown}",
        "To state it, write 'đã xem dữ liệu kết quả: có' or 'đã xem dữ liệu kết quả: chưa' in "
        "the lock note. Only you can say it; the agent assumes nothing.",
    ]


def _decided_lines(ws: Workspace) -> list[str]:
    if not ws.get(DECIDED):
        return []
    found = []
    given = ws.get(student_forecast.KEY) or {}
    for h in hypotheses_of(ws):
        hid = h["id"]
        answer = ledger.researcher_margin(ws, hid)
        if answer is None or answer.value is None:
            offered = margin.choices(None, ws, hid, margin.event_share(None, ws, hid))
            picks = "".join(
                f", 'margin {hid}: {option_id}' ({value:g}: {words})"
                for option_id, (value, words) in offered.items()
            )
            proposed = ledger.margin_in_force(ws, hid) if answer is None else None
            if proposed is not None:
                found.append(
                    f"margin {hid}: the agent proposed {proposed.value:g} ({proposed.reason}). "
                    f"It was set before any confirmation number and from no exploration estimate. "
                    f"Change: write 'margin {hid}: <number>'{picks}, or 'margin {hid}: unknown' "
                    "and the result is read at each size the plan lists."
                )
            else:
                found.append(
                    f"margin {hid}: not set. The agent sets no number: the result reads a "
                    f"direction only. Change: write 'margin {hid}: <number>'{picks}."
                )
        if hid not in given:
            found.append(
                f"forecast {hid}: no forecast from the student. The agent sets none for you. "
                f"Change: write 'forecast {hid}: <0.01 to 0.99>'."
            )
    ready = _by_measured_ready(ws)
    for hid in ready:
        name = f" {hid}" if len(hypotheses_of(ws)) > 1 else ""
        found.append(
            f"assignment{name}: by_measured? It means the exposure was set only by causes this "
            "table measures, so the claim may say 'an effect under the assumption of no "
            "unmeasured common cause', with its E-value. Silence leaves it unsaid. Change: write "
            f"'assignment{name}: by_measured'."
        )
    return [HEAD, *found] if found else []


def _by_measured_ready(ws: Workspace) -> list[str]:
    """The hypotheses whose only open rival is a cause no table column measures, with every order
    settled: the researcher's word is all that stands between their claim and an effect under
    the assumption."""
    found = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        rivals = plan.rivals_of(
            h,
            mapping(ws, "programs").get(hid),
            plan._changed_by_exposure(ws, h),  # noqa: SLF001
            ledger.records(ws),
            plan._earlier_measures(ws, h),  # noqa: SLF001
        )
        if ledger.by_measured_ready(ws, hid, rivals) and not timing.unsettled(ws, hid):
            found.append(hid)
    return found


def without_lines(text: str) -> str:
    """``text`` without its ``key: value`` lines."""
    return "\n".join(
        line
        for line in text.splitlines()
        if _CANDIDATE.match(typed_words.canonical_line(line.strip())) is None
    ).strip()


def apply(ctx: RunContext, ws: Workspace, text: str) -> str | None:
    """Record each line of ``text`` as the researcher's; the reason the first one fails, or None.
    Each line applied, and each ``word: word`` line that is no key, is kept as a decided line the
    researcher reads at the next screen. A sentence that says they looked at the data, with no
    ``prior_look`` line in the note, is read as ``prior_look: yes`` and echoed with the line that
    changes it; recording stays the researcher's, who can correct it."""
    with under_answer("quote:lock_note"):
        return _apply(ctx, ws, text)


def _apply(ctx: RunContext, ws: Workspace, text: str) -> str | None:
    _prose_prior_look(ws, text)
    for typed in (raw.strip() for raw in text.splitlines()):
        line = typed_words.canonical_line(typed)
        # the student's own words, with the line code read in brackets when it is another
        said = f'{typed}"' + (f" ({line})" if line != typed else "")
        if _CANDIDATE.match(line) is None:
            if _SHAPED.match(line) is not None:
                _echo(
                    ws,
                    f"{typed_words.ECHO_HEAD}{said}{typed_words.ECHO_NOT_READ}"
                    f"{typed_words.NOT_A_LOCK_LINE}.",
                )
            continue
        if (reason := _one(ctx, ws, line, typed)) is not None:
            return f"not applied, so nothing is locked: {line!r} {reason}; the researcher fixes it"
        _echo(ws, f"{typed_words.ECHO_HEAD}{said}{typed_words.ECHO_APPLIED}")
    return None


def _floor(ctx: RunContext, ws: Workspace, column: str, value: str, typed: str) -> str | None:
    """The researcher's columns for the floor rule of ``column``: each must be a column of the
    table recorded before it. None or an empty list removes the rule, so the doubt fork reads both
    readings; the rule and the quote are recorded when the design is built again."""
    if column not in {f["column"] for f in ws.get("outcome_floors") or []}:
        return (
            f"has nothing to change: the data step found no 0s of {column} worth asking about; "
            "if you know there are, send the data step back with a note"
        )
    said = [w for w in re.findall(r"[\w.]+", value) if typed_words.plain(w) not in _JOINERS]
    if typed_words.plain(value) in _NO_COLUMNS:
        said = []
    known = variables_of(ws)
    line = timeline_of(ws)
    for name in said:
        if name == column or name not in known:
            return f"names {name}, which is not another column of the table"
        # a column dated after the outcome, or with it, is no earlier measure; one with no
        # confirmed time stays allowed, and the plan states that its time is not confirmed
        if floor_dated(line, name, column) and not dated_before(line, name, [column]):
            return f"names {name}, which is not recorded before {column}"
    held = ws.get("floor_choices") or {}
    put(
        ws,
        "floor_choices",
        {**held, column: {"earlier": said, "words": typed}},
        Actor.user,
        **_theirs(typed),
    )
    for h in hypotheses_of(ws):
        if column in h["outcome"]:
            build.rebuild(ctx, ws, h)
    return None


def _echo(ws: Workspace, line: str) -> None:
    """A line the lock reply earned, kept as a decided line of this stage and carried with the
    plan's ledger: the stage has no later question, so the next stage's first gate shows it."""
    ws.note_decided(line)
    kept = list(ws.get(AGENT_CHANGES) or [])
    if line not in kept:
        put(ws, AGENT_CHANGES, [*kept, line], Actor.code)


PRIOR_LOOK_ECHO = (
    "Mình hiểu bạn đã xem dữ liệu kết quả trước; nếu không đúng, gõ "
    f"`{typed_words.SHOWN_KEYS[0]}: chưa`"
)


def _prose_prior_look(ws: Workspace, text: str) -> None:
    lines = [typed_words.canonical_line(raw.strip()) for raw in text.splitlines()]
    if any(re.match(r"^\s*prior_look\b", line, re.IGNORECASE) for line in lines):
        return  # the typed key line is the answer
    prose = "\n".join(line for line in lines if _CANDIDATE.match(line) is None)
    if typed_words.prior_look_of(prose) == "yes":
        _prior_look(ws, "yes", prose)
        _echo(ws, PRIOR_LOOK_ECHO)


def _keep_exploratory(ws: Workspace, hid: str, reason: str, typed: str) -> str | None:
    """The researcher keeps the whole hypothesis ``hid`` exploratory in this round: it stays in
    the plan and runs on the confirmation rows, and its label is exploratory, so no verdict of it
    is read as a confirmation. The label is settled now, with the reason they typed."""
    from logos_experiment_design.plan import current_diagnosis  # noqa: PLC0415
    from logos_experiment_design.tools.diagnosis import settle_label  # noqa: PLC0415

    if not ledger.write(
        ws,
        kind=CHOSEN_EXPLORATION_ONLY,
        subject=hid,
        value=whole_hypothesis(ws, hid),
        by="researcher",
        reason=reason,
        **_theirs(typed),
    ):
        return f"could not record the exploration choice for {hid}"
    settle_label(ws, hid, current_diagnosis(ws, hid) or {})
    _echo(ws, f"{hid}: kept exploratory at your request ({reason}); it runs, and confirms nothing")
    return None


def _one(ctx: RunContext, ws: Workspace, line: str, typed: str = "") -> str | None:
    ids = {h["id"] for h in hypotheses_of(ws)}
    if (floor := _FLOOR.match(line)) is not None:
        return _floor(ctx, ws, floor.group(1), floor.group(2), typed or line)
    if (assignment := _ASSIGNMENT.match(line)) is not None:
        return _by_measured(ws, assignment.group(1), line)
    if (looked := _PRIOR_LOOK.match(line)) is not None:
        return _prior_look(ws, looked.group(1).lower(), typed or line)
    if (exploration := _EXPLORATION.match(line)) is not None:
        aid, reason = exploration.groups()
        if aid in ids:
            return _keep_exploratory(ws, aid, reason, typed or line)
        record = next(
            (r for r in ledger.plan_records(ws) if r["kind"] == "analysis" and r["subject"] == aid),
            None,
        )
        code = record["value"].get("code_sha256") if record else None
        if not code:
            return f"names {aid}, which is not a chosen analysis with its own code"
        if not ledger.write(
            ws,
            kind=CHOSEN_EXPLORATION_ONLY,
            subject=aid,
            value=code,
            by="researcher",
            reason=reason,
            **_theirs(typed or line),
        ):
            return f"could not record the exploration choice for {aid}"
        ledger.settle_objection(ws, "analysis", aid)
        return None
    keyed = _KEYED.match(line)
    if keyed is None:
        return (
            "is not 'margin H1: <number>', 'forecast H1: <number>', 'assignment: by_measured', "
            "'prior_look: yes|no|unknown' or 'exploration <analysis id or hypothesis id>: <reason>'"
        )
    key, hid, value = keyed.group(1).lower(), keyed.group(2), keyed.group(3)
    if hid not in ids:
        return f"names {hid}, which is not a hypothesis ({', '.join(sorted(ids))})"
    if key == "forecast":
        probability = student_forecast.probability_of(value)
        if probability is None:
            return "is not a number from 0.01 to 0.99, or a percentage"
        held = ws.get(student_forecast.KEY) or {}
        put(
            ws,
            student_forecast.KEY,
            {**held, hid: probability},
            Actor.user,
            **_theirs(typed or line),
        )
        student_forecast.remember(ws, hid, probability)
        return None
    event = margin.event_share(ctx, ws, hid)
    word = value.strip().lower()
    reason = value
    if typed_words.plain(" ".join(word.split())) in typed_words.NO_MARGIN_WORDS:
        margin._write(ws, hid, None, "")  # noqa: SLF001
        ledger.settle_objection(ws, MARGIN, hid)
        margin._rebuild(ctx, ws, hid)  # noqa: SLF001
        return None
    if word in (margin.LITERATURE, margin.CONVENTION):
        offered = margin.choices(ctx, ws, hid, event)
        if word not in offered:
            return f"names {word}, which code cannot compute for {hid}"
        typed, words = offered[word]
        reason = f"{word}: {words}"
    elif _NUMBER.fullmatch(value) is None:
        return "is not a positive number, 'literature', 'convention' or 'not set'"
    else:
        typed = float(value)
    if margin.as_test_reads(ws, hid, typed, event) is None:
        return "states no margin the test can read (it must be above zero and leave room)"
    margin._write(ws, hid, typed, reason)  # noqa: SLF001
    ledger.settle_objection(ws, MARGIN, hid)
    margin._rebuild(ctx, ws, hid)  # noqa: SLF001
    return None


def _by_measured(ws: Workspace, named: str | None, line: str) -> str | None:
    """Record the researcher's typed ``assignment: by_measured`` for the one hypothesis it names
    (or the only one ready); refused when that hypothesis is not ready for it."""
    ready = _by_measured_ready(ws)
    hid = named or (ready[0] if len(ready) == 1 else None)
    if hid is None:
        return "names no hypothesis: write 'assignment H1: by_measured'"
    if hid not in ready:
        return (
            f"has nothing to settle for {hid}: it needs the orders settled, no other rival open "
            "and no unmeasured cause recorded"
        )
    ledger.researcher_by_measured(ws, hid, line)
    return None


def _theirs(typed: str) -> dict[str, str]:
    """What a write of the lock note as the researcher's rests on: the words they typed."""
    return {"answer_ref": "quote:lock_note", "said": typed, "quote": typed}


def _prior_look(ws: Workspace, word: str, typed: str) -> str | None:
    """Record the researcher's word on having looked at the outcome. ``yes`` is the prior look the
    claim's weak-confirmation ceiling reads; ``unknown`` leaves the plan's limit standing."""
    status, text, reason = {
        "yes": ("recorded", "the researcher stated that they looked at the outcome data", ""),
        "no": ("none_seen", "", ""),
        "unknown": ("not_recorded", "", "the researcher said they do not know"),
    }[word]
    prior._store(ws, status, text, reason, Actor.user, **_theirs(typed))  # noqa: SLF001
    return None
