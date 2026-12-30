"""How code builds the plan, step by step, as the researcher watches it (stage 1 of the screen).

Each time the plan is built again (made, decisions saved, an answer to a question of the plan),
one ``design.build_started`` record, then one ``design.build_step`` record per part of the plan in
the order the standard builds it, then ``design.built``. A step record says what code put there
in a short line, the problems the standard names on it, and the decision it waits for when it
needs the researcher (a ``gate``: the field and how it is answered). The workspace's stream sends
each record as it commits, so the screen shows the plan being built part by part and stops at a
question. The figures are drawn from the Protocol the view returns; the records say what was
built, when, and what stopped it."""

from __future__ import annotations

import time
import uuid
from typing import Any

from logos_design import DesignError
from logos_design.explain import step_of
from logos_design.model import Protocol
from logos_design.standard import exact

from management.workspace.design import service
from management.workspace.record import append_record

STARTED = "design.build_started"
STEP = "design.build_step"
BUILT = "design.built"

#: The parts of the plan in the order code builds them, a step of the design or the fields
#: that make a part of their own.
PARTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("inputs", "Read the hypothesis and the data", ("question", "data")),
    ("estimand", "What is estimated, in whom", ()),
    ("variables", "Which columns, and why", ()),
    ("missing", "Missing data", ("missing_mechanism", "missing_reason", "missing")),
    ("balance", "Balance of the two groups", ("balance",)),
    ("rows", "Which rows, and how they are split", ()),
    ("analysis", "How it is analysed", ()),
    ("rule", "When the answer is yes", ()),
    ("power", "Can it detect it", ()),
    ("robustness", "Is it robust", ()),
    ("report", "What the report will show", ("readings", "figures", "tables")),
]

#: The decisions a step may wait for, by the field a problem names: how the screen asks it.
GATES: dict[str, str] = {
    "level": "level",
    "population": "text",
    "primary_metric": "choice",
    "variables": "variables",
    "known_before": "text",
    "missing_mechanism": "mechanism",
    "sesoi": "sesoi",
    "sesoi_basis": "sesoi",
    "subgroups": "subgroups",
    "family": "family",
}


def _part_of(field: str) -> str:
    """The part of the plan a problem's field belongs to."""
    for key, _, fields in PARTS:
        if field in fields or any(field.startswith(f + ".") for f in fields):
            return key
    step = step_of(field)
    return step if any(step == key for key, _, _ in PARTS) else "report"


def _summary(key: str, p: Protocol) -> str:
    """What code put in a part, in one line."""
    if key == "inputs":
        return f"{p.data.rows} rows, {len(p.data.columns)} columns; {p.question.text}"
    if key == "estimand":
        return p.estimand.summary if p.estimand else "–"
    if key == "variables":
        adjust = len(p.adjust_for)
        out = len([v for v in p.variables if v.use == "excluded"])
        feats = len(p.features)
        if p.question_type == "compare_groups":
            named = ", ".join(p.only_beside)
            more = f", only beside the main comparison: {named}" if named else ""
            return f"{adjust} held equal, {out} left out{more}"
        return f"{feats} columns the models read, {out} left out"
    if key == "missing":
        m = p.missing
        if m is None or m.largest is None:
            return "Counting on the data host"
        if m.largest == 0:
            return "No value is missing in the columns read"
        return f"Up to {m.largest:.0%} missing; {m.primary.replace('_', ' ')}"
    if key == "balance":
        b = p.balance
        if b is None or b.largest is None:
            return "Reading the groups on the data host"
        if not b.rows:
            return "No other column to compare them on"
        return f"Most unlike on {b.rows[0].column}: standardized difference {exact(b.largest)}"
    if key == "rows":
        return p.strategy.split if p.strategy else p.validation.scheme.replace("_", " ")
    if key == "analysis":
        n = len(p.matrix)
        return f"{n} configuration{'s' if n != 1 else ''}, {p.analysis.test.replace('_', ' ')}"
    if key == "rule":
        sesoi = p.analysis.rule.sesoi
        return f"Meaningful beyond {sesoi:g}" if sesoi is not None else "Sign only: no margin yet"
    if key == "power":
        g = p.diagnosis
        if g is None or g.method == "not_applicable":
            return "No power to check for this question"
        if g.method == "pending":
            return "Waits for the dry run"
        if g.power_at_sesoi is not None:
            low = g.power_at_sesoi_low
            band = f"{low:.0%}–" if low is not None and low != g.power_at_sesoi else ""
            return f"Power {band}{g.power_at_sesoi:.0%} at the margin"
        return f"Detects {exact(g.detectable)}" if g.detectable is not None else "–"
    if key == "robustness":
        kept = len([f for f in p.forks if f.kept])
        subs = len(p.subgroups.subgroups) if p.subgroups else 0
        e = f", E-value {exact(p.e_value.at_sesoi)}" if p.e_value and p.e_value.at_sesoi else ""
        return f"{kept} other analyses, {len(p.rivals)} rivals, {subs} subgroups{e}"
    if key == "report":
        return f"{len(p.readings)} readings, {len(p.figures)} figures, {len(p.tables)} tables"
    return ""


def _applies(key: str, p: Protocol) -> bool:
    if key == "balance":
        return p.balance is not None
    return True


async def record(writes, workspace, design, actor_user_id, trigger: str) -> str | None:
    """Write the build of the draft's plan as it is now, part by part. None when the design has
    no decisions yet or cannot be filled (its problem is the view's)."""
    try:
        made = service.filled(design)
    except DesignError:
        return None
    if made is None:
        return None
    p = made.protocol
    build_id = str(uuid.uuid4())
    started = time.perf_counter()

    async def add(kind: str, payload: dict[str, Any]) -> None:
        await append_record(
            writes,
            workspace.id,
            kind=kind,
            payload={"build_id": build_id, **payload},
            actor_kind="platform",
            actor_user_id=actor_user_id,
            actor_label="platform:build",
            object_id=design.object_id,
            object_kind=service.KIND,
        )

    await add(STARTED, {"summary": "Building the plan again.", "trigger": trigger})
    by_part: dict[str, list[dict[str, Any]]] = {}
    for problem in made.problems:
        if problem.field in ("dry_run", "critique", "statement") or problem.field.startswith(
            ("code:", "critic:")
        ):
            continue
        by_part.setdefault(_part_of(problem.field), []).append(
            {
                "code": problem.code,
                "field": problem.field,
                "message": problem.message,
                "blocking": problem.blocking,
            }
        )
    waiting = 0
    shown = 0
    for key, title, _ in PARTS:
        if not _applies(key, p):
            continue
        problems = by_part.get(key, [])
        gate = next(
            (
                {"field": x["field"], "kind": GATES[x["field"]], "message": x["message"]}
                for x in problems
                if x["field"] in GATES
            ),
            None,
        )
        status = "needs_you" if gate else "done"
        waiting += gate is not None
        shown += 1
        await add(
            STEP,
            {
                "summary": f"{title}: {_summary(key, p)}",
                "step": key,
                "title": title,
                "line": _summary(key, p),
                "status": status,
                "problems": problems,
                "gate": gate,
                "ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
    await add(
        BUILT,
        {
            "summary": f"The plan is built: {shown} parts, {waiting} for you to decide.",
            "parts": shown,
            "waiting": waiting,
        },
    )
    return build_id
