"""The page a study ends with, wherever it stopped: the best answer the record holds to the
person's question, its level, its numbers with their source, what was not done and what could
change it.

It is built from what each step of the line already gathered (``results``), read upstream from the
Workspace whose Run ends, and it adds no number and no judgement: a planned test's own answer with
its level, else the first look the main hypothesis rests on, else what the studies say when the
Run read only those, else "not answered yet" and why. When a Run ends otherwise than completed the
page is kept with its results; for any other Run it is read live. Nothing here blocks."""

from __future__ import annotations

import json
from typing import Any

from logos_design.standard import number
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.workspace import kinds, research
from management.workspace.drawn import one_level
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import NOT_READ_HERE
from management.workspace.record import CELL, COMPUTE, CONCLUSION, INITIAL, Actor
from management.workspace.runs import Run

SCHEMA = "logos.closing/1"
EXPLORATION = "exploration"
#: what a step that was not reached leaves out
_LEFT_OUT = {
    "data": "Dataset: no version of the data was read and published",
    "question": "Question: no question was settled",
    "design": "Design: no test was planned",
    "execution": "Execution: no planned test was run",
}


def _numbers_text(x: dict[str, Any]) -> str:
    """One estimate in words: its interval, its unit and the size that matters, where recorded."""
    if x.get("in_words"):
        return x["in_words"]
    text = number(x["estimate"])
    if x["low"] is not None and x["high"] is not None:
        text += f" ({number(x['low'])} to {number(x['high'])})"
    if x["unit"]:
        text += f", in {x['unit']}"
    if x["size_that_matters"] is not None:
        text += f"; the size that matters is {number(x['size_that_matters'])}"
    return text


def _tested(made: dict) -> list[dict[str, Any]]:
    """What Execution answers, each hypothesis with the estimates its answer was read from."""
    said = research._fs(made, "execution").get("answer") or []
    effects = {r.get("result"): r for r in research._rows(made, "execution", "effect")}
    out = []
    for a in said:
        numbers = []
        for r in a.get("results") or []:
            if r.get("estimate") is None:
                continue
            effect = effects.get(r["key"]) or {}
            numbers.append({
                "what": effect.get("metric") or "estimate", "estimate": r["estimate"],
                "low": r.get("low"), "high": r.get("high"),
                "interval_level": effect.get("interval_level"), "unit": effect.get("unit"),
                "in_words": effect.get("in_words"),
                "size_that_matters": a.get("size_that_matters"),
                "source": {"stage": "execution", "analysis": "effect",
                           "where": {"result": r["key"]}},
            })  # fmt: skip
        level = a.get("level") or EXPLORATION
        text = f'"{a.get("hypothesis")}": {a.get("in_words") or a.get("answer")}'
        if numbers:
            text += " The estimate is " + "; and ".join(map(_numbers_text, numbers)) + "."
        if level == EXPLORATION:
            text = f"A first answer, not confirmed. {text}"
        out.append({"text": text, "level": level, "numbers": numbers})
    return out


def _first_look(made: dict) -> list[dict[str, Any]]:
    """What the rows already seen say of the main hypothesis: only a number a run made."""
    out = []
    for h in research._rows(made, "question", "hypotheses"):
        if not h.get("main") or h.get("expected") is None or not h.get("expected_run"):
            continue
        number = {
            "what": h.get("quantity"), "estimate": h["expected"], "low": h.get("expected_low"),
            "high": h.get("expected_high"), "interval_level": None,
            "unit": h.get("sesoi_metric"), "size_that_matters": h.get("sesoi"),
            "source": {"stage": "question", "analysis": "hypotheses", "where": {"id": h["id"]},
                       "run": h["expected_run"]},
        }  # fmt: skip
        out.append({
            "text": f'A first look, not a test. The claim, still to be tested: "{h["statement"]}" '
                    f"On the rows already seen, the estimate is {_numbers_text(number)}.",
            "level": EXPLORATION, "numbers": [number],
        })  # fmt: skip
    return out


def _from_studies(run: dict, made: dict) -> list[dict[str, Any]]:
    """For a Run that reads literature alone: what each study found, a sentence each, and what data
    would test the claim it ends with. The passages are in the question's ``evidence_matrix``."""
    text, speaks = "What earlier studies say, not tested here.", False
    if (run.get("question_intake") or {}).get("mode") == "literature_only":
        for x in research._rows(made, "question", "evidence_matrix"):
            source = x["title"] + (f" (doi {x['doi']})" if x["doi"] else "")
            text += f' {source}, {x["direction"].replace("_", " ")}: "{x["claim"]}".'
            speaks |= x["direction"] in ("supports", "against", "mixed", "null")
    for h in research._rows(made, "question", "hypotheses"):
        if h.get("main") and h.get("quantity"):
            text += f' To test "{h["statement"]}", data must give: {h["quantity"]}; {h["rows"]}.'
    return [{"text": text, "level": EXPLORATION, "numbers": []}] if speaks else []


def _other_looks(made: dict, own: list[StudyRecord], used: set[str]) -> list[dict[str, Any]]:
    """The other runs that read the outcome, with the plain numbers they gave."""
    looks = [
        {"run": p["id"], "stage": "question", "what": "an exploratory run of the question",
         "output": p.get("output")}
        for p in research._rows(made, "question", "pilots")
        if p.get("reads_outcome") and p.get("output_status") == "shown"
    ]  # fmt: skip
    for row in own:
        if row.kind == COMPUTE and row.payload.get("succeeded"):
            ran = json.loads(row.payload["core"])["object"]
            if ran.get("reads_outcome") and ran.get("output_status") == "shown":
                looks.append(
                    {"run": ran["id"], "stage": "design", "what": row.payload.get("summary"),
                     "output": ran.get("output")}
                )  # fmt: skip
        elif row.object_kind == CELL and row.kind == "object.committed":
            looks.append({"run": row.object_id, "stage": "explore",
                          "what": row.payload.get("summary"), "output": None})  # fmt: skip
    out = []
    for x in looks:
        if x["run"] in used:
            continue
        given = x["output"] if isinstance(x["output"], dict) else {}
        plain = {k: v for k, v in given.items() if isinstance(v, (int, float, str))}
        out.append({**x, "output": plain})
    return out


def _lacking(run: dict, made: dict) -> list[str]:
    """The steps not reached. A Run that read a published version (an exploration has no line of
    steps behind it) does not lack the data."""
    read = any(d.get("kind") == "published" for d in run.get("datasets") or [])
    return [k for k in research.ORDER if made.get(k) is None and not (k == "data" and read)]


def _not_done(made: dict, lacking: list[str]) -> list[str]:
    out = []
    for kind in research.ORDER:
        name, stage = research.NAMES[kind], made.get(kind)
        if stage is None:
            out += [_LEFT_OUT[kind]] if kind in lacking else []
            continue
        if stage.get("failed") or stage.get("working"):
            out.append(f"{name}: its results could not be read for this page")
            continue
        out += [
            f"{name}: {p['name']} was not finished"
            for p in stage["phases"]
            if p["state"] not in ("done", "not_applicable")
        ]
        out += [f"{name}: {t['text']}" for t in research._takeaways(made, kind)
                if t.get("kind") == "open"]  # fmt: skip
    if any(r.get("read_here") is False for r in research._rows(made, "execution", "sealed")):
        out.append(NOT_READ_HERE)
    return out


def _could_change(made: dict) -> list[str]:
    out = [
        f"{research.NAMES[kind]}: {t['text']}"
        for kind in reversed(research.ORDER)
        for t in research._takeaways(made, kind)
        if t.get("kind") == "warning"
    ]
    out += [h["expected_caveat"] for h in research._rows(made, "question", "hypotheses")
            if h.get("main") and h.get("expected_caveat")]  # fmt: skip
    out += [
        f"Asked of {research.NAMES.get(r['to'], r['to'])}: {r['what']} "
        + (f"Answer: {r['answer']}" if r.get("answer") else "Not answered yet.")
        for r in research._rows(made, "design", "requests")
        if r.get("state") != "done"
    ]
    return list(dict.fromkeys(out))


def _why(run: dict, made: dict, lacking: list[str]) -> str:
    """Why there is no answer: the first thing the line lacks."""
    if research._has(made, "execution"):
        return "the planned test gave no answer that can be read"
    if (run.get("question_intake") or {}).get("mode") == "literature_only":
        kept = [x["title"] for x in research._rows(made, "question", "papers") if x.get("kept")]
        return "no finding for or against a claim was taken from the papers read" + (
            f" (kept: {'; '.join(kept)})" if kept else "")  # fmt: skip
    return _LEFT_OUT[next(iter(lacking), "execution")].split(": ", 1)[1]


def build(run: dict[str, Any], made: dict[str, dict], own: list[StudyRecord]) -> dict[str, Any]:
    """The page. ``run``: the Run as the API lists it; ``made``: each step's results; ``own``: the
    records of the Workspace that stopped."""
    found = _tested(made) or _first_look(made) or _from_studies(run, made)
    numbers = [n for a in found for n in a["numbers"]]
    looks = _other_looks(made, own, {n["source"].get("run") for n in numbers})
    lacking = _lacking(run, made)
    why = None if found else _why(run, made, lacking)
    text = " ".join(a["text"] for a in found) or f"Not answered yet: {why}."
    if looks:
        text += f" {len(looks)} more looks at the data are listed apart and may say otherwise."
    words: dict[Any, dict[str, Any]] = {}
    for row in own:
        if row.kind in (INITIAL, CONCLUSION):
            words[row.payload["member"]] = {"what": "conclusion", "text": row.payload["text"]}
    if run.get("reason"):
        words["reason"] = {"what": "reason to stop", "text": run["reason"]}
    asked = (research._ov(made, "question").get("headline") or {}).get("question")
    return {
        "schema": SCHEMA,
        "run": {k: run.get(k) for k in ("id", "number", "title", "status", "finished_at")},
        "question": asked or run.get("purpose") or run.get("title"),
        "answered": bool(found),
        "answer": text,
        "why_not_answered": why,
        "level": one_level(found),
        "numbers": numbers,
        "person_says": list(words.values()),
        "other_looks": looks,
        "not_done": _not_done(made, lacking),
        "could_change_it": _could_change(made),
    }


async def page(app_state, db: AsyncSession, workspace: Workspace, run: Run, actor: Actor,
               wait: float | None = None) -> dict[str, Any]:  # fmt: skip
    _, _, made = await research.collect(
        app_state, db, workspace.project_id, actor, wait, ending=run.id
    )
    query = select(StudyRecord).where(
        StudyRecord.workspace_id == workspace.id,
        StudyRecord.run_id == run.id,
        StudyRecord.kind.in_((COMPUTE, INITIAL, CONCLUSION, "object.committed")),
    )
    if run.end_seq is not None:
        query = query.where(StudyRecord.seq < run.end_seq)
    out = build(run.item(), made, list(await db.scalars(query.order_by(StudyRecord.seq))))
    # a study may end where no review was due: the review of the step it ended at, said here
    review = kinds.kind_of(workspace.kind).review
    found = await review.report(db, workspace) if review is not None else None
    if (found or {}).get("state") != "done":
        name = research.NAMES.get(workspace.kind, workspace.kind)
        since = " as it is now" if found and found["state"] == "stale" else ""
        out["not_done"].append(f"{name}: not reviewed independently{since}")
    return out
