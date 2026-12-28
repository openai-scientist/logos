"""The Research Package: what the four Workspaces of a project made, read as one study.

It is made from each Workspace's own results (``results.gather``), never from a copy: the
package of a Workspace is its record, and this page only joins them. It reads:

1. ``first_screen``: the question, the answer with its level of evidence, how sure, why, what it
   may and may not be used for, and the stages not made yet;
2. ``flow``: the four stages, each with what it received, did, concluded and handed on;
3. ``handovers``: Dataset -> Question, Question -> Design, Design -> Execution, each row built from
   both sides: what was given (and where), what the next one did with it (and where), kept,
   changed, dropped or unclear, and why; a check is a check, passed or failed, not an item kept;
4. ``columns``: each column of the dataset from its strength at Dataset to the model: forbidden or
   not, its role in the plan, whether it entered the model;
5. ``hypotheses`` and ``limitations``: where each was born and how far it went;
6. ``lineage``: each number of the answer back to its result, run, plan, question, columns, data
   version, cleaning steps and source file, a missing link named; a number no run made says so;
7. ``breaks``: what does not carry from one stage to the next, said first and loudly;
8. ``report``: an IMRaD draft whose every sentence names its source, the unsourced ones marked;
9. ``effort``: who decided (a person or the assistant), looks at the outcome, models, work;
10. ``take_away``: files, and the stages' own rerunnable packages when they are made.

It opens with one, two or three Workspaces done: a stage not made yet is named, never hidden.
Nothing here blocks: what is missing is said."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core import ablation
from management.core.errors import APIError
from management.workspace import guard, kinds, links, results, studies
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor

SCHEMA = "logos.research/2"
ORDER = ("data", "question", "design", "execution")
NAMES = {"data": "Dataset", "question": "Question", "design": "Design", "execution": "Execution",
         "explore": "Explore"}  # fmt: skip
#: how a row of a comparison says what happened to what was given; anything else is unclear
_STATES = {
    "kept": "kept", "same": "kept", "delivered": "kept", "done": "kept", "finished": "kept",
    "changed": "changed", "different": "changed", "deviated": "changed", "partial": "changed",
    "dropped": "dropped", "missing": "dropped", "not_delivered": "dropped",
    "not delivered": "dropped",
    "not carried": "dropped", "not_carried": "dropped", "not_run": "dropped", "failed": "dropped",
    "added": "added", "not given": "not given", "unclear": "unclear",
}  # fmt: skip
#: what a dropped or changed row of each kind weighs: what a conclusion rests on is loud (5)
_WEIGHT = {"rule": 5, "sample": 5, "item": 5, "column": 5, "plan": 5, "version": 5,
           "limitation": 4, "check": 5, "field": 5, "promise": 4, "rival": 5,
           "suggestion": 0, "column_time": 0}  # fmt: skip
#: where a limitation the Execution package names was born
_BORN = {
    "plan": "design",
    "dry_run": "design",
    "level": "design",
    "design": "design",
    "review": "execution",
    "execution": "execution",
    "question": "question",
    "data": "data",
}
#: the fields Design compares, and where the Question stage itself holds each
_ASKED = {"metric": "sesoi_metric", "smallest difference that matters": "sesoi",
          "direction": "direction", "rows the answer is read on": "confirm_on",
          "prediction": "supports", "falsification": "refuted_if", "claim kind": "claim_kind",
          "level": "level", "outcome": "outcome", "population": "population",
          "contrast": "contrast", "answered when": "answered_when", "rivals": "rivals",
          "confounders": "confounders"}  # fmt: skip
#: how a field is judged when the question's own value differs from what Design recorded of it:
#: a code is the same or changed, a count is compared, two texts are read by a person
_JUDGED = {"claim kind": "code", "level": "code", "outcome": "code", "direction": "code",
           "smallest difference that matters": "number", "rivals": "count"}  # fmt: skip
#: the same code in the words of either stage
_SAME = {"exploratory": "exploration", "confirmatory": "confirmation", "predict": "predictive",
         "forecast": "predictive", "describe": "descriptive", "associate": "associational",
         "association": "associational"}  # fmt: skip
_DECIDES = {"action if the answer is A": "if_it_holds", "action if the answer is B": "if_not"}
#: what a point is about, read from the quantity its cells hold (a field, the name of a count,
#: the part of a split): points on one subject state one fact, whatever their words
_SUBJECTS = {
    "the sealed rows: the answer is not read on them": {
        "confirm_on", "rows the answer is read on", "sealed rows", "development rows",
        "sealed_rows", "development_rows", "opened"},
    "the power the plan stated": {
        "power_at_sesoi", "power_at_sesoi_low", "se", "expected_se", "measured_se",
        "expected_power", "measured_power_t", "se_ratio", "detectable", "inflation",
        "exaggeration", "target power"},
}  # fmt: skip
#: what a limitation is about, first match wins
_THEMES = (
    ("what the independent review asks of the literature", r"noted by the independent review"),
    ("leads and other questions not followed", r"\bleads of the data|other questions were opened"),
    ("the sealed rows: exploration, not confirmation",
     r"sealed|as an exploration|needs the data at confirmation"),
    ("rival explanations not tested", r"\brival"),
    ("what is known: the literature read",
     r"literature:|synthesis:|\bpapers?\b|kept card|kept stud"),
    ("the unit of observation and repeated rows",
     r"unit of observation|repeat customers|unit may recur|exact_duplicates|same unit"
     r"|rows that repeat another"
     r"|copy of a training row"),
    ("missing values and codes", r"missing"),
    ("how the models were tuned and can be rerun", r"random search|not reproducible"),
    ("how sure: precision, power and folds", r"precision section|\bpower\b|fold scores"),
    ("calibration and decision thresholds", r"calibration|decision-relevant"),
    ("change over time", r"change_point|\bdrift\b|sudden change along"),
    ("what the data checks found in the columns", r"data stage (found|did not check)"),
)  # fmt: skip
#: numbers of Execution no planned run made, by the analysis they stand in
_MAKERS = {"reviews": "review", "explorations": "exploration", "exploration_results": "exploration",
           "exploration_tables": "exploration", "sealed": "seal"}  # fmt: skip
#: fields Execution shows beside a result that the plan set
_PLANNED = {"size_that_matters", "margin_on_the_better_side", "alpha", "interval_level",
            "planned_by"}  # fmt: skip
_HOW_MADE = {
    "run": "a planned run, or worked out from its result",
    "plan": "no run made it: the plan set it before the result",
    "review": "no run made it: an independent reviewer wrote it",
    "exploration": "an exploration outside the plan made it, not a planned run",
    "seal": "no run made it: it says how the rows were set apart",
}
#: the stages' own packages a reader reruns without LOGOS, carried in research.zip when made
STAGE_FILES = (("execution", "research-package.zip"), ("data", "notebook.ipynb"),
               ("design", "plan.ipynb"))  # fmt: skip
FILES = [
    {"name": "research.json", "media_type": "application/json", "holds_rows": False,
     "what": "everything on this page, as data"},
    {"name": "report.md", "media_type": "text/markdown", "holds_rows": False,
     "what": "the IMRaD draft, the handovers, columns, hypotheses and limitations, sourced"},
    {"name": "handovers.csv", "media_type": "text/csv", "holds_rows": False,
     "what": "every row of the three handovers, from both sides"},
    {"name": "columns.csv", "media_type": "text/csv", "holds_rows": False,
     "what": "each column from Dataset to the model"},
    {"name": "limitations.csv", "media_type": "text/csv", "holds_rows": False,
     "what": "every limitation, once, where it was born and where it went"},
    {"name": "research.zip", "media_type": "application/zip", "holds_rows": False,
     "what": "this page, each Workspace's results and the stages' rerunnable packages when "
             "made (Execution's research package with verify.py, the data notebook, the plan "
             "notebook), with SHA256SUMS"},
]  # fmt: skip
FILE_NAMES = {f["name"] for f in FILES}


# ---- reading the project ------------------------------------------------------------------------


def line_of(workspaces: list[Any], items: list[dict[str, Any]]) -> tuple[dict, dict, list]:
    """The Workspace of each stage and the links between them, from the project's Workspaces and
    link items. The line is the longest chain of accepted links, the furthest along and newest
    when two are as long; a stage the line does not reach takes its newest Workspace. ``joined``
    holds the accepted links of each pair; ``others`` every other link of the project (rejected,
    withdrawn, still open, or from Explore), with its status."""
    by_id = {str(w.id): w for w in workspaces if w.kind in ORDER}
    edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
    others: list[dict[str, Any]] = []
    for item in items:
        src, dst = item.get("source") or {}, item.get("target") or {}
        inside = src.get("workspace_id") in by_id and dst.get("workspace_id") in by_id
        if inside and item.get("status") == links.ACCEPTED:
            edges[dst["workspace_id"]].append(item)
        else:
            others.append(_link(item))
    memo: dict[str, list[Any]] = {}

    def back(w: Any) -> list[Any]:
        key = str(w.id)
        if key not in memo:
            memo[key] = [w]  # a cycle cannot extend itself
            best: list[Any] = [w]
            for item in edges.get(key, []):
                source = by_id[item["source"]["workspace_id"]]
                line = back(source) + [w]
                if len(line) > len(best):
                    best = line
            memo[key] = best
        return memo[key]

    lines = [back(w) for w in by_id.values()]
    line = max(lines, key=lambda x: (len(x), ORDER.index(x[-1].kind), x[-1].created_at),
               default=[])  # fmt: skip
    chosen: dict[str, Any] = {k: None for k in ORDER}
    for w in line:
        chosen[w.kind] = w
    for w in sorted(by_id.values(), key=lambda w: w.created_at):  # the newest last wins
        if all(x.kind != w.kind for x in line):
            chosen[w.kind] = w
    joined = {}
    for a, b in zip(ORDER, ORDER[1:], strict=False):
        wa, wb = chosen[a], chosen[b]
        joined[(a, b)] = [] if wa is None or wb is None else [
            i for i in edges.get(str(wb.id), [])
            if i["source"]["workspace_id"] == str(wa.id)]  # fmt: skip
    return chosen, joined, others


def line_in(
    workspaces: list[Any],
    items: list[dict[str, Any]],
    line: dict[str, dict[str, Any] | None],
    pinned: dict[str, set[tuple]],
) -> tuple[dict, dict, list]:
    """As ``line_of``, for the Runs of one study (``studies.runs_in``): a link joins two stages when
    the Run after it was started from what the link handed on. ``pinned``: the objects (id and
    version) each Run was started from. A stage the study does not reach has no Workspace."""
    by_id = {str(w.id): w for w in workspaces}
    chosen: dict[str, Any] = {
        k: by_id.get(run["workspace"]["id"]) if (run := line.get(k)) else None for k in ORDER
    }
    joined: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for a, b in zip(ORDER, ORDER[1:], strict=False):
        given, taken = line.get(a), line.get(b)
        joined[(a, b)] = [] if given is None or taken is None else [
            i for i in items
            if i.get("status") == links.ACCEPTED
            and (i.get("source") or {}).get("run_id") == given["id"]
            and (i.get("target") or {}).get("workspace_id") == taken["workspace"]["id"]
            and pinned.get(taken["id"], set())
            & {(x.get("object_id"), x.get("version")) for x in i.get("items") or []}
        ]  # fmt: skip
    inside = {i["id"] for between in joined.values() for i in between}
    return chosen, joined, [_link(i) for i in items if i["id"] not in inside]


async def _pinned_now(db: AsyncSession, joined: dict) -> None:
    """Each item a link pinned, with the version its source holds now (``current_version``)."""
    for between in joined.values():
        for item in between:
            for i in item.get("items") or []:
                ws = (item.get("source") or {}).get("workspace_id")
                if not i.get("object_id") or not ws:
                    continue
                i["current_version"] = await db.scalar(
                    select(func.max(StudyRecord.version)).where(
                        StudyRecord.workspace_id == UUID(ws),
                        StudyRecord.object_id == i["object_id"],
                    )
                )


#: built pages by project (or study), keyed by what each stage's Workspace holds: anything recorded
#: since makes the page anew, so one nothing was added to is kept for long (reading it takes ~15 s)
_CACHE: dict[str, tuple[tuple, float, tuple]] = {}
TTL = 6 * 3600.0
KEPT = 32
#: how many points open the page; every other importance-5 point stands right below them
LEAD = 5


async def gather(app_state, db: AsyncSession, project_id: UUID, actor: Actor,
                 wait: float | None = None, study: str | None = None,
                 line: str | None = None) -> dict[str, Any]:  # fmt: skip
    return build(*await collect(app_state, db, project_id, actor, wait, study, line))


async def _of_study(
    db: AsyncSession, project_id: UUID, study: str, line: str | None
) -> tuple[tuple[dict, dict, list], dict[UUID, str], list[dict[str, Any]]]:
    """The line of one study, the Run of each of its Workspaces, and the project's links."""
    found = await studies.studies_of(db, project_id)
    one = next((s for s in found["studies"] if s["id"] == study), None)
    chain = None if one is None else studies.runs_in(one, line)
    if chain is None:
        raise APIError(404, "NOT_FOUND", "The project has no such study")
    held = [run for run in chain.values() if run]
    spaces = list(await db.scalars(select(Workspace).where(
        Workspace.id.in_([UUID(run["workspace"]["id"]) for run in held]))))  # fmt: skip
    started = await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.study_id == project_id, StudyRecord.kind == "run.started",
               StudyRecord.object_id.in_([run["id"] for run in held]))
        .execution_options(include_all_runs=True)
    )  # fmt: skip
    pinned = {str(r.object_id): {(i.get("object_id"), i.get("version"))
                                 for i in (r.payload.get("data") or {}).get("inputs") or []}
              for r in started}  # fmt: skip
    items = await links.links_of(db, project_id)
    run_of = {UUID(run["workspace"]["id"]): run["id"] for run in held}
    return line_in(spaces, items, chain, pinned), run_of, items


async def collect(app_state, db: AsyncSession, project_id: UUID, actor: Actor,
                  wait: float | None = None, study: str | None = None,
                  line: str | None = None) -> tuple[dict, dict, dict]:  # fmt: skip
    """The Workspace of each stage, the links between them (with ``others`` under the key
    ``"others"``), and each one's results. A stage still working is not kept in the cache.

    ``study`` (and ``line``, one way it was tested) reads the Runs of that study alone; without it
    each stage is read at the Run it started last, whichever question that Run is about."""
    if study is not None:
        (chosen, joined, others), runs, items = await _of_study(db, project_id, study, line)
        return await _read(app_state, db, f"{project_id}:{study}:{line or ''}", actor, wait,
                           chosen, joined, others, runs, items)  # fmt: skip
    found = list(await db.scalars(select(Workspace).where(Workspace.project_id == project_id)))
    # every stage has its Workspace from the start: one with no Run yet has made nothing
    runs = await _newest_runs(db, [w.id for w in found])
    found = [w for w in found if w.id in runs]
    items = await links.links_of(db, project_id)
    chosen, joined, others = line_of(found, items)
    return await _read(app_state, db, str(project_id), actor, wait,
                       chosen, joined, others, runs, items)  # fmt: skip


async def _read(
    app_state, db: AsyncSession, name: str, actor: Actor, wait: float | None,
    chosen: dict, joined: dict, others: list, runs: dict, items: list,
) -> tuple[dict, dict, dict]:  # fmt: skip
    """The results of the chosen Runs, kept under ``name`` while nothing new is recorded."""
    await _pinned_now(db, joined)
    joined["others"] = others
    held = tuple((k, str(w.id), runs[w.id], int(w.last_seq or 0))
                 for k, w in chosen.items() if w is not None)  # fmt: skip
    key = (held, json.dumps(items, sort_keys=True, default=str))
    kept = _CACHE.get(name)
    if kept and kept[0] == key and time.monotonic() - kept[1] < TTL:
        return kept[2]
    kinds_held = [k for k in ORDER if chosen[k] is not None]

    async def one(kind: str) -> dict[str, Any]:
        try:
            run_id = runs[chosen[kind].id]
            with results.reading(chosen[kind].id, run_id):
                got = await results.gather(app_state, chosen[kind], actor, wait)
            return {**got, "run_id": run_id}
        except Exception as error:  # noqa: BLE001 - one stage failing leaves the others readable
            return {"failed": f"{type(error).__name__}: {error}"}

    made = dict(zip(kinds_held, await asyncio.gather(*(one(k) for k in kinds_held)), strict=True))
    out = (chosen, joined, made)
    if not any(m.get("working") or m.get("failed") for m in made.values()):
        _keep(name, key, out)
    return out


async def _newest_runs(db: AsyncSession, workspace_ids: list[UUID]) -> dict[UUID, str]:
    """The Run each Workspace started last: the one its results are read from."""
    rows = await db.execute(
        select(StudyRecord.workspace_id, StudyRecord.object_id)
        .where(StudyRecord.workspace_id.in_(workspace_ids), StudyRecord.kind == "run.started")
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    )
    return {workspace_id: str(run_id) for workspace_id, run_id in rows}


def _keep(project: str, key: tuple, out: tuple) -> None:
    """Keep a built project for ``TTL`` seconds, at most ``KEPT`` of them, the oldest out first."""
    now = time.monotonic()
    for k in [k for k, (_, at, _) in _CACHE.items() if now - at >= TTL]:
        del _CACHE[k]
    _CACHE.pop(project, None)
    while len(_CACHE) >= KEPT:
        del _CACHE[next(iter(_CACHE))]
    _CACHE[project] = (key, now, out)


async def stage_files(app_state, chosen: dict, made: dict, actor: Actor) -> dict[str, Any]:
    """The stages' own rerunnable files: ``{path: bytes}`` for those made, ``{path: why}`` not."""
    out: dict[str, Any] = {}
    for kind, name in STAGE_FILES:
        path = f"workspaces/{kind}/{name}"
        w, offered = chosen.get(kind), _offered(made, kind, name)
        given = None if w is None else kinds.kind_of(w.kind).results
        if given is None or not offered["available"]:
            out[path] = offered["why_not"] or f"no {NAMES[kind]} results yet"
            continue
        try:
            with results.reading(w.id, made[kind].get("run_id")):
                out[path] = await given.file(app_state, w, actor, name, made[kind]) or "not made"
        except Exception as error:  # noqa: BLE001 - one file failing leaves the rest
            out[path] = f"could not be made: {type(error).__name__}"
    return out


def _ws(w: Any) -> dict[str, Any] | None:
    return None if w is None else {"id": str(w.id), "kind": w.kind, "name": w.name}


# ---- building the page --------------------------------------------------------------------------


def build(chosen: dict[str, Any], joined: dict, made: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failed: list[dict[str, Any]] = [
        {"what": f"the {NAMES[k]} stage", "error": m["failed"]}
        for k, m in made.items() if m.get("failed")]  # fmt: skip

    def part(what: str, make, fallback):
        return guard.call(what, make, fallback, failed)

    handovers = part("the handovers", lambda: _handovers(chosen, joined, made), [])
    columns = part("the columns", lambda: _columns(made), {"rows": [], "not_columns": []})
    breaks = part("what does not carry", lambda: _breaks(made, handovers, columns), [])
    report = part("the report", lambda: _report(made, breaks), {})
    return {
        "schema": SCHEMA,
        # a bench arm made with one mechanism off says so first, with the check it lacked
        "ablation": None
        if (marked := ablation.label()) is None
        else {"label": marked, "limitation": ablation.limitation()},
        "working": any(m.get("working") for m in made.values()),
        "stages_made": [k for k in ORDER if _has(made, k)],
        "stages_missing": [
            {"kind": k, "name": NAMES[k], "why": _why_missing(k, chosen, made)}
            for k in ORDER
            if not _has(made, k)
        ],  # fmt: skip
        "first_screen": part("the first screen", lambda: _first(made, breaks, chosen), None),
        "flow": part("the stages", lambda: _stages(chosen, joined, made), []),
        "handovers": handovers,
        "links_not_in_the_line": joined.get("others") or [],
        "columns": columns,
        "hypotheses": part("the hypotheses", lambda: _hypotheses(made), []),
        "limitations": part("the limitations", lambda: _limitations(made), {}),
        "lineage": part("the lineage", lambda: _lineage(chosen, made), {}),
        "breaks": breaks,
        "report": report,
        "effort": part("the effort", lambda: _effort(made), {}),
        "take_away": FILES
        + [
            {
                "name": f"workspaces/{k}/{n}",
                "inside": "research.zip",
                "stage": k,
                **_offered(made, k, n),
            }
            for k, n in STAGE_FILES
        ],  # fmt: skip
        "failed": failed,
    }


def _offered(made: dict, kind: str, name: str) -> dict[str, Any]:
    """Whether a stage's own file can go into research.zip, which never carries rows of the data:
    a file the stage does not say is free of them stays out, named."""
    if not _has(made, kind):
        return {"available": False, "why_not": f"no {NAMES[kind]} results yet"}
    f = next((f for f in _ov(made, kind).get("take_away") or [] if f.get("name") == name), None)
    if f is None:
        return {"available": False, "why_not": f"{NAMES[kind]} does not offer {name}"}
    if f.get("available") is False:
        return {"available": False, "why_not": f.get("why_not") or "not made"}
    if f.get("holds_rows") is not False:
        why = (
            "it holds rows of the data"
            if f.get("holds_rows")
            else "the stage does not say whether it holds rows of the data"
        )
        return {
            "available": False,
            "why_not": f"{why}: take it from the {NAMES[kind]} Workspace, "
            "which checks who may read them",
        }
    return {"available": True, "why_not": None}


def _has(made: dict, kind: str) -> bool:
    m = made.get(kind)
    return bool(m and not m.get("failed") and (m.get("overview") or m.get("first_screen")))


def _why_missing(kind: str, chosen: dict, made: dict) -> str:
    if chosen.get(kind) is None:
        return f"no Run of {NAMES[kind]} has started yet"
    m = made.get(kind) or {}
    if m.get("failed"):
        return "its results could not be read just now: read again, or open the Workspace"
    if m.get("working"):
        return "its results are still being made: read again in a moment"
    return "it has not gathered results yet"


def _ov(made: dict, kind: str) -> dict[str, Any]:
    return (made.get(kind) or {}).get("overview") or {}


def _fs(made: dict, kind: str) -> dict[str, Any]:
    m = made.get(kind) or {}
    return m.get("first_screen") or _ov(made, kind).get("first_screen") or {}


def _takeaways(made: dict, kind: str) -> list[dict[str, Any]]:
    return [{**t, "stage": kind} for t in _ov(made, kind).get("takeaways") or []]


def _rows(made: dict, kind: str, key: str) -> list[dict[str, Any]]:
    a = next((a for a in _ov(made, kind).get("analyses") or [] if a.get("key") == key), None)
    return list((a or {}).get("rows") or [])


def _cell(stage: str, of: str | None = None, /, row: dict[str, Any] | None = None,
          field: str | None = None, **where: Any) -> dict[str, Any]:  # fmt: skip
    """A cell of a stage: its analysis ``of``, the row ``where`` (``row`` for keys Python would
    take as another argument, such as ``field``), its ``field``. Without ``of`` the field is a path
    in the stage's overview."""
    cell: dict[str, Any] = {"stage": stage}
    if of:
        cell["analysis"] = of
    if field:
        cell["field"] = field
    where = {**(row or {}), **where}
    if where:
        cell["where"] = where
    return cell


def _none(stage: str, why: str) -> dict[str, Any]:
    """The stage records no such cell: said, so no cell is empty and none points at nothing."""
    return {"stage": stage, "not_recorded": why}


def _first(made: dict, breaks: list[dict], chosen: dict) -> dict[str, Any]:
    q = _ov(made, "question").get("headline") or {}
    e, efs = _ov(made, "execution"), _fs(made, "execution")
    furthest = next((k for k in reversed(ORDER) if _has(made, k)), None)
    answers = efs.get("answer") or []
    answers = answers if isinstance(answers, list) else [answers]
    level = efs.get("level") or (e.get("use") or {}).get("level")
    sealed = (e.get("headline") or {}).get("sealed_opened")
    ceilings = (e.get("use") or {}).get("ceilings") or []
    not_for = [r for c in ceilings for r in c.get("reasons") or []]
    if sealed is False:
        not_for.insert(0, "a confirmed claim: the sealed rows were never opened, so every number "
                          "comes from rows the work had already seen")  # fmt: skip
    usable = efs.get("usable_for") or level
    loud = [b for b in breaks if b.get("importance", 0) >= 5]  # every one is in the breaks
    return {
        "question": q.get("question"),
        "why_it_matters": q.get("why_it_matters"),
        "decides": q.get("decides"),
        "answer": answers,
        "in_words": [a.get("in_words") for a in answers if isinstance(a, dict)],
        "answered": bool(answers),
        "level": level if answers else None,
        "why_not_answered": None if answers else (
            "Execution has not answered yet" if furthest != "execution"
            else "Execution ran but gave no answer"),
        "why": [t["text"] for t in _takeaways(made, "execution") if t.get("importance", 0) >= 4],
        "usable_for": None if usable is None else f"{usable}: a lead to test again"
        if usable == "exploration" else usable,
        "not_usable_for": not_for,
        "furthest_stage": furthest,
        "most_important": loud[:LEAD],
        "also_important": loud[LEAD:],
        "stages": [{"kind": k, "name": NAMES[k], "workspace": _ws(chosen.get(k)),
                    "made": _has(made, k), "what_it_is": _fs(made, k).get("what_it_is"),
                    "usable_for": _fs(made, k).get("usable_for")} for k in ORDER],
    }  # fmt: skip


def _stages(chosen: dict, joined: dict, made: dict) -> list[dict[str, Any]]:
    out = []
    for i, kind in enumerate(ORDER):
        ov, fs = _ov(made, kind), _fs(made, kind)
        came = joined.get((ORDER[i - 1], kind), []) if i else []
        went = joined.get((kind, ORDER[i + 1]), []) if i + 1 < len(ORDER) else []
        out.append({
            "kind": kind, "name": NAMES[kind], "workspace": _ws(chosen.get(kind)),
            "made": _has(made, kind), "working": bool((made.get(kind) or {}).get("working")),
            "received": [_link(x) for x in came],
            "did": (ov.get("headline") or {}).get("work"),
            "headline": ov.get("headline"),
            "concluded": fs.get("most_important") or [],
            "usable_for": fs.get("usable_for"),
            "handed": [_link(x) for x in went],
            "take_away": ov.get("take_away") or [],
            "journey": ov.get("journey") or [],
        })  # fmt: skip
    return out


def _link(item: dict[str, Any]) -> dict[str, Any]:
    decision = item.get("decision") or {}
    return {
        "link": item.get("id"), "status": item.get("status"),
        "status_text": item.get("status_text"), "why": item.get("message"),
        "from": (item.get("source") or {}).get("kind"),
        "to": (item.get("target") or {}).get("kind"),
        "items": [{k: i.get(k) for k in ("object_id", "kind", "version", "current_version",
                                         "summary")} for i in item.get("items") or []],
        "approved": decision.get("approved_items"), "conditions": decision.get("conditions"),
        "comments": decision.get("comments"),
    }  # fmt: skip


def _state(row: dict[str, Any]) -> str:
    for key in ("state", "status", "change"):
        if row.get(key) is not None:
            return _STATES.get(str(row[key]).lower(), "unclear")
    return "unclear"


def _row(kind: str, what: str, given: Any, given_by: dict, taken: Any, received_by: dict | None,
         state: str, why: str | None = None) -> dict[str, Any]:  # fmt: skip
    return {"kind": kind, "what": what, "given": given, "given_by": given_by, "received": taken,
            "received_by": received_by, "state": state, "why": why,
            "evidence_from": given_by, "evidence_to": received_by}  # fmt: skip


def _short(x: Any, n: int = 400) -> Any:
    text = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    return text if len(text) <= n else text[: n - 1] + "…"


def _quantities(cell: dict[str, Any]) -> set[str]:
    """What a cell holds, by name: its field, the field a comparison row names, the name of a
    count after its design, the part of a split."""
    where = cell.get("where") or {}
    names = {str(cell.get("field") or "")}
    names |= {str(where[k]) for k in ("field", "part") if isinstance(where.get(k), str)}
    if isinstance(what := where.get("what"), str):
        names.add(what.rsplit(":", 1)[-1])
    return {n.strip().lower() for n in names if n}


def _scope(cell: dict[str, Any]) -> str | None:
    """What a cell is of: its design, its result's design, the design a count is named after, or
    the item it names; None when it names none."""
    where = cell.get("where") or {}
    if where.get("design") is not None:
        return str(where["design"])
    if isinstance(where.get("result"), str):
        return where["result"].split("/", 1)[0]
    if isinstance(where.get("what"), str) and ":" in where["what"]:
        return where["what"].split(":", 1)[0]
    return None if where.get("id") is None else str(where["id"])


def _anchors(t: dict[str, Any]) -> tuple[set[str], set[str]]:
    """What a point shares with another that states the same fact: its words, each cell it stands
    on (with its stage, so the ids, columns and hypothesis the cell names are part of it), and the
    subjects of those cells, each with what the cell is of (one design's power is not another's)."""
    text = " ".join(str(t.get("text") or "").split()).lower()
    cells, subjects = {f"text:{text}"}, set()
    for c in t.get("basis") or []:
        if not isinstance(c, dict) or c.get("not_recorded"):
            continue
        c = {"stage": t.get("stage"), **c}
        cells.add("cell:" + json.dumps(c, sort_keys=True, default=str))
        names, of = _quantities(c), _scope(c)
        subjects |= {(s, of) for s, held in _SUBJECTS.items() if names & held}
    return cells | {f"subject:{s}@{of}" for s, of in subjects}, {s for s, _ in subjects}


def _source(t: dict[str, Any]) -> tuple:
    """Where a point was written: a stage's own takeaways, one handover, or the column check.
    Two points of one source are two facts: each source writes a fact once."""
    if t.get("handover"):
        return ("handover", t["handover"])
    return (t.get("kind") if t.get("kind") == "forbidden_column" else "takeaway", t.get("stage"))


def _merge(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The points that state the same fact as one: two points of different sources join when they
    share an anchor (the same words, the same cell of a stage, a cell on the same subject of the
    same design), never from a pattern of their words, and two groups join only when no source is
    in both: a group holds one point of each source at most. A stage's own sentence leads, else
    the handover row; ``said_by`` keeps every wording with its stage and its cells."""
    items = [t for t in items if " ".join(str(t.get("text") or "").split())]
    up = list(range(len(items)))
    sources = [{_source(t)} for t in items]

    def root(i: int) -> int:
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    held = [_anchors(t) for t in items]
    by: dict[str, list[int]] = defaultdict(list)
    for i, (anchors, _) in enumerate(held):
        for a in anchors:
            by[a].append(i)
    for found in by.values():
        for n, i in enumerate(found):
            for j in found[n + 1 :]:
                a, b = root(i), root(j)
                if a != b and not sources[a] & sources[b]:
                    up[b] = a
                    sources[a] |= sources[b]
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(items)):
        groups[root(i)].append(i)
    out = []
    for members in groups.values():
        group = [items[i] for i in members]
        lead = max(group, key=lambda t: (t.get("importance", 0), "handover" not in t))
        shared = Counter(x for i in members for x in held[i][1])
        about = sorted(x for x, n in shared.items() if n > 1)
        said = {(t.get("stage"), t.get("text")): t for t in group}
        stages = {s for t in group for s in (t.get("stage"), t.get("from")) if s}
        cells = [c for t in group for c in t.get("basis") or []]
        basis = list({json.dumps(c, sort_keys=True, default=str): c for c in cells}.values())
        out.append({
            **lead, "about": about[0] if about else None, "basis": basis or None,
            "cross_stage": len(stages) > 1,
            "stages": [k for k in ORDER if k in stages],
            "handovers": sorted({t["handover"] for t in group if t.get("handover")}),
            "said_by": [{"stage": s, "text": x, "importance": t.get("importance"),
                         "basis": t.get("basis")} for (s, x), t in said.items()],
        })  # fmt: skip
    return out


def _loudest(t: dict[str, Any]) -> tuple:
    """What does not carry between stages first, over the most stages, then nearest the answer."""
    last = max((ORDER.index(s) for s in t.get("stages") or []), default=0)
    return (-t.get("importance", 0), not t.get("cross_stage"), -len(t.get("stages") or []), -last)


def _versions(between: list[dict]) -> list[dict[str, Any]]:
    out = []
    for item in between:
        for i in item.get("items") or []:
            pinned, now = i.get("version"), i.get("current_version")
            if now is None or pinned is None:
                continue
            same = int(now) == int(pinned)
            out.append(_row(
                "version", f"{i.get('kind')} {i.get('object_id')}", pinned,
                {"stage": item["source"].get("kind"), "link": item.get("id"), "field": "version"},
                now, {"stage": item["target"].get("kind"), "field": "current_version"},
                "kept" if same else "changed",
                None if same else f"the link pinned version {pinned}; the source holds version "
                                  f"{now} now: what this page shows of it is newer than what was "
                                  "handed"))  # fmt: skip
    return out


def _columns_passed(made: dict) -> dict[str, dict[str, Any]]:
    """The columns the question passes on, each with its check of time: its structured list."""
    return {str(r["key"])[5:]: r for r in _rows(made, "question", "feasibility")
            if str(r.get("key") or "").startswith("time:")}  # fmt: skip


def _names(value: Any) -> list[str]:
    """Whole names from a list, or from a list written as text."""
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value]
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def _rule_rows(made: dict) -> list[dict[str, Any]]:
    """Each rule Dataset gives with what Question did with it."""
    d, out = _ov(made, "data"), []
    passed = _columns_passed(made)
    looks = _rows(made, "question", "looks")
    hyps = _rows(made, "question", "hypotheses")
    main = next((h for h in hyps if h.get("main")), hyps[0] if hyps else {})
    feas = {r.get("key"): r for r in _rows(made, "question", "feasibility")}
    for i, r in enumerate((d.get("use") or {}).get("rules") or []):
        kind, cols = r.get("kind"), _names(r.get("columns"))
        given_by = _cell("data", field=f"use.rules[{i}].rule")
        if kind == "forbidden_column":
            used = [c for c in cols if c in passed]
            if used:
                by = _cell("question", "feasibility", key=f"time:{used[0]}", field="met")
                why = "a column known only after the outcome was passed on"
            elif "columns" in feas:
                by = _cell("question", "feasibility", key="columns", field="text")
                why = None
            else:
                by = _none("question", "it lists no columns")
                why = "the question lists no columns it passes on"
            out.append(_row("rule", f"forbidden: {', '.join(cols)}", r.get("rule"), given_by,
                            f"passed on by the question: {', '.join(used)}" if used
                            else "not used by the question", by,
                            "changed" if used else "kept", why))  # fmt: skip
        elif kind == "sealed_part":
            confirm = main.get("confirm_on")
            by = (
                _cell("question", "hypotheses", id=main.get("id"), field="confirm_on")
                if "confirm_on" in main
                else _none("question", "no hypothesis names the rows that confirm it")
            )
            held = "rows_kept_aside" in (d.get("headline") or {})
            out.append(_row("sample", "the sealed rows, read once to confirm",
                            d["headline"]["rows_kept_aside"] if held else r.get("rule"),
                            _cell("data", field="headline.rows_kept_aside") if held else given_by,
                            confirm, by, "kept" if confirm else "unclear",
                            None if confirm
                            else "the question names no rows to confirm on"))  # fmt: skip
        elif kind == "keep_row_order" and "order" in feas:
            met = feas["order"]
            out.append(_row("rule", "keep_row_order", r.get("rule"), given_by, met.get("text"),
                            _cell("question", "feasibility", key="order", field="text"),
                            "kept" if met.get("met") else "changed"))  # fmt: skip
        else:
            look = next((x for x in looks if cols and set(cols) <= set(_names(x.get("columns")))),
                        None)  # fmt: skip
            by = (
                _cell("question", "looks", id=look.get("id"), field="columns")
                if look
                else _none("question", "no field of its results states this rule")
            )
            out.append(_row("rule", f"{kind}: {', '.join(cols) or '-'}", r.get("rule"), given_by,
                            f"read in {look.get('id')}" if look else None, by, "unclear",
                            ("its looks read the column, but " if look else "")
                            + "no field of the question states this rule"))  # fmt: skip
    return out


def _column_rows(made: dict) -> list[dict[str, Any]]:
    """Each column's time against the outcome: what Dataset knows, and what Question passed on."""
    passed, out = _columns_passed(made), []
    d = _ov(made, "data")
    outcomes = {c for r in (d.get("use") or {}).get("rules") or [] if r.get("kind") == "outcome"
                for c in _names(r.get("columns"))}  # fmt: skip
    said = {True: "known before the outcome", False: "known only after the outcome",
            None: "Dataset does not know when it is known"}  # fmt: skip
    listed = d.get("columns") or []
    held = {c.get("name"): (i, c.get("known_before_outcome")) for i, c in enumerate(listed)}
    for name in [*held, *(n for n in passed if n not in held)]:
        check = passed.get(name)
        i, known = held.get(name, (None, None))
        given = None if i is None else said.get(known, str(known))
        if i is None:
            given_by = _none("data", "it holds no such column")
        elif "known_before_outcome" in listed[i]:
            given_by = _cell("data", field=f"columns[{i}].known_before_outcome")
        else:
            given_by = _none("data", "it does not say when this column is known")
        if check is None:
            why = (
                "it is the outcome, not an input"
                if name in outcomes
                else "the question does not pass this column on"
            )
            out.append(_row("column_time", name, given, given_by, None, _none("question", why),
                            "not taken up", why))  # fmt: skip
            continue
        met, why = check.get("met"), None
        state = "check passed" if met else "check failed"
        if met and known is False:
            state = "check failed"
            why = "Dataset marks it known only after the outcome; the question passed it as known "
            why += "before"
        elif met and known is None and held:
            state = "unclear"
            why = "Dataset has no such column" if i is None else str(said[None])
            why += ": the question passed it as known before"
        out.append(_row("check", check.get("text") or name, given, given_by,
                        "passed" if met else "failed",
                        _cell("question", "feasibility", key=f"time:{name}", field="met"),
                        state, why))  # fmt: skip
    return out


def _data_to_question(made: dict) -> list[dict[str, Any]]:
    d, q = _ov(made, "data"), _ov(made, "question")
    use, out = d.get("use") or {}, _rule_rows(made)
    limits = [x.get("text") if isinstance(x, dict) else str(x)
              for x in (q.get("use") or {}).get("limits") or []]  # fmt: skip
    for i, lim in enumerate(use.get("limits") or []):
        text = (lim.get("text") if isinstance(lim, dict) else str(lim)) or ""
        at = next((j for j, x in enumerate(limits) if text and text[:60] in (x or "")), None)
        why = (
            "the question does not repeat it: it may still reach Design through the data handoff"
            if at is None
            else None
        )
        by = (
            _none("question", "none of its limits repeats it")
            if at is None
            else _cell("question", field=f"use.limits[{at}]")
        )
        out.append(_row("limitation", _short(text, 160),
                        lim.get("kind") if isinstance(lim, dict) else None,
                        _cell("data", field=f"use.limits[{i}]"),
                        None if at is None else "carried", by,
                        "unclear" if at is None else "kept", why))  # fmt: skip
    considered = _rows(made, "question", "considered")
    for i, s in enumerate((d.get("next") or {}).get("questions") or []):
        head = (s.get("text") or "")[:40]
        got = next((c for c in considered if head and head in str(c.get("text") or "")), None)
        by = (
            _cell("question", "considered", id=got.get("id"), field="text")
            if got
            else _none("question", "no question or candidate it weighed repeats it")
        )
        out.append(_row("suggestion", _short(s.get("text"), 200), s.get("label"),
                        _cell("data", field=f"next.questions[{i}].text"),
                        "weighed" if got else None, by,
                        "kept" if got else "not taken up"))  # fmt: skip
    rules = [x.get("kind") for x in use.get("rules") or []]
    head_ = d.get("headline") or {}
    for r in _rows(made, "question", "feasibility"):
        key = str(r.get("key") or "")
        if key.startswith("time:"):
            continue  # with its column, below
        given, given_by = None, _none("data", "no field of its results states this")
        if key == "columns" and d.get("columns"):
            given, given_by = f"{len(d['columns'])} columns", _cell("data", field="columns")
        elif key == "unseen" and "rows_kept_aside" in head_:
            given = head_["rows_kept_aside"]
            given_by = _cell("data", field="headline.rows_kept_aside")
        elif key == "order" and "keep_row_order" in rules:
            at = rules.index("keep_row_order")
            given = use["rules"][at].get("rule")
            given_by = _cell("data", field=f"use.rules[{at}].rule")
        out.append(_row("check", r.get("text") or key, given, given_by,
                        "passed" if r.get("met") else "failed",
                        _cell("question", "feasibility", key=key, field="met"),
                        "check passed" if r.get("met") else "check failed"))  # fmt: skip
    return out + _column_rows(made)


def _asked(made: dict, field: str, main: dict) -> tuple[Any, dict[str, Any]]:
    """What the question itself holds for a field Design compares: its value and its cell."""
    key = _ASKED.get(field)
    if key and key in main:
        return main.get(key), _cell("question", "hypotheses", id=main.get("id"), field=key)
    key = _DECIDES.get(field)
    decides = (_ov(made, "question").get("headline") or {}).get("decides") or {}
    if key and key in decides:
        return decides.get(key), _cell("question", field=f"headline.decides.{key}")
    return None, _none("question", f"no field of its results states the {field}; what is given is "
                                   "what Design recorded of it")  # fmt: skip


def _rival_cell(r: dict[str, Any]) -> dict[str, Any]:
    row = {k: r[k] for k in ("design", "rival", "named_in") if k in r}
    return _cell("design", "rivals", row=row, field="tested")


def _plain(x: Any) -> str:
    """A value to compare: numbers as numbers, words without case or spacing, a list as its items
    joined, a code in the words of either stage."""
    if isinstance(x, list | tuple):
        x = ", ".join(map(str, x))
    try:
        return repr(float(x))
    except (TypeError, ValueError):
        text = " ".join(re.sub(r"[_]+", " ", str(x)).split()).lower().rstrip(".")
        return _SAME.get(text, text)


def _or_blank(x: Any) -> Any:
    return "" if x is None else x


def _empty(x: Any) -> bool:
    return x is None or x == "" or x == []


def _as_given(field: str, own: Any) -> Any:
    """The question's own value in the form Design records it: rivals as their count, none named
    as no count (Design records none as no count too)."""
    if field == "rivals" and isinstance(own, list):
        return len(own) or None
    return own


def _rejudged(field: str, own: Any, held: Any) -> tuple[str, str]:
    """The question's own value against what the design holds, read from both sides."""
    own = _as_given(field, own)
    how = _JUDGED.get(field, "text")
    if _empty(own) and _empty(held):
        return "not given", "neither stage names one"
    if _empty(held):
        return "dropped", f"the question holds {own!r}; the design holds none"
    if _empty(own):
        return "added", f"the question names none; the design holds {held!r}"
    if _plain(own) == _plain(held):
        return "kept", "the same on both sides"
    if how == "count":
        return "changed", f"the question names {own}; the design holds {held}"
    if how in ("code", "number"):
        return "changed", f"the question holds {own!r}; the design holds {held!r}"
    return (
        "unclear",
        f"two texts, for a person to read: the question holds {own!r}; the design holds {held!r}",
    )


#: what Design names of the hypothesis's roles in its rivals: not a rival the question named
_ROLES = ("confounder:", "mediator:", "collider:")


def _rivals_received(made: dict, design: Any) -> list[str]:
    """The rivals a design received from the question (its input's question and hypothesis)."""
    return [str(r.get("rival")) for r in _rows(made, "design", "rivals")
            if r.get("design") == design and r.get("named_in") in ("question", "hypothesis")
            and not str(r.get("rival")).startswith(_ROLES)]  # fmt: skip


def _rivals_judged(own: list[Any], received: list[str]) -> tuple[str, str]:
    """The rivals the question named against those the design received, by their words: the
    same count with other words is for a person to read."""
    mine, theirs = {_plain(x) for x in own}, {_plain(x) for x in received}
    if not mine and not theirs:
        return "not given", "neither stage names one"
    if mine == theirs:
        return "kept", "the same rivals on both sides"
    said = f"the question names {sorted(map(str, own))}; the design received {sorted(received)}"
    if len(mine) == len(theirs):
        return "unclear", f"as many rivals, in other words, for a person to read: {said}"
    return ("dropped" if mine - theirs else "added"), said


def _question_to_design(made: dict) -> list[dict[str, Any]]:
    """Each line Design compares, against the hypothesis that line is of (its ``hypothesis``; the
    main one for a line that names none)."""
    out = []
    hyps = _rows(made, "question", "hypotheses")
    main = next((h for h in hyps if h.get("main")), {})
    by_id = {h.get("id"): h for h in hyps}
    lines = (_ov(made, "design").get("comparisons") or {}).get("question_and_design") or []
    of_design = {r.get("design"): r.get("hypothesis") for r in lines if r.get("hypothesis")}

    def hypothesis_of(hid: Any) -> dict[str, Any]:
        return main if hid is None else by_id.get(hid, {"id": hid})

    for r in lines:
        field = r.get("field") or r.get("what") or "a field"
        hyp = hypothesis_of(r.get("hypothesis"))
        own, given_by = _asked(made, field, hyp)
        copy, state, why = r.get("question"), _state(r), r.get("how_judged")
        if "not_recorded" in given_by:
            own = copy
        elif field == "rivals" and isinstance(own, list):
            # by name: a count alone may hide one rival swapped for another
            state, judged = _rivals_judged(own, _rivals_received(made, r.get("design")))
            why = f"Design recorded {copy!r} rivals; {judged}"
        elif _plain(_or_blank(_as_given(field, own))) != _plain(_or_blank(copy)):
            # what Design recorded is not what the question holds: judged again from both sides
            state, judged = _rejudged(field, own, r.get("design_holds"))
            why = f"Design recorded the question's value as {copy!r}; {judged}"
        row = {k: r[k] for k in ("design", "hypothesis", "field") if k in r}
        out.append(_row("field", field, own, given_by, r.get("design_holds"),
                        _cell("design", "question_and_design", row=row, field="design_holds"),
                        state, why))  # fmt: skip
    title = (_ov(made, "design").get("headline") or {}).get("question")
    by = (
        _cell("design", field="headline.question")
        if title
        else _none("design", "it names no question")
    )
    for h in hyps:
        if not h.get("main"):
            continue
        held = bool(title) and str(h.get("statement") or "").strip()[:80] == str(title).strip()[:80]
        out.append(_row("item", f"hypothesis {h.get('id')}", h.get("statement"),
                        _cell("question", "hypotheses", id=h.get("id"), field="statement"),
                        title, by, "kept" if held else "unclear",
                        None if held
                        else "the design does not state this hypothesis as written"))  # fmt: skip
    for r in _rows(made, "design", "rivals"):
        hyp = hypothesis_of(of_design.get(r.get("design")))
        given_by = (
            _cell("question", "hypotheses", id=hyp.get("id"), field="rival_prediction")
            if "rival_prediction" in hyp
            else _none("question", "it records no rival")
        )
        tested = bool(r.get("tested"))
        out.append(_row("rival", f"rival explanation: {_short(r.get('rival'), 200)}",
                        hyp.get("rival_prediction"), given_by,
                        "the plan tests it" if tested else "named, not tested by the plan",
                        _rival_cell(r), "kept" if tested else "dropped",
                        None if tested else f"Design names it (in {r.get('named_in')}) and plans "
                        "no run that could tell it from the hypothesis"))  # fmt: skip
    return out


def _promised(made: dict, r: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """What the plan holds of a thing Execution says was promised: its value and its cell."""
    rid = r.get("id")
    where, field = ("forks", "change") if r.get("kind") == "fork" else ("planned_outputs", "title")
    got = next((x for x in _rows(made, "design", where) if x.get("id") == rid), None)
    if got is not None:
        return got.get(field), _cell("design", where, id=rid, field=field)
    for x in _rows(made, "design", "plan_facts"):
        metrics = x.get("field") in ("primary_metric", "secondary_metrics")
        if metrics and rid in _names(x.get("value")):
            row = {"part": x.get("part"), "field": x.get("field")}
            return x.get("value"), _cell("design", "plan_facts", row=row, field="value")
    return None, _none("design", f"no cell of its results names the {r.get('kind')} {rid}")


def _answer_level(answers: Any) -> str | None:
    """The one level the answers themselves have, or None: a stage's own level is the weakest of
    all its results, so a confirmed study would read as explored because it was rehearsed first."""
    rows = answers if isinstance(answers, list) else [answers]
    levels = {a.get("level") for a in rows
              if isinstance(a, dict) and a.get("answer") != "not_answerable"}  # fmt: skip
    return levels.pop() if len(levels) == 1 else None


def _design_to_execution(made: dict) -> list[dict[str, Any]]:
    out = []
    e, de = _ov(made, "execution"), _ov(made, "design")
    comps = e.get("comparisons") or {}
    for r in comps.get("plan_and_done") or []:
        given, given_by = _promised(made, r)
        where = {k: r[k] for k in ("kind", "id") if k in r}
        out.append(_row("promise", f"{r.get('kind')} {r.get('id')}: {r.get('name')}", given,
                        given_by, r.get("state"),
                        _cell("execution", "promises", row=where, field="state"),
                        _state(r), r.get("why")))  # fmt: skip
    lock = (
        _cell("design", field="headline.lock_hash")
        if (de.get("headline") or {}).get("lock_hash")
        else _none("design", "its results hold no lock hash")
    )
    for r in _rows(made, "execution", "deviations"):
        name = next((k for k in ("what", "text") if r.get(k)), None)
        where = {k: v for k, v in r.items() if isinstance(v, (str, int)) and k != name}
        out.append(_row("plan", _short(r.get(name) if name else r, 160), "as locked", lock,
                        _short(r, 200), _cell("execution", "deviations", row=where, field=name),
                        "changed", r.get("why")))  # fmt: skip
    split = _rows(made, "design", "split_map")

    def part(word: str) -> tuple[Any, dict[str, Any]]:
        got = next((p for p in split if str(p.get("part") or "").lower().startswith(word)), None)
        if got is None:
            return None, _none("design", f"its split names no {word} rows")
        return got.get("rows"), _cell("design", "split_map", part=got.get("part"), field="rows")

    for r in _rows(made, "execution", "coverage"):
        rows, given_by = part("seal" if "seal" in str(r.get("part")) else "development")
        where = {k: r[k] for k in ("design", "member", "part") if k in r}
        out.append(_row("plan", f"planned run {r.get('member')} on {r.get('part')}",
                        None if rows is None else f"{rows} rows", given_by, r.get("status"),
                        _cell("execution", "coverage", row=where, field="status"),
                        _state(r)))  # fmt: skip
    for s in _rows(made, "execution", "sealed"):
        opened = s.get("opened")
        rows, given_by = part("seal")
        where = {k: s[k] for k in ("design",) if k in s}
        took = f"never opened: every number comes from the {s.get('development_rows')} "
        out.append(_row("sample", "the sealed rows the question asked its answer on",
                        None if rows is None else f"{rows} rows sealed", given_by,
                        "opened and read" if opened else took + "development rows",
                        _cell("execution", "sealed", row=where, field="opened"),
                        "kept" if opened else "dropped",
                        None if opened else "the answer stands on rows the work had already used; "
                        "it cannot confirm"))  # fmt: skip
    ran = {f.get("analysis"): f for f in comps.get("main_and_forks") or []}
    shown = {f.get("analysis") for f in _rows(made, "execution", "forks")}
    for f in _rows(made, "design", "forks"):
        fid = f.get("id")
        r = ran.get(fid)
        status = str((r or {}).get("status") or "")
        state = "kept"
        if r is None:
            state = "dropped"
        elif status.startswith("not testable"):
            state = "not testable"
        elif not status:
            state = "unclear"
        by = (
            _cell("execution", "forks", analysis=fid, field="status")
            if fid in shown
            else _none("execution", "no run of this alternative")
        )
        out.append(_row("plan", f"alternative {f.get('name') or fid}", f.get("change"),
                        _cell("design", "forks", id=fid, field="change"),
                        None if r is None else f"{status or 'no status'}: {r.get('conclusion')}",
                        by, state, "it ran and changed nothing: it says nothing about how sure the "
                        "answer is" if state == "not testable" else None))  # fmt: skip
    for r in _rows(made, "design", "rivals"):
        tested = bool(r.get("tested"))
        out.append(_row("rival", f"rival explanation: {_short(r.get('rival'), 200)}",
                        "planned" if tested else "named, not tested by the plan", _rival_cell(r),
                        None, _none("execution", "no field of its results names a run that tests "
                                                 "this rival"),
                        "unclear" if tested else "dropped",
                        "Execution does not say whether it ran" if tested else
                        "no planned run tests it: the result does not tell it from the "
                        "hypothesis"))  # fmt: skip
    readings = [r.get("id") for r in _rows(made, "design", "readings")]
    for r in _rows(made, "execution", "effect"):
        rule = r.get("conclusion")
        known = rule in readings
        why = (
            "the conclusion is not one of the readings the plan prepared"
            if readings
            else "the plan prepared no readings to hold it against"
        )
        by = (
            _cell("design", "readings", row={"id": rule} if known else None, field="id")
            if readings
            else _none("design", "the plan prepared no readings")
        )
        out.append(_row("rule", f"reading of {r.get('result')}", sorted(str(x) for x in readings),
                        by, rule,
                        _cell("execution", "effect", result=r.get("result"), field="conclusion"),
                        "kept" if known else "changed" if readings else "unclear",
                        None if known else why))  # fmt: skip
    d_level = (de.get("headline") or {}).get("level")
    answered = _answer_level((e.get("headline") or {}).get("answers"))
    e_level = answered or (e.get("use") or {}).get("level")
    if d_level or e_level:
        out.append(_row("field", "level of evidence", d_level,
                        _cell("design", field="headline.level") if d_level
                        else _none("design", "it states no level"), e_level,
                        _cell("execution", field="headline.answers" if answered else "use.level")
                        if e_level
                        else _none("execution", "it states no level"),
                        "kept" if d_level == e_level else "changed"))  # fmt: skip
    return out


_PAIRS = (("data", "question", _data_to_question), ("question", "design", _question_to_design),
          ("design", "execution", _design_to_execution))  # fmt: skip


def _handovers(chosen: dict, joined: dict, made: dict) -> list[dict[str, Any]]:
    out = []
    for a, b, rows_of in _PAIRS:
        given, taken = chosen.get(a), chosen.get(b)
        between = joined.get((a, b), [])
        rows = (rows_of(made) if _has(made, a) and _has(made, b) else []) + _versions(between)
        if given is None or taken is None:
            why = f"no {NAMES[a if given is None else b]} Workspace yet"
        elif not _has(made, a) or not _has(made, b):
            why = f"{NAMES[b if _has(made, a) else a]} has no results yet"
        else:
            why = None if rows else f"{NAMES[b]} names nothing it did with what it received"
        note = (
            None
            if between or given is None or taken is None
            else (
                "no accepted link joins the two Workspaces: what was handed is not on record; the "
                "rows compare their results as they stand"
            )
        )
        out.append({"from": a, "to": b, "name": f"{NAMES[a]} → {NAMES[b]}",
                    "links": [_link(x) for x in between], "joined": bool(between), "note": note,
                    "rows": rows, "counted": dict(Counter(r["state"] for r in rows)),
                    "empty": why})  # fmt: skip
    return out


def _breaks(made: dict, handovers: list[dict], columns: dict) -> list[dict[str, Any]]:
    """What does not carry, loudest first and between stages first: every importance-5 point of a
    stage, every handover row dropped, changed, failed or unclear on what a conclusion rests on,
    and a forbidden column that reached the plan or the model. A fact several stages state is one
    item, with every wording in ``said_by``."""
    out = [t for k in ORDER for t in _takeaways(made, k) if t.get("importance", 0) >= 5]
    for h in handovers:
        for r in h["rows"]:
            weight = _WEIGHT.get(r["kind"], 4)
            if r["state"] in ("dropped", "changed", "check failed") and weight:
                importance = weight
            elif r["state"] in ("unclear", "not testable") and weight:
                importance = 3
            else:
                continue
            out.append({
                "importance": importance, "kind": "handover", "stage": h["to"], "from": h["from"],
                "text": f"{h['name']}: {r['what']}: {r['state']}"
                + (f" ({r['why']})" if r.get("why") else ""),
                "basis": [r["given_by"], r["received_by"]], "handover": h["name"],
            })  # fmt: skip
    rules = (_ov(made, "data").get("use") or {}).get("rules") or []
    for c in columns.get("rows") or []:
        if c.get("forbidden") and (c.get("in_plan_as") == "feature" or c.get("entered_the_model")):
            at = next(i for i, r in enumerate(rules) if r.get("kind") == "forbidden_column"
                      and c["column"] in (r.get("columns") or []))  # fmt: skip
            out.append({
                "importance": 5, "kind": "forbidden_column", "stage": "design", "from": "data",
                "text": f"{c['column']} is forbidden ({c.get('forbidden')}) yet the plan uses it "
                        f"as {c.get('in_plan_as')}",
                "basis": [_cell("data", field=f"use.rules[{at}].rule"),
                          _cell("design", "variables", column=c["column"], field="use")],
            })  # fmt: skip
    return sorted(_merge(out), key=_loudest)


def _columns(made: dict) -> dict[str, Any]:
    """Each column of the dataset from Dataset to the model, and names the other stages read that
    are not columns of the dataset."""
    d = _ov(made, "data")
    forbidden = {
        c: r.get("rule")
        for r in (d.get("use") or {}).get("rules") or []
        if r.get("kind") == "forbidden_column"
        for c in r.get("columns") or []
    }
    outcome = {
        c
        for r in (d.get("use") or {}).get("rules") or []
        if r.get("kind") == "outcome"
        for c in r.get("columns") or []
    }
    variables = defaultdict(list)
    for v in _rows(made, "design", "variables"):
        variables[v.get("column")].append(v)
    ran = any(r.get("status") == "finished" for r in _rows(made, "execution", "coverage"))
    rows = []
    for c in d.get("columns") or []:
        name = c.get("name")
        plan = variables.get(name) or []
        use = plan[0].get("use") if plan else None
        rows.append({
            "column": name, "meaning": c.get("meaning"), "role_in_data": c.get("role"),
            "outcome": name in outcome,
            "known_before_outcome": c.get("known_before_outcome"),
            "strength": c.get("strength"),
            "strength_inside_a_part": c.get("strength_inside_a_part"),
            "holds": c.get("holds"),
            "forbidden": forbidden.get(name),
            "findings": len(c.get("found") or []), "steps": len(c.get("done") or []),
            "in_plan_as": use, "plan_timing": plan[0].get("timing") if plan else None,
            "plan_set_by": plan[0].get("by") if plan else None,
            "entered_the_model": bool(use == "feature" and ran),
            "entered_how": "a feature of the locked plan, and a planned run finished" if (
                use == "feature" and ran) else None,
            "basis": [_cell("data", field="columns", name=name)]
            + ([_cell("design", "variables", column=name)] if plan else []),
        })  # fmt: skip
    known = {r["column"] for r in rows}
    elsewhere = defaultdict(set)
    for kind in ("question", "design", "execution"):
        for a in _ov(made, kind).get("analyses") or []:
            for r in a.get("rows") or []:
                v = r.get("column")
                if isinstance(v, str) and v not in known:
                    elsewhere[v].add(f"{kind}:{a.get('key')}")
    return {"rows": rows, "count": len(rows),
            "entered_the_model": sum(r["entered_the_model"] for r in rows),
            "not_columns": [{"name": n, "read_in": sorted(w),
                             "why": "derived from a column (a flag or an encoding)"
                             if n.split("__")[0] in known else "not a column of the dataset"}
                            for n, w in sorted(elsewhere.items())],
            "empty": None if rows else "no Dataset results: the columns are not known"}  # fmt: skip


def _hypotheses(made: dict) -> list[dict[str, Any]]:
    """Each hypothesis from where it was born to its answer."""
    history = _rows(made, "question", "history")
    design = _ov(made, "design")
    title = str((design.get("headline") or {}).get("question") or "").strip()
    q_to_d = [r for r in (design.get("comparisons") or {}).get("question_and_design") or []
              if r.get("field") in ("prediction", "falsification", "smallest difference that "
                                    "matters", "direction", "answered when")]  # fmt: skip
    answers = _fs(made, "execution").get("answer") or []
    answers = answers if isinstance(answers, list) else [answers]
    out, used = [], set()
    for h in _rows(made, "question", "hypotheses"):
        hid, text = h.get("id"), str(h.get("statement") or "")
        said = [a for a in answers if isinstance(a, dict)
                and (a.get("member") == hid or a.get("hypothesis") == text)]  # fmt: skip
        used.update(id(a) for a in said)
        in_design = bool(title) and text.strip()[:80] == title[:80]
        out.append({"id": hid, "statement": text, "born": "question", "main": h.get("main"),
                    "rival": h.get("rival"), "versions": [r for r in history if r.get("id") == hid
                                                          or r.get("of") == hid],
                    "in_design": {"stated": in_design, "fields": q_to_d if in_design else []},
                    "answers": said,
                    "fate": "answered" if said else "planned, not answered yet" if in_design
                    else "not carried to the plan" if design else "not planned yet"})  # fmt: skip
    for a in answers:
        if isinstance(a, dict) and id(a) not in used:
            out.append(
                {
                    "id": a.get("member"),
                    "statement": a.get("hypothesis"),
                    "born": "unknown",
                    "answers": [a],
                    "fate": "answered, not traced to the question",
                }
            )
    return out


def _theme(text: str) -> str:
    """What a limitation is about, from its words; one no theme fits says so."""
    return next((name for name, pattern in _THEMES if re.search(pattern, text, re.I)),
                "read it as written: no theme fits")  # fmt: skip


def _scrub(text: str) -> str:
    """A limitation without the ids one stage spells out and the next leaves off, or gives as the
    number of the hypothesis ("hypothesis 1")."""
    text = re.sub(r"\bhypothesis(?:-[0-9a-f]{8,}| \d+)", "hypothesis", text.lower())
    text = re.sub(r"\b[a-z_]+-[0-9a-f]{8,}|[,#:]", " ", text)
    return " ".join(re.sub(r"\(\s*\)", " ", text).split()).replace(" )", ")")


#: ids of the record: in brackets they only point at an item, before a word they stand for it
_IDS = r"[a-z_]+-[0-9a-f]{8,}"


def _readable(text: Any) -> str:
    """A sentence of the report as a person reads it: no id of the record."""
    said = re.sub(rf" ?\((?:{_IDS}(?:, )?)+\)", "", str(text or ""))
    return re.sub(r"\b([a-z_]{3,})-[0-9a-f]{8,}", lambda m: f"the {m[1].replace('_', ' ')}", said)


def _limitations(made: dict) -> dict[str, Any]:
    """Every limitation once: Execution's list names where each was born; the others add what it
    does not hold. One a later stage carries without its ids is the same one: it keeps both
    wordings. Two of the same stage that differ only in ids stay two."""
    rows: list[dict[str, Any]] = []
    exact: dict[str, dict[str, Any]] = {}
    later: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(born: str, x: Any, stage: str) -> None:
        text = str((x.get("text") if isinstance(x, dict) else x) or "")
        key = " ".join(text.split()).lower()
        if not key:
            return
        same = exact.get(key)
        if same is None:
            same = next((r for r in later[_scrub(text)] if stage not in r["held_by"]), None)
            if same is not None:
                other = {"stage": stage, "text": text}
                same["other_wording"] = [*same.get("other_wording", []), other]
        if same is not None:
            exact[key] = same
            if stage not in same["held_by"]:
                same["held_by"].append(stage)
            return
        row = {
            "text": text,
            "born": born,
            "source": x.get("source") if isinstance(x, dict) else None,
            "kind": x.get("kind") if isinstance(x, dict) else None,
            "carried_to": stage,
            "held_by": [stage],
            "theme": _theme(text),
        }
        rows.append(row)
        exact[key] = row
        later[_scrub(text)].append(row)

    for x in (_ov(made, "execution").get("use") or {}).get("limits") or []:
        source = x.get("source") if isinstance(x, dict) else None
        add(_BORN.get(str(source), "execution"), x, "execution")
    for kind in ("design", "question", "data"):
        for x in (_ov(made, kind).get("use") or {}).get("limits") or []:
            add(kind, x, kind)
        for x in (made.get(kind) or {}).get("limitations") or []:
            add(kind, x, kind)
    themes: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        r["held_by"].sort(key=ORDER.index)
        themes[r["theme"]].append(i)
    return {
        "rows": rows,
        "count": len(rows),
        "by_stage": dict(Counter(r["born"] for r in rows)),
        "by_theme": {k: {"count": len(v), "rows": v} for k, v in sorted(themes.items())},
        "reached_the_end": sum(r["carried_to"] == "execution" for r in rows),
    }


def _matches(made: dict, cell: dict[str, Any]) -> list[dict[str, Any]]:
    where = cell.get("where") or {}
    return [r for r in _rows(made, "execution", cell.get("analysis") or "")
            if all(k in r and str(r[k]) == str(v) for k, v in where.items())]  # fmt: skip


def _lookup(made: dict, cell: dict[str, Any]) -> dict[str, Any] | None:
    """The row of Execution a cell names by every key of its ``where``; none when no row, or more
    than one, fits: a number is never read from a neighbour."""
    found = _matches(made, cell)
    return found[0] if len(found) == 1 else None


def _maker(cell: dict[str, Any]) -> str:
    """Who made a number: a planned run, the plan, an exploration, the review, or the seal."""
    field = str(cell.get("field") or "")
    if field in _PLANNED or field.startswith("expected_"):
        return "plan"
    return _MAKERS.get(str(cell.get("analysis")), "run")


def _version_link(made: dict, run: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """The data version the run read, against the versions Dataset holds. Equal row counts are said
    and prove nothing."""
    d = _ov(made, "data")
    dh = d.get("headline") or {}
    keys = ("data_version", "data_version_id", "dataset_version", "version_id")
    heads = [run] + [_ov(made, k).get("headline") or {} for k in ("execution", "design")]
    used = next((h[k] for h in heads for k in keys if h.get(k)), None)
    kept = (d.get("comparisons") or {}).get("clean_versions")
    own = {str(v[k]) for v in (kept if isinstance(kept, list) else [])
           for k in ("id", "tier2_sha256") if v.get(k)}  # fmt: skip
    own |= {str(dh[k]) for k in (*keys, "source") if dh.get(k)}
    said = {"used": used, "dataset_holds": sorted(own), "run_rows": run.get("version_rows"),
            "dataset_rows": dh.get("rows")}  # fmt: skip
    if used is None:
        same = dh.get("rows") is not None and dh.get("rows") == run.get("version_rows")
        why = "no stage's results name the data version the run read; " + (
            "the row counts agree, which does not prove it"
            if same
            else "the row counts do not settle it"
        )
        return False, {**said, "why": why}
    if str(used) not in own:
        return False, {**said, "why": f"the run read {used}, which is not a version Dataset holds"}
    return True, said


def _lineage(chosen: dict, made: dict) -> dict[str, Any]:
    """Each number of Execution back to its source, link by link. A number no planned run made says
    what made it and has the chain of that; a link that is not on record is missing, with why."""
    numbers = [_chain(made, t, cell) for t in _takeaways(made, "execution")
               for cell in t.get("basis") or [] if isinstance(cell, dict)]  # fmt: skip
    version = (_ov(made, "question").get("headline") or {}).get("data_version")
    return {
        "numbers": numbers,
        "count": len(numbers),
        "complete": sum(not n["missing"] for n in numbers),
        "made_by": dict(Counter(n["made_by"] for n in numbers)),
        "missing_links": dict(Counter(m for n in numbers for m in n["missing"])),
        "question_data_version": version,
        "empty": None if numbers else "Execution has no numbers yet",
    }


def _chain(made: dict, t: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    d, de = _ov(made, "data"), _ov(made, "design")
    dh, deh = d.get("headline") or {}, de.get("headline") or {}
    found, field, maker = _matches(made, cell), cell.get("field"), _maker(cell)
    row = found[0] if len(found) == 1 else {}
    chain: list[tuple[str, bool, dict[str, Any]]] = []

    def add(step: str, ok: Any, value: dict[str, Any], why: str | None = None) -> None:
        chain.append((step, bool(ok), value if ok or why is None else {**value, "why": why}))

    def done() -> dict[str, Any]:
        return {
            "text": t.get("text"),
            "importance": t.get("importance"),
            "made_by": maker,
            "how_made": _HOW_MADE[maker],
            "chain": [{"step": s, **v} for s, ok, v in chain if ok],
            "missing": [s for s, ok, _ in chain if not ok],
            "why_missing": {s: v for s, ok, v in chain if not ok},
        }

    add("the result", row and field in row,
        {"analysis": cell.get("analysis"), "where": cell.get("where"), "field": field,
         "value": row.get(field)},
        f"the row holds no {field}" if row
        else f"{len(found)} rows fit the cell, not one")  # fmt: skip
    if maker == "review":
        add("the review", row.get("seq") is not None,
            {"round": row.get("round"), "record_seq": row.get("seq"), "model": row.get("model"),
             "read_at": row.get("stage"),
             "covers_current_work": row.get("covers_current_work")})  # fmt: skip
        add("what it read", row.get("on"), {"on": row.get("on")})
        return done()
    # a row without its design names the result it was worked out from: that result names it
    parent = row if row.get("design") else next(
        (r for r in _rows(made, "execution", "effect")
         if row.get("result") and r.get("result") == row["result"]), {})  # fmt: skip
    design, on = parent.get("design"), parent.get("part")
    planned = [r for r in _rows(made, "execution", "coverage") if r.get("design") == design]
    runs = [r for r in planned if design and (not on or r.get("part") == on)]
    run = runs[0] if len(runs) == 1 else {}
    if maker == "run":
        keys = ("member", "part", "record_seq", "result_sha256", "code_check")
        add("the run", run, {k: run.get(k) for k in keys},
            f"{len(runs)} runs fit this number, not one")  # fmt: skip
    if maker == "exploration":
        keys = ("purpose", "planned", "same_on_a_rerun")
        add("the exploration", row.get("number") is not None,
            {"record_seq": row.get("number"), **{k: row.get(k) for k in keys}})  # fmt: skip
    if maker == "seal":
        add("the seal", row.get("how_sealed"),
            {"how_sealed": row.get("how_sealed"), "opened": row.get("opened")})  # fmt: skip
    locked = bool(design) and str(design) == str(deh.get("design_id"))
    add("the plan", locked,
        {"design": design, "lock_hash": deh.get("lock_hash") if locked else None},
        "the plan this number names is not the one Design shows" if design
        else "the row names no plan")  # fmt: skip
    member = row.get("member") or parent.get("member") or run.get("member")
    hyp = next((h for h in _rows(made, "question", "hypotheses")
                if member and h.get("id") == member), None)  # fmt: skip
    add("the question", hyp, {"hypothesis": member, "question": (hyp or {}).get("question")},
        "the hypothesis is not one the Question stage holds" if member
        else "neither the row nor its run names a hypothesis")  # fmt: skip
    if maker == "plan":
        return done()
    if maker != "seal":
        by: dict[str, list[Any]] = defaultdict(list)
        for v in _rows(made, "design", "variables"):
            by[str(v.get("use"))].append(v.get("column"))
        add("the columns", locked and by["feature"],
            {"features": by["feature"], "outcome": by["outcome"], "excluded": by["excluded"],
             "cell": _cell("design", "variables", use="feature", field="column")},
            "the plan on record names no features")  # fmt: skip
    proven, version = _version_link(made, run)
    chain.append(("the data version", proven, version))
    steps = ((d.get("comparisons") or {}).get("cleaning") or {}).get("what") or {}
    now = {} if proven else {
        "proven": False,
        "note": "what Dataset holds now: the version the run read is not on record"}  # fmt: skip
    added = [{k: s.get(k) for k in ("step", "kind", "columns")} for s in steps.get("added") or []]
    add("the cleaning steps", steps, {**now, "added": added}, "Dataset compares no versions")
    add("the source file", dh.get("source"),
        {**now, "source": dh.get("source"), "collected_by": dh.get("collected_by")},
        "Dataset names no source")  # fmt: skip
    return done()


_IMRAD = (
    ("introduction", "question", "Why this question, and what is known"),
    ("methods", "data", "The data"),
    ("methods", "design", "The plan, locked before the result"),
    ("results", "execution", "What the run found"),
    ("discussion", None, "What does not carry, and what it may be used for"),
)


def _sentence(text: Any, source: dict[str, Any]) -> dict[str, Any]:
    return {"text": text, "source": source, "unsourced": not source.get("basis")}


def _report(made: dict, breaks: list[dict]) -> dict[str, Any]:
    """An IMRaD draft: each stage's own written report when it has one, else its takeaways; the
    introduction adds what the papers kept say. A sentence with no basis is marked."""
    sections: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for section, kind, title in _IMRAD:
        if kind is None:
            sentences = [_sentence(b["text"], {"stage": b.get("stage"), "basis": b.get("basis")})
                         for b in breaks]  # fmt: skip
        else:
            written = _ov(made, kind).get("report")
            if isinstance(written, dict) and written.get("sections"):
                sentences = [_sentence(s.get("text"), {"stage": kind, "report": True,
                                                       "basis": s.get("basis"),
                                                       "not_found": s.get("not_found")})
                             for part in written["sections"].values() for s in part]  # fmt: skip
            else:
                sentences = [_sentence(t.get("text"), {"stage": kind, "basis": t.get("basis"),
                                                       "importance": t.get("importance")})
                             for t in _takeaways(made, kind)]  # fmt: skip
            if kind == "question":
                sentences += [_sentence(
                    f"{r.get('study')}: {r.get('claim')} ({r.get('direction')}; risk of bias "
                    f"{r.get('risk_of_bias')}; applies {r.get('applies')})",
                    {"stage": "question", "basis": [_cell("question", "evidence_matrix",
                                                          study=r.get("study"), field="claim")],
                     "paper": r.get("doi") or r.get("study")})
                    for r in _rows(made, "question", "evidence_matrix")]  # fmt: skip
        sections[section].append(
            {
                "title": title,
                "stage": kind,
                "sentences": sentences,
                "unsourced": sum(s["unsourced"] for s in sentences),
                "empty": None if sentences else "nothing to say yet",
            }
        )
    all_s = [s for parts in sections.values() for p in parts for s in p["sentences"]]
    return {
        "sections": dict(sections),
        "sentences": len(all_s),
        "unsourced": sum(s["unsourced"] for s in all_s),
    }


def _effort(made: dict) -> dict[str, Any]:
    stages, by = [], Counter()
    for kind in ORDER:
        ov = _ov(made, kind)
        effort = ov.get("effort") or (ov.get("headline") or {}).get("effort") or {}
        decided = Counter()
        for t in ov.get("takeaways") or []:
            d = t.get("decided")
            if not d:
                continue
            text = json.dumps(d, ensure_ascii=False, default=str).lower()
            who = "agent" if ("agent" in text or "assistant" in text) else "person" if (
                "researcher" in text or "person" in text or (isinstance(d, dict) and d.get("by"))
            ) and "no person" not in text else "not recorded"  # fmt: skip
            if text.startswith(('"set by platform', '"set by standard')):
                who = "platform"  # its reason may name a person who did not decide it
            decided[who] += 1
        for c in _rows(made, kind, "choices"):
            s = str(c.get("set_by") or "")
            decided["agent" if "agent" in s else "platform" if s in ("platform", "standard")
                    else "person" if s else "not recorded"] += 1  # fmt: skip
        by.update(decided)
        looks = sum(int(j.get("read_the_outcome") or 0) for j in ov.get("journey") or [])
        stages.append(
            {
                "stage": kind,
                "work": (ov.get("headline") or {}).get("work"),
                "looks_at_the_outcome": effort.get("looks_at_the_outcome", looks),
                "decided": dict(decided),
                "models": effort.get("models") or [],
                "records": effort.get("records"),
                "from": effort.get("from"),
                "to": effort.get("to"),
                "phases": [
                    {"key": p.get("key"), "state": p.get("state"), "ran": len(p.get("ran") or [])}
                    for p in (made.get(kind) or {}).get("phases") or []
                ],
            }
        )
    return {"stages": stages, "decided": dict(by),
            "looks_at_the_outcome": sum(int(s["looks_at_the_outcome"] or 0) for s in stages),
            "models": sorted({m.get("model") for s in stages for m in s["models"]
                              if isinstance(m, dict) and m.get("model")})}  # fmt: skip


# ---- files --------------------------------------------------------------------------------------


def _csv(rows: list[dict[str, Any]]) -> bytes:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO()
    writer = csv.DictWriter(out, fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: v if isinstance(v, (str, int, float)) or v is None
                         else json.dumps(v, ensure_ascii=False, default=str)
                         for k, v in r.items()})  # fmt: skip
    return out.getvalue().encode()


#: a sentence on what a handover carried
_HANDED = re.compile(r"(Dataset|Question|Design) → ")


def _md(page: dict[str, Any]) -> bytes:
    fs = page.get("first_screen") or {}
    out = ["# Research package", ""]
    if marked := page.get("ablation"):
        out += [f"> **{marked['label']}.** {marked['limitation']}", ""]
    if fs.get("question"):
        out += [f"**Question.** {fs['question']}", ""]
    if fs.get("answered"):
        level = _answer_level(fs.get("answer")) or fs.get("level")
        for w in fs.get("in_words") or []:
            out.append(f"**Answer.** {w} (level of evidence: {level or 'not set'})")
        out.append("")
        out += [f"- Not usable for: {x}" for x in fs.get("not_usable_for") or []]
    else:
        out += [f"**Not answered yet.** {fs.get('why_not_answered')}", ""]
    for m in page.get("stages_missing") or []:
        out.append(f"- {m['name']}: {m['why']}")
    if page.get("breaks"):
        out += ["", "## What does not carry", ""]
        for b in page["breaks"]:
            out.append(f"- ({b.get('importance')}) {_readable(b['text'])}")
            out += [f"  - also said by {NAMES.get(x['stage'], x['stage'])}: {_readable(x['text'])}"
                    for x in b.get("said_by") or [] if x["text"] != b["text"]]  # fmt: skip
    for h in page.get("handovers") or []:
        out += ["", f"## Handover: {h['name']}", ""]
        if h.get("empty"):
            out.append(f"_{h['empty']}_")
        if h.get("note"):
            out.append(f"_{h['note']}_")
        out += ["| what | given | received | state | why |", "|---|---|---|---|---|"]
        out += [f"| {_readable(_cell_md(r['what']))} | {_readable(_cell_md(r['given']))} "
                f"| {_readable(_cell_md(r['received']))} | {r['state']} "
                f"| {_readable(_cell_md(r.get('why')))} |" for r in h["rows"]]  # fmt: skip
    cols = (page.get("columns") or {}).get("rows") or []
    if cols:
        out += ["", "## Columns", "", "| column | strength | forbidden | in the plan | entered |",
                "|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {c['column']} | {c.get('strength')} | {_cell_md(c.get('forbidden'))} "
            f"| {c.get('in_plan_as')} | {c.get('entered_the_model')} |"
            for c in cols
        ]
    if page.get("hypotheses"):
        out += ["", "## Hypotheses", ""]
        out += [
            f"- {_readable(h.get('statement'))}: {_readable(h.get('fate'))}"
            for h in page["hypotheses"]
        ]
    lims = (page.get("limitations") or {}).get("rows") or []
    if lims:
        out += ["", f"## Limitations ({len(lims)})", ""]
        out += [f"- [{x['theme']}] {_readable(x['text'])}" for x in lims]
    report = page.get("report") or {}
    for section, parts in (report.get("sections") or {}).items():
        out += ["", f"## {section.capitalize()}"]
        for p in parts:
            out += ["", f"### {p['title']}", ""]
            for s in p["sentences"]:
                if _HANDED.match(s["text"]):  # it has its row in the table of its handover
                    continue
                src = s.get("source") or {}
                where = NAMES.get(src.get("stage"), src.get("stage"))
                tag = f"{where}, source not recorded" if s.get("unsourced") else where
                out.append(f"- {_readable(s['text'])} [{tag}]")
            if not p["sentences"]:
                out.append(f"_{p['empty']}_")
    return "\n".join(out).encode()


def _cell_md(x: Any) -> str:
    text = (
        ""
        if x is None
        else x
        if isinstance(x, str)
        else json.dumps(x, ensure_ascii=False, default=str)
    )
    return text.replace("|", "\\|").replace("\n", " ")


def file(page: dict[str, Any], made: dict[str, Any] | None, name: str,
         extra: dict[str, Any] | None = None) -> bytes | None:  # fmt: skip
    """One file of ``take_away``; ``extra``: the stages' own files for the zip (``stage_files``)."""
    if name == "research.json":
        return results_json(page)
    if name == "report.md":
        return _md(page)
    if name == "handovers.csv":
        return _csv([{"handover": h["name"], **r} for h in page["handovers"] for r in h["rows"]])
    if name == "columns.csv":
        return _csv((page.get("columns") or {}).get("rows") or [])
    if name == "limitations.csv":
        return _csv((page.get("limitations") or {}).get("rows") or [])
    if name == "research.zip":
        files: dict[str, bytes] = {}
        for n in sorted(FILE_NAMES - {"research.zip"}):
            got = file(page, None, n)
            if got is not None:
                files[n] = got
        for kind, m in (made or {}).items():
            files[f"workspaces/{kind}/results.json"] = results_json(m)
        missing = [f"{x['name']}: {x['why']}" for x in page.get("stages_missing") or []]
        for path, got in (extra or {}).items():
            if isinstance(got, bytes):
                files[path] = got
            else:
                missing.append(f"{path}: {got}")
        if missing:
            files["NOT_INCLUDED.txt"] = ("\n".join(missing) + "\n").encode()
        sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(files.items()))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in sorted(files.items()):
                z.writestr(n, b)
            z.writestr("SHA256SUMS", sums)
        return buffer.getvalue()
    return None


def results_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=1, default=str).encode()
