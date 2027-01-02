"""The Writing Workspace: the research package an approved link handed on, and what the Workspace
recorded of the paper it writes from it.

The package is read through the link, never from a pin alone: a pin made by hand says that somebody
wants to read an object, not that a manager approved it to be written from. Everything written
names the package it rests on, by object, version and hash."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any
from uuid import UUID

from logos_paper import facts
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.datasets.personal_columns import personal_of
from management.workspace import links, objects, run_scope, runs
from management.workspace.data.lifecycle import replacement
from management.workspace.execution.service import PACKAGE, withdrawn_note
from management.workspace.models import StudyRecord, Workspace, WorkspaceInput

Json = dict[str, Any]
PAPER = "writing.paper"
#: a job of the writing: its start, what it recorded, and how it ended (``continuity.JOBS``)
STARTED, DONE, FAILED = "writing.started", "writing.done", "writing.failed"
STEP, OUTLINE, REVIEW = "writing.step", "writing.outline", "writing.review"
#: what names a package in the records of the paper, and the columns it was read without
SOURCE = (
    "object_id", "version", "title", "sha256", "link_id", "source_workspace_id", "withheld",
)  # fmt: skip
WITHHELD = "What is said here of a column marked as personal is withheld."


def ensure_writing(workspace: Workspace) -> None:
    if workspace.kind != "writing":
        raise APIError(409, "WRONG_WORKSPACE_KIND", "This route is for a Writing Workspace")


async def package_at(db: AsyncSession, project_id: UUID, object_id: str, version: int) -> Json:
    """One version of a research package of the project, its contents checked against the hashes
    it was assembled with."""
    row = await objects.creation(db, project_id, object_id, version)
    if row is None or row.object_kind != PACKAGE:
        raise APIError(404, "NOT_FOUND", "The research package was not found in this project")
    data = row.payload["data"]
    files = data["files"]
    sums = files.get("SHA256SUMS", "")
    listed = dict(line.split(maxsplit=1)[::-1] for line in sums.splitlines() if line.strip())
    # every file, as any of them may be read from here on: a changed result is no result
    binary = set(data.get("binary") or [])
    held = {"contents.json": "", "products.json": "", **files}
    if _sha256(sums) != data.get("sha256") or any(
        listed.get(name)
        != (hashlib.sha256(base64.b64decode(body)).hexdigest() if name in binary else _sha256(body))
        for name, body in held.items()
        if name != "SHA256SUMS"
    ):
        raise APIError(
            409, "PRODUCT_INTEGRITY",
            "The research package no longer matches its hash: assemble it again in Execution and "
            "link the new version",
        )  # fmt: skip
    contents = json.loads(files["contents.json"])
    versions = await _data_of(db, files)
    withheld = (await personal_of(db, project_id, versions)).withheld
    replaced = data.get("stale") or [
        "The data version" for v in versions if await replacement(db, v) is not None]  # fmt: skip
    told = _without(contents, withheld)
    if replaced:
        told = {**told, "limitations": [*(told.get("limitations") or []), {
            "source": "products", "text": f"{', '.join(replaced)} was replaced by a corrected one, "
            "which these results were not computed from."}]}  # fmt: skip
    return {
        "object_id": row.object_id,
        "version": row.version,
        "title": data.get("title"),
        "sha256": data["sha256"],
        "source_workspace_id": str(row.workspace_id),
        "withdrawn": await withdrawn_note(db, data),
        "personal": _rests_on(contents, withheld),
        "replaced": replaced,
        # those that change what a model is sent: a column the package only lists does not
        "withheld": [
            c
            for c in _naming(contents, withheld)
            if facts.sheet(_without(contents, frozenset({c}))) != facts.sheet(contents)
        ],
        "contents": told,
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def _data_of(db: AsyncSession, files: Json) -> list[DatasetVersion]:
    """The versions of the data a package was made from."""
    refs = [p.get("ref") or {} for p in json.loads(files.get("products.json", "[]"))
            if p.get("stage") == "data"]  # fmt: skip
    found = [await db.get(DatasetVersion, UUID(str(r["publication_id"])))
             for r in refs if r.get("publication_id")]  # fmt: skip
    return [v for v in found if v is not None]


#: what the platform composes itself, never from a value of a column no result is made of
_OURS = frozenset((
    "estimator", "ceiling", "trace", "reporting", "guidelines", "coverage", "method",
    "level_reasons", "rule_says", "shows", "summary", "contrast", "primary_text",
))  # fmt: skip
#: what is asked, and what other studies say: naming a column there tells no value of it, but for
#: a code, a number or a name beside it. A rival is what the study says of its own rows
_ASKED = frozenset(("question", "statement", "title", "literature"))
_OF_OTHERS = frozenset(("papers", "literature", "title"))
#: a word written as a name is, but for the first of a sentence and "ICU"
_NAME = re.compile(r"(?<![.!?:]\s)(?<![\"“(])(?<!^)\b(?=[^\W\d_])(?!I\b)(\w+)", re.MULTILINE)


def _without(contents: Json, withheld: frozenset[str]) -> Json:
    """The contents without what may tell a value of a withheld column: the items about one are
    left out, wherever they stand, and a text that names one is withheld. An analysis has its rows
    in the tables and figures too, by the labels of its items alone."""
    if not withheld:
        return contents
    names = {c.casefold() for c in withheld}
    data, extra = contents.get("data") or {}, contents.get("explorations") or {}
    known = {str(c.get("name")).casefold() for c in data.get("columns") or []}

    def about(x: Any) -> bool:
        return isinstance(x, dict) and any(
            str(c).casefold() in names
            for k in ("column", "columns") for c in (x[k] if isinstance(x.get(k), list) else
                                                     [x.get(k)]))  # fmt: skip

    def tells(text: str, asked: bool | None, others: bool) -> bool:
        if text.casefold() in names or not _naming(text, withheld):
            return False
        values = re.findall(r"[\w-]*\d[\w-]*", text)
        if not others:
            values += [w for w in _NAME.findall(text) if w[0].isupper() and not w.isupper()]
        return not asked or any(w.casefold() not in known | names for w in values)

    def clean(x: Any, asked: bool | None = False, others: bool = False) -> Any:
        if isinstance(x, str):
            return WITHHELD if tells(x, asked, others) else x
        if isinstance(x, list):
            return [clean(v, asked, others) for v in x if not about(v)]
        if isinstance(x, dict):
            return {k: v if k in _OURS else clean(v, None) if k == "rivals" else
                    clean(v, asked if asked is None else asked or k in _ASKED,
                          others or k in _OF_OTHERS)
                    for k, v in x.items()}  # fmt: skip
        return x

    def free(given: Any) -> list:
        return [x for x in given or [] if not _naming(x, withheld)]

    def told(given: Any) -> list:
        return [{**x, **{k: WITHHELD for k in ("text", "what", "why") if x.get(k)}}
                if _naming(x, withheld) else x for x in given or []]  # fmt: skip

    kept = free(extra.get("analyses"))
    gone = {(x.get("design"), x.get("part"), x.get("fork"), i.get("label"))
            for x in extra.get("analyses") or [] if x not in kept
            for i in x.get("items") or []}  # fmt: skip

    def rows(x: Json) -> Json:
        held = x.get("rows") or []
        left = [r for r in held if not _naming(r, withheld) and not (
            r.get("by") == "assistant"
            and (x.get("design"), r.get("part"), r.get("analysis"), r.get("label")) in gone
        )]  # fmt: skip
        return {**x, "rows": left, **({"withheld": True} if len(left) < len(held) else {})}

    whole = {"limitations", "deviations", "tables", "figures", "explorations"}
    left = clean({k: v for k, v in contents.items() if k not in whole})
    hidden = {h for h, text in (left.get("conclusions") or {}).items() if text == WITHHELD}
    return {
        **left,
        "data": {**(left.get("data") or {}),
                 **{k: free(data.get(k)) for k in ("cleaning", "decisions", "dictionary")}},
        "explorations": {**extra, "analyses": kept},
        **{k: told(contents.get(k)) for k in ("limitations", "deviations")},
        # the numbers of a text go with it
        "numbers_not_in_results": {h: x for h, x in (
            contents.get("numbers_not_in_results") or {}).items() if h not in hidden},
        **{k: [rows(x) for x in contents.get(k) or []] for k in ("tables", "figures")},
    }  # fmt: skip


def _rests_on(contents: Json, withheld: frozenset[str]) -> list[str]:
    """The withheld columns a comparison or an outcome is made of: their values are the names of
    the groups, in every result and every text, so no row can be left out for them. A question that
    only has the word of one is made of none."""
    designs = contents.get("designs") or []
    return _naming([
        [[d.get(k) for k in ("groups", "outcome")] for d in designs],
        [v.get("column") for d in designs for v in d.get("variables") or []
         if v.get("use") in ("outcome", "group")],
        [[r.get(k) for k in ("compared", "reference", "label")]
         for r in contents.get("results") or []],
        [a.get("otherwise") for a in contents.get("answers") or []],
        (contents.get("data") or {}).get("outcome"),
    ], withheld)  # fmt: skip


def _naming(given: Any, withheld: frozenset[str]) -> list[str]:
    """The withheld columns a part of the package names, however a sentence writes them ("Staff ID"
    is ``staff_id``). Its keys are the platform's own words."""
    said: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, str):
            said.append(x)
        elif isinstance(x, (dict, list, tuple)):
            for v in x.values() if isinstance(x, dict) else x:
                walk(v)

    walk(given)
    text = "\n".join(said)
    return sorted(c for c in withheld if re.search(
        r"(?<!\w)" + (r"[\s_-]+".join(re.escape(w) for w in re.split(r"[\s_-]+", c) if w)
                      or re.escape(c)) + r"(?!\w)", text, re.IGNORECASE))  # fmt: skip


def ensure_usable(package: Json) -> None:
    """Refused before a model is sent anything of a package whose data may not be used now."""
    if package["withdrawn"]:
        raise APIError(
            409, "HANDOFF_STALE", f"{package['withdrawn']} To write, assemble a package from the "
            "version that replaced it and link that one",
        )  # fmt: skip
    if package["personal"]:
        raise APIError(
            409, "PERSONAL_COLUMN", "The results of this package are made of columns now marked as "
            f"personal ({', '.join(package['personal'])}), so no model is sent them. Clear the "
            "columns in the dataset's personal-columns setting, or link a package without them",
        )  # fmt: skip


async def still_usable(db: AsyncSession, project_id: UUID, source: Json) -> None:
    """Refused before a paper that waited goes on: what it is written from may have been withdrawn,
    or a column of it marked as personal, since a model last read it."""
    for ref in [source.get("package") or {}, *((source.get("studies") or {}).get("studies") or [])]:
        if not ref.get("object_id"):
            continue
        package = await package_at(
            db, UUID(str(ref.get("project_id") or project_id)), ref["object_id"], ref["version"]
        )
        ensure_usable(package)
        if "withheld" in ref and (new := set(package["withheld"]) - set(ref["withheld"] or [])):
            raise APIError(
                409, "PERSONAL_COLUMN", "This paper was begun before these columns were marked as "
                f"personal: {', '.join(sorted(new))}. Start it again, without them",
            )  # fmt: skip


async def run_binding(
    db: AsyncSession, workspace: Workspace, inputs: list[dict], _earlier: list, link_id: str | None
) -> tuple[list[dict], Json]:
    """What a new Run writes from: the package the link ``link_id`` handed on; none named, the one
    accepted last (``received``). A package may have several papers, each a Run of its own."""
    if link_id is None:
        return inputs, {}
    packages = [i for i in inputs if i.get("object_kind") == PACKAGE]
    return await links.handed_by(
        db, workspace, packages, link_id,
        "Select an accepted link from Execution whose research package is still pinned",
    )  # fmt: skip


async def _pinned(db: AsyncSession, workspace: Workspace) -> dict[str, tuple[str, int]]:
    """The object and version of each pin a paper may rest on, by its id: those held now, and the
    earlier versions of what is held now. A newer version accepted for another paper takes the
    place of the pin, not of what a Run writes from; one a person took away gives nothing."""
    held = {p.object_id for p in await objects.active_inputs(db, workspace.id)}
    rows = await db.scalars(select(WorkspaceInput).where(
        WorkspaceInput.workspace_id == workspace.id,
        WorkspaceInput.object_id.in_(held)))  # fmt: skip
    return {str(p.id): (p.object_id, p.version) for p in rows}


async def received(db: AsyncSession, workspace: Workspace) -> Json | None:
    """The package the Run asked for (the last one when none is) may write from: the one of the
    link it was started on, else the one accepted last of those it is bound by, as the manager
    approved it and still pinned here. None when no link did."""
    asked = run_scope.run_key(workspace.id)[1]
    of = [r for r in await runs.runs_of(db, workspace.id) if not asked or r.id == asked]
    if not of:
        return None
    run = of[-1]
    lineage = run.data.get("lineage") or {}
    if link := (lineage.get("link") or {}).get("id"):
        bound = [link]
    else:
        bound = lineage.get("bound_by_links") or []
    pins = await _pinned(db, workspace)
    accepted = [await links.current(db, workspace.project_id, x) for x in {*bound} - {None}]
    # by time: `seq` counts within one Workspace, and two links may come from two
    for link in sorted(accepted, key=lambda x: x.created_at, reverse=True):
        data = link.payload["data"]
        if (
            link.status != links.ACCEPTED
            or data["target"]["workspace_id"] != str(workspace.id)
        ):  # fmt: skip
            continue
        held = {pins[p] for p in data["response"].get("pins") or [] if p in pins}
        for item in data["decision"]["approved_items"]:
            if item["kind"] != PACKAGE or (item["object_id"], item["version"]) not in held:
                continue
            row = await links.approved_record(db, workspace.project_id, data, item)
            package = await package_at(db, workspace.project_id, row.object_id, row.version)
            asked = next(i["preview"] for i in data["items"]
                         if (i["object_id"], i["version"]) == (row.object_id, row.version)
                         )  # fmt: skip
            if asked.get("package_sha256") != package["sha256"]:
                raise APIError(
                    409, "PRODUCT_INTEGRITY", "The approved package changed: link it again"
                )
            return {**package, "link_id": str(link.object_id), "run_id": run.id}
    return None


def source(package: Json) -> Json:
    return {k: package[k] for k in SOURCE}


def changed(written_from: Json, now: Json) -> str | None:
    """Why what was written from a package is not gone on with now: another took its place, or it
    may quote a column whose values no model is sent any more."""
    if any(written_from[k] != now[k] for k in ("object_id", "version", "sha256")):
        return (f"This was written from version {written_from['version']} of the research package "
                f"and version {now['version']} took its place")  # fmt: skip
    since = sorted({*now["withheld"]} - {*(written_from.get("withheld") or [])})
    return f"Marked as personal since this was written: {', '.join(since)}" if since else None


async def newer(db: AsyncSession, workspace: Workspace, package: Json) -> int | None:
    """The version of the package Execution made after this one, None when this is the last."""
    last = await objects.latest_version(db, workspace.project_id, package["object_id"])
    return last if last is not None and last > package["version"] else None


# ---- what the Workspace recorded ---------------------------------------------------------------


async def state_of(db: AsyncSession, workspace: Workspace) -> Json:
    """The paper as the record holds it: the job running or how the last one ended, the steps of
    the latest attempt, its outline and its review, and the latest version of the paper."""
    rows = list(await db.scalars(
        select(StudyRecord)
        .where(StudyRecord.workspace_id == workspace.id,
               StudyRecord.kind.in_((STARTED, STEP, OUTLINE, REVIEW, DONE, FAILED))
               | ((StudyRecord.kind == "object.committed") & (StudyRecord.object_kind == PAPER)))
        .order_by(StudyRecord.seq)
    ))  # fmt: skip
    begun = [r.payload for r in rows if r.kind == STARTED]
    ended = {r.payload["job_id"]: r for r in rows if r.kind in (DONE, FAILED)}
    last = begun[-1] if begun else None
    end = None if last is None else ended.get(last["job_id"])
    attempt = [r for r in rows if last and r.payload.get("attempt_id") == last["attempt_id"]]

    def latest(kind: str) -> Json | None:
        return next((r.payload for r in reversed(attempt) if r.kind == kind), None)

    papers = [r for r in rows if r.kind == "object.committed"]
    failed = end.payload if end is not None and end.kind == FAILED else None
    going = last if last is not None and end is None else None
    asked = run_scope.run_key(workspace.id)[1]
    if going and asked and await run_scope.finished_run(db, workspace.id, asked):
        # a Run that ended takes no record, so the job could not say how it ended
        why = "The run was ended before the writing was done"
        going, failed = None, {**going, "summary": f"The writing stopped: {why}",
                               "message": why, "code": "RUN_FINISHED"}  # fmt: skip
    return {
        "running": going,
        "failed": failed,
        "attempt_id": None if last is None else last["attempt_id"],
        "steps": [{**r.payload, "seq": r.seq, "at": r.created_at.isoformat()}
                  for r in attempt if r.kind == STEP],
        "outline": next((r.payload for r in reversed(rows) if r.kind == OUTLINE), None),
        "review": latest(REVIEW),
        "paper": None if not papers else {
            **papers[-1].payload["data"], "object_id": papers[-1].object_id,
            "version": papers[-1].version, "at": papers[-1].created_at.isoformat()},
        "versions": [r.version for r in papers],
    }  # fmt: skip


async def view(db: AsyncSession, workspace: Workspace) -> Json:
    """The state as a screen shows it. A package that cannot be read says why, and what was
    written stays readable."""
    state = await state_of(db, workspace)
    package, problem = None, None
    try:
        package = await received(db, workspace)
    except APIError as error:
        problem = error.message
    held = [x["package"] for x in (state["outline"], state["paper"]) if x]
    if paper := state["paper"]:  # the marks of its sources are code's, and no reader's
        bare = facts.without_marks
        state["paper"] = {**paper, "sections": {n: bare(s) for n, s in paper["sections"].items()},
                          "checks": [{**f, "sentence": bare(f["sentence"])}
                                     for f in paper["checks"]]}  # fmt: skip
    return {
        **state,
        "package_problem": problem,
        "source_changed": package is not None and any(changed(x, package) for x in held),
        "package": None if package is None else {
            **source(package), "withdrawn": package["withdrawn"],
            "personal": package["personal"], "replaced": package["replaced"],
            "newer_version": await newer(db, workspace, package),
            "results": len(package["contents"].get("results") or []),
            "figures": sum(f.get("state") == "delivered"
                           for f in package["contents"].get("figures") or []),
        },
    }  # fmt: skip


async def read_package(
    db: AsyncSession, workspace: Workspace, object_id: str, version: int
) -> Json:
    """What the assistant reads of a package: the fact sheet the paper is written from."""
    package = await package_at(db, workspace.project_id, object_id, version)
    ensure_usable(package)
    return facts.shown(facts.sheet(package["contents"]))
