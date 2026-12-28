"""How the platform reads the results of a design Workspace, and the files a person takes away."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from logos_design import DesignError
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import result_files
from management.workspace.design import results, service
from management.workspace.design.hand_on import HANDED, preview
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, record_item, study_reads

logger = logging.getLogger("management.workspace")


async def _asked(db, workspace: Workspace, views: list[dict[str, Any]]) -> dict[str, Any]:
    """What the question handed on for each design: its hypothesis as handed and the purpose
    (who acts on the answer, and how), read from the link the design was made through."""
    from management.workspace import links

    out: dict[str, Any] = {}
    for view in views:
        link_id = (view.get("handoff") or {}).get("link_id")
        if not link_id:
            continue
        try:
            link = await links.current(db, workspace.project_id, link_id)
            snapshots = await links.question_snapshots(db, workspace.project_id, link)
        except APIError:
            continue  # the handoff is no longer readable: the design's own facts stand
        wanted = (((view.get("protocol") or {}).get("question") or view.get("question") or {})
                  .get("hypothesis") or {}).get("id")  # fmt: skip
        for snap in snapshots:
            doc = snap.document or {}
            found = next((x for x in doc.get("hypotheses") or [] if x.get("id") == wanted), None)
            if found is not None or len(snapshots) == 1:
                out[view["id"]] = {"hypothesis": found or {}, "purpose": doc.get("purpose") or {}}
    return out


async def _kept_sensitivity(app_state, db, workspace_id: UUID) -> dict | None:
    """The ``sensitivity`` analysis of an Execution's latest kept results, None if none is kept:
    Execution is not computed again for what it already kept."""
    from management.workspace.results import kept, read_kept

    versions = await kept(db, workspace_id)
    if not versions:
        return None
    made = await read_kept(app_state, db, workspace_id, versions[0]["version"])
    analyses = ((made or {}).get("overview") or {}).get("analyses") or []
    found = next((a for a in analyses if a.get("key") == "sensitivity"), None)
    if found is None:
        return None
    # a later run may not be kept yet: each number says which version it was read from
    at = versions[0].get("at")
    source = f"Execution's results kept as version {versions[0]['version']}"
    return {**found, "read_from": source + (f" at {at}" if at else "")}


async def _measured(app_state, db, workspace: Workspace, actor: Actor) -> list | None:
    """What a linked Execution measured of the designs (its ``sensitivity`` rows, from its latest
    kept results, else computed); None when no Execution is linked yet. One that cannot be read is
    a row ``{target, failed}``, and the others stand."""
    from management.workspace import kinds, links

    targets = [i["target"]["workspace_id"] for i in await links.links_of(db, workspace.project_id)
               if (i.get("source") or {}).get("workspace_id") == str(workspace.id)
               and i.get("status") == links.ACCEPTED and i.get("target")]  # fmt: skip
    given = kinds.kind_of("execution").results
    found: list | None = None
    for target in sorted(targets):
        try:
            other = await db.get(Workspace, UUID(target))
            if other is None or other.kind != "execution" or given is None:
                continue
            made = await _kept_sensitivity(app_state, db, other.id)
            if made is None:  # nothing kept yet: computed live
                made = await given.analysis(app_state, other, actor, "sensitivity")
            source = (made or {}).get("read_from") or "Execution's results as they stand now"
            rows = [{**r, "read_from": source} for r in (made or {}).get("rows") or []
                    if isinstance(r, dict)]  # fmt: skip
        except Exception as error:  # noqa: BLE001 - one Execution unread leaves the others
            logger.exception("Execution %s was not read for workspace %s", target, workspace.id)
            rows = [{"target": target, "failed": f"{type(error).__name__}: {error}"}]
        found = [*(found or []), *rows]
    return found


async def gathered(
    app_state,
    workspace: Workspace,
    actor: Actor,
    wait: float | None = None,
    withheld: bool = False,
) -> dict[str, Any]:
    """``{phases, overview}``: each design as the platform shows it, the record, what the
    question handed on and what a linked Execution measured; ``withheld``: for the design's
    agent, which never reads a result (no peeking), so Execution is not read at all."""
    from management.workspace.design.routes import _view

    views = []
    unread: list[dict[str, Any]] = []  # told in the results, never only in the log
    async with study_reads(app_state, workspace.id) as db:
        for design in service.live(await service.designs_of(db, workspace.id)):
            try:
                views.append(await _view(db, workspace, design, actor.user_id))
            except APIError as error:
                # a design the platform cannot fill is shown as it stands, with why
                views.append({"id": design.object_id, "title": design.title,
                              "status": design.status, "versions": design.versions,
                              "question": design.question.model_dump(mode="json"),
                              "limits": [f"The plan cannot be read: {error.message}"]})  # fmt: skip
        found = await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace.id)
            .order_by(StudyRecord.seq)
        )
        rows = [record_item(r) for r in found]
        try:
            asked = await _asked(db, workspace, views)
        except Exception as error:  # noqa: BLE001 - the design's own facts stand without it
            logger.exception("what the question asked of workspace %s was not read", workspace.id)
            asked = {}
            unread.append({"what": "what the question handed on",
                           "error": f"{type(error).__name__}: {error}"})  # fmt: skip
    try:
        async with study_reads(app_state, None) as db:
            measured = None if withheld else await _measured(app_state, db, workspace, actor)
    except Exception as error:  # noqa: BLE001 - the plan stands without what Execution measured
        logger.exception("what Execution measured of workspace %s was not read", workspace.id)
        measured = [{"target": "(all linked)", "failed": f"{type(error).__name__}: {error}"}]
    latest: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("object_kind") == HANDED and r["kind"] == "object.committed":
            data = (r.get("payload") or {}).get("data") or {}
            latest[r["object_id"]] = {"id": r["object_id"], "version": r.get("version"),
                                      **preview(data)}  # fmt: skip
    return await asyncio.to_thread(
        results.results,
        views,
        rows,
        list(latest.values()),
        asked,
        measured,
        withheld,
        unread,
    )


async def analysed(app_state, workspace: Workspace, actor: Actor, key: str) -> dict | None:
    made = await gathered(app_state, workspace, actor)
    return next((a for a in made["overview"]["analyses"] if a["key"] == key), None)


def _rows(made: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return next((a["rows"] for a in made["overview"]["analyses"] if a["key"] == key), [])


def _part(made: dict[str, Any], phase: str, key: str) -> Any:
    parts = next((p["parts"] for p in made["phases"] if p["key"] == phase), [])
    return next((x["data"] for x in parts if x["key"] == key), None)


def _document(made: dict[str, Any], key: str) -> Any:
    return ((made["overview"] or {}).get("documents") or {}).get(key)


def _safe(name: str, make, made: dict[str, Any]) -> bytes | None:
    """One file; a file that cannot be made says so in the log and is not served."""
    try:
        return make(made)
    except Exception:  # noqa: BLE001 - one file never stops the others
        logger.exception("the file %s of a design Workspace could not be made", name)
        return None


def _report(made: dict[str, Any]) -> bytes:
    o = made["overview"] or {}
    readings = [f"- {r.get('when')}: {r.get('conclusion')}. {r.get('say') or ''}".rstrip()
                for r in _rows(made, "readings")]  # fmt: skip
    use = o.get("use") or {}
    missing = [f"- {m}" for x in use.get("levels") or [] for m in x["missing"]]
    return result_files.report_md(
        made,
        ("If the result is this, the conclusion is that", readings),
        ("What holds it back", missing),
    )


MAKERS = {
    "report.md": _report,
    "analyses.xlsx": result_files.analyses_xlsx,
    "readings.csv": lambda m: result_files.table(_rows(m, "readings")),
    "choices.csv": lambda m: result_files.table(_rows(m, "choices")),
    "critique.csv": lambda m: result_files.table(_rows(m, "critique")),
    "handoff.json": lambda m: result_files.json_bytes(_part(m, "lock", "handed")),
    "timeline.csv": result_files.timeline_csv,
    "results.json": result_files.json_bytes,
    "manifest.json": lambda m: result_files.json_bytes(_document(m, "manifest")),
    "preregistration.md": lambda m: str(_document(m, "preregistration")).encode(),
    "methods.md": lambda m: str(_document(m, "methods")).encode(),
}
#: the plan files, made by the design's own export from the plan it was locked with
PLAN = {"plan.json": "json", "plan.tex": "tex", "plan.ipynb": "ipynb", "plan.pdf": "pdf"}


async def _plan(app_state, workspace: Workspace, made: dict[str, Any], fmt: str) -> bytes | None:
    from management.workspace.design import exports

    design_id = ((made["overview"] or {}).get("headline") or {}).get("design_id")
    if design_id is None:
        return None
    async with study_reads(app_state, workspace.id) as db:
        design = await service.design_of(db, workspace.id, design_id)
        if design is None:
            return None
        try:
            filled = service.filled(design)
            if filled is None:
                return None
            return (await exports.build(db, workspace.project_id, design, filled, fmt)).body
        except (APIError, DesignError):
            return None  # no PDF here: the route says the file cannot be made
        except Exception:  # noqa: BLE001 - one file never stops the others
            logger.exception("the plan file %s of workspace %s was not made", fmt, workspace.id)
            return None


async def filed(
    app_state, workspace: Workspace, actor: Actor, name: str, made: dict[str, Any]
) -> bytes | None:
    if name not in results.FILES or not made.get("overview"):
        return None
    if name in PLAN:
        return await _plan(app_state, workspace, made, PLAN[name])
    if name == "package.zip":
        written: dict[str, bytes] = {}
        for file, fmt in PLAN.items():
            if fmt != "pdf" and (body := await _plan(app_state, workspace, made, fmt)):
                written[file] = body

        def made_all() -> dict[str, bytes]:
            out, failed = {}, []
            for file, make in MAKERS.items():
                body = _safe(file, make, made)
                if body is None:
                    failed.append(file)
                else:
                    out[file] = body
            if failed:
                out["NOT_MADE.txt"] = ("These files could not be made: " + ", ".join(failed)
                                       + "\n").encode()  # fmt: skip
            return out

        return await asyncio.to_thread(
            result_files.package, made, {}, {**await asyncio.to_thread(made_all), **written}
        )
    return await asyncio.to_thread(_safe, name, MAKERS[name], made)
