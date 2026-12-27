"""The Writing Workspace: the research package an accepted link pinned, and what the Workspace
recorded of the paper it writes from it.

Every step is a ``writing.step`` record (what ran, how long, what it found), the outline waits for
the researcher as ``writing.outline``, the reviewer's points are ``writing.review`` and the paper
is a committed ``writing.paper`` object. A screen streams the records; nothing of the paper lives
anywhere else."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.sessions import as_utc
from management.workspace import objects
from management.workspace.exposure import DATA_CONTEXT, DATA_VERSION
from management.workspace.models import StudyRecord, Workspace

PACKAGE = "execution.package"
PAPER = "writing.paper"
STEP = "writing.step"
OUTLINE = "writing.outline"
REVIEW = "writing.review"
STARTED = "writing.started"
FAILED = "writing.failed"
MANUSCRIPT = "writing.manuscript"
TECTONIC_SECONDS = 180


def ensure_writing(workspace: Workspace) -> None:
    if workspace.kind != "writing":
        raise APIError(409, "WRONG_WORKSPACE_KIND", "This route is for a Writing Workspace")


async def package_at(
    db: AsyncSession, project_id: UUID, object_id: str, version: int
) -> dict[str, Any] | None:
    """One research package of a project: its files (text, and the drawn figures as bytes), its
    title and where it came from; None when the object is no research package."""
    row = await objects.creation(db, project_id, object_id, version)
    if row is None or row.object_kind != PACKAGE:
        return None
    data = row.payload["data"]
    binary = set(data.get("binary") or [])
    files = data.get("files") or {}
    return {
        "object_id": row.object_id,
        "version": int(row.version or 1),
        "source_workspace_id": str(row.workspace_id),
        "title": data.get("title"),
        "sha256": data.get("sha256"),
        "contents": json.loads(files["contents.json"]),
        "files": {name: body for name, body in files.items() if name not in binary},
        "figures": {
            name: base64.b64decode(body)
            for name, body in files.items()
            if name in binary and name.startswith("figures/")
        },
    }


async def package_of(db: AsyncSession, workspace: Workspace) -> dict[str, Any] | None:
    """The research package the latest accepted link pinned (``package_at``); None before a
    link."""
    for pin in reversed(await objects.active_inputs(db, workspace.id)):
        if pin.version is None:
            continue
        found = await package_at(db, workspace.project_id, pin.object_id, pin.version)
        if found is not None:
            return found
    return None


async def recorded(db: AsyncSession, project_id: UUID, package: dict[str, Any]) -> dict[str, Any]:
    """What the Workspaces recorded and the package does not carry (``bridge.build``'s
    arguments): when the designs the package ran were locked, when Execution's first run
    started, which designs were locked again after it, when the sealed rows were opened, how
    many rows the source file held when the Data Workspace read it, and what that Workspace
    settled of the data's context. The paper says the plan was locked before the first run, and
    that no row was removed since."""
    products = (package["contents"].get("trace") or {}).get("products") or []
    designs = [
        (str(p["ref"]["object_id"]), int(p["ref"]["version"]))
        for p in products
        if p.get("kind") == "design.protocol" and (p.get("ref") or {}).get("object_id")
    ]
    in_project = select(Workspace.id).where(Workspace.project_id == project_id)

    async def first(kind: str) -> datetime | None:
        at = await db.scalar(
            select(func.min(StudyRecord.created_at)).where(
                StudyRecord.workspace_id == UUID(str(package["source_workspace_id"])),
                StudyRecord.workspace_id.in_(in_project),
                StudyRecord.kind == kind,
            )
        )
        return None if at is None else as_utc(at)

    commits = {
        object_id: [
            as_utc(at)
            for at in await db.scalars(
                select(StudyRecord.created_at)
                .where(
                    StudyRecord.workspace_id.in_(in_project),
                    StudyRecord.kind == "object.committed",
                    StudyRecord.object_id == object_id,
                    StudyRecord.version <= version,
                )
                .order_by(StudyRecord.created_at)
            )
        ]
        for object_id, version in designs
    }
    started = await first("execution.run_started")
    read_in = next(
        (
            UUID(str(p["ref"]["workspace_id"]))
            for p in products
            if p.get("kind") == "data.version" and (p.get("ref") or {}).get("workspace_id")
        ),
        None,
    )

    async def newest(kind: str) -> dict[str, Any]:
        """The newest version of one kind of object the Data Workspace holds."""
        payload = await db.scalar(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == read_in,
                StudyRecord.workspace_id.in_(in_project),
                StudyRecord.object_kind == kind,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        return (payload or {}).get("data") or {}

    return {
        **lock_times(commits, started),
        "opened_at": await first("execution.seal_opened"),
        "source_rows": (await newest(DATA_VERSION)).get("rows"),
        "data_context": await newest(DATA_CONTEXT),
    }


def lock_times(commits: dict[str, list[datetime]], started: datetime | None) -> dict[str, Any]:
    """The lock of the plan the runs started under, and the designs locked again after the first
    run: a design's lock is its last commit before that run (its first when none came before)."""
    if not commits or not all(commits.values()):
        return {"locked_at": None, "started_at": started, "relocked": []}
    before = {
        d: [t for t in times if started is None or t <= started] for d, times in commits.items()
    }
    return {
        "locked_at": max(b[-1] if b else commits[d][0] for d, b in before.items()),
        "started_at": started,
        "relocked": [
            {"design": d, "at": t}
            for d, times in commits.items()
            for t in times[max(len(before[d]), 1) :]
        ],
    }


async def records_of(db: AsyncSession, workspace: Workspace) -> list[StudyRecord]:
    return list(
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace.id,
                StudyRecord.kind.in_(
                    (STARTED, STEP, OUTLINE, REVIEW, FAILED, MANUSCRIPT, "object.committed")
                ),
            )
            .order_by(StudyRecord.seq.asc())
        )
    )


async def state_of(db: AsyncSession, workspace: Workspace) -> dict[str, Any]:
    """The paper as the record holds it: the steps of the last attempt, the outline waiting for
    the researcher or accepted, the review, and the paper."""
    rows = await records_of(db, workspace)
    attempt: list[StudyRecord] = []
    for r in rows:
        if r.kind == STARTED:
            attempt = [r]
        elif attempt:
            attempt.append(r)
    steps = [
        {**(r.payload or {}), "seq": r.seq, "at": r.created_at.isoformat()}
        for r in attempt
        if r.kind == STEP
    ]
    outline = next((r.payload for r in reversed(attempt) if r.kind == OUTLINE), None)
    review = next((r.payload for r in reversed(attempt) if r.kind == REVIEW), None)
    failed = next((r.payload for r in reversed(attempt) if r.kind == FAILED), None)
    papers = [r for r in rows if r.kind == "object.committed" and r.object_kind == PAPER]
    paper = None
    if papers:
        last = papers[-1]
        paper = {**(last.payload or {}).get("data", {}), "object_id": last.object_id,
                 "version": last.version}  # fmt: skip
    manuscripts = [r.payload for r in rows if r.kind == MANUSCRIPT]
    return {
        "manuscript": manuscripts[-1] if manuscripts else None,
        "started": None if not attempt else attempt[0].payload,
        "steps": steps,
        "outline": outline,
        "review": review,
        "failed": failed,
        "paper": paper,
    }


def compile_pdf(tex: str, figures: dict[str, bytes]) -> tuple[bytes | None, list[str]]:
    """The paper's PDF by tectonic, in a scratch folder with its figures beside it."""
    binary = shutil.which("tectonic")
    if binary is None:
        return None, ["tectonic is not installed on this server"]
    with tempfile.TemporaryDirectory(prefix="paper-tex-") as tmp:
        root = Path(tmp)
        for name, body in figures.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        (root / "paper.tex").write_text(tex, encoding="utf-8")
        try:
            done = subprocess.run(
                [binary, "--keep-logs", "--chatter", "minimal", "--reruns", "2", "paper.tex"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=TECTONIC_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, [f"tectonic took longer than {TECTONIC_SECONDS} s"]
        pdf = root / "paper.pdf"
        if done.returncode != 0 or not pdf.exists():
            log = done.stdout + done.stderr
            errors = re.findall(r"^(?:error|!)[: ].*$", log, flags=re.M)[:5]
            return None, errors or [f"tectonic exited with {done.returncode}"]
        return pdf.read_bytes(), []
