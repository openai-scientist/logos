"""The files a design hands on: the analysis plan in LaTeX and as a PDF, the
notebook, and the machine-readable Protocol.

The locked version is exported when there is one (with its hash); else the draft, marked "not
locked". The PDF is compiled by tectonic the way the Writing stage compiles its paper: in a scratch
folder, twice for references; with no tectonic, or a failed compile, the route says so and the
LaTeX source stays available. It never fakes a PDF."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from logos_design import check as dry_check
from logos_design import export
from logos_design.fill import Filled
from logos_design.model import Protocol
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.identity.models import User
from management.projects.models import Project
from management.workspace import objects
from management.workspace.design.service import Design, locked_source, run_source
from management.workspace.notebook import CODE_SECONDS


@dataclass
class Exported:
    body: bytes
    media_type: str
    filename: str


def compile_pdf(source: str) -> tuple[bytes | None, list[str]]:
    """The PDF, and what its reader misses in it; None and why where there is none."""
    binary = shutil.which("tectonic")
    if binary is None:
        return None, ["tectonic is not installed on this server"]
    with tempfile.TemporaryDirectory(prefix="design-tex-") as tmp:
        root = Path(tmp)
        (root / "plan.tex").write_text(source, encoding="utf-8")
        try:
            done = subprocess.run(
                [binary, "--keep-logs", "--chatter", "minimal", "--reruns", "2", "plan.tex"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=CODE_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, [f"tectonic took longer than {CODE_SECONDS} s"]
        pdf = root / "plan.pdf"
        if done.returncode != 0 or not pdf.exists():
            log = done.stdout + done.stderr
            errors = re.findall(r"^(?:error|!)[: ].*$", log, flags=re.M)[:5]
            return None, errors or [f"tectonic exited with {done.returncode}"]
        log = root / "plan.log"
        said = log.read_text("utf-8", errors="replace") if log.exists() else ""
        lost = dict.fromkeys(
            re.findall(r"Missing character: There is no .+? \((U\+[0-9A-F]+)\)", said)
        )
        return pdf.read_bytes(), [
            f"The font of this PDF has no letter for {len(lost)} character(s) "
            f"({', '.join(list(lost)[:20])}): the text file holds them."
        ] if lost else []


async def _admin(
    db: AsyncSession, project_id: UUID, design: Design, status: str, version: int, lock: str | None
) -> dict[str, Any]:
    project = await db.get(Project, project_id)
    # the locked version is written by who approved it; the approved one is by who submitted it
    approver = (design.committed or {}).get("by") if status == "committed" else None

    async def name(user_id: str | None) -> str | None:
        """A person's display name, never their email: the plan is shared beyond the project."""
        if user_id is None:
            return None
        user = await db.get(User, UUID(user_id))
        return (user.display_name if user is not None else None) or "A member of the project"

    return {
        "title": design.title,
        "design_id": design.object_id,
        "version": version,
        "status": status,
        "lock_hash": lock,
        "designer": await name(design.created_by),
        "approver": await name(approver),
        "self_approved": bool(
            design.committed and design.committed.get("self_approved") and status == "committed"
        ),
        "project": None if project is None else project.name,
        "history": [
            {"version": v["version"], "status": v["status"], "reason": v.get("reason")}
            for v in design.versions
        ],
    }


async def _chosen(
    db: AsyncSession, project_id: UUID, design: Design, made: Filled
) -> tuple[Protocol, str | None, int, str, dict[str, Any]]:
    """The version a file is built from: the locked one with its hash when there is one, else the
    draft, marked as not locked."""
    committed = design.committed
    if committed is not None:
        row = await objects.creation(db, project_id, design.object_id, committed["version"])
        if row is None:
            raise APIError(404, "NOT_FOUND", "The locked version was not found")
        data = (row.payload or {}).get("data") or {}
        protocol = Protocol.model_validate(data["protocol"])
        lock = data.get("lock_hash")
        status, version = "committed", committed["version"]
    else:
        protocol, lock = made.protocol, None
        status, version = design.status, design.latest["version"]
    source = run_source(design, made) if committed is None else locked_source(design, protocol)
    if source is None:
        from logos_design.runfn import source as platform_source

        source = platform_source(protocol)
    admin = await _admin(db, project_id, design, status, version, lock)
    return protocol, lock, version, source, admin


async def document(
    db: AsyncSession, project_id: UUID, design: Design, made: Filled
) -> dict[str, Any]:
    """The analysis plan as the platform shows it: the same sections the PDF prints."""
    protocol, _, _, _, admin = await _chosen(db, project_id, design, made)
    return export.document(protocol, admin)


async def build(
    db: AsyncSession, project_id: UUID, design: Design, made: Filled, fmt: str
) -> Exported:
    protocol, lock, version, source, admin = await _chosen(db, project_id, design, made)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", design.title).strip("-") or "design"
    stem = f"{stem}-v{version}"
    if fmt == "json":
        body = export.machine(protocol, lock_hash=lock, run_source=source, admin=admin)
        return Exported(
            json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8"),
            "application/json",
            f"{stem}.json",
        )
    if fmt == "ipynb":
        book = export.notebook(protocol, source, dry_check.plan(protocol, dry=True))
        return Exported(
            json.dumps(book, ensure_ascii=False, indent=1).encode("utf-8"),
            "application/x-ipynb+json",
            f"{stem}.ipynb",
        )
    tex = export.latex(protocol, admin)
    if fmt == "tex":
        return Exported(tex.encode("utf-8"), "application/x-tex", f"{stem}.tex")
    pdf, errors = compile_pdf(tex)
    if pdf is None:
        raise APIError(
            503,
            "PDF_UNAVAILABLE",
            "The PDF could not be built here: " + "; ".join(errors) + ". Download the LaTeX "
            "source (.tex) instead.",
        )
    return Exported(pdf, "application/pdf", f"{stem}.pdf")
