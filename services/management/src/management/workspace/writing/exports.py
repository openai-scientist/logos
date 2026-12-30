"""A paper as a file: Markdown, LaTeX or PDF, made when it is asked for from the version kept and
the very package version it was written from. Nothing of the package is written again."""

from __future__ import annotations

import asyncio
import re

from logos_paper import exhibits, facts, render
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.workspace import objects
from management.workspace.design.exports import Exported, compile_pdf
from management.workspace.models import Workspace
from management.workspace.writing import service

Json = service.Json


def notes_of(paper: Json, package: Json) -> list[str]:
    """What a reader must know of this version: it stays with the file."""
    review = paper["review"]
    changed = review.get("changed_since") or []
    out = [review["limitation"]] if review.get("limitation") else []
    if review["state"] == "done" and changed:
        out.append(f"Changed after the independent review: {', '.join(changed)}.")
    out += [f"{'The independent reader' if f['check'] == 'reading' else 'A check by code'} still "
            f"questions {f['section']}: “{facts.without_marks(f['sentence'])}” ({f['why']})."
            for f in paper["checks"]]  # fmt: skip
    if not (was_read := paper["reading"]["state"] == "done") and not review.get("limitation"):
        out.append("No independent reader compared the final text with the package: "
                   f"{paper['reading']['why']}.")  # fmt: skip
    since = ", ".join(paper["reading"].get("changed_since") or [])
    if was_read and since:
        out.append(f"Sentences mended after the independent reader read the text: {since}. Nobody "
                   "read them again.")  # fmt: skip
    who = "an independent model read the paper for it" if was_read else "nobody checked it"
    who += f", before the last mends of {since}" if was_read and since else ""
    out += [f"Approved on the condition “{c}”: {who}." for c in paper["conditions"]]
    if package["replaced"]:
        out.append(f"{', '.join(package['replaced'])} was replaced by a corrected one: these "
                   "results were not computed from it.")  # fmt: skip
    return out + ([package["withdrawn"]] if package["withdrawn"] else [])


async def build(db: AsyncSession, workspace: Workspace, fmt: str, version: int | None) -> Exported:
    latest = (await service.state_of(db, workspace))["paper"]
    if latest is None:
        raise APIError(404, "NOT_FOUND", "There is no paper yet")
    row = await objects.creation(
        db, workspace.project_id, latest["object_id"], version or latest["version"]
    )
    if row is None:
        raise APIError(404, "NOT_FOUND", f"The paper has no version {version}")
    paper = row.payload["data"]
    ref = paper["package"]
    package = await service.package_at(db, workspace.project_id, ref["object_id"], ref["version"])
    if package["sha256"] != ref["sha256"]:
        raise APIError(409, "PRODUCT_INTEGRITY", "The package this paper was written from changed")
    await db.commit()  # the compiler takes seconds: no connection is held for it
    found = facts.sheet(package["contents"])
    sections, shown, missing = exhibits.printed(
        paper["sections"], exhibits.exhibits(package["contents"], found), paper.get("exhibits")
    )
    written = (paper["title"], sections, found, shown,
               [*notes_of(paper, package), *missing])  # fmt: skip
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", paper["title"]).strip("-") or "paper"
    stem = f"{stem[:80]}-v{row.version}"
    if fmt == "md":
        body = render.markdown(*written).encode("utf-8")
        return Exported(body, "text/markdown; charset=utf-8", f"{stem}.md")
    tex = render.latex(*written)
    if fmt == "tex":
        return Exported(tex.encode("utf-8"), "application/x-tex; charset=utf-8", f"{stem}.tex")
    pdf, errors = await asyncio.to_thread(compile_pdf, tex)
    if pdf is not None and errors:  # it is made: what it lacks is said in it
        told = render.latex(*written[:-1], [*written[-1], *errors])
        pdf, again = await asyncio.to_thread(compile_pdf, told)
        errors += again if pdf is None else []
    if pdf is None:
        raise APIError(
            503, "PDF_UNAVAILABLE", f"The PDF could not be built here: {'; '.join(errors)}. "
            "Download the LaTeX source (.tex) instead",
        )  # fmt: skip
    return Exported(pdf, "application/pdf", f"{stem}.pdf")
