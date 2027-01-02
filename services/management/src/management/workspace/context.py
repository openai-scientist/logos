"""The Context Assembly Engine: the manifest of what a Workspace's agent may read, and the tools
that read it further.

Sources: the project's documents (Project Documents, read page by page: a page that gives no text
is named, never skipped in silence), the inputs the Workspace pinned (a newer version of the same
object is ``stale``: the study rests on the pinned one until the researcher moves it), the
Workspace's own objects, and the researcher's decisions, limitations and lowered claims on the
record. The index goes in the agent's instructions each turn and a ``context.assembled`` record
keeps its digest; the text itself stays where it is (the file store, the Study Record), so the
manifest is a view, never a second copy.

A table uploaded as a project document (CSV, Excel) is ``restricted``: data is read through a data
Workspace, under its dataset's level, not as a document."""

from __future__ import annotations

import asyncio
import hashlib
import io
import unicodedata
import zipfile
from dataclasses import dataclass
from typing import Any
from uuid import UUID
from xml.etree import ElementTree

from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.context import ContextItem, ContextManifest, index_text
from sqlalchemy import select

from management.projects.models import ProjectFile
from management.workspace import intake, objects, runs
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import INPUT, append_record, study_reads, study_writes
from management.workspace.statements import said_in, their_words

ASSEMBLED = "context.assembled"
EXTRACTED = "document.extracted"
DOC = "doc:"
RECORD = "record:"  # then the Workspace and the seq: the one name of a record (``said_in``)
TEXT_KINDS = intake.DOCUMENT_KINDS
#: the most characters one read of a document gives; the result says where to go on
READ_CHARS = 12_000
SEARCH_CONTEXT = 240  # characters on each side of a hit
SEARCH_HITS = 20  # hits one search shows; the result counts them all and says where to go on
#: records of the Workspace the agent reads as the researcher's decisions and their consequences
DECIDED = ("ask.resolved", "ask.method_chosen", "claim.lowered")


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    reason: str = ""  # why it gave no text


def pages_of(kind: str, data: bytes) -> list[Page]:
    """The text of a document page by page (a text file is one page). A page that gives no text
    is kept, empty, with why: the agent is told which pages it cannot read."""
    if kind == "pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                return [Page(1, "", "the PDF asks for a password: upload a copy without one")]
            sheets = list(reader.pages)
        except Exception:  # noqa: BLE001 - any failure of the parser is "cannot be read"
            return [Page(1, "", "the PDF could not be opened (damaged or encrypted)")]
        found = []
        for number, page in enumerate(sheets, 1):
            try:
                text = _clean(page.extract_text() or "")
            except Exception:  # noqa: BLE001
                text = ""
            reason = "" if text.strip() else "no text on this page (scanned? there is no OCR)"
            found.append(Page(number, text, reason))
        return found
    if kind == "docx":
        try:
            text = word_text(data)
        except Exception:  # noqa: BLE001
            return [Page(1, "", "the Word file could not be opened")]
        return [Page(1, _clean(text), "" if text.strip() else "the file holds no text")]
    text = _clean(data.decode("utf-8", errors="replace"))
    return [Page(1, text, "" if text.strip() else "the file holds no text")]


#: Word's own namespace, and the most of its text part that is unpacked
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WORD_BYTES = 50_000_000


def word_text(data: bytes) -> str:
    """The paragraphs and tables of a Word file in their order, a table's row on one line."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        part = archive.getinfo("word/document.xml")
        if part.file_size > WORD_BYTES:
            raise ValueError("the Word file is too large to read")
        content = archive.read(part)
    if b"<!DOCTYPE" in content:  # Word never writes one; it is how an XML file grows unbounded
        raise ValueError("not a Word document")
    body = ElementTree.fromstring(content).find(f"{_W}body")  # noqa: S314 - checked above

    def paragraph(node) -> str:
        breaks = {f"{_W}tab": "\t", f"{_W}br": "\n"}
        return "".join(
            n.text or "" if n.tag == f"{_W}t" else breaks.get(n.tag, "") for n in node.iter()
        )

    def blocks(node) -> list[str]:
        lines = []
        for child in node:
            if child.tag == f"{_W}p":
                lines.append(paragraph(child))
            elif child.tag == f"{_W}tbl":
                for row in child.iter(f"{_W}tr"):
                    cells = [" ".join(blocks(c)).strip() for c in row.findall(f"{_W}tc")]
                    lines.append(" | ".join(cells))
            elif child.tag in (f"{_W}sdt", f"{_W}sdtContent"):  # a content control wraps both
                lines += blocks(child)
        return lines

    return "\n".join(blocks(body)) if body is not None else ""


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\x00", ""))


async def _bytes(app_state, file: ProjectFile) -> bytes:
    chunks = [chunk async for chunk in app_state.file_store.open(file.storage_key)]
    return b"".join(chunks)


async def document_pages(app_state, file: ProjectFile) -> list[Page]:
    """The pages of a project document, read once per process and file content."""
    cache = getattr(app_state, "context_pages", None)
    if cache is None:
        cache = app_state.context_pages = {}
    if file.sha256 not in cache:
        data = await _bytes(app_state, file)
        if hashlib.sha256(data).hexdigest() != file.sha256:
            raise Refused("The document no longer matches the SHA-256 selected for research.")
        cache[file.sha256] = await asyncio.to_thread(pages_of, file.kind, data)
    return cache[file.sha256]


def _doc_id(file: ProjectFile) -> str:
    return f"{DOC}{file.sha256[:12]}"


async def _documents(app_state, db, workspace: Workspace) -> list[ContextItem]:
    items = []
    async for selected, file in intake.files_for_run(db, workspace):
        if file is None:
            items.append(
                ContextItem(
                    id=f"{DOC}{selected['sha256'][:12]}",
                    source="project_document",
                    title=selected["name"],
                    status="unavailable",
                    reason="the selected file is missing or its content changed",
                    provenance={"sha256": selected["sha256"], "file": selected["file_id"]},
                )
            )
            continue
        base = {
            "id": _doc_id(file),
            "source": "project_document",
            "title": file.original_filename,
            "provenance": {"sha256": file.sha256, "file": str(file.id)},
        }
        if file.kind not in TEXT_KINDS:
            items.append(ContextItem(
                **base, status="restricted",
                reason="a table is data: it is read through a data Workspace under its dataset's "
                "level, not as a document",
            ))  # fmt: skip
            continue
        try:
            pages = await document_pages(app_state, file)
        except Exception as error:  # noqa: BLE001 - the store may not have it
            why = f"the file could not be read ({type(error).__name__})"
            items.append(ContextItem(**base, status="unavailable", reason=why))
            continue
        missing = [p.number for p in pages if p.reason]
        readable = len(pages) - len(missing)
        items.append(ContextItem(
            **base,
            status="available_not_read" if readable else "unavailable",
            reason=pages[0].reason if not readable else "",
            size={"pages": len(pages), "characters": sum(len(p.text) for p in pages)},
            gaps={"pages": missing} if missing and readable else {},
            how="read_input (by page) or context_search",
        ))  # fmt: skip
    return items


async def _inputs(db, workspace: Workspace) -> list[ContextItem]:
    items = []
    run = await intake.current(db, workspace)
    for pinned in await intake.inputs(db, workspace):
        made = await objects.creation(db, workspace.project_id, pinned.object_id, pinned.version)
        latest = await objects.latest_version(db, workspace.project_id, pinned.object_id)
        source = None
        if pinned.source_workspace_id is not None:
            source = await db.get(Workspace, pinned.source_workspace_id)
        kind = made.object_kind if made is not None else "object"
        newer = latest is not None and latest > pinned.version
        items.append(ContextItem(
            id=f"{INPUT}{pinned.object_id}@{pinned.version}",
            source="dsw_input" if source is not None and source.kind == "data" else "input",
            title=f"{kind} pinned from {source.name if source else 'an external source'}",
            status="stale" if newer and run is None else "available_not_read",
            reason=f"version {latest} exists. A correction needs nothing of the researcher: the "
            "question stands as asked, and an open plan reads the newest table by itself"
            if newer else "",
            how="read_input",
            provenance={"version": str(pinned.version), "seq": str(made.seq if made else "")},
        ))  # fmt: skip
    return items


async def _decided(db, workspace: Workspace) -> list[ContextItem]:
    run = await intake.current(db, workspace)
    query = select(StudyRecord).where(
        StudyRecord.workspace_id == workspace.id,
        StudyRecord.kind.in_(DECIDED),
    )
    if run is not None:
        query = query.where(StudyRecord.seq > run.since)
    rows = list(await db.scalars(query.order_by(StudyRecord.seq.asc())))
    if not rows:
        return []
    began = run.began if run is not None else 0
    return [
        ContextItem(
            id=f"{RECORD}{workspace.kind}:{r.seq}",
            source="limitation" if r.kind == "claim.lowered" else "decision",
            title=str((r.payload or {}).get("summary") or r.kind),
            status="provided",
            reason=runs.EARLIER_DATA if r.seq < began else "",
            how="read_input",
            provenance={"seq": str(r.seq), "kind": r.kind},
        )
        for r in rows
    ]


async def assemble(app_state, workspace_id: UUID) -> ContextManifest:
    """The manifest of a Workspace's sources as they stand now."""
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        assert workspace is not None
        items = [
            *(await _documents(app_state, db, workspace)),
            *(await _inputs(db, workspace)),
            *(await _decided(db, workspace)),
        ]
    return ContextManifest(items=items)


async def view(app_state, workspace_id: UUID) -> dict[str, Any]:
    """The manifest as the phases read it, as it stands now (a source gone stale since the last
    turn shows at once): its items by status (``counts``), every item and its ``digest``."""
    manifest = await assemble(app_state, workspace_id)
    return {
        "counts": manifest.counts(),
        "items": [i.model_dump(mode="json") for i in manifest.items],
        "digest": manifest.digest(),
    }


async def _extracted(app_state, db, workspace_id: UUID, manifest: ContextManifest) -> None:
    """Record, once per document content, what reading it gave: how many pages, and each page
    with no text with the reason, so a gap is on the record and not only in one turn's text."""
    done = {
        (p or {}).get("sha256")
        for p in await db.scalars(
            select(StudyRecord.payload).where(
                StudyRecord.workspace_id == workspace_id, StudyRecord.kind == EXTRACTED
            )
        )
    }
    cache = getattr(app_state, "context_pages", None) or {}
    for item in manifest.items:
        sha = item.provenance.get("sha256")
        if item.source != "project_document" or sha in done or sha not in cache:
            continue
        pages = cache[sha]
        unreadable = [{"page": p.number, "reason": p.reason} for p in pages if p.reason]
        await append_record(
            db,
            workspace_id,
            kind=EXTRACTED,
            payload={"summary": f"{item.title}: {len(pages) - len(unreadable)} of {len(pages)} "
                     "pages read.", "sha256": sha, "file": item.provenance.get("file"),
                     "pages": len(pages), "unreadable": unreadable},
            actor_kind="system",
            actor_user_id=None,
            actor_label="context",
        )  # fmt: skip


async def assembled(app_state, workspace_id: UUID, turn: str | None = None) -> str:
    """The index for the agent's instructions; the manifest's digest goes on the record, and
    what reading each document gave, once per document."""
    manifest = await assemble(app_state, workspace_id)
    async with study_writes(app_state, workspace_id) as db:
        await _extracted(app_state, db, workspace_id, manifest)
        await append_record(
            db,
            workspace_id,
            kind=ASSEMBLED,
            payload={"summary": f"Context of {len(manifest.items)} sources assembled.",
                     "digest": manifest.digest(), "counts": manifest.counts(), "turn": turn,
                     "items": [i.id for i in manifest.items]},
            actor_kind="system",
            actor_user_id=None,
            actor_label="context",
        )  # fmt: skip
    return index_text(manifest)


async def _file(app_state, workspace_id: UUID, item_id: str) -> ProjectFile:
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        async for _, file in intake.files_for_run(db, workspace):
            if file is not None and (_doc_id(file) == item_id or str(file.id) == item_id):
                if file.kind not in TEXT_KINDS:
                    raise Refused("a table is data: read it through a data Workspace")
                return file
    raise Refused(f"no document {item_id!r}: read_input with no id lists what you may read")


async def document_text(app_state, workspace_id: UUID, item_id: str) -> str:
    """The whole text of a project document (``doc:...``); ``Refused`` naming what may be read."""
    pages = await document_pages(app_state, await _file(app_state, workspace_id, item_id))
    return "\n".join(p.text for p in pages)


async def _decision(context, item_id: str) -> Result:
    """A decision or limitation the manifest lists, whole, as its record holds it; of another
    Workspace of the study, the person's words the settled lines name."""
    kind, _, number = item_id.removeprefix(RECORD).rpartition(":")
    try:
        seq = int(number)
    except ValueError as error:
        raise Refused(f"no decision {item_id!r}: read_input with no id lists them") from error
    async with study_reads(context.app_state, context.workspace_id) as db:
        workspace = await db.get(Workspace, context.workspace_id)
        if kind and kind != workspace.kind:
            held = await said_in(db, workspace, item_id)
            if held is None:
                raise Refused(f"no words of a person at {item_id!r}: the settled lines name them")
            said = await db.get(StudyRecord, held)
            return Result({"record": item_id, "question": said.payload.get("question"),
                           "said": their_words(said)})  # fmt: skip
        run = await intake.current(db, workspace)
        row = await db.scalar(
            select(StudyRecord).where(
                StudyRecord.workspace_id == context.workspace_id, StudyRecord.seq == seq,
                StudyRecord.kind.in_(DECIDED),
                StudyRecord.seq > (run.since if run is not None else 0),
            )
        )  # fmt: skip
    if row is None:
        raise Refused(f"no decision {item_id!r}: read_input with no id lists them")
    payload = {k: v for k, v in (row.payload or {}).items() if v not in (None, "", [], {})}
    earlier = run is not None and row.seq < run.began
    return Result({"record": item_id, "kind": row.kind,
                   **({"said": runs.EARLIER_DATA} if earlier else {}),
                   "by": row.actor_label or row.actor_kind,
                   "actor_user_id": str(row.actor_user_id) if row.actor_user_id else None,
                   **payload})  # fmt: skip


async def listed(context, *, blind: bool = False) -> Result:
    """Every source that may be read now, with its status and why: the list the instructions open
    with, as it stands after the researcher added or pinned something."""
    manifest = await assemble(context.app_state, context.workspace_id)
    rows = {
        i.id: {"label": f"{i.title} [{i.source}] {i.status}"
               + (f": {i.reason}" if i.reason else "") + (f"; read: {i.how}" if i.how else "")}
        for i in manifest.items
        if not blind or i.source in ("project_document", "dsw_input")
    }  # fmt: skip
    return Result({"items": rows}, words=["items", *rows, *(r["label"] for r in rows.values())])


async def read_source(
    context, item_id: str, page: int = 1, start: int = 0, *, blind: bool = False
) -> Result:
    """The text of a project document from ``page`` and character ``start`` in it, always saying
    where the read stops; a decision or limitation of the manifest (``record:...``) is whole."""
    if item_id.startswith(RECORD):
        if blind:
            raise Refused("Recorded decisions are outside the blind review. Read the brief.")
        return await _decision(context, item_id)
    file = await _file(context.app_state, context.workspace_id, item_id)
    pages = await document_pages(context.app_state, file)
    if not 1 <= page <= len(pages):
        raise Refused(f"page is 1 to {len(pages)}")
    given: list[str] = []
    shown: list[int] = []
    left = READ_CHARS
    offset = max(0, start)
    end = offset
    number = page
    for p in pages[page - 1 :]:
        number = p.number
        if p.reason:
            given.append(f"[page {p.number}: {p.reason}]")
            shown.append(p.number)
            offset = 0
            continue
        piece = p.text[offset : offset + left]
        given.append(f"[page {p.number}]\n{piece}")
        shown.append(p.number)
        left -= len(piece)
        end = offset + len(piece)
        if end < len(p.text):
            break
        offset, end = 0, 0
        if left <= 0:
            break
    more = end > 0 and end < len(pages[number - 1].text)
    next_page = number if more else (number + 1 if number < len(pages) else 0)
    text = "\n\n".join(given)
    data = {
        "text": text,
        "pages": [str(n) for n in shown],
        "total_pages": {"n": len(pages)},
        "unreadable": [str(p.number) for p in pages if p.reason],
        "next_page": {"n": next_page},
        "start": {"n": end if more else 0},
        "more": "yes" if next_page else "no: this is the end of the document",
    }
    return Result(data, words=[text, *data["pages"], *data["unreadable"], data["more"]])


def search_tool(context) -> ToolSpec:
    @tool(reads_outcome=False, changes_data=False, decision=False,
          words=["matches", "passages", "shown", "offset"],
          title="Search the documents for {query}")  # fmt: skip
    async def context_search(query: str, offset: int = 0) -> Result:
        """The passages of the project's documents that hold ``query`` (case and accents
        folded), each under its document and page; ``matches`` counts them all and ``offset``
        reads the next ones."""
        needle = _fold(query)
        if not needle:
            raise Refused("say what to search for")
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            files = [file async for _, file in intake.files_for_run(db, workspace)
                     if file is not None and file.kind in TEXT_KINDS]  # fmt: skip
        hits: list[tuple[str, int, str]] = []
        for file in files:
            for p in await document_pages(context.app_state, file):
                folded = _fold(p.text)
                at = folded.find(needle)
                while at != -1:
                    lo, hi = max(0, at - SEARCH_CONTEXT), at + len(needle) + SEARCH_CONTEXT
                    hits.append((_doc_id(file), p.number, p.text[lo:hi]))
                    at = folded.find(needle, at + len(needle))
        window = hits[offset : offset + SEARCH_HITS]
        group = {f"{d} page {n} #{offset + i}": {"label": t} for i, (d, n, t) in enumerate(window)}
        return Result(
            {"matches": {"n": len(hits)}, "shown": {"n": len(window)}, "passages": group,
             "offset": {"n": offset + len(window)}},
            words=[*group, *(g["label"] for g in group.values())],
        )  # fmt: skip

    return context_search


def _fold(text: str) -> str:
    """Case and accents folded, so "Café" finds "cafe". Lengths stay those of the text."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFD", ch)[0]
        out.append(base.casefold()[:1] or base)
    return "".join(out)
