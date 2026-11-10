"""The files of the paper pack, rendered from the current workspace: the Markdown paper with its
figures embedded, the PDF, the editable sources and the facts table.

Rendering is pure code, so one document always gives the same files; they are kept per document
digest for the life of the process, and the PDF is compiled once per digest."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from logos_engine.harness import Workspace

from logos_paper.document import Document
from logos_paper.figures import draw_figures
from logos_paper.formats import used_facts
from logos_paper.formats.latex import bibtex, latex
from logos_paper.formats.markdown import markdown
from logos_paper.formats.package import sources_zip
from logos_paper.formats.pdf import compile_pdf
from logos_paper.sections import SECTIONS
from logos_paper.workspace import document_of, inputs_of, manuscript_of, put

_KEPT = 4  # rendered packs held in memory at once
#: Rendered packs by key: (files, why the PDF is missing). Tools of several runs render from
#: their threads, so every read and write holds the lock.
_cache: dict[str, tuple[dict[str, bytes], str]] = {}
_lock = threading.Lock()


def digest(document: Document) -> str:
    """The same for the same content: a workspace object read back from its saved version keeps
    its values but not the order of its keys."""
    canonical = json.dumps(document.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def pack_key(ws: Workspace, document: Document) -> str:
    """What the pack files are rendered from: the document and the layout of each figure (a
    redrawn figure changes its image, not the document)."""
    variants = json.dumps(ws.get("figure_variants") or {}, sort_keys=True)
    return hashlib.sha256((digest(document) + variants).encode()).hexdigest()


def unwritten(ws: Workspace) -> list[str]:
    """The Scribe sections that hold no text yet."""
    manuscript = manuscript_of(ws)
    return [s.id for s in SECTIONS if not (manuscript.get(s.id) or "").strip()]


def facts_json(document: Document) -> list[dict[str, Any]]:
    """Every fact of the table, with whether the paper prints it: the click-to-source record."""
    printed = {f.id for f in used_facts(document)}
    return [
        {**fact.model_dump(mode="json"), "printed": fact.id in printed}
        for fact in document.facts.values()
    ]


def render(ws: Workspace) -> tuple[str, dict[str, bytes], str]:
    """``(digest, files, reason)``: the pack files of the current document, and why the PDF is
    missing from them (empty when it is there)."""
    document, rows = document_of(ws)
    key = pack_key(ws, document)
    with _lock:
        kept = _cache.get(key)
    if kept is not None:
        return key, *kept
    inputs = inputs_of(ws)
    figures = draw_figures(inputs.bundle, inputs.plan, dict(ws.get("figure_variants") or {}))
    tex = latex(document)
    sources = {
        "paper.tex": tex.encode(),
        "refs.bib": bibtex(document).encode(),
        "paper.md": markdown(document).encode(),
        "facts.json": json.dumps(facts_json(document), indent=2).encode(),
        "checklist.json": json.dumps([r.model_dump(mode="json") for r in rows], indent=2).encode(),
        **figures.files,
    }
    pdf, reason = compile_pdf(tex, figures.files)
    if pdf is not None:
        sources["paper.pdf"] = pdf
    files = {
        "paper.md": markdown(document, figures.files).encode(),
        "facts.json": sources["facts.json"],
        "paper_sources.zip": sources_zip(sources),
        **({"paper.pdf": pdf} if pdf is not None else {}),
    }
    if pdf is None:
        # a timeout or a failed download may pass on the next try: only a full pack is kept
        return key, files, reason
    with _lock:
        while len(_cache) >= _KEPT:
            _cache.pop(next(iter(_cache)))
        _cache[key] = (files, reason)
    return key, files, reason


def refresh_formats(ws: Workspace) -> None:
    """Render the pack when every Scribe section holds text, and record whether every format
    was produced; before that, record what is still unwritten."""
    missing = unwritten(ws)
    if missing:
        put(ws, "formats", {"digest": "", "pdf": False, "reason": "", "unwritten": missing})
        return
    key, files, reason = render(ws)
    previous = ws.get("formats") or {}
    if previous.get("digest") == key:
        return
    put(
        ws,
        "formats",
        {
            "digest": key,
            "pdf": "paper.pdf" in files,
            "reason": reason,
            "unwritten": [],
            "sizes": {name: len(content) for name, content in sorted(files.items())},
        },
    )
