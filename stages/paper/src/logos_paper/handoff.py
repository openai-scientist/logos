"""The published files: the paper pack (the hand-off), the Markdown paper, the PDF, the
editable sources and the facts table."""

from __future__ import annotations

from collections import Counter

from logos_contract.handoff import PaperPack, content_hash
from logos_engine.harness import Workspace

from logos_paper import checklist
from logos_paper.pack import render
from logos_paper.workspace import document_of, inputs_of

PACK_ID = "paper-pack"


def build_pack(ws: Workspace) -> PaperPack:
    inputs = inputs_of(ws)
    document, rows = document_of(ws)
    counts = Counter(r.status for r in rows)
    return PaperPack(
        id=PACK_ID,
        version=1,
        pinned={
            obj.id: content_hash(obj)
            for obj in (inputs.bundle, inputs.plan, inputs.lock, inputs.snapshot, inputs.base)
        },
        sections=[
            {"title": document.title},
            *(block.model_dump(mode="json") for block in document.blocks),
        ],
        figures=[f.model_dump(mode="json") for f in document.figures],
        tables=[t.model_dump(mode="json") for t in document.tables],
        references=[r.model_dump(mode="json") for r in document.references if r.number],
        reporting_checklist={
            "standards": [checklist.STROBE, checklist.RECORD],
            "counts": dict(sorted(counts.items())),
            "rows": [r.model_dump(mode="json") for r in rows],
        },
    )


def _file(name: str):
    def build(ws: Workspace) -> bytes | None:
        return render(ws)[1].get(name)

    return build


build_markdown = _file("paper.md")
build_pdf = _file("paper.pdf")
build_sources = _file("paper_sources.zip")
build_facts = _file("facts.json")
