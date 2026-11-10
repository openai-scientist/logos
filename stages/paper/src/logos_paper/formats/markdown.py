"""The manuscript as Markdown."""

from __future__ import annotations

import base64
from collections.abc import Mapping

from logos_paper.document import Block, Document, FigureMeta, Reference, Table, label
from logos_paper.formats import (
    cited_references,
    reference_sentences,
    substitute,
    used_facts,
)


def _render(document: Document, text: str) -> str:
    rendered = substitute(
        document,
        text,
        literal=lambda s: s,
        ref=lambda fact: fact.text,
        cite=lambda text, _reference: text,
        fig=lambda _slot, text: text,
        tab=lambda _id, text: text,
    )
    return " ".join(rendered.split())


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _figure(document: Document, figure: FigureMeta, images: Mapping[str, bytes]) -> str:
    name = label(document, "fig", figure.slot_id)
    caption = _render(document, figure.caption)
    png = images.get(figure.files.png)
    target = "data:image/png;base64," + base64.b64encode(png).decode() if png else figure.files.png
    return f"![{name}]({target})\n\n*{name}. {caption}*"


def _table(document: Document, table: Table) -> str:
    name = label(document, "tab", table.id)
    lines = [f"**{name}.** {_render(document, table.caption)}", ""]
    lines.append("| " + " | ".join(_cell(c) for c in table.columns) + " |")
    lines.append("|" + "|".join(" --- " for _ in table.columns) + "|")
    for row in table.rows:
        lines.append("| " + " | ".join(_cell(_render(document, c)) for c in row) + " |")
    notes = [_render(document, n) for n in table.notes]
    return "\n".join(lines + ([""] + [f"*{n}*" for n in notes] if notes else []))


def _block(document: Document, block: Block, images: Mapping[str, bytes]) -> str:
    if block.kind == "heading":
        return f"{'#' * (block.level + 1)} {_render(document, block.text)}"
    if block.kind == "paragraph":
        return _render(document, block.text)
    if block.kind == "list":
        return "\n".join(f"- {_render(document, item)}" for item in block.items)
    if block.kind == "figure":
        figure = next(f for f in document.figures if f.slot_id == block.ref)
        return _figure(document, figure, images)
    return _table(document, next(t for t in document.tables if t.id == block.ref))


def _reference_line(reference: Reference) -> str:
    sentences = reference_sentences(reference)
    if reference.doi:
        sentences.append(f"https://doi.org/{reference.doi}")
    return " ".join(sentences)


def markdown(document: Document, images: Mapping[str, bytes] | None = None) -> str:
    """The whole paper as Markdown: title, blocks, references, then the numbers appendix. A
    figure whose PNG is in ``images`` (by its pack path) is embedded; any other is linked."""
    sections = [f"# {_render(document, document.title)}"]
    sections += [_block(document, block, images or {}) for block in document.blocks]
    references = cited_references(document)
    if references:
        sections.append("## References")
        sections.append("\n\n".join(f"[{r.number}] {_reference_line(r)}" for r in references))
    facts = used_facts(document)
    if facts:
        rows = [
            f"| {_cell(f.id)} | {_cell(f.text)} | {_cell('; '.join(f.sources))} |" for f in facts
        ]
        sections.append("## Numbers and their sources")
        sections.append("\n".join(["| Id | Printed | Sources |", "| --- | --- | --- |", *rows]))
    return "\n\n".join(sections) + "\n"
