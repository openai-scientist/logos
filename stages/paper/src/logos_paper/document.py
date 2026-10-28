"""The manuscript as an ordered list of blocks, the one model every format renders.

Text in a block may hold the tokens of ``tokens.py``. A renderer turns a ``{{ref:id}}`` into the
fact's text, a ``{{cite:card}}`` into the number of its reference, a ``{{fig:F2}}`` into
"Figure 2" and drops ``{{claim:..}}`` and ``{{point:..}}``. Numbers of figures, tables and
references are given here, once, so every format prints the same ones."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from logos_paper.facts import Fact
from logos_paper.tokens import TOKEN

Placement = Literal["main", "supplement"]


class Block(BaseModel):
    kind: Literal["heading", "paragraph", "list", "figure", "table"]
    #: The manuscript anchor of the block, such as ``methods.statistics``; a checklist item or a
    #: review finding points at it.
    anchor: str
    level: int = 0  # headings: 1 for a section, 2 for a subsection
    text: str = ""  # heading text, or a paragraph with tokens
    items: list[str] = Field(default_factory=list)  # list items with tokens
    ref: str = ""  # the slot id of a figure, the id of a table
    author: Literal["code", "scribe"] = "code"


class FigureFile(BaseModel):
    png: str  # file names inside the pack, such as ``figures/F2.png``
    pdf: str


class FigureMeta(BaseModel):
    slot_id: str
    chart_key: str
    placement: Placement
    number: int = 0  # set by ``number``
    caption: str  # tokens allowed
    standard: str
    files: FigureFile
    #: Every number drawn, with the bundle pointer it was read from.
    drawn: list[dict[str, object]] = Field(default_factory=list)
    #: The required elements of its registry entry, each with whether the render has it.
    elements: dict[str, bool] = Field(default_factory=dict)
    hypothesis_id: str | None = None


class Table(BaseModel):
    id: str  # T1, T2 ... or S1 ... for the supplement
    placement: Placement
    number: int = 0
    caption: str
    columns: list[str]
    rows: list[list[str]]  # cells with tokens; every number is a {{ref:..}}
    notes: list[str] = Field(default_factory=list)


class Reference(BaseModel):
    card_id: str
    record_id: str
    number: int = 0
    key: str  # BibTeX key
    title: str
    year: int | None = None
    doi: str = ""
    authors: list[str] = Field(default_factory=list)
    journal: str = ""
    #: True when doi.org answered for the DOI with its metadata.
    resolved: bool = False
    #: The quotes of the card a sentence may cite, by quote id (``design``, ``effect1`` ...).
    quotes: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    title: str
    blocks: list[Block]
    figures: list[FigureMeta]
    tables: list[Table]
    references: list[Reference]
    facts: dict[str, Fact]


def texts(document: Document) -> list[str]:
    """Every text of the document that may hold tokens, in reading order."""
    found: list[str] = [document.title]
    tables = {t.id: t for t in document.tables}
    figures = {f.slot_id: f for f in document.figures}
    for block in document.blocks:
        if block.kind in ("heading", "paragraph"):
            found.append(block.text)
        elif block.kind == "list":
            found += block.items
        elif block.kind == "figure" and block.ref in figures:
            found.append(figures[block.ref].caption)
        elif block.kind == "table" and block.ref in tables:
            table = tables[block.ref]
            found += [table.caption, *[c for row in table.rows for c in row], *table.notes]
    return found


def number(document: Document) -> Document:
    """The document with figures, tables and cited references numbered in reading order: main
    figures and tables first, then the supplement; references by first citation. A reference
    never cited keeps number 0 and is not printed."""
    order = [b.ref for b in document.blocks if b.kind == "figure"]
    figures = sorted(
        document.figures,
        key=lambda f: (f.placement != "main", order.index(f.slot_id) if f.slot_id in order else 99),
    )
    numbered_figures, counts = [], {"main": 0, "supplement": 0}
    for figure in figures:
        counts[figure.placement] += 1
        numbered_figures.append(figure.model_copy(update={"number": counts[figure.placement]}))
    table_order = [b.ref for b in document.blocks if b.kind == "table"]
    tables = sorted(
        document.tables,
        key=lambda t: (
            t.placement != "main",
            table_order.index(t.id) if t.id in table_order else 99,
        ),
    )
    numbered_tables, counts = [], {"main": 0, "supplement": 0}
    for table in tables:
        counts[table.placement] += 1
        numbered_tables.append(table.model_copy(update={"number": counts[table.placement]}))
    cited: list[str] = []
    for text in texts(document):
        for match in TOKEN.finditer(text):
            if match[1] == "cite":
                card = match[2].partition("#")[0]
                if card not in cited:
                    cited.append(card)
    references = [
        r.model_copy(update={"number": cited.index(r.card_id) + 1 if r.card_id in cited else 0})
        for r in document.references
    ]
    references.sort(key=lambda r: (r.number == 0, r.number))
    return document.model_copy(
        update={"figures": numbered_figures, "tables": numbered_tables, "references": references}
    )


def label(document: Document, kind: str, value: str) -> str:
    """The printed label of a fig, tab or cite token of a numbered document."""
    if kind == "fig":
        figure = next((f for f in document.figures if f.slot_id == value), None)
        if figure is None:
            return value
        prefix = "Figure" if figure.placement == "main" else "Supplementary Figure"
        return f"{prefix} {figure.number}"
    if kind == "tab":
        table = next((t for t in document.tables if t.id == value), None)
        if table is None:
            return value
        prefix = "Table" if table.placement == "main" else "Supplementary Table"
        return f"{prefix} {table.number}"
    if kind == "cite":
        card = value.partition("#")[0]
        reference = next((r for r in document.references if r.card_id == card), None)
        return f"[{reference.number}]" if reference and reference.number else "[?]"
    raise ValueError(f"no label for {kind}")


def plain(document: Document, text: str) -> str:
    """``text`` with every token rendered as plain text: what a reviewer reads."""

    def one(match) -> str:
        kind, value = match[1], match[2]
        if kind == "ref":
            fact = document.facts.get(value)
            return fact.text if fact else f"[unknown fact {value}]"
        if kind in ("claim", "point"):
            return ""
        return label(document, kind, value)

    return " ".join(TOKEN.sub(one, text).split())
