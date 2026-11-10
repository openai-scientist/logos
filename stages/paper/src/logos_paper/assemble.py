"""The manuscript put together: the code-written blocks, the Scribe's sections in their places,
the tables, the figures that were drawn, the references and the reporting checklist."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    LiteratureBase,
    Lock,
)

from logos_paper import checklist
from logos_paper.back import back_blocks
from logos_paper.document import Block, Document, FigureMeta, Reference, Table, number
from logos_paper.facts import Fact
from logos_paper.methods import _h, methods_blocks
from logos_paper.results import (
    main_table,
    other_table,
    results_blocks,
    unadjusted_fork,
)
from logos_paper.sections import BY_ID
from logos_paper.supplement import (
    envelope_table,
    ledger_table,
    missing_table,
    supplement_blocks,
    variables_table,
)
from logos_paper.tokens import tokens

#: Where each Scribe section goes, after the heading code writes for it.
_FRONT = ("abstract", "introduction")
_DISCUSSION = (
    "discussion.key",
    "discussion.limitations",
    "discussion.interpretation",
    "discussion.generalisability",
)
_RELATIVE = ("odds_ratio", "risk_ratio", "hazard_ratio")
_CUT = ("cut", "bin", "categorise")
_STATUS = {
    "mapped": "reported",
    "awaiting_author": "awaiting author",
    "not_applicable": "not applicable",
    "missing": "missing",
}


@dataclass(frozen=True)
class Inputs:
    bundle: EvidenceBundle
    plan: AnalysisPlan
    lock: Lock
    snapshot: DatasetSnapshot
    base: LiteratureBase


def awaiting_scribe(section_id: str) -> str:
    return f"[not written yet: {BY_ID[section_id].title.lower()}]"


def scribe_blocks(section_id: str, text: str | None) -> list[Block]:
    """The blocks of one Scribe section: a paragraph per blank-line-separated part, a list for
    lines that start with a dash."""
    if not text or not text.strip():
        return [Block(kind="paragraph", anchor=section_id, text=awaiting_scribe(section_id))]
    blocks: list[Block] = []
    for part in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in part.splitlines() if line.strip()]
        if lines and all(line.startswith(("- ", "* ")) for line in lines):
            blocks.append(
                Block(
                    kind="list",
                    anchor=section_id,
                    items=[line[2:].strip() for line in lines],
                    author="scribe",
                )
            )
        else:
            blocks.append(
                Block(kind="paragraph", anchor=section_id, text=" ".join(lines), author="scribe")
            )
    return blocks


def checklist_facts(inputs: Inputs, figures: list[FigureMeta]) -> checklist.Facts:
    primary = next((s for s in inputs.snapshot.sources if s.get("role") == "primary"), {})
    programs = [h["program"] for h in inputs.plan.hypotheses]
    return checklist.Facts(
        design=str((primary.get("attributes") or {}).get("design") or ""),
        linked=bool(inputs.snapshot.table_model.get("links")),
        has_flow_figure=any(f.chart_key == "flow_diagram" for f in figures),
        has_subgroup_search=bool(inputs.bundle.tried_ledger),
        categorised=any(t.get("kind") in _CUT for p in programs for t in p.get("transforms") or []),
        relative_measures=any(
            (h.get("decision_rule") or {}).get("metric") in _RELATIVE
            for h in inputs.plan.hypotheses
        ),
        has_unadjusted=any(unadjusted_fork(inputs.plan, h["id"]) for h in inputs.plan.hypotheses),
        has_descriptives=any(
            t.get("chart_key") == "descriptives" for t in inputs.bundle.tables_and_figures
        ),
        collection_dates=any(s.get("collected_from") for s in inputs.snapshot.sources),
    )


def points_of(manuscript: Mapping[str, str]) -> dict[str, set[str]]:
    return {
        section: {t.value for t in tokens(text) if t.kind == "point"}
        for section, text in manuscript.items()
    }


def _headings(blocks: list[Block]) -> dict[str, str]:
    found: dict[str, str] = {}
    for block in blocks:
        if block.kind == "heading" and block.anchor not in found:
            found[block.anchor] = block.text
    return found


def checklist_table(rows: list[checklist.Row], blocks: list[Block]) -> Table:
    headings = {**_headings(blocks), **{s: BY_ID[s].title for s in BY_ID}}
    cells = []
    for row in rows:
        where = headings.get(row.anchor, row.anchor) if row.anchor else ""
        note = "; ".join(p for p in (where, row.reason) if p)
        cells.append([row.id, row.standard, row.text, _STATUS[row.status], note])
    return Table(
        id="S5",
        placement="supplement",
        caption="Reporting checklist: STROBE for cross-sectional studies and its RECORD "
        "extension for routinely collected data.",
        columns=["Item", "Standard", "Recommendation", "Status", "Where or why"],
        rows=cells,
        notes=[checklist.STROBE + ".", checklist.RECORD + "."],
    )


def _blocks(
    inputs: Inputs,
    facts: Mapping[str, Fact],
    figures: list[FigureMeta],
    manuscript: Mapping[str, str],
) -> list[Block]:
    drawn = {f.slot_id for f in figures}
    main = [s["id"] for s in inputs.plan.figure_slots if s["id"] in drawn and _main(figures, s)]
    supplement = [
        s["id"] for s in inputs.plan.figure_slots if s["id"] in drawn and not _main(figures, s)
    ]
    blocks: list[Block] = []
    for section in _FRONT:
        blocks.append(_h(section, BY_ID[section].title, 1))
        blocks += scribe_blocks(section, manuscript.get(section))
    blocks += methods_blocks(inputs.plan, inputs.snapshot, inputs.bundle, facts, drawn)
    for block in results_blocks(inputs.plan, inputs.bundle, facts, main):
        if block.author == "scribe" and block.anchor == "results.narrative":
            blocks += scribe_blocks("results.narrative", manuscript.get("results.narrative"))
        else:
            blocks.append(block)
    # every main figure is placed: one the results text does not place closes the results
    placed = {b.ref for b in blocks if b.kind == "figure"}
    blocks += [
        Block(kind="figure", anchor="results.other", ref=slot)
        for slot in main
        if slot not in placed
    ]
    blocks.append(_h("discussion", "Discussion", 1))
    for section in _DISCUSSION:
        blocks.append(_h(section, BY_ID[section].title))
        blocks += scribe_blocks(section, manuscript.get(section))
    blocks.append(_h("conclusion", BY_ID["conclusion"].title, 1))
    blocks += scribe_blocks("conclusion", manuscript.get("conclusion"))
    blocks += back_blocks(inputs.snapshot, inputs.bundle, facts)
    blocks += supplement_blocks(inputs.bundle, supplement)
    return blocks


def _main(figures: list[FigureMeta], slot: Mapping[str, object]) -> bool:
    return next(f.placement for f in figures if f.slot_id == slot["id"]) == "main"


def build_document(
    inputs: Inputs,
    facts: Mapping[str, Fact],
    figures: list[FigureMeta],
    references: list[Reference],
    manuscript: Mapping[str, str],
) -> tuple[Document, list[checklist.Row]]:
    """The numbered manuscript and its checklist rows."""
    blocks = _blocks(inputs, facts, figures, manuscript)
    rows = checklist.rows(
        checklist_facts(inputs, figures),
        points_of(manuscript),
        {b.anchor for b in blocks},
    )
    tables = [
        main_table(inputs.plan, facts),
        other_table(inputs.plan, inputs.bundle, facts),
        variables_table(inputs.plan, inputs.snapshot),
        missing_table(inputs.plan, inputs.bundle, facts),
        checklist_table(rows, blocks),
    ]
    if inputs.bundle.tried_ledger:
        tables.append(ledger_table(inputs.bundle, facts))
    if inputs.bundle.envelope_log:
        tables.append(envelope_table(inputs.bundle, facts))
    title = (manuscript.get("title") or "").strip() or awaiting_scribe("title")
    document = Document(
        title=title,
        blocks=blocks,
        figures=figures,
        tables=tables,
        references=references,
        facts=dict(facts),
    )
    return number(document), rows
