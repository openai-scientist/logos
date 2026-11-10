"""The contract of a paper: twelve checks over the workspace. Each reads only workspace objects,
so a rerun of a check gives the same answer for the same objects."""

from __future__ import annotations

from collections.abc import Callable

from logos_engine.harness import CheckResult, ContractItem, Workspace

from logos_paper.back import AUTHOR_ONLY
from logos_paper.document import texts
from logos_paper.lexicon import check_sentence
from logos_paper.pack import pack_key
from logos_paper.sections import BY_ID, SECTIONS, Section, gaps
from logos_paper.tokens import sentences, tokens
from logos_paper.workspace import (
    context_of,
    document_of,
    figures_of,
    limits_of,
    manuscript_of,
    references_of,
)

_SHOWN = 6  # problems named in a reason


def _reason(problems: list[str]) -> str:
    shown = "; ".join(problems[:_SHOWN])
    more = len(problems) - _SHOWN
    return shown + (f"; and {more} more" if more > 0 else "")


def _result(problems: list[str]) -> CheckResult:
    return CheckResult(not problems, _reason(problems))


#: The Scribe's sections in three items, in the order authors write them: the results first, the
#: abstract last. Each item is its own repair task, so one writer's context holds one part.
PARTS = {
    "results_text": ("results.narrative",),
    "discussion": (
        "discussion.key",
        "discussion.limitations",
        "discussion.interpretation",
        "discussion.generalisability",
        "conclusion",
    ),
    "front_matter": ("title", "abstract", "introduction"),
}


def check_part(part: str) -> Callable[[Workspace], CheckResult]:
    """Every section of ``part`` is written, within its length, and states what it must."""

    def check(ws: Workspace) -> CheckResult:
        return _sections(ws, [BY_ID[sid] for sid in PARTS[part]])

    return check


def _sections(ws: Workspace, wanted: list[Section]) -> CheckResult:
    manuscript, context = manuscript_of(ws), context_of(ws)
    problems = []
    for section in wanted:
        text = manuscript.get(section.id, "")
        if not text.strip():
            problems.append(f"{section.id} is not written")
            continue
        problems += [
            g for g in gaps(BY_ID[section.id], text, context) if "lacks the points" not in g
        ]
    return _result(problems)


def check_reporting(ws: Workspace) -> CheckResult:
    """Every STROBE and RECORD item is reported, awaits the authors with a reason, or does not
    apply with a reason."""
    _, rows = document_of(ws)
    missing = [f"{r.id} ({r.reason})" for r in rows if r.status == "missing"]
    return _result([f"checklist item {m} is missing" for m in missing])


def check_claims(ws: Workspace) -> CheckResult:
    """Every sentence of the whole paper, the title and the code-written ones included, states
    a result only with its claim token and only in words its verdict allows."""
    document, _ = document_of(ws)
    context = context_of(ws)
    results_anchors = {s.id for s in SECTIONS if s.results_scope} | {
        "results.main",
        "results.other",
    }
    problems = [
        p
        for sentence in sentences(document.title)
        for p in check_sentence(sentence, context.claims, context.facts, True)
    ]
    for block in document.blocks:
        if block.kind not in ("paragraph", "list"):
            continue
        for text in [block.text, *block.items]:
            for sentence in sentences(text):
                problems += check_sentence(
                    sentence,
                    context.claims,
                    context.facts,
                    block.anchor in results_anchors,
                    implicit=not block.anchor.startswith("methods."),
                )
    return _result(list(dict.fromkeys(problems)))


def check_figures_tables(ws: Workspace) -> CheckResult:
    """Enough main figures, each drawn number read from a record that still holds it, with every
    required element, every figure and table token pointing at one the pack holds, and the
    visual check done unless an admin turned it off."""
    figures = figures_of(ws)
    problems = []
    main = [f for f in figures if f.placement == "main"]
    floor = limits_of(ws).min_main_figures
    if len(main) < floor:
        problems.append(f"the pack has {len(main)} main figures; it needs {floor}")
    for slot, found in sorted((ws.get("figure_problems") or {}).items()):
        problems += [f"{slot}: {p}" for p in found]
    document, _ = document_of(ws)
    known = {"fig": {f.slot_id for f in document.figures}, "tab": {t.id for t in document.tables}}
    for text in texts(document):
        for token in tokens(text):
            if token.kind in known and token.value not in known[token.kind]:
                problems.append(f"{{{{{token.kind}:{token.value}}}}} names no {token.kind}")
    visual = ws.get("figure_review") or {}
    if visual.get("ran") is False and not visual.get("off"):
        problems.append(f"the visual check of the figures did not run: {visual.get('reason')}")
    return _result(list(dict.fromkeys(problems)))


def check_citations(ws: Workspace) -> CheckResult:
    """Every citation names a card whose DOI resolved, with a quote of that card."""
    references = {r.card_id: r for r in references_of(ws)}
    problems = []
    for text in manuscript_of(ws).values():
        for token in tokens(text):
            if token.kind != "cite":
                continue
            reference = references.get(token.card)
            if reference is None:
                problems.append(f"{token.value} names no card of the literature base")
            elif not reference.resolved:
                problems.append(f"{token.card}: its DOI did not resolve")
            elif token.quote not in reference.quotes:
                problems.append(f"{token.value} names no quote of its card")
    if not any(r.resolved for r in references.values()):
        problems.append("no reference of the literature base resolved at doi.org")
    return _result(list(dict.fromkeys(problems)))


def check_limitations(ws: Workspace) -> CheckResult:
    """The limitations section covers every limitation code found."""
    context = context_of(ws)
    text = manuscript_of(ws).get("discussion.limitations", "")
    covered = {t.value for t in tokens(text) if t.kind == "point"}
    missing = sorted(set(context.limitations) - covered)
    if not text.strip():
        return CheckResult(False, "the limitations section is not written")
    return _result([f"limitation {m} is not discussed" for m in missing])


def check_reproducibility(ws: Workspace) -> CheckResult:
    """The reproducibility record prints the lock, the file hashes and the rerun."""
    document, _ = document_of(ws)
    facts = {
        t.value
        for b in document.blocks
        if b.anchor == "reproducibility"
        for item in b.items
        for t in tokens(item)
        if t.kind == "ref"
    }
    needed = {"lock.spec_hash", "lock.program_hash", "lock.split_digest"}
    return _result([f"the record lacks {f}" for f in sorted(needed - facts)])


def check_declarations(ws: Workspace) -> CheckResult:
    """Every declaration a journal asks for is present; what only the authors know is marked."""
    document, _ = document_of(ws)
    headings = {b.text for b in document.blocks if b.kind == "heading"}
    wanted = [*AUTHOR_ONLY, "Use of artificial intelligence", "Data availability"]
    missing = [w for w in wanted if w not in headings]
    if missing:
        return _result([f"the declaration {m} is missing" for m in missing])
    return CheckResult(True, f"{len(AUTHOR_ONLY)} declarations await the authors")


def check_review(ws: Workspace) -> CheckResult:
    """The independent review left no blocking finding open; it runs after the work. A known
    risk is named by its anchor (the hand-off states its scenario once, as its own gap); a
    reviewer that gave no answer and a finding the fix could not change are stated whole."""
    review = ws.get("review")
    if review is None:
        return CheckResult(True, "the review runs after the work", not_applicable=True)
    risks = [r["anchor"] for r in review.get("known_risks", [])]
    risks += [
        f"{name} did not review: {why}"
        for name, why in sorted((ws.get("reviewers_failed") or {}).items())
    ]
    risks += [f"{r['anchor']}: {r['failure_scenario']}" for r in ws.get("unfixable") or []]
    return _result([f"open after review: {r}" for r in risks])


def check_formats(ws: Workspace) -> CheckResult:
    """The pack holds the Markdown, the PDF and the sources of the current manuscript."""
    formats = ws.get("formats") or {}
    if formats.get("unwritten"):
        return CheckResult(
            False, "rendered once every section is written: " + ", ".join(formats["unwritten"])
        )
    document, _ = document_of(ws)
    if formats.get("digest") != pack_key(ws, document):
        return CheckResult(False, "the formats were rendered from an older manuscript")
    if not formats.get("pdf"):
        return CheckResult(False, f"the PDF did not compile: {formats.get('reason')}")
    return CheckResult(True)


CONTRACT = [
    *(ContractItem(part, f"manuscript.{part}", check_part(part)) for part in PARTS),
    ContractItem("reporting_checklist", "manuscript.points", check_reporting),
    ContractItem("claims", "manuscript.claims", check_claims),
    ContractItem("citations", "manuscript.citations", check_citations),
    ContractItem("limitations", "manuscript.discussion.limitations", check_limitations),
    ContractItem("figures_tables", "figures.slots", check_figures_tables),
    ContractItem("reproducibility", "manuscript.reproducibility", check_reproducibility),
    ContractItem("declarations", "manuscript.declarations", check_declarations),
    ContractItem("review", "review.known_risks", check_review),
    ContractItem(
        "formats",
        "formats.pdf",
        check_formats,
        requires=tuple(PARTS),
    ),
]
