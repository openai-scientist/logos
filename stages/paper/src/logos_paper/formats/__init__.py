"""The formats a paper team edits and submits, rendered from one numbered ``Document``.

Every number printed is the text of a fact named by a ``{{ref:id}}`` token; a renderer never
formats a number itself."""

from __future__ import annotations

from collections.abc import Callable

from logos_paper.document import Document, Reference, label, texts
from logos_paper.facts import Fact
from logos_paper.tokens import TOKEN

MAX_AUTHORS = 6


def fact_of(document: Document, fact_id: str) -> Fact:
    """The fact a ref token names; ``KeyError`` when the table has none, because the engine
    checks references before rendering and a placeholder would hide the defect."""
    return document.facts[fact_id]


def substitute(
    document: Document,
    text: str,
    *,
    literal: Callable[[str], str],
    ref: Callable[[Fact], str],
    cite: Callable[[str, Reference | None], str],
    fig: Callable[[str, str], str],
    tab: Callable[[str, str], str],
) -> str:
    """``text`` with each token rendered by the callback of its kind and the words between
    tokens passed through ``literal``. ``claim`` and ``point`` tokens render as nothing. A cite of
    the card the cite just before it named (two quotes of one record) prints once."""
    parts: list[str] = []
    end = 0
    last_card = None
    for match in TOKEN.finditer(text):
        between = text[end : match.start()]
        kind, value = match[1], match[2]
        card = value.partition("#")[0] if kind == "cite" else None
        if card is not None and card == last_card and not between.strip():
            end = match.end()
            continue
        parts.append(literal(between))
        end = match.end()
        if kind not in ("claim", "point"):
            last_card = card
        if kind == "ref":
            parts.append(ref(fact_of(document, value)))
        elif kind == "cite":
            reference = next((r for r in document.references if r.card_id == card), None)
            parts.append(cite(label(document, kind, value), reference))
        elif kind == "fig":
            parts.append(fig(value, label(document, kind, value)))
        elif kind == "tab":
            parts.append(tab(value, label(document, kind, value)))
    parts.append(literal(text[end:]))
    return "".join(parts)


def used_facts(document: Document) -> list[Fact]:
    """The facts the document references, in order of first use."""
    order: list[str] = []
    for text in texts(document):
        for match in TOKEN.finditer(text):
            if match[1] == "ref" and match[2] not in order:
                order.append(match[2])
    return [fact_of(document, fact_id) for fact_id in order]


def cited_references(document: Document) -> list[Reference]:
    """The references cited at least once, sorted by number."""
    return sorted((r for r in document.references if r.number > 0), key=lambda r: r.number)


def authors_text(reference: Reference) -> str:
    names = reference.authors[:MAX_AUTHORS]
    text = ", ".join(names)
    return f"{text} et al." if len(reference.authors) > MAX_AUTHORS else text


def reference_sentences(reference: Reference) -> list[str]:
    """``Authors (year).``, ``Title.`` and ``Journal.``, each only when the reference has it."""
    head = authors_text(reference)
    if reference.year:
        head = f"{head} ({reference.year})".strip()
    parts = [head, reference.title.rstrip("."), reference.journal.rstrip(".")]
    return [p if p.endswith(".") else f"{p}." for p in parts if p]
