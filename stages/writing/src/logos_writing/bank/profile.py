"""The writing frame built from a run's bank snapshot (logos spec 11, WB-301 to WB-306).

The bank decides which sections the venue's paper has and in what order, and the formats it states
with a source. Logos keeps what its approved rules rest on (WB-614): the slots of each section and
the statements they take, the guidance, tenses and sentence caps of the generic profile, and the
sections the bank has no section for (Q-B16):

- Data and Limitations, always (Q-B1);
- Conclusion, even for a venue without one: the paper ends on what it learned (Q-1901, CR-1410);
- Related work only where the venue has it, written as logos writes it (from literature cards); a
  venue that requires it is told at the checklist, never by failing the run.

A format the bank does not state keeps the generic value, and the frame says so (WB-306).
"""

from __future__ import annotations

import re
from typing import Any

from logos_writing.journal import GENERIC, JournalProfile, SectionSpec

#: Bank section roles logos writes, by logos section id.
ROLES = ("introduction", "related_work", "methods", "results", "discussion", "conclusion")
SETTINGS = "the generic profile (the journal does not say)"
NUMBERED = re.compile(r"\b(numbered|numeric|vancouver|superscript)\b", re.I)
AUTHOR_YEAR = re.compile(r"\b(author[- ]year|harvard|apa)\b", re.I)


def _status_note(frame: Any) -> str:
    drafts = sum(
        1 for entries in frame.collections.values() for e in entries if e.get("status") == "draft"
    )
    total = sum(len(entries) for entries in frame.collections.values())
    title = frame.blueprint.get("title") or frame.context_id
    return (
        f"From the Writing Bank, release {frame.release.release}: {title}. {drafts} of its "
        f"{total} entries are still drafts and only suggest; check the journal's own "
        "instructions to authors before submitting."
    )


def _citation_style(journal: dict[str, Any]) -> tuple[str, str]:
    """The citation style the venue states, with where it says so; the generic one otherwise."""
    compliance = (journal.get("signature") or {}).get("editorial_compliance") or {}
    stated = compliance.get("reference_style")
    if isinstance(stated, str):
        where = f"{journal.get('name', journal['id'])}: “{stated}” (Writing Bank)"
        if NUMBERED.search(stated):
            return "numeric", where
        if AUTHOR_YEAR.search(stated):
            return "author_year", where
    return GENERIC.citation_style, SETTINGS


def _venue_sections(blueprint: dict[str, Any]) -> list[dict[str, Any]]:
    """The bank sections logos writes, first one of each role, in the blueprint's order."""
    seen, out = set(), []
    for section in blueprint.get("sections") or []:
        role = section.get("section")
        if role in ROLES and role not in seen:
            seen.add(role)
            out.append(section)
    return out


def section_order(blueprint: dict[str, Any]) -> list[str]:
    """The logos sections in the venue's order: Data before Methods, Limitations then Conclusion
    after Discussion; a Conclusion the venue has stays where the venue puts it."""
    order = [s["section"] for s in _venue_sections(blueprint)]
    if "data" not in order:
        at = (
            order.index("methods")
            if "methods" in order
            else (order.index("introduction") + 1 if "introduction" in order else 0)
        )
        order.insert(at, "data")
    if "limitations" not in order:
        at = order.index("discussion") + 1 if "discussion" in order else len(order)
        order.insert(at, "limitations")
    if "conclusion" not in order:
        order.insert(order.index("limitations") + 1, "conclusion")
    return order


def profile_from_frame(frame: Any) -> JournalProfile:
    """The journal profile of a run that has a bank snapshot."""
    blueprint, journal, context = frame.blueprint, frame.journal, frame.context
    venue = {s["section"]: s for s in _venue_sections(blueprint)}
    generic = {s.section_id: s for s in GENERIC.sections}
    sources: dict[str, str] = {}
    sections: list[SectionSpec] = []
    for section_id in section_order(blueprint):
        base = generic[section_id]
        bank = venue.get(section_id)
        update: dict[str, Any] = {}
        if bank is not None:
            label = (bank.get("label") or "").strip()
            purpose = (bank.get("purpose") or "").strip()
            told = " ".join(x for x in (label and f"The venue's section: {label}.", purpose) if x)
            if told:
                update["guidance"] = f"{base.guidance} {told}"
            budget = bank.get("wordBudget")
            if isinstance(budget, int) and budget > 0:
                update["words"] = (min(base.words[0], budget), budget)
                sources[f"words.{section_id}"] = (
                    f"{journal.get('name', journal['id'])} (Writing Bank)"
                )
        # Related work is required where the venue's template requires it (logos spec 15, W19,
        # in place of Q-B16): the outline gives it the background on prior studies when the run
        # has literature cards, and a run without cards has none to give (``outline_problems``).
        if section_id == "related_work":
            update["required"] = bool((bank or {}).get("required"))
        sections.append(base.model_copy(update=update))
    limits = blueprint.get("wordLimits") or {}
    abstract = limits.get("abstract")
    abstract_words = GENERIC.abstract_words
    if isinstance(abstract, int) and abstract > 0:
        abstract_words = (min(GENERIC.abstract_words[0], abstract), abstract)
        sources["abstract_words"] = f"{journal.get('name', journal['id'])} (Writing Bank)"
    else:
        sources["abstract_words"] = SETTINGS
    citation_style, sources["citation_style"] = _citation_style(journal)
    article = blueprint.get("names", {}).get(context.get("articleType", ""), "research article")
    return GENERIC.model_copy(
        update={
            "profile_id": f"bank:{frame.journal_id}/{frame.context_id}",
            "name": journal.get("name", frame.journal_id),
            "article_type": article.lower() if isinstance(article, str) else "research article",
            "abstract_words": abstract_words,
            "sections": sections,
            "citation_style": citation_style,
            "structure_fixed": False,
            "note": _status_note(frame),
            "sources": sources,
            "source_url": None,
        }
    )
