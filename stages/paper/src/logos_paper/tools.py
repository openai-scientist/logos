"""The Scribe's tools: the brief of a section, a search of the facts table, and the one way to
store a section's text (refused when it breaks provenance or a verdict)."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import CATALOGUE
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_paper.checklist import ITEMS
from logos_paper.document import plain
from logos_paper.lexicon import FITTING
from logos_paper.pack import refresh_formats
from logos_paper.sections import BY_ID, SECTIONS, Context, allowed_points, gaps, refusals
from logos_paper.tokens import TOKEN
from logos_paper.workspace import context_of, document_of, figures_of, manuscript_of, put

WRITE = CATALOGUE["paper.write_section"]
READ = CATALOGUE["paper.read_evidence"]
ACTIONS = {WRITE.name: WRITE, READ.name: READ}

_TITLE_CHARS = 100
_CARDS_MAX = 8
_FOUND_MAX = 40
_RESULT_KEYS = (
    "estimate",
    "interval",
    "p",
    "percent",
    "percent_interval",
    "sesoi",
    "verdict",
    "grade",
    "n",
    "power",
)
_DESIGN_FACTS = (
    "data.rows",
    "split.confirmation",
    "split.reserve",
    "validation.rows",
    "hypotheses.count",
    "ci_level",
)
_ITEM_TEXT = {item.id: item.text for item in ITEMS}
_STUDY_ANCHORS = ("methods.design", "methods.setting", "methods.variables")
_STUDY_CHARS = 450


def refuse(reason: str) -> dict[str, Any]:
    return {"error": reason}


class SectionArgs(BaseModel):
    section: str = Field(description="A section id: " + ", ".join(s.id for s in SECTIONS))


class FindArgs(BaseModel):
    query: str = Field(description="Part of a fact id, such as 'H2.' or 'lit.' or 'missing'.")


class CardsArgs(BaseModel):
    cards: list[str] = Field(description="Card ids, at most eight, such as ['c3', 'c7'].")


class WriteArgs(BaseModel):
    section: str = Field(description="A section id: " + ", ".join(s.id for s in SECTIONS))
    text: str = Field(
        description="The whole text of the section, with tokens. Separate paragraphs with a "
        "blank line; a list item starts with '- '."
    )


def _fact_rows(context: Context, ids: list[str]) -> dict[str, str]:
    """Fact id -> what it prints; a result whose claim is not the start of its id names it."""
    rows = {}
    for i in dict.fromkeys(ids):
        fact = context.facts.get(i)
        if fact is None:
            continue
        own = fact.claim and not i.startswith(fact.claim + ".")
        rows[i] = fact.text + (f" (a result of {fact.claim})" if own else "")
    return rows


def _section_facts(section_id: str, context: Context) -> list[str]:
    ids = list(_DESIGN_FACTS)
    if section_id == "introduction":
        return ids + sorted(f for f in context.facts if f.startswith("lit."))
    if section_id == "discussion.limitations":
        for limitation in context.limitations.values():
            ids += limitation.facts
        ids += [f"{h}.power" for h in context.hypotheses]
        return ids
    if not BY_ID[section_id].results_scope:
        return ids
    for claim in context.claims.values():
        ids += [f"{claim.id}.{key}" for key in _RESULT_KEYS]
    ids += [f for f, fact in context.facts.items() if fact.claim and f.startswith("explore.")]
    if section_id == "discussion.interpretation":
        ids += sorted(f for f in context.facts if f.startswith("lit.") and f.endswith(".value"))
    return ids


def _claims(section_id: str, context: Context) -> dict[str, Any]:
    """The hypotheses in full, every other claim by its verdict, and the words each verdict
    allows."""
    if not BY_ID[section_id].results_scope:
        return {}
    hypotheses, others = [], {}
    for claim in context.claims.values():
        if claim.id not in context.hypotheses:
            others[claim.id] = claim.verdict
            continue
        rules = [
            rule
            for rule, holds in (
                ("observational: no causal words", claim.observational),
                ("gate closed: never significant", claim.gate_closed),
                ("exploratory: never confirmed", claim.exploratory),
            )
            if holds
        ]
        hypotheses.append(
            {"claim": claim.id, "verdict": claim.verdict, "about": claim.label, "rules": rules}
        )
    verdicts = {c.verdict for c in context.claims.values()}
    return {
        "hypotheses": hypotheses,
        "other_claims": others,
        "words_that_fit": {v: FITTING[v] for v in sorted(verdicts) if v in FITTING},
    }


def _citable(section_id: str, context: Context) -> list[dict[str, Any]]:
    """The cards a section may cite, by title and quote ids; read_cards gives the quotes."""
    if not BY_ID[section_id].min_citations and section_id != "discussion.generalisability":
        return []
    return [
        {
            "card": r.card_id,
            "title": r.title[:_TITLE_CHARS],
            "year": r.year,
            "quotes": sorted(r.quotes),
        }
        for r in context.references.values()
        if r.resolved
    ]


def _points(section_id: str, context: Context) -> list[dict[str, str]]:
    section = BY_ID[section_id]
    rows = [{"point": p, "cover": _ITEM_TEXT.get(p, "")} for p in section.points]
    if section.all_limitations:
        rows += [
            {
                "point": lid,
                "cover": limitation.text
                + (f" ({', '.join(limitation.hypotheses)})" if limitation.hypotheses else ""),
            }
            for lid, limitation in context.limitations.items()
        ]
    return rows


def _clip(text: str, limit: int) -> str:
    """``text`` cut at the last full stop before ``limit`` characters."""
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[: cut + 1] if cut > 0 else text[:limit]


def study(ws: Workspace) -> dict[str, Any]:
    """The study as the code-written methods describe it: design, data source and each
    hypothesis with its exposure and outcome. The Scribe describes the study only with these."""
    document, _ = document_of(ws)
    found: dict[str, list[str]] = {}
    for block in document.blocks:
        if block.kind == "paragraph" and block.anchor in _STUDY_ANCHORS:
            found.setdefault(block.anchor, []).append(plain(document, block.text))
    hypotheses = context_of(ws).hypotheses
    return {
        "design": _clip(" ".join(found.get("methods.design", [])), _STUDY_CHARS),
        "source": _clip(" ".join(found.get("methods.setting", [])), _STUDY_CHARS),
        "hypotheses": [
            _clip(text, _STUDY_CHARS)
            for text in found.get("methods.variables", [])
            if text.split(" ", 1)[0] in hypotheses
        ],
    }


def brief(ws: Workspace, section_id: str) -> dict[str, Any]:
    section = BY_ID[section_id]
    context = context_of(ws)
    text = manuscript_of(ws).get(section_id, "")
    figures = {f.slot_id: f for f in figures_of(ws)}
    return {
        "section": section.id,
        "title": section.title,
        "purpose": section.purpose,
        "study": study(ws),
        "years_you_may_type": context.years,
        "words": list(section.words),
        "states_results": section.results_scope,
        "must_state_with_claim_token": (
            context.hypotheses
            if section.all_hypotheses
            else ([context.primary] if section.primary_hypothesis else [])
        ),
        "least_citations": min(section.min_citations, len(context.citable())),
        "points_to_cover": _points(section_id, context),
        "claims": _claims(section_id, context),
        "facts": _fact_rows(context, _section_facts(section_id, context)),
        "citable": _citable(section_id, context),
        "figures": {
            sid: f"{f.placement}: {TOKEN.sub('', f.caption)[:100]}" for sid, f in figures.items()
        },
        "tables": sorted(context.tables),
        "current_text": text,
        "current_gaps": gaps(section, text, context) if text else [],
    }


def _brief(ctx: RunContext, args: SectionArgs) -> dict[str, Any]:
    if args.section not in BY_ID:
        return refuse(f"no section {args.section!r}; the sections are " + ", ".join(BY_ID))
    return brief(current_workspace(), args.section)


def _find(ctx: RunContext, args: FindArgs) -> dict[str, Any]:
    context = context_of(current_workspace())
    query = args.query.strip().lower()
    found = [f for f in context.facts if query in f.lower()]
    return {
        "facts": _fact_rows(context, found[:_FOUND_MAX]),
        "more": max(0, len(found) - _FOUND_MAX),
    }


def _cards(ctx: RunContext, args: CardsArgs) -> dict[str, Any]:
    references = context_of(current_workspace()).references
    found, unknown = {}, []
    for card in args.cards[:_CARDS_MAX]:
        reference = references.get(card)
        if reference is None or not reference.resolved:
            unknown.append(card)
            continue
        found[card] = {"title": reference.title, "year": reference.year, "quotes": reference.quotes}
    return {"cards": found} | ({"not_citable": unknown} if unknown else {})


def store(ws: Workspace, section_id: str, text: str) -> dict[str, Any]:
    """Store ``text`` as the section when no check refuses it; the result says what it still
    lacks."""
    section = BY_ID[section_id]
    context = context_of(ws)
    text = text.strip()
    problems = refusals(section, text, context)
    if problems:
        return {
            "stored": False,
            "problems": problems,
            "next": "fix every problem and write the whole section again",
        }
    manuscript = manuscript_of(ws)
    manuscript[section_id] = text
    put(ws, "manuscript", manuscript, Actor.agent)
    refresh_formats(ws)
    left = gaps(section, text, context)
    return {
        "stored": True,
        "still_lacks": left,
        "points_allowed": sorted(allowed_points(section, context)),
        "unwritten_sections": [s.id for s in SECTIONS if not manuscript.get(s.id)],
    }


def _write(ctx: RunContext, args: WriteArgs) -> dict[str, Any]:
    if args.section not in BY_ID:
        return refuse(f"no section {args.section!r}; the sections are " + ", ".join(BY_ID))
    return store(current_workspace(), args.section, args.text)


def _describe(args: WriteArgs) -> str:
    section = BY_ID.get(args.section)
    return f"Write the {section.title.lower()} of the paper" if section else "Write a section"


def scribe_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "section_brief",
                "What a section must hold: its purpose and length, the claims it states with "
                "their verdicts and fitting words, the points it covers, the facts it may print, "
                "the citable cards with their quotes, and its current text and gaps.",
                SectionArgs,
                _brief,
                memo=False,
            ),
            READ.name,
        ),
        HarnessTool(
            Tool(
                "find_facts",
                "Search the facts table by part of an id; every number you print is one of these.",
                FindArgs,
                _find,
            ),
            READ.name,
        ),
        HarnessTool(
            Tool(
                "read_cards",
                "The full quotes of citable cards; cite a card as {{cite:CARD#QUOTE}} with the "
                "quote that supports your sentence.",
                CardsArgs,
                _cards,
            ),
            READ.name,
        ),
        HarnessTool(
            Tool(
                "write_section",
                "Store the whole text of one section. A text that breaks a rule is refused with "
                "the reasons and nothing is stored; a stored text may still lack points.",
                WriteArgs,
                _write,
                mutates=True,
            ),
            WRITE.name,
            describe=_describe,
        ),
    ]
