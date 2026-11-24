"""The paper as the researcher edits it, checked again: the Platform calls this tool over a run's
files each time the researcher saves a change. Each section sent is scored on the same card its
stage scored it on (the rules of each sentence, of its paragraphs' plans and of its craft), so a
change that breaks a rule shows where it breaks it. The tool says; it never refuses a change."""

from __future__ import annotations

import re
from typing import Any

from logos_engine import RunContext

from logos_writing import craft
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    ParagraphContract,
    Sentence,
    WrittenSection,
    paragraph_problems,
    point_last_allowed,
    role_count_problems,
    said_once_problems,
)
from logos_writing.steps.common import (
    VERIFICATION,
    frame_of,
    glossary,
    planned_paragraphs,
    tree_of,
    unchecked,
)
from logos_writing.steps.draft import SECTION_ORDER, said_before, section_card, wording_of
from logos_writing.style import plain, repeats
from logos_writing.tree import BUILDS_TO_POINT, POINT_LAST, ManuscriptTree

ROLES = set(Sentence.model_fields["role"].annotation.__args__)  # type: ignore[union-attr]


def _sentence(raw: dict[str, Any]) -> Sentence:
    # A sentence you wrote or changed is checked as a writer's: only code's own words, unchanged,
    # are taken on trust (the frame tells them by their text, never by the origin claimed).
    role = raw.get("role") if raw.get("role") in ROLES else "evidence"
    origin = "code" if raw.get("origin") == "code" else "model"
    return Sentence(
        text=str(raw["text"]),
        role=role,
        origin=origin,
        statements=[str(x) for x in raw.get("statements") or []],
        step=str(raw.get("step") or ""),
    )


def section_of(raw: dict[str, Any]) -> WrittenSection:
    return WrittenSection(
        section_id=str(raw["section_id"]),
        heading=str(raw.get("heading") or raw["section_id"]),
        paragraphs=[
            DraftParagraph(
                paragraph_id=str(p["paragraph_id"]),
                sentences=[_sentence(s) for s in p["sentences"]],
            )
            for p in raw.get("paragraphs") or []
            if p.get("sentences")
        ],
    )


def plan_problems(
    section: WrittenSection, contracts: list[ParagraphContract], frame: Frame
) -> list[str]:
    """What the section's paragraphs break of their plans. A paragraph you added has no plan; one
    the plan has that is gone, or stands out of the plan's order, is named."""
    by_id = {c.paragraph_id: c for c in contracts}
    problems: list[str] = []
    here = [p.paragraph_id for p in section.paragraphs if p.paragraph_id in by_id]
    for c in contracts:
        if c.paragraph_id not in here:
            problems.append(f"{c.paragraph_id}: the plan's paragraph is not in the section")
    order = [c.paragraph_id for c in contracts if c.paragraph_id in here]
    if here != order:
        problems.append(f"the plan's paragraphs stand out of its order: planned {order}")
    for para in section.paragraphs:
        problems += paragraph_problems(para, by_id.get(para.paragraph_id), frame)
    sentences = [
        (f"{p.paragraph_id}.s{i}", s)
        for p in section.paragraphs
        for i, s in enumerate(p.sentences, start=1)
    ]
    problems += repeats([(where, s.text) for where, s in sentences])
    problems += role_count_problems(section.section_id, [s.role for _, s in sentences], frame)
    problems += said_once_problems(section.section_id, sentences, frame)
    return problems


#: "Section 3", "Sections 2 and 4": a sentence that tells the reader where a part of the paper is.
ROADMAP = re.compile(r"\bSections?\s+(\d+(?:\s*(?:,|and|to|–|-)\s*\d+)*)")
#: Openers that answer the paragraph before: once another paragraph stands before, they may not.
BACKWARD = re.compile(
    r"^(also|in addition|moreover|furthermore|however|in contrast|by contrast|by comparison|"
    r"conversely|on the other hand|similarly|likewise|nevertheless|nonetheless|still|yet|"
    r"second|secondly|third|thirdly|then|next|finally|lastly|more important|"
    r"a further question|a second|another|thus|therefore|hence|in sum)\b",
    re.IGNORECASE,
)


def _row(section_id: str, rule: str, kind: str, locator: str, note: str) -> dict[str, Any]:
    return {"section_id": section_id, "rule": rule, "kind": kind, "locator": locator, "note": note}


def _first_use(sections: list[WrittenSection], term: str) -> str | None:
    for sec in sections:
        for p in sec.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                if craft.has_term(plain(s.text), term):
                    return f"{p.paragraph_id}.s{n}"
    return None


def order_problems(
    paper: list[WrittenSection],
    frame: Frame,
    planned: list[dict[str, Any]],
    order: list[str] | None = None,
    tree: ManuscriptTree | None = None,
) -> list[dict[str, Any]]:
    """What a paper whose sections or paragraphs were moved no longer keeps, against the order
    it was written in: the venue's order of sections, a sentence that names a section by its
    number, a term met before the sentence that defines it, the moves each section makes, an
    opener that answered the paragraph once before it, and a paragraph that builds to its point
    moved where the story does not resolve. ``order``: every section of the body where it stands,
    those not written yet included. Said where it breaks; nothing refused."""
    out: list[dict[str, Any]] = []
    venue = [s.section_id for s in frame.profile.sections]
    here = order or [s.section_id for s in paper]
    names = {s.section_id: s.heading for s in frame.profile.sections} | {
        s.section_id: s.heading for s in paper
    }
    # The order the paper was written in: the venue's sections, each with its planned paragraphs
    # in the plan's order, then those added to it where they stand.
    home = {p["paragraph_id"]: p["section_id"] for p in planned}
    rank = {p["paragraph_id"]: n for n, p in enumerate(planned)}
    paras = {p.paragraph_id: p for s in paper for p in s.paragraphs}
    written = sorted(here, key=lambda x: venue.index(x) if x in venue else len(venue))
    present = {s.section_id for s in paper}
    original = [
        WrittenSection(
            section_id=sid,
            heading=names[sid],
            paragraphs=sorted(
                (paras[x] for x in paras if home.get(x) == sid),
                key=lambda p: rank[p.paragraph_id],
            )
            + [
                p
                for s in paper
                if s.section_id == sid
                for p in s.paragraphs
                if p.paragraph_id not in home
            ],
        )
        for sid in written
        if sid in present
    ]

    # The venue's order of sections.
    known = [x for x in here if x in venue]
    if known != sorted(known, key=venue.index):
        for n, sid in enumerate(known[1:], start=1):
            before = known[n - 1]
            if venue.index(sid) < venue.index(before):
                out.append(
                    _row(
                        sid,
                        "section-order",
                        "H",
                        sid,
                        f"This order differs from the structure the venue asks for: "
                        f"{names[sid]} usually comes before {names[before]}",
                    )
                )

    # A sentence that names a section by the number it had when written.
    for sec in paper:
        for p in sec.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                for m in ROADMAP.finditer(plain(s.text)):
                    for k in (int(x) for x in re.findall(r"\d+", m.group(1))):
                        if not 0 < k <= len(here):
                            continue
                        was, now = written[k - 1], here[k - 1]
                        if was != now:
                            out.append(
                                _row(
                                    sec.section_id,
                                    "roadmap",
                                    "H",
                                    f"{p.paragraph_id}.s{n}",
                                    f"“Section {k}” was written for the {names[was]}; "
                                    f"Section {k} is now the {names[now]}",
                                )
                            )

    # A term readers must be told, or an abbreviation, met before the sentence that introduced it.
    terms = list(glossary(frame.evidence.pkg)["define"]) + list(frame.abbreviations)
    where = {p.paragraph_id: s.section_id for s in paper for p in s.paragraphs}
    for term in dict.fromkeys(terms):
        defined, first = _first_use(original, term), _first_use(paper, term)
        if defined and first and defined != first:
            out.append(
                _row(
                    where[first.split(".s")[0]],
                    "defined-first",
                    "H",
                    first,
                    f"“{term}” is now met here first, before the sentence that introduced it "
                    f"({defined}); introduce it where the reader first meets it",
                )
            )

    # Each section's moves: one it was planned to make and no longer makes; a paragraph moved in
    # that makes none of the moves this section makes.
    moves = {p["paragraph_id"]: list(p.get("moves") or []) for p in planned}
    for sec in paper:
        spec = frame.profile.section(sec.section_id)
        planned_moves = {
            m
            for p in planned
            if p["section_id"] == sec.section_id
            for m in moves[p["paragraph_id"]]
        }
        made = {m for p in sec.paragraphs for m in moves.get(p.paragraph_id, [])}
        for m in sorted(planned_moves - made):
            gone = next(
                (
                    p["paragraph_id"]
                    for p in planned
                    if p["section_id"] == sec.section_id and m in moves[p["paragraph_id"]]
                ),
                "",
            )
            to = names.get(
                next(
                    (s.section_id for s in paper if gone in [x.paragraph_id for x in s.paragraphs]),
                    "",
                ),
                "",
            )
            out.append(
                _row(
                    sec.section_id,
                    "moves",
                    "H",
                    sec.section_id,
                    f"The {names[sec.section_id]} no longer makes its move “{m.replace('_', ' ')}”"
                    + (f": its paragraph went to the {to}" if to else ""),
                )
            )
        for p in sec.paragraphs:
            if home.get(p.paragraph_id, sec.section_id) == sec.section_id:
                continue
            mine = moves.get(p.paragraph_id, [])
            if spec and mine and not set(mine) & set(spec.moves):
                out.append(
                    _row(
                        sec.section_id,
                        "moves",
                        "M",
                        p.paragraph_id,
                        f"Planned for the {names.get(home[p.paragraph_id], home[p.paragraph_id])} "
                        f"({', '.join(mine)}); the {names[sec.section_id]} makes "
                        f"{', '.join(x.replace('_', ' ') for x in spec.moves)}",
                    )
                )

    # An opener that answered the paragraph before it, now that another stands there.
    before = {
        p.paragraph_id: (s.paragraphs[i - 1].paragraph_id if i else None)
        for s in original
        for i, p in enumerate(s.paragraphs)
    }
    for sec in paper:
        for i, p in enumerate(sec.paragraphs):
            prev = sec.paragraphs[i - 1].paragraph_id if i else None
            if not p.sentences or before.get(p.paragraph_id, prev) == prev:
                continue
            m = BACKWARD.match(plain(p.sentences[0].text))
            if m:
                out.append(
                    _row(
                        sec.section_id,
                        "opener",
                        "M",
                        f"{p.paragraph_id}.s1",
                        f"“{m.group(0)}” answered the paragraph that stood before this one; "
                        "another stands there now",
                    )
                )

    # A paragraph planned to build to its point where the story opens, turns or resolves (11.2),
    # now somewhere it does not.
    nodes = {n.paragraph_id: n for _, n in tree.paragraphs()} if tree is not None else {}
    was = {
        p.paragraph_id: (s.section_id, i, len(s.paragraphs))
        for s in original
        for i, p in enumerate(s.paragraphs)
    }
    for sec in paper:
        for i, p in enumerate(sec.paragraphs):
            node = nodes.get(p.paragraph_id)
            now = (sec.section_id, i, len(sec.paragraphs))
            if (
                node is None
                or node.shape not in POINT_LAST
                or node.pattern in BUILDS_TO_POINT
                or was.get(p.paragraph_id) == now
                or point_last_allowed(*now)
            ):
                continue
            out.append(
                _row(
                    sec.section_id,
                    "point-last",
                    "H",
                    p.paragraph_id,
                    f"It builds to its point ({node.shape}), as it may where the story opens, "
                    f"turns or resolves; here in the {names[sec.section_id]} it must open with "
                    "its point",
                )
            )
    return out


def check_document(ctx: RunContext, body: dict[str, Any]) -> dict[str, Any]:
    """``body``: ``sections``, each a section of the paper as edited (``section_id``, ``heading``,
    ``paragraphs`` of ``paragraph_id`` and ``sentences``); and ``paper``, every section of the
    body in the order it stands, when the order is to be checked. Answers, by section, each rule
    that fails, where and why; and, under ``order``, what the order of the paper breaks."""
    frame = frame_of(ctx)
    wording_of(ctx, frame)
    tree = tree_of(ctx)
    planned = [p for p in planned_paragraphs(ctx) if p["status"] == "ok"]
    out = []
    for raw in body.get("sections") or []:
        section = section_of(raw)
        contracts = [
            ParagraphContract.model_validate(p)
            for p in planned
            if p["section_id"] == section.section_id
        ]
        left = plan_problems(section, contracts, frame) if section.paragraphs else []
        # The sections written before this one, in the order they are written.
        drafted = [
            section_of(r)
            for r in body.get("sections") or []
            if r.get("section_id") in SECTION_ORDER
            and section.section_id in SECTION_ORDER
            and SECTION_ORDER.index(r["section_id"]) < SECTION_ORDER.index(section.section_id)
        ]
        card = section_card(
            f"S:{section.section_id}", section, frame, left, tree, (), said_before(drafted, frame)
        )
        out.append(
            {
                "section_id": section.section_id,
                "rows": [
                    {
                        "rule": r.rule,
                        "kind": r.kind,
                        "locator": r.locator,
                        "note": r.note,
                        "book_ref": r.book_ref,
                    }
                    for r in card.rows
                    if not r.passed
                ],
            }
        )
    paper = [section_of(raw) for raw in body.get("paper") or []]
    order = order_problems(paper, frame, planned, body.get("order"), tree) if paper else []
    return {"sections": out, "order": order}


def banner_of(ctx: RunContext) -> str | None:
    """The line the printed paper opens with: the sign-off's verdict once it has run, else that the
    run stopped before its final checks, naming each critical issue the record holds, which the
    stage that owns it must resolve before the paper can be checked."""
    if not ctx.exists("signoff", VERIFICATION):
        return unchecked(ctx)
    found = ctx.read_json("signoff", VERIFICATION)
    if found.get("status") == "ready":
        return None
    n = len(found.get("reasons") or [])
    return f"Draft — not ready for submission: {n} open item{'s' if n != 1 else ''}"


def print_view(ctx: RunContext, body: dict[str, Any]) -> dict[str, Any]:
    """The paper's words as the printed paper sets them (one spelling, each term in its running
    case, counts in the paper's number style, the profile's interval label), so the page shows what
    the paper prints; and the line it opens with. ``body``: ``texts``, each as stored."""
    frame = frame_of(ctx)
    return {
        "texts": [frame.polish(str(t)) for t in body.get("texts") or []],
        "banner": banner_of(ctx),
    }
