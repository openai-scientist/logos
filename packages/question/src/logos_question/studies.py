"""The literature review of the stage, on the record and counted by code.

- **Criteria**: every paper read is kept or set aside by a line of the protocol. A line written
  when a paper first needs it is a new version, on the record with its date.
- **Screening**: every card names the protocol line it applied.
- **Search log and PRISMA flow**: every search is recorded with the papers it found, so each has
  a status (``statuses``: included, excluded or not screened; none is lost when the process
  restarts); the flow (identified, duplicates, screened, not screened, set aside by reason and by
  whom, kept, citable) is counted from the record, never written by a model. Only a paper that was
  read owes a decision: the others are counted as found, not read (``not_screened``).
- **Appraisal**: each kept study has its design, its risk of bias (RoB 2, ROBINS-I words) and
  whether it applies to this data. A study from another setting serves to frame the question and
  choose rivals, not to lend its numbers.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterable
from typing import Any

from logos_data import statements
from logos_data.reads import normal
from logos_data.record import StudyRecord
from logos_data.statements import known_of
from logos_question import families
from logos_question.cards import current as current_cards
from logos_question.cards import document_type
from logos_question.literature.models import (
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
    open_first,
    title_key,
)
from logos_question.objects import (
    Appraisal,
    Decision,
    EvidenceFinding,
    ExtractionLimit,
    FoundPaper,
    FullText,
    Gap,
    ProposedSources,
    Protocol,
    Question,
    ScreeningDecision,
    SearchRun,
    SourceCard,
    Survey,
    UnreadText,
)

#: The status of a found paper: kept, set aside, or not screened (yet).
INCLUDED, EXCLUDED, NOT_SCREENED = "included", "excluded", "not_screened"
LITERATURE_SCOPE = "literature_scope"
#: The subject of the note on the review as a whole; a note on one need has the need as its subject.
WHOLE = "literature"
#: What the study needs of earlier work, in words.
NEEDS: dict[str, str] = {
    "closest": "the study closest to this comparison and outcome, and how this one differs",
    "size": "how large the difference was where others measured it",
    "explains": "what drives the outcome and what else could make the difference",
}


def corpus_basis(record: StudyRecord) -> list[str]:
    from logos_question.literature import screening

    rules = protocol(record)
    return sorted(
        [
            *(item.id for item in record.items(SearchRun)),
            *(
                item.id
                for item in (screening.decisions(record).values() if rules else ())
            ),
            *(card.id for card in current_cards(record)),
            *(item.id for item in record.items(ExtractionLimit)),
            *([rules.id] if rules else []),
        ]
    )


def scope_note(record: StudyRecord, *, reason: str, by: str) -> Decision:
    if not reason.strip():
        raise ValueError("Describe the assessed scope and why this corpus cannot support a gap.")
    return record.append(
        Decision(
            stop=LITERATURE_SCOPE,
            subject=WHOLE,
            choice="scope_only",
            reason=reason.strip(),
            by=by,
            based_on=corpus_basis(record),
        )
    )


def scoped(record: StudyRecord) -> Decision | None:
    basis = corpus_basis(record)
    return next(
        (
            item
            for item in reversed(list(record.items(Decision)))
            if item.stop == LITERATURE_SCOPE and item.subject == WHOLE and item.based_on == basis
        ),
        None,
    )


def not_found(record: StudyRecord, *, need: str, searched: str, by: str) -> Decision:
    """That a need of the study was looked for and not found, with how. It stands beside the
    nearest thing found (``based_on``) until a later result answers the need."""
    if not searched.strip():
        raise ValueError(f"say how you looked for {NEEDS[need]}: the words and the sources")
    return record.append(
        Decision(stop=LITERATURE_SCOPE, subject=need, choice="not_found", reason=searched.strip(),
                 by=by, based_on=[f.id for f in answered(record)[need]])
    )  # fmt: skip


def answered(record: StudyRecord) -> dict[str, list[EvidenceFinding]]:
    """What the kept studies found for each need of ``NEEDS``."""
    kept = {c.id for c in current_cards(record) if c.included}
    findings = [f for f in record.items(EvidenceFinding) if f.card in kept]
    return {need: [f for f in findings if need in f.answers] for need in NEEDS}


def looked_for(record: StudyRecord) -> dict[str, str]:
    """The needs said to be looked for and not found, with how, while nothing since answers them."""
    has = answered(record)
    return {
        d.subject: d.reason for d in record.items(Decision)
        if d.stop == LITERATURE_SCOPE and d.subject in NEEDS
        and d.based_on == [f.id for f in has[d.subject]]
    }  # fmt: skip


def owed(record: StudyRecord) -> list[str]:
    """The needs neither a kept study answers nor a search was said to miss."""
    has, missed = answered(record), looked_for(record)
    return [need for need in NEEDS if not has[need] and need not in missed]


def told(finding: dict[str, Any], study: str) -> str:
    """What one earlier study found, as the hypothesis and the plan are told it."""
    size = ", ".join(x for x in (finding.get("effect"), finding.get("uncertainty")) if x)
    fits = f" Carries over: {finding['applicability']}" if finding.get("applicability") else ""
    return f"{study}: {finding['claim']}" + (f" Size: {size}." if size else "") + fits


def asked_now(record: StudyRecord) -> Question | None:
    """The question the study asks now: the one chosen, else the one last surveyed, else the one
    opened first."""
    from logos_question.phases import current_questions

    open_ = current_questions(record)
    surveyed = (q for s in reversed(list(record.items(Survey))) for q in open_ if speaks_for(s, q))
    return next((q for q in open_ if q.main), None) or next(surveyed, None) or next(
        iter(open_), None)  # fmt: skip


def survey_of(record: StudyRecord, question: Question | None = None) -> Survey | None:
    """The last survey of what is known (``literature.survey``) that speaks for ``question``, else
    for the one the study asks now."""
    now = question or asked_now(record)
    return next((s for s in reversed(list(record.items(Survey))) if speaks_for(s, now)), None)


def speaks_for(survey: Survey, question: Question | None) -> bool:
    """Whether what a survey says holds for ``question``."""
    return question is None or _same(survey.asked, survey.of, survey.outcome, survey.compared,
                                     question)  # fmt: skip


def same_study(a: Question, b: Question) -> bool:
    """Whether a survey of ``a`` would speak for ``b``."""
    return _same(a.text, a.id, families.outcomes(a.targets), families.compared(a.targets), b)


def _same(asked: str, of: str, outcome: list[str], sides: list[str], question: Question) -> bool:
    """The same outcome and comparison or, where one side names no outcome, the same question or
    a rewording of it."""
    theirs = families.outcomes(question.targets)
    if theirs and outcome:
        return sorted(theirs) == sorted(outcome) and families.compared(question.targets) == sides
    return normal(asked) == normal(question.text) or of in {question.id, *question.based_on}


def papers_kept(record: StudyRecord) -> set[str]:
    return {c.paper for c in current_cards(record) if c.included and c.paper}


def data_of(record: StudyRecord) -> str:
    """The version of the data the study stands on now, empty where it has none."""
    return str((getattr(record, "facts", None) or {}).get("version") or "")


def expected(record: StudyRecord, question: Question | None = None) -> dict[str, Any] | None:
    """The size earlier studies make one expect, in the outcome's own unit: the range of those the
    survey could put in it, each with its step, and those it left out."""
    if (made := survey_of(record, question)) is None:
        return None
    kept = {c.id for c in current_cards(record) if c.included}
    stand = {f.id for f in record.items(EvidenceFinding) if f.card in kept}
    if not (sizes := [s for s in made.sizes if s.finding in stand]):
        return None
    whole = len(sizes) == len(made.sizes)
    depth = {f.id: f.evidence_depth for f in record.items(EvidenceFinding)}
    brief = sum(depth.get(s.finding) == "abstract" for s in sizes)
    # said by code of the range as it stands now, whatever the model said when it was weighed
    since = [
        f"{brief} of the {len(sizes)} studies behind the range were read by their abstract alone."
        if brief else "",
        "The data changed since these sizes were worked out: survey again for new ones."
        if made.data and made.data != data_of(record) else "",
    ]  # fmt: skip
    return {
        "unit": made.unit,
        "above_zero": made.above_zero,
        "outcome": made.outcome,
        "compared": made.compared,
        "low": min(s.low for s in sizes),
        "high": max(s.high for s in sizes),
        # the ends of many studies are their two oddest: the middle one is told beside them
        "middle": statistics.median((s.low + s.high) / 2 for s in sizes) if len(sizes) > 3
        else None,
        "from": [s.model_dump() for s in sizes],
        "left_out": made.left_out,
        # said of a range one of whose studies was set aside since
        "against_what_matters": made.against_what_matters if whole else "",
        # an abstract tells the result and not how it was come by
        "trust": "weak" if not whole or since[1] or brief == len(sizes) else made.trust,
        "why": " ".join(x for x in (
            made.trust_why if whole else "A study behind the range was set aside since.", *since)
            if x),
    }


def _between(low: float, high: float) -> str:
    a, b = f"{low:.3g}", f"{high:.3g}"
    return f"about {a}" if a == b else f"{a} to {b}"


def expected_told(size: dict[str, Any] | None) -> list[str]:
    """The expected size as the hypothesis and the plan are told it: a line for each study."""
    if not size:
        return []
    return [
        f"In this outcome's own unit ({size['unit']}), {s['study']} makes one expect "
        f"{_between(s['low'], s['high'])} "
        f"(from {' and '.join(dict.fromkeys((s['low_from'], s['high_from'])))}). "
        f"{s['how']} Trust in the range: {size['trust']}. {size['why']}"
        for s in size["from"]
    ]


def known_before(record: StudyRecord) -> list[str]:
    """What the kept studies found of the size of the difference and of what explains it."""
    has = answered(record)
    each = {f.id: f for f in [*has["size"], *has["explains"]]}
    return [*expected_told(expected(record)), *(told(f.model_dump(), f.card)
                                                for f in each.values())]  # fmt: skip


def closest(
    record: StudyRecord, *, most: int = 9, first: Iterable[str] = ()
) -> list[dict[str, str]]:
    """The kept studies that answer a need, the closest first, as the person who chooses the
    question is told them: which, what it found (``most`` results), where to read it, and what
    this study adds to it (the gap that rests on it). ``first``: the cards to begin with."""
    kept = {c.id: c for c in current_cards(record)}
    replaced = {g.replaces for g in record.items(Gap) if g.replaces}
    rests = [(g, {*g.based_on, *g.justification.established_by})
             for g in record.items(Gap) if g.justification and g.id not in replaced]  # fmt: skip
    papers, out = found(record), dict[str, dict[str, str]]()
    of: Counter[str] = Counter()
    told = dict.fromkeys([*first, *(f.card for need in answered(record).values() for f in need)])
    for f in (f for card in told for f in record.items(EvidenceFinding) if f.card == card):
        card = kept[f.card]
        paper = papers.get(card.paper)
        year = paper.year if paper else None
        said = out.setdefault(
            f.card, {"study": f"{card.title} ({year})" if year else card.title, "found": ""}
        )
        if of[f.card] >= most:
            continue
        of[f.card] += 1
        said["found"] += f"{' ' if said['found'] else ''}{f.claim}" + (
            f" ({f.effect})" if any(c.isdigit() for c in f.effect) else ""
        )
        if at := (f"https://doi.org/{paper.doi}" if paper.doi else paper.oa_url) if paper else "":
            said["read_at"] = at
        if adds := [g.justification.contribution for g, on in rests if {f.card, f.id} & on]:
            said["this_study_adds"] = adds[-1]
    return list(out.values())


def known_said(
    record: StudyRecord, question: Question | None = None, matters: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """What a survey concludes, as the person who chooses the question reads it: what is settled
    and what is not, the difference to expect beside the one that matters to them, what else they
    could ask, and what turned out to be answered already. The steps and numbers behind it stay on
    the record. ``matters``: the smallest difference that matters where it is settled on the same
    card, else as the record has it."""
    if (made := survey_of(record, question)) is None or not (
        made.settled or made.openings or made.closed
    ):
        return None
    size = expected(record, question)
    # a study set aside since takes what was said of its size with it
    none = {"against_what_matters": "", "why": ""} if made.sizes else {
        "against_what_matters": made.against_what_matters, "why": made.trust_why}  # fmt: skip
    told = size or none
    given = statements.size(known_of(record), made.outcome)
    matters = matters or (given.value if given else None) or {}
    beside = told["against_what_matters"]
    # a sentence about another threshold than the one that stands now is not said
    noted = made.mattered
    if size and noted is not None and matters.get("amount") != noted.get("amount"):
        beside = matters and (  # nobody gave one: nothing is said of it
            f"The smallest difference that matters ({matters['amount']:g} {matters['unit']}) was "
            "given after these studies were weighed: set it beside the range.")  # fmt: skip
    said = {
        "for_the_question": made.asked,
        "beside_what_matters": beside,
        "above_zero_means": size and size["above_zero"],
        "expect": size and f"{_between(size['low'], size['high'])} {size['unit']}" + (
            f"; the middle one of {len(size['from'])} studies is about {size['middle']:.3g}"
            if size["middle"] is not None else ""),
        "how_far_to_trust": told["why"],
        "settled": made.settled,
        "not_settled": made.unsettled,
        "you_could_add": made.closed and (
            "Nobody could open these. If you can get one, add its PDF to this question's "
            "documents and ask to survey again: " + "; ".join(made.closed)),
        "could_also_ask": [
            {"question": o.question, "if_yes": o.if_yes, "if_no": o.if_no,
             **({"not_checked": o.why} if o.status == "untested" else {})}
            for o in made.openings if o.gap
        ],
        "answered_already": [f"{o.first} {o.why}" for o in made.openings
                             if o.status == "answered"],
    }  # fmt: skip
    return {k: v for k, v in said.items() if v}


def closest_said(
    record: StudyRecord, question: Question | None = None
) -> list[dict[str, str]] | str:
    """What the card of the choice shows of earlier studies: every one the expected size rests on,
    so none that points the other way is out of sight, up to the first four; of more than eight,
    the nearest and the two at each end; or how far the review came without one."""
    of = {f.id: f.card for f in record.items(EvidenceFinding)}
    size = expected(record, question) or {"from": []}
    sizes = size["from"]
    if len(sizes) > 8:
        ends = sorted(sizes, key=lambda s: s["low"] + s["high"])
        sizes = [*sizes[:4], *ends[:2], *ends[-2:]]
    behind = dict.fromkeys(of[s["finding"]] for s in sizes)
    if told := closest(record, most=2, first=behind):
        return told[: max(4, len(behind))]
    if missed := looked_for(record).get("closest"):
        made = survey_of(record)
        return " ".join(x for x in (
            "No study of the same comparison was found.", made.settled if made else "",
            f"How we looked: {missed}") if x)  # fmt: skip
    papers, opened = found(record), full_texts(record)
    if not papers:
        return "Nobody has looked for earlier studies of this yet."
    return (
        f"Papers found: {len(papers)}, opened: {len(opened)}. None is set beside this question "
        "yet, so whether somebody already answered it is not known."
    )


def earlier_studies(document: dict[str, Any]) -> list[str]:
    """What the kept studies found of the size of the difference and of what explains the outcome,
    in the review's words, read from what the question stage handed on."""
    matrix = (document.get("evidence") or {}).get("matrix") or {}
    findings, out = matrix.get("findings") or [], expected_told(matrix.get("expected"))
    for f in findings:
        if {"size", "explains"} & set(f.get("answers") or []):
            cite = f.get("citation") or {}
            named = " ".join(x for x in (cite.get("title"), cite.get("doi")) if x)
            out.append(told(f, f"An earlier study ({named})"))
    return list(dict.fromkeys(out))


def protocol(record: StudyRecord) -> Protocol | None:
    found = list(record.items(Protocol))
    return found[-1] if found else None  # type: ignore[return-value]


def write_protocol(
    record: StudyRecord,
    *,
    include: list[str],
    exclude: list[str] | None = None,
    queries: list[str] | None = None,
    by: str,
    reason: str = "",
    kind: str = "",
    kind_why: str = "",
    stopping_rule: str = "",
    staged: bool = False,
) -> Protocol:
    """The protocol, or a new version of it."""
    old = protocol(record)
    made = Protocol(
        include=list(include),
        exclude=list(exclude or []),
        queries=list(queries or []),
        by=by,
        reason=reason.strip(),
        review=kind,  # type: ignore[arg-type]
        review_why=kind_why.strip(),
        stopping_rule=stopping_rule.strip(),
        staged=staged,
        version=1 if old is None else old.version + 1,
        based_on=[] if old is None else [old.id],
    )
    if old is not None and staged:
        revision = {"id", "version", "based_on", "by", "reason"}
        if old.model_dump(exclude=revision) == made.model_dump(exclude=revision):
            return old
    return record.append(made)  # type: ignore[return-value]


def line_of(record: StudyRecord, criterion: str, *, keep: bool, by: str, staged: bool) -> str:
    """The id of the protocol line a paper is kept or set aside by: the one ``criterion`` names (its
    id or its text). A text that is no line yet is written as one, in a new version of the
    criteria; naming none, the decision rests on its own reason."""
    from logos_question.literature import screening

    rules = protocol(record)
    lines = screening.criteria(rules) if rules else {}
    kind = "include" if keep else "exclude"
    named = criterion.strip()
    if not named:
        if rules is None:  # the review a decision belongs to, with no line yet
            write_protocol(record, include=[], by=by, staged=staged)
        return ""
    if named in lines:
        return named
    if found := next((k for k, v in lines.items() if v == named), None):
        return found
    if screening.LINE_ID.fullmatch(named):
        raise ValueError(f"criterion: name one of {lines}, or write a new line in words")
    include, exclude = (list(rules.include), list(rules.exclude)) if rules else ([], [])
    held = include if keep else exclude
    held.append(named)
    write_protocol(
        record, include=include, exclude=exclude, by=by, reason="a line a paper read needed",
        queries=rules.queries if rules else None, kind=rules.review if rules else "",
        kind_why=rules.review_why if rules else "",
        stopping_rule=rules.stopping_rule if rules else "",
        staged=rules.staged if rules else staged,
    )  # fmt: skip
    return f"{kind}_{len(held)}"


def screen(record: StudyRecord, card: SourceCard) -> SourceCard:
    """Put a screened card on the record, under the current criteria."""
    rules = protocol(record)
    if rules is not None and rules.staged and card.paper:
        card = SourceCard(**card.model_dump(exclude={"id", "protocol_id"}), protocol_id=rules.id)
    # screening a study again replaces its card: the latest screening is the one that counts
    earlier = [c.id for c in current_cards(record) if _same_study(c, card)]
    if earlier:
        fields = card.model_dump(exclude={"id"})
        card = SourceCard(**{**fields, "based_on": sorted({*card.based_on, *earlier})})
    return record.append(card)  # type: ignore[return-value]


def _same_study(one: SourceCard | FoundPaper, other: SourceCard | FoundPaper) -> bool:
    """Two records of one study: the same found paper, the same DOI, or the same title when
    either has no DOI."""
    if isinstance(one, SourceCard) and isinstance(other, SourceCard) and one.paper and other.paper:
        return one.paper == other.paper
    if one.doi and other.doi:
        return one.doi.strip().casefold() == other.doi.strip().casefold()
    return " ".join(one.title.casefold().split()) == " ".join(other.title.casefold().split())


def _same_report(one: FoundPaper, other: FoundPaper) -> bool:
    if one.id == other.id:
        return True
    if one.doi and other.doi:
        return normalise_doi(one.doi) == normalise_doi(other.doi)
    if one.arxiv_id and other.arxiv_id:
        return normalise_arxiv_id(one.arxiv_id) == normalise_arxiv_id(other.arxiv_id)
    if (
        one.pub_type
        and other.pub_type
        and (
            (document_type(one.pub_type) == "preprint")
            != (document_type(other.pub_type) == "preprint")
        )
    ):
        return False
    title = title_key(one.title)
    return (
        bool(title)
        and title == title_key(other.title)
        and [normalise_title(a) for a in one.authors] == [normalise_title(a) for a in other.authors]
        and (not one.year or not other.year or one.year == other.year)
    )


def _paper_basis(paper: FoundPaper) -> dict[str, Any]:
    """Report content and provenance without the time of the current retrieval."""
    return {
        **paper.model_dump(exclude={"source_records"}),
        "source_records": [
            {key: value for key, value in row.items() if key != "retrieved_at"}
            for row in paper.source_records
        ],
    }


def _join_corpus(
    known: dict[str, FoundPaper],
    papers: list[FoundPaper],
    trace: dict,
) -> tuple[list[FoundPaper], dict]:
    aliases = {}
    canonical = {}
    for paper in papers:
        matches = [p for p in known.values() if _same_report(p, paper)]
        prior = matches[0] if len(matches) == 1 else None
        if prior is not None:
            if prior.id != paper.id:
                aliases[paper.id] = prior.id
            copies = open_first([*prior.open_at, *paper.open_at])
            paper = paper.model_copy(
                update={
                    "id": prior.id,
                    "doi": paper.doi or prior.doi,
                    "authors": paper.authors or prior.authors,
                    "year": paper.year or prior.year,
                    "abstract": paper.abstract or prior.abstract,
                    "oa_url": next(iter(copies), ""),
                    "oa_more": copies[1:],
                    "pub_type": paper.pub_type or prior.pub_type,
                    "retracted": paper.retracted or prior.retracted,
                    "providers": list(dict.fromkeys([*prior.providers, *paper.providers])),
                    "source_records": list(
                        {
                            (r.get("provider"), r.get("source_id")): r
                            for r in [*prior.source_records, *paper.source_records]
                        }.values()
                    ),
                }
            )
        canonical[paper.id] = paper
    provenance = {
        **trace,
        "aliases": aliases,
        "canonical_reports": sorted(
            {aliases.get(p, p) for p in (trace.get("canonical_reports") or canonical)}
        ),
        "retrieved": [
            {**row, "report_id": aliases.get(row.get("report_id"), row.get("report_id"))}
            for row in trace.get("retrieved", [])
        ],
    }
    return list(canonical.values()), provenance


def log_search(
    record: StudyRecord, *, queries: list[str], found: int, records: list[FoundPaper],
    errors: list[str], by: str, sources: list[str] | None = None, proposal: str | None = None,
    trace: dict[str, Any] | None = None,
) -> SearchRun:  # fmt: skip
    """A search on the record, with every paper it found (``records``, duplicates removed)."""
    known = _found_reports(record) if trace else {}
    if trace:
        records, trace = _join_corpus(known, records, trace)
    search = SearchRun(
            queries=queries,
            found=found,
            papers=[r.id for r in records],
            records=list(records),
            errors=errors,
            by=by,
            sources=list(sources or []),
            based_on=[proposal] if proposal else [],
            trace=trace or {},
        )  # fmt: skip
    payloads = [_paper_basis(paper) for paper in records]
    if trace and all(
        paper.id in known and _paper_basis(known[paper.id]) == payload
        for paper, payload in zip(records, payloads, strict=True)
    ):
        comparable = {"protocol_id", "purpose", "target", "filters", "per_query"}
        for earlier in record.items(SearchRun):
            if (
                earlier.queries == search.queries
                and earlier.papers == search.papers
                and [_paper_basis(paper) for paper in earlier.records] == payloads
                and earlier.errors == search.errors
                and earlier.found == search.found
                and earlier.sources == search.sources
                and earlier.based_on == search.based_on
                and all(earlier.trace.get(k) == search.trace.get(k) for k in comparable)
            ):
                return earlier
    return record.append(search)


def source_proposals(record: StudyRecord) -> list[dict[str, Any]]:
    """Show search provenance for sources awaiting selection, outside the evidence counts."""
    admitted: dict[str, list[str]] = {}
    for run in record.items(SearchRun):
        for proposal in run.based_on:
            admitted.setdefault(proposal, []).append(run.id)
    return [
        {
            **proposal.model_dump(mode="json", exclude={"records"}),
            "admitted_searches": admitted.get(proposal.id, []),
        }
        for proposal in record.items(ProposedSources)
    ]


def _found_reports(record: StudyRecord) -> dict[str, FoundPaper]:
    out: dict[str, FoundPaper] = {}
    for run in record.items(SearchRun):
        for paper in run.records:  # type: ignore[attr-defined]
            old = out.get(paper.id)
            out[paper.id] = (
                paper.model_copy(update={"retracted": True})
                if old and old.retracted and not paper.retracted
                else paper
            )
    return out


def found(record: StudyRecord) -> dict[str, FoundPaper]:
    """Every paper, with current metadata and any known retraction."""
    return _found_reports(record)


def source_ranks(record: StudyRecord) -> dict[str, int]:
    """The best place a source gave each found paper in any search; 0 for one asked for by name."""
    out: dict[str, int] = {}
    for run in record.items(SearchRun):
        given: dict[str, int] = {}
        for row in run.trace.get("retrieved", []):
            paper, rank = row.get("report_id"), row.get("rank") or 0
            given[paper] = min(given.get(paper, rank), rank)
        for paper in run.papers:
            out[paper] = min(out.get(paper, given.get(paper, 0)), given.get(paper, 0))
    return out


def full_texts(record: StudyRecord) -> dict[str, FullText]:
    """The full text read of each found paper, by its id (the latest reading)."""
    return {t.paper: t for t in record.items(FullText) if not t.ahead}  # type: ignore[attr-defined,misc]


def fetched_texts(record: StudyRecord) -> dict[str, FullText]:
    """Every full text held, those fetched ahead and not opened yet among them."""
    return {t.paper: t for t in record.items(FullText)}  # type: ignore[attr-defined,misc]


def unread_texts(record: StudyRecord) -> dict[str, str]:
    """Why the full text of a paper could not be read, for those no later try read."""
    read = fetched_texts(record)
    return {u.paper: u.why for u in record.items(UnreadText) if u.paper not in read}  # type: ignore[attr-defined]


def source_text(record: StudyRecord, paper: FoundPaper) -> str:
    """What a quote of ``paper`` is checked against: its abstract, and its full text when one was
    read."""
    read = full_texts(record).get(paper.id)
    return paper.abstract if read is None else f"{paper.abstract}\n\n{read.text}"


def statuses(record: StudyRecord) -> dict[str, str]:
    """The status of every found paper: ``included`` or ``excluded`` by its latest card (made from
    it, or, for an older card, of the same study), else ``not_screened``."""
    cards = current_cards(record)
    by_paper = {c.paper: c for c in cards if c.paper}
    out: dict[str, str] = {}
    excluded = screening_exclusions(record)
    for paper_id, paper in found(record).items():
        made = by_paper.get(paper_id) or next(
            (c for c in cards if not c.paper and _same_study(c, paper)), None
        )
        out[paper_id] = (
            EXCLUDED
            if paper_id in excluded
            else NOT_SCREENED
            if made is None
            else INCLUDED
            if made.included
            else EXCLUDED
        )
    return out


def rounds_of(record: StudyRecord, paper_id: str) -> list[str]:
    """The screening rounds of the current protocol a paper passed."""
    rules = protocol(record)
    if rules is None or not rules.staged:
        return []
    from logos_question.literature import screening

    return [
        round_name
        for (paper, round_name), d in screening.decisions(record).items()
        if paper == paper_id and d.outcome == "pass"
    ]


def undecided(record: StudyRecord) -> list[str]:
    """The papers read in full that nobody kept or set aside yet."""
    from logos_question.literature import screening

    decided = {p for p, _ in screening.decisions(record)}
    status = statuses(record)
    return [p for p in full_texts(record) if status.get(p) == NOT_SCREENED and p not in decided]


def screening_exclusions(record: StudyRecord) -> dict[str, ScreeningDecision]:
    rules = protocol(record)
    if rules is None or not rules.staged:
        return {}
    from logos_question.literature import screening

    return {
        paper_id: d
        for (paper_id, _), d in screening.decisions(record).items()
        if d.outcome == "exclude"
    }


def appraisals(record: StudyRecord) -> dict[str, Appraisal]:
    """The latest appraisal of each card."""
    out: dict[str, Appraisal] = {}
    for a in record.items(Appraisal):
        out[a.card] = a  # type: ignore[attr-defined,assignment]
    return out


def appraise(record: StudyRecord, *, card: str, by: str, **fields: Any) -> Appraisal:
    """An appraisal of a kept card; a person's own appraisal stands as confirmed by them."""
    kept = {c.id for c in current_cards(record) if c.included}
    if card not in kept:
        raise ValueError(f"no kept study {card}: only kept studies are appraised")
    person = not by.startswith("agent:")
    made = Appraisal(
        card=card, proposed_by=by, confirmed_by=by if person else None, based_on=[card], **fields
    )
    return record.append(made)  # type: ignore[return-value]


def confirm(record: StudyRecord, card: str, by: str) -> Appraisal:
    """A person confirms the appraisal an agent proposed for ``card``: a new version."""
    old = appraisals(record).get(card)
    if old is None:
        raise ValueError(f"no appraisal of {card} to confirm")
    fields = old.model_dump(exclude={"id", "based_on", "version", "confirmed_by"})
    made = Appraisal(**fields, confirmed_by=by, version=old.version + 1, based_on=[old.id])
    return record.append(made)  # type: ignore[return-value]


def unappraised(record: StudyRecord) -> list[str]:
    """The kept studies nobody appraised yet."""
    done = appraisals(record)
    return [c.id for c in current_cards(record) if c.included and c.id not in done]


def prisma(record: StudyRecord) -> dict[str, Any]:
    """The flow of the review, counted from the record: records identified by every search, the
    duplicates removed, those screened, those found but not read (``not_screened``), set aside by
    reason and by whom (a person or the agent), those kept and those citable (quote checked)."""
    from logos_question.literature import screening

    runs: list[SearchRun] = list(record.items(SearchRun))  # type: ignore[arg-type]
    retrieved_reports = {p for r in runs for p in (r.trace.get("canonical_reports") or r.papers)}
    unique = {p for r in runs for p in r.papers}
    identified = sum(r.found for r in runs)
    status = statuses(record)
    cards = current_cards(record)
    aside = [c for c in cards if not c.included]
    kept = [c for c in cards if c.included]
    on_card = {card.paper for card in aside}
    round_exclusions = [
        d for paper, d in screening_exclusions(record).items() if paper not in on_card
    ]
    lines = screening.lines(record)
    reasons = [c.criterion or c.reason for c in aside]
    reasons += [lines.get((d.protocol_id, d.criterion), d.reason) for d in round_exclusions]
    actors = [c.proposed_by for c in aside] + [d.by for d in round_exclusions]
    return {
        "searches": len(runs),
        "identified": identified,
        "duplicates": max(identified - len(retrieved_reports), 0),
        **({"not_admitted": len(retrieved_reports - unique)} if retrieved_reports - unique else {}),
        "screened": len(cards) + len(round_exclusions),
        "not_screened": sum(s == NOT_SCREENED for s in status.values()),
        "excluded": len(aside) + len(round_exclusions),
        "excluded_by_reason": dict(Counter(reasons)),
        "excluded_by": dict(
            Counter("agent" if by.startswith("agent:") else "person" for by in actors)
        ),
        "included": len(kept),
        "citable": sum(c.quote_checked for c in kept),
        "failed_sources": sorted({e for r in runs for e in r.errors}),
        "sources": sorted({s for r in runs for s in r.sources}),
    }
