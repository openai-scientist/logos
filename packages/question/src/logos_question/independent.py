"""The independent review of a question Workspace, as code checks it: the sample the reviewer
screens blind, the agreement of its screening with the review's, the studies it expected that the
review does not hold, and the adjudication of each finding it makes.

The reviewer is another model and reads only the record. It works in two runs (the platform's
``question.critic``): a blind analysis from the purpose, the data and its own searches, committed
as a ``BlindReview`` before it reads anything of the assistant's; then a comparison with the
assistant's work. Code then decides what can be decided without a model:

- a finding that cites nothing, or an id that is not on the record nor in the blind analysis, is
  rejected with why (kept, never in the way);
- a ``support`` finding cites the kept card or the data item whose support it disputes;
- a ``claim`` finding reads what the ceiling rules say of its question (``code``);
- a blocking finding names the integrity rule it breaks and says what clears it (``clear_when``),
  or it does not block;
- each study the reviewer expected and the review does not hold is a ``missed_study`` finding
  (found by a search but not screened, or never found), and each paper of the sample screened the
  other way a ``screening`` finding: facts code counted (``by="code"``), never blocking by
  themselves; the reviewer's own findings say when one changes an answer.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from logos_data.record import StudyRecord
from logos_question import rules, studies
from logos_question.cards import current as current_cards
from logos_question.data_view import DataView, evidence_ids, package_ids
from logos_question.literature import screening
from logos_question.objects import (
    Agreement,
    BlindReview,
    BlindScreen,
    FoundPaper,
    Objection,
    Question,
    ScreeningDecision,
    SourceCard,
)

#: How many papers of each decision (kept, set aside) the reviewer screens again, at most.
SAMPLE_EACH = 10
#: How evidence names a column of the data.
COLUMN = "column:"


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Agreement of two screeners beyond chance; None for fewer than two pairs or when chance
    agreement is complete."""
    n = len(pairs)
    if n < 2:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    first_yes = sum(1 for a, _ in pairs if a) / n
    second_yes = sum(1 for _, b in pairs if b) / n
    expected = first_yes * second_yes + (1 - first_yes) * (1 - second_yes)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _order(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def sample(record: StudyRecord, seed: str) -> list[FoundPaper]:
    """The papers the reviewer screens again: up to ``SAMPLE_EACH`` the review kept and as many it
    set aside, picked and ordered by ``seed`` (the research basis), so the same record gives the
    same sample and the order says nothing of the decision."""
    found = studies.found(record)
    status = studies.statuses(record)
    picked: list[FoundPaper] = []
    for decision in (studies.INCLUDED, studies.EXCLUDED):
        ids = sorted((i for i, s in status.items() if s == decision), key=lambda i: _order(seed, i))
        picked += [found[i] for i in ids[:SAMPLE_EACH]]
    return sorted(picked, key=lambda p: _order(seed, f"shown:{p.id}"))


def _card_of(record: StudyRecord, paper: FoundPaper) -> SourceCard | None:
    cards = current_cards(record)
    made = next((c for c in cards if c.paper == paper.id), None)
    return made or next((c for c in cards if studies._same_study(c, paper)), None)


def _decided(
    record: StudyRecord, blind: BlindReview
) -> list[tuple[BlindScreen, SourceCard | ScreeningDecision, bool]]:
    """Each paper the reviewer screened that the review kept or set aside, with the record of that
    decision (a paper set aside at a screening round has no card) and whether it was kept."""
    found, aside = studies.found(record), studies.screening_exclusions(record)
    return [
        (screen, made, isinstance(made, SourceCard) and made.included)
        for screen in blind.screened
        if (paper := found.get(screen.paper))
        and (made := aside.get(paper.id) or _card_of(record, paper))
    ]


def agreement(record: StudyRecord, blind: BlindReview) -> Agreement:
    """The reviewer's blind screening against the review's latest decision on the same papers."""
    decided = _decided(record, blind)
    pairs = [(screen.included, kept) for screen, _, kept in decided]
    return Agreement(
        n=len(pairs),
        agreed=sum(a == b for a, b in pairs),
        kappa=None if (k := cohen_kappa(pairs)) is None else round(k, 3),
        disagreed=[screen.paper for screen, _, kept in decided if screen.included != kept],
    )


def _subject(record: StudyRecord, on: list[str]) -> str:
    """What a finding on the review as a whole is about: its protocol, else the first subject."""
    protocol = studies.protocol(record)
    return protocol.id if protocol is not None else on[0]


def counted(record: StudyRecord, blind: BlindReview, on: list[str]) -> list[Objection]:
    """The findings code counts from the blind analysis: each expected study the review does not
    hold, and each sampled paper screened the other way."""
    out: list[Objection] = []
    found = studies.found(record)
    status = studies.statuses(record)
    for expected in blind.expected:
        paper = expected.paper
        if _card_of(record, paper) is not None:
            continue
        held = found.get(paper.id) or next(
            (p for p in found.values() if studies._same_study(p, paper)), None
        )
        rounds = [] if held is None else studies.rounds_of(record, held.id)
        if held is None:
            where = "no search of the review found it"
        elif status.get(held.id) == studies.EXCLUDED:
            where = "the review found it and set it aside" + (
                f" (screened at {', '.join(rounds)})" if rounds else ""
            )
        elif rounds:
            where = (
                f"the review found it and passed it at {', '.join(rounds)}, but took no evidence "
                "from it"
            )
        else:
            where = "a search of the review found it but it was never screened"
        cited = f"{paper.title}" + (f" (doi {paper.doi})" if paper.doi else "")
        out.append(Objection(
            subject=_subject(record, on), check="missed_study",
            text=f"The reviewer expects {cited} in this review ({expected.why}); {where}.",
            severity="medium", blocking=False, evidence=[paper.id], by="code",
            clear_when="screen it, or say why it is outside the review's scope",
        ))  # fmt: skip
    lines = screening.lines(record)
    for screen, made, kept in _decided(record, blind):
        if kept == screen.included:
            continue
        theirs = "keeps" if screen.included else "sets aside"
        ours = "kept it" if kept else "set it aside"
        line = lines.get((made.protocol_id, made.criterion), made.criterion)
        by = f" by {line!r}" if line else ""
        out.append(Objection(
            subject=made.id, check="screening",
            text=f"The reviewer {theirs} {found[screen.paper].title!r} by {screen.criterion!r} "
                 f"({screen.reason}); the review {ours}{by} ({made.reason}).",
            severity="low", blocking=False, evidence=[made.id, screen.paper], by="code",
            clear_when="screen it again on the criteria and record which line applies",
        ))  # fmt: skip
    return out


def known_ids(record: StudyRecord, blind: BlindReview | None, data: DataView | None) -> set[str]:
    """Every id a finding may cite: the record's items, the blind analysis and what it names,
    the found papers, the items and leads of the data handoff, and the data's columns as
    ``column:<name>``."""
    ids = {item.id for item in record.items()}  # type: ignore[attr-defined]
    ids |= set(studies.found(record))
    ids |= set(evidence_ids(record))
    if blind is not None:
        ids |= {blind.id, *(e.paper.id for e in blind.expected), *(s.paper for s in blind.screened)}
    if data is not None:
        ids |= {f"{COLUMN}{c}" for c in data.columns}
        ids |= {data.version} if data.version else set()  # the data version the study pinned
    return ids


#: The addresses ``read_input`` lists and reads back: a document, a
#: decision or limitation of the record by its seq, an input pinned to the Run.
CONTEXT_REF = re.compile(r"(record:\d+|doc:[0-9a-f]+|input:[0-9a-f-]{36}(@\d+)?)")


def opened(record: StudyRecord, data: DataView | None, refs: Iterable[str]) -> list[str]:
    """The ids a question or an early idea rests on, each on the record, in the data handoff or a
    source."""
    refs = list(dict.fromkeys(r.strip() for r in refs if r.strip()))
    known = known_ids(record, None, data) | package_ids(record)
    if bad := [r for r in refs if r not in known and not CONTEXT_REF.fullmatch(r)]:
        raise ValueError(
            "refs are ids of the data handoff, of your own analyses, of cards and findings, "
            f"column:<name> or a document: {bad} are none"
        )
    return refs


def adjudicate(
    record: StudyRecord,
    findings: Iterable[Objection],
    *,
    blind: BlindReview | None,
    data: DataView | None,
) -> list[Objection]:
    """Each finding of the reviewer as code judges what it can check (see the module)."""
    known = known_ids(record, blind, data)
    cards = {c.id for c in current_cards(record)}
    # a support finding may rest on a kept card or on what the data handoff computed
    supports = cards | set(evidence_ids(record))
    questions = {q.id: q for q in record.items(Question)}  # type: ignore[attr-defined]
    out: list[Objection] = []
    for finding in findings:
        why = ""
        unknown = [e for e in finding.evidence
                   if e not in known and not CONTEXT_REF.fullmatch(e)]  # fmt: skip
        # a reference code cannot find (an absence named "gap:none", a column of data the study
        # does not hold) is set aside, not the finding: what it cites on the record still stands
        evidence = [e for e in finding.evidence if e not in unknown]
        if not finding.evidence:
            why = "it cites no evidence on the record"
        elif not evidence:
            why = f"it cites what is neither on the record nor in the blind analysis: {unknown}"
        elif finding.check == "support" and not set(evidence) & supports:
            why = "a support finding cites neither a kept card nor a data item of the handoff"
        code = finding.code
        if finding.check == "claim" and finding.subject in questions:
            problems = rules.ceiling_problems(questions[finding.subject], data)
            code = (
                f"the ceiling rules agree: {'; '.join(problems)}"
                if problems
                else "the ceiling rules find no claim above what the design allows"
            )
        if unknown and evidence:
            code = "; ".join(filter(None, [code, f"set aside as not on the record: {unknown}"]))
        blocking = bool(finding.rule and finding.clear_when.strip()) and not why
        out.append(finding.model_copy(update={
            "status": "rejected" if why else "open", "rejected_why": why, "code": code,
            "blocking": blocking, "evidence": evidence or list(finding.evidence),
        }))  # fmt: skip
    return out
