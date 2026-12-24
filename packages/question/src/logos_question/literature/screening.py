"""Versioned title, abstract and full-text decisions for the literature corpus."""

import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from logos_data.record import StudyRecord
from logos_question import review
from logos_question.cards import RETRACTED
from logos_question.objects import Protocol, ScreeningDecision, ScreeningOutcome, ScreeningRound

ROUNDS: tuple[ScreeningRound, ...] = ("title", "abstract", "full_text")


class ScreeningInput(BaseModel):
    paper_id: str
    outcome: ScreeningOutcome
    criterion: str
    reason: str = Field(min_length=1)
    locator: str = ""
    #: other papers decided the same way for the same reason; each keeps its own decision
    also: list[str] = []


def compatible_protocols(record: StudyRecord, protocol_id: str) -> set[str]:
    """Follow protocol revisions while their screening rules and required depth match."""
    protocols = {item.id: item for item in record.items(Protocol)}
    plan = protocols.get(protocol_id)
    compatible = {protocol_id}
    while plan is not None and plan.based_on:
        earlier = protocols.get(plan.based_on[0])
        if earlier is None or (
            earlier.include,
            earlier.exclude,
            earlier.staged,
            earlier.review == "systematic",
        ) != (plan.include, plan.exclude, plan.staged, plan.review == "systematic"):
            break
        compatible.add(earlier.id)
        plan = earlier
    return compatible


def _words(text: str) -> set[str]:
    """The content words of ``text``, a plural read as its singular."""
    return {w.rstrip("s") for w in re.findall(r"[^\W\d_]{4,}", text.lower())}


def closeness(papers: list[Any], questions: list[str]) -> dict[str, float]:
    """How much of the questions' wording each paper's title and abstract share, a word few of
    the papers use counting more: an order to read in, never a reason to set a paper aside."""
    asked = set().union(*(_words(q) for q in questions)) if questions else set()
    shared = {p.id: _words(f"{p.title} {p.abstract}") & asked for p in papers}
    used = Counter(w for words in shared.values() for w in words)
    return {i: sum(math.log(1 + len(papers) / used[w]) for w in ws) for i, ws in shared.items()}


def decisions(record: StudyRecord, protocol_id: str) -> dict[tuple[str, str], ScreeningDecision]:
    compatible = compatible_protocols(record, protocol_id)
    current = {}
    for item in record.items(ScreeningDecision):
        if item.protocol_id not in compatible:
            continue
        paper = item.paper_id
        if not earlier_rounds_allow(current, paper, item.round):
            continue
        if item.outcome == "exclude":
            for later in ROUNDS[ROUNDS.index(item.round) + 1 :]:
                current.pop((paper, later), None)
        current[(paper, item.round)] = item
    return current


def criteria(protocol: Protocol) -> dict[str, str]:
    return {
        f"{kind}_{n}": text
        for kind in ("include", "exclude")
        for n, text in enumerate(getattr(protocol, kind), start=1)
    }


def earlier_rounds_allow(
    current: dict[tuple[str, str], ScreeningDecision], paper: str, round_name: ScreeningRound
) -> bool:
    return all(
        (row := current.get((paper, name))) is not None and row.outcome != "exclude"
        for name in ROUNDS[: ROUNDS.index(round_name)]
    )


def eligible_depth(
    protocol: Protocol, current: dict[tuple[str, str], ScreeningDecision], paper: str
) -> str | None:
    """The highest depth this report may support under the current decisions: the full text it
    passed, else its abstract, which a systematic review takes only once the full text proved
    unavailable (carried to the handoff as a limitation)."""
    full = current.get((paper, "full_text"))
    if full is not None and full.outcome == "exclude":
        return None
    if full is not None and full.outcome == "pass":
        return "full_text"
    abstract = current.get((paper, "abstract"))
    unread = full is not None and full.outcome == "unavailable"
    passed = abstract is not None and abstract.outcome == "pass"
    if passed and (protocol.review != "systematic" or unread):
        return "abstract"
    return None


def outstanding(
    record: StudyRecord, protocol: Protocol, kept: set[str]
) -> tuple[ScreeningRound, list[str]] | None:
    """The next required round for the depth promised in this protocol."""
    current = decisions(record, protocol.id)
    corpus = set(review.found(record))
    systematic = protocol.review == "systematic"
    for name in ROUNDS:
        decided = {
            paper: row.outcome
            for (paper, stage), row in current.items()
            if stage == name and paper in corpus
        }
        completed = set(decided)
        if name == "full_text":
            completed = {paper for paper, outcome in decided.items() if outcome != "pending"}
        if systematic:
            missing = corpus - completed
        elif name == "full_text" and (required := kept & corpus):
            missing = required - completed
        else:
            missing = corpus if not completed else set()
        if missing:
            return name, sorted(missing)
        corpus = {paper for paper, outcome in decided.items() if outcome != "exclude"}
    return None


def batch(
    record: StudyRecord,
    *,
    round_name: ScreeningRound,
    items: list[dict[str, Any]] | list[ScreeningInput],
    by: str,
) -> dict[str, Any]:
    """Commit each valid decision in a batch and keep the failures next to them."""
    protocol = review.protocol(record)
    if protocol is None:
        raise ValueError("Write the protocol before screening papers.")
    found, texts = review.found(record), review.full_texts(record)
    current = decisions(record, protocol.id)
    rule_ids = criteria(protocol)
    saved, refused = [], []
    given = [
        raw if isinstance(raw, ScreeningInput) else ScreeningInput.model_validate(raw)
        for raw in items
    ]
    each = [
        item.model_copy(update={"paper_id": paper_id})
        for item in given
        for paper_id in dict.fromkeys([item.paper_id, *item.also])
    ]
    for item in each:
        paper_id = item.paper_id
        paper = found.get(paper_id)
        why = ""
        if paper is None:
            why = "This paper is outside the review corpus."
        elif item.criterion not in rule_ids:
            why = "Name a criterion ID from the current protocol."
        elif not earlier_rounds_allow(current, paper_id, round_name):
            why = "Complete or reconsider the earlier screening rounds first."
        elif (
            round_name == "abstract" and not paper.abstract and item.outcome in ("pass", "exclude")
        ):
            why = "An abstract is unavailable. Record that and consider the full text."
        elif (
            round_name == "full_text"
            and paper_id not in texts
            and item.outcome in ("pass", "exclude")
        ):
            why = "Read the full text before making this decision."
        if why:
            refused.append({"paper_id": paper_id, "why": why})
            continue
        fields = item.model_dump(exclude={"also"})
        if paper.retracted:
            fields.update(outcome="exclude", reason=RETRACTED)
        old = current.get((paper_id, round_name))
        draft = ScreeningDecision(
            **fields,
            round=round_name,
            by=by,
            protocol_id=protocol.id,
            version=old.version + 1 if old else 1,
            based_on=[old.id] if old else [],
        )
        compare = {"id", "version", "based_on", "protocol_id"}
        if old and old.model_dump(exclude=compare) == draft.model_dump(exclude=compare):
            draft = old
        else:
            draft = record.append(draft)
        if draft.outcome == "exclude":
            for later in ROUNDS[ROUNDS.index(round_name) + 1 :]:
                current.pop((paper_id, later), None)
        current[(paper_id, round_name)] = draft
        saved.append(draft.model_dump(mode="json"))
    return {"decisions": saved, "refused": refused}


def progress(record: StudyRecord) -> dict[str, Any]:
    protocol = review.protocol(record)
    corpus = review.found(record)
    all_rows = list(record.items(ScreeningDecision))
    current = decisions(record, protocol.id) if protocol else {}
    stages = {}
    for round_name in ROUNDS:
        outcomes = Counter(d.outcome for d in current.values() if d.round == round_name)
        prior = ROUNDS[: ROUNDS.index(round_name)]
        ineligible = {
            paper
            for (paper, stage), item in current.items()
            if stage in prior and item.outcome == "exclude"
        }
        stages[round_name] = {
            **{state: outcomes[state] for state in ("pass", "exclude", "pending", "unavailable")},
            "not_started": sum(
                (paper, round_name) not in current for paper in set(corpus) - ineligible
            ),
            "not_applicable": len(ineligible),
        }
    return {
        "protocol_id": protocol.id if protocol else None,
        "criteria": criteria(protocol) if protocol else {},
        "reports": len(corpus),
        "stages": stages,
        "revisit": sorted({d.paper_id for d in all_rows if (d.paper_id, d.round) not in current}),
        "history": [row.model_dump(mode="json") for row in all_rows],
    }
