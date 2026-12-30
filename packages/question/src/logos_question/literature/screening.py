"""Versioned title, abstract and full-text decisions for the literature corpus."""

import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from logos_data.record import StudyRecord
from logos_question import studies
from logos_question.cards import RETRACTED
from logos_question.objects import Protocol, ScreeningDecision, ScreeningOutcome, ScreeningRound

ROUNDS: tuple[ScreeningRound, ...] = ("title", "abstract", "full_text")
#: The id of a line of the criteria (``criteria``).
LINE_ID = re.compile(r"(include|exclude)_\d+")


class ScreeningInput(BaseModel):
    paper_id: str
    outcome: ScreeningOutcome
    #: the id of a line of the criteria; empty: the reason stands alone
    criterion: str = ""
    reason: str = Field(min_length=1)
    locator: str = ""
    #: other papers decided the same way for the same reason; each keeps its own decision
    also: list[str] = []


def decisions(record: StudyRecord) -> dict[tuple[str, str], ScreeningDecision]:
    """The latest decision on each paper at each round. One stands when its line of the criteria is
    reworded or dropped (``reworded``): whether that changes it is a judgement."""
    current = {}
    for item in record.items(ScreeningDecision):
        paper = item.paper_id
        if not earlier_rounds_allow(current, paper, item.round):
            continue
        if item.outcome == "exclude":
            for later in ROUNDS[ROUNDS.index(item.round) + 1 :]:
                current.pop((paper, later), None)
        current[(paper, item.round)] = item
    return current


def lines(record: StudyRecord) -> dict[tuple[str, str], str]:
    """The words of every line of the criteria a decision may name, by the version that held it."""
    return {(p.id, key): text for p in record.items(Protocol) for key, text in criteria(p).items()}


def reworded(record: StudyRecord) -> dict[str, str]:
    """The papers decided on a line that no longer stands in those words on that side (what keeps
    a paper, what sets it aside), with the words."""
    plan, said = studies.protocol(record), lines(record)
    now = {(key.split("_")[0], text) for key, text in criteria(plan).items()} if plan else set()
    return {
        paper: words
        for (paper, _), d in decisions(record).items()
        if (words := said.get((d.protocol_id, d.criterion)))
        and (d.criterion.split("_")[0], words) not in now
    }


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


def batch(
    record: StudyRecord,
    *,
    round_name: ScreeningRound,
    items: list[dict[str, Any]] | list[ScreeningInput],
    by: str,
) -> dict[str, Any]:
    """Commit each valid decision in a batch and keep the failures next to them. A paper is decided
    at the round it was read to: code writes the rounds before it."""
    protocol = studies.protocol(record)
    if protocol is None:
        raise ValueError("No criteria are written yet.")
    found, texts = studies.found(record), studies.full_texts(record)
    current, said = decisions(record), lines(record)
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

    def keep(paper_id: str, name: ScreeningRound, **fields: Any) -> ScreeningDecision:
        old = current.get((paper_id, name))
        draft = ScreeningDecision(
            paper_id=paper_id, round=name, by=by, protocol_id=protocol.id,
            version=old.version + 1 if old else 1, based_on=[old.id] if old else [], **fields,
        )  # fmt: skip
        compare = {"id", "version", "based_on", "protocol_id"}
        same = (
            old
            and old.model_dump(exclude=compare) == draft.model_dump(exclude=compare)
            and said.get((old.protocol_id, old.criterion)) == rule_ids.get(draft.criterion)
        )
        made = old if same else record.append(draft)
        if made.outcome == "exclude":
            for later in ROUNDS[ROUNDS.index(name) + 1 :]:
                current.pop((paper_id, later), None)
        current[(paper_id, name)] = made
        return made

    for item in each:
        paper_id = item.paper_id
        paper = found.get(paper_id)
        why = ""
        if paper is None:
            why = "no search of this review found this paper"
        elif item.criterion and item.criterion not in rule_ids:
            why = f"criterion is the id of a line, or empty: one of {sorted(rule_ids)}"
        elif item.outcome not in ("pass", "exclude"):
            pass
        elif round_name == "abstract" and not paper.abstract:
            why = "no source gives its abstract: decide on its title, or on its full text"
        elif round_name == "full_text" and paper_id not in texts:
            why = "its full text was not read here: read it, or decide on its abstract"
        if why:
            refused.append({"paper_id": paper_id, "why": why})
            continue
        fields = item.model_dump(exclude={"also", "paper_id"})
        if paper.retracted:
            fields.update(outcome="exclude", reason=RETRACTED)
        for name in ROUNDS[: ROUNDS.index(round_name)]:
            made = current.get((paper_id, name))
            if made is None or (made.outcome == "exclude" and fields["outcome"] != "exclude"):
                empty = name == "abstract" and not paper.abstract
                keep(
                    paper_id, name, criterion=item.criterion,
                    outcome="unavailable" if empty
                    else "pass" if fields["outcome"] == "pass" else "pending",
                    reason="no source gives its abstract" if empty
                    else f"decided at the {round_name} reading",
                )  # fmt: skip
        saved.append(keep(paper_id, round_name, **fields).model_dump(mode="json"))
    return {"decisions": saved, "refused": refused}


def progress(record: StudyRecord) -> dict[str, Any]:
    protocol = studies.protocol(record)
    corpus = studies.found(record)
    all_rows = list(record.items(ScreeningDecision))
    current = decisions(record)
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
        "reworded": reworded(record),
        "history": [row.model_dump(mode="json") for row in all_rows],
    }
