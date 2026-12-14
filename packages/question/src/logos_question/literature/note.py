"""One note per paper read: the reader says once what the paper is and what it found, and code
writes the review's records of it (the screening decision of each round read, the card with its
checked passage, the findings, the appraisal, or why it gives nothing usable).

Code still checks each passage against the text read and each decision against the protocol: one
note in place of a call per record, never a looser check. A note that does not hold writes
nothing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from logos_data.reads import quoted
from logos_data.record import StudyRecord
from logos_question import cards, review, synthesis
from logos_question.literature import screening
from logos_question.literature import work as review_work
from logos_question.objects import Bearing

Read = Literal["title", "abstract", "full_text"]


class PaperFinding(BaseModel):
    """One result the paper reports, with the passage that gives it word for word."""

    model_config = ConfigDict(extra="forbid")

    quote: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"]
    population: str = "unclear"
    study_design: str = "unclear"
    measure: str = "unclear"
    locator: str = "unclear"
    effect: str = ""
    uncertainty: str = ""
    applicability: str = ""


class PaperAppraisal(BaseModel):
    """How far the paper can be trusted and carried over to this data."""

    model_config = ConfigDict(extra="forbid")

    design: str = Field(min_length=1)
    risk_of_bias: str = Field(min_length=1)
    applies: str = Field(min_length=1)
    reason: str = Field(min_length=1)


def note_paper(
    record: StudyRecord,
    *,
    paper_id: str,
    read: Read,
    keep: bool,
    criterion: str,
    reason: str,
    by: str,
    findings: Sequence[PaperFinding] = (),
    bears_on: Sequence[Bearing] = (),
    stance: str = "",
    appraisal: PaperAppraisal | None = None,
    no_finding: str = "",
) -> dict[str, Any]:
    """Write the records of one paper read to ``read``: kept or set aside by the protocol line
    ``criterion``. A round before ``read`` with no decision yet is passed (kept) or left pending
    (set aside, the decision being taken at ``read``). A kept paper gives its ``findings`` (the
    first carries ``bears_on``) or ``no_finding``, and may give its ``appraisal``."""
    protocol = review.protocol(record)
    if protocol is None:
        raise ValueError("Write the protocol first (question_write_protocol).")
    paper = review.found(record).get(paper_id)
    if paper is None:
        raise ValueError(f"no paper {paper_id} in this Workspace's searches")
    lines = screening.criteria(protocol)
    line = lines.get(criterion) or next((k for k, v in lines.items() if v == criterion), None)
    if line is None:
        raise ValueError(f"criterion is a line of the protocol: one of {sorted(lines)}")
    line = criterion if criterion in lines else line
    if keep != line.startswith("include"):
        raise ValueError(
            f"{line} is an {'exclusion' if keep else 'inclusion'} line: a paper kept names an "
            "include line, one set aside an exclude line"
        )
    if keep and read == "title":
        raise ValueError("a paper is kept on its abstract or its full text, not its title")
    if keep and not (findings or no_finding.strip()):
        raise ValueError(
            "say what the paper found (findings, each with its passage) or why it gives nothing "
            "usable for the question (no_finding)"
        )
    if not protocol.staged:
        return _carded(record, paper, keep, lines[line], reason, by, findings, stance, appraisal)
    rounds = screening.ROUNDS[: screening.ROUNDS.index(read) + 1]
    current = screening.decisions(record, protocol.id)
    for name in rounds:
        last = name == read
        outcome = "pass" if keep or not last else "exclude"
        if not last and (made := current.get((paper_id, name))) is not None:
            if made.outcome == "exclude":
                raise ValueError(f"{paper_id} was set aside at {name}: screen it there again")
            continue
        if not last and not keep:
            outcome = "pending"
        if name == "abstract" and not paper.abstract and outcome == "pass":
            outcome = "unavailable"
        why = reason if last or outcome != "pending" else f"decided at the {read} reading"
        if outcome == "unavailable":
            why = "no abstract is indexed; read in full"
        done = screening.batch(
            record,
            round_name=name,
            items=[{"paper_id": paper_id, "outcome": outcome, "criterion": line, "reason": why}],
            by=by,
        )
        if done["refused"]:
            raise ValueError(f"{name}: {done['refused'][0]['why']}")
    out: dict[str, Any] = {"paper_id": paper_id, "kept": keep, "read": read}
    if not keep:
        return out
    depth = "full_text" if read == "full_text" else "abstract"
    made = [
        synthesis.extract(
            record,
            paper_id=paper_id,
            depth=depth,
            by=by,
            bears_on=list(bears_on) if i == 0 else [],
            stance=stance,
            quote=f.quote,
            **f.model_dump(exclude={"quote"}),
        )
        for i, f in enumerate(findings)
    ]
    out["findings"] = [f.id for f in made]
    if made:
        out["card"] = made[0].card
    if no_finding.strip():
        out["limit"] = review_work.limit_extraction(
            record, paper_id=paper_id, reason=no_finding, by=by
        ).id
    if appraisal is not None:
        if not made:
            raise ValueError("an appraisal is of a kept card: give the paper's findings first")
        out["appraisal"] = review.appraise(
            record, card=made[0].card, by=by, design=appraisal.design,
            risk_of_bias=appraisal.risk_of_bias, applies=appraisal.applies, why=appraisal.reason,
        ).id  # fmt: skip
    return out


def _carded(
    record: StudyRecord,
    paper: Any,
    keep: bool,
    criterion: str,
    reason: str,
    by: str,
    findings: Sequence[PaperFinding],
    stance: str,
    appraisal: PaperAppraisal | None,
) -> dict[str, Any]:
    """A review without screening rounds keeps a card per paper: its passage is the first
    finding's, checked against the full text read, else the abstract."""
    quote = findings[0].quote if findings else ""
    full = review.full_texts(record).get(paper.id)
    deep = full is not None and bool(quote) and quoted(quote, full.text)
    made = review.screen(record, cards.card(
        paper, included=keep, reason=reason, by=by, quote=quote, criterion=criterion,
        stance=stance, evidence_depth="full_text" if deep else "abstract",
        text=f"{paper.abstract}\n\n{full.text}" if full is not None else None,
    ))  # fmt: skip
    out: dict[str, Any] = {"paper_id": paper.id, "kept": made.included, "card": made.id,
                           "quote_checked": made.quote_checked}  # fmt: skip
    if keep and appraisal is not None:
        out["appraisal"] = review.appraise(
            record, card=made.id, by=by, design=appraisal.design,
            risk_of_bias=appraisal.risk_of_bias, applies=appraisal.applies, why=appraisal.reason,
        ).id  # fmt: skip
    return out
