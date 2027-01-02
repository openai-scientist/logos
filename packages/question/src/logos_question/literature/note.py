"""One note per paper read: the reader says once what the paper is and what it found, and code
writes the review's records of it (the screening decisions, the card with its checked passage, the
findings, the appraisal, or why it gives nothing usable).

Code checks each passage against the text read. What does not hold is left out and said, with
why; the rest of the note is kept."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from logos_data.reads import quoted
from logos_data.record import StudyRecord
from logos_question import cards, studies, synthesis
from logos_question.literature import screening
from logos_question.literature import work as review_work
from logos_question.objects import Applies, Bearing, FoundPaper, Need, RiskOfBias, Stance

Read = Literal["title", "abstract", "full_text"]


class PaperFinding(BaseModel):
    """One result the paper reports."""

    model_config = ConfigDict(extra="forbid")

    quote: str = Field(
        min_length=1, description="The passage that reports the result, copied word for word."
    )
    claim: str = Field(
        min_length=1,
        description="The result in one sentence, in plain words: the card that offers the "
        "question shows it to the researcher.",
    )
    direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"]
    population: str = "unclear"
    study_design: str = "unclear"
    measure: str = "unclear"
    locator: str = Field(default="unclear", description="Where it stands: a section or a table.")
    effect: str = Field(default="", description="Its size, as the paper gives it.")
    uncertainty: str = Field(default="", description="Its interval or p value, as given.")
    applicability: str = ""
    answers: list[Need] = Field(
        default=[],
        description="What this study needs that the result gives. closest: of all you found, the "
        "study nearest to this comparison and outcome. size: how large the same or a like "
        "difference was. explains: what drives the outcome, or what else could make the "
        "difference. Empty when it gives none: a paper on the topic is not yet an answer.",
    )


class PaperAppraisal(BaseModel):
    """How far the paper can be trusted and carried over to this data."""

    model_config = ConfigDict(extra="forbid")

    design: str = Field(min_length=1)
    risk_of_bias: RiskOfBias
    applies: Applies = Field(description="Whether its population and setting fit this data.")
    reason: str = Field(min_length=1)


class PaperNote(BaseModel):
    """All the review keeps of one paper you read."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str
    keep: bool = Field(description="Whether it bears on what this study asks or found.")
    reason: str = Field(min_length=1, description="Why it is kept or set aside, in a sentence.")
    criterion: str = Field(
        default="",
        description="The line of the criteria it is kept or set aside by: its id (include_1), or "
        "a new line in words, which is added. Left out: your reason stands alone, on this paper.",
    )
    read: Read | None = Field(
        default=None,
        description="What you decided on. Left out: the full text when you opened it, else the "
        "abstract, else the title. Say abstract when what you opened was not the paper itself.",
    )
    findings: list[PaperFinding] = Field(
        default=[],
        description="Each result that bears on an open question or on what the data showed (a "
        "result, never a method).",
    )
    bears_on: list[Bearing] = Field(
        default=[], description="What its results show for the candidate answers it speaks to."
    )
    stance: Stance = Field(
        default="",
        description="Whether it goes with what the data showed, against it, both (mixed) or "
        "neither (neutral).",
    )
    appraisal: PaperAppraisal | None = None
    no_finding: str = Field(
        default="", description="For a paper kept with nothing usable: what it lacks."
    )
    also: list[str] = Field(
        default=[], description="Other papers decided the same way for the same reason."
    )


def note_paper(record: StudyRecord, note: PaperNote, *, by: str) -> dict[str, Any]:
    """Write the records of one paper read, and of those decided with it (``also``)."""
    papers = studies.found(record)
    if note.paper_id not in papers:
        raise ValueError(f"no search of this review found {note.paper_id}")
    paper = papers[note.paper_id]
    read = note.read or (
        "full_text" if paper.id in studies.full_texts(record)
        else "abstract" if paper.abstract else "title"
    )  # fmt: skip
    line = studies.line_of(record, note.criterion, keep=note.keep, by=by, staged=True)
    protocol = studies.protocol(record)
    out: dict[str, Any] = {"paper_id": paper.id, "kept": note.keep, "read": read,
                           "criterion": line}  # fmt: skip
    if not protocol.staged:
        return out | _carded(record, paper, note, screening.criteria(protocol).get(line, ""), by)
    done = screening.batch(
        record,
        round_name=read,
        items=[screening.ScreeningInput(
            paper_id=paper.id, outcome="pass" if note.keep else "exclude", criterion=line,
            reason=note.reason, also=note.also)],
        by=by,
    )  # fmt: skip
    if done["refused"] and done["refused"][0]["paper_id"] == paper.id:
        raise ValueError(done["refused"][0]["why"])
    missed: list[dict[str, str]] = [
        {"what": r["paper_id"], "why": r["why"]} for r in done["refused"]
    ]
    why = studies.unread_texts(record).get(paper.id)
    if note.keep and read != "full_text" and why:
        screening.batch(record, round_name="full_text", by=by, items=[
            {"paper_id": paper.id, "outcome": "unavailable", "criterion": line, "reason": why},
        ])  # fmt: skip

    def attempt(what: str, work: Callable[[], Any]) -> Any:
        try:
            return work()
        except ValueError as error:
            missed.append({"what": what, "why": str(error)})
            return None

    if note.keep:
        depth = "full_text" if read == "full_text" else "abstract"
        text, _ = synthesis.source_text_and_version(record, paper, depth)
        bears = [
            b for b in note.bears_on
            if attempt(f"bears_on {b.candidate}",
                       lambda b=b: synthesis.checked_bearing(record, paper.id, text, b))
        ]  # fmt: skip
        made = []
        for f in note.findings:
            found = attempt(f"finding {f.claim!r}", lambda f=f: synthesis.extract(
                record, paper_id=paper.id, depth=depth, by=by, stance=note.stance,
                bears_on=[] if made else bears, **f.model_dump()))  # fmt: skip
            if found is not None:
                made.append(found)
        out["findings"] = [f.id for f in made]
        card = made[0].card if made else next(
            (c.id for c in cards.citable(record) if c.paper == paper.id), None)  # fmt: skip
        out["card"] = card
        if note.no_finding.strip():
            out["limit"] = attempt("no_finding", lambda: review_work.limit_extraction(
                record, paper_id=paper.id, reason=note.no_finding, by=by).id)  # fmt: skip
        if note.appraisal is not None and card is None:
            why = "it is of a kept result: give a finding the text holds"
            missed.append({"what": "appraisal", "why": why})
        elif note.appraisal is not None:
            out["appraisal"] = _appraised(record, card, note.appraisal, by)
    return {**out, **({"not_saved": missed} if missed else {})}


def _appraised(record: StudyRecord, card: str, given: PaperAppraisal, by: str) -> str:
    return studies.appraise(
        record, card=card, by=by, design=given.design, risk_of_bias=given.risk_of_bias,
        applies=given.applies, why=given.reason,
    ).id  # fmt: skip


def _carded(
    record: StudyRecord, paper: FoundPaper, note: PaperNote, criterion: str, by: str
) -> dict[str, Any]:
    """A review without screening rounds keeps a card per paper: its passage is the first
    finding's, checked against the full text read, else the abstract."""
    quote = note.findings[0].quote if note.findings else ""
    full = studies.full_texts(record).get(paper.id)
    deep = full is not None and bool(quote) and quoted(quote, full.text)
    made = studies.screen(record, cards.card(
        paper, included=note.keep, reason=note.reason, by=by, quote=quote, criterion=criterion,
        stance=note.stance, evidence_depth="full_text" if deep else "abstract",
        text=f"{paper.abstract}\n\n{full.text}" if full is not None else None,
    ))  # fmt: skip
    out: dict[str, Any] = {"kept": made.included, "card": made.id,
                           "quote_checked": made.quote_checked}  # fmt: skip
    if note.keep and note.appraisal is not None:
        out["appraisal"] = _appraised(record, made.id, note.appraisal, by)
    return out
