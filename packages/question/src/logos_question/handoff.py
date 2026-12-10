"""What the question stage hands the design stage, in a form a machine reads.

- **The question** (required): the one the researcher chose as main, with its kind, family,
  columns by role, unit, population, the criterion of "done", the ceiling and why it is not
  higher, its threats and rivals, and the measurement validity of its columns.
- **The hypotheses** (0..n): those of the main question; a describe or structure question hands
  none. Each says whether it was stated before or after its columns were looked at.
- **The denominator**: every question and hypothesis considered, the dropped ones too, so the
  design stage can correct for the comparisons the study made.
- **Requests back**: what the data stage was asked for (a variable, the source of the data).
- **Evidence**: the studies read (kept or set aside, each quote checked or not) and the gaps
  named on them, conflicts among them: what the field said before this study.
- **Ethics**: the five questions of the checklist with the researcher's answers, and what code
  warned of (small groups, a causal claim on an attribute).
- **Limitations**: every exit condition left unmet when the researcher moved on past a phase.

The outcome is ``handed`` (a question) or ``stopped``: "this data cannot answer the question you
care about, because ..., it needs ..." is a valid result, handed on as such.

Nothing is handed before a person chose the main question; the stage refuses instead.
"""

from __future__ import annotations

from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict

from logos_data.record import StudyRecord
from logos_question import ethics, framing, review
from logos_question.cards import current as current_cards
from logos_question.data_view import DataView
from logos_question.feasibility import confirm_on, feasibility, issues_for
from logos_question.objects import Decision, Gap, Question
from logos_question.phases import (
    RIVALS,
    THREATENED,
    carried,
    current_hypotheses,
    latest,
    purpose_fit,
    review_approved,
    stopped_of,
)
from logos_question.power import item as power_item
from logos_question.power import power
from logos_question.rules import chain_problems, set_problems

HANDOFF_VERSION = "1.0.0"
SCHEMA_ID = f"https://logos.local/schemas/question-handoff/{HANDOFF_VERSION}.json"
#: The stop at which a person sends a request back to the data stage.
REQUEST_BACK = "request_back"


class HandoffRefused(ValueError):
    """The stage has nothing it may hand on yet."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HandedQuestion(_Strict):
    id: str
    text: str
    source: str
    why_it_matters: str
    kind: str
    family: str
    unit: str
    population: str
    targets: dict[str, list[str]]
    done_when: str
    ceiling: str
    ceiling_reasons: list[str]
    threats: list[str]
    rivals: list[str]
    measurement_validity: dict[str, str]
    chosen_by: str
    feasibility: list[dict[str, Any]]
    #: The arrows of an effect question's causal graph, ``source`` None when unsourced.
    dag: list[dict[str, Any]]


class HandedHypothesis(_Strict):
    id: str
    form: str
    reasoning: list[str]
    statement: str
    refuted_if: str
    chain: dict[str, Any] | None
    prediction: str | None
    sesoi: dict[str, Any] | None
    zone: list[float | None]
    unit: str
    rival: bool
    rival_prediction: str
    confirm_on: Literal["the same rows", "unseen rows", "new data or a replication"]
    columns: dict[str, list[str]]
    look: Literal["before", "after"]
    looked: list[str]
    grounds: list[str]
    dag_reviewed_by: str | None
    limits: list[str]


class Considered(_Strict):
    """One question or hypothesis of the denominator."""

    id: str
    kind: Literal["question", "hypothesis"]
    text: str
    kept: bool
    #: the family of a question, the form of a hypothesis: what a stopped stage still shows
    family: str | None = None
    form: str | None = None


class RequestBack(_Strict):
    asked: str
    reason: str
    by: str


class HandedCard(_Strict):
    id: str
    title: str
    doi: str | None
    quote: str
    quote_checked: bool
    included: bool
    reason: str
    criterion: str


class HandedGap(_Strict):
    id: str
    kind: str
    text: str
    cards: list[str]


class Evidence(_Strict):
    protocol: dict[str, Any] | None
    prisma: dict[str, Any]
    cards: list[HandedCard]
    appraisals: list[dict[str, Any]]
    gaps: list[HandedGap]


class StopResult(_Strict):
    why: str
    needs: list[str]
    by: str


class Handoff(_Strict):
    """The handoff document, version ``HANDOFF_VERSION``."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        title="Question handoff",
        json_schema_extra={"$id": SCHEMA_ID},
    )

    schema_version: Literal["1.0.0"] = HANDOFF_VERSION
    data_version: str | None
    outcome: Literal["handed", "stopped"]
    question: HandedQuestion | None
    stopped: StopResult | None
    evidence: Evidence
    ethics: dict[str, Any]
    #: What the answer is for and what answer A and B lead to; None when never stated.
    purpose: dict[str, Any] | None
    hypotheses: list[HandedHypothesis]
    considered: list[Considered]
    requests_back: list[RequestBack]
    limitations: list[str]
    #: ``confirmatory`` when the data has the rows to test the hypotheses (``power``), else
    #: ``exploratory``: the hypotheses are proposed for a study with the rows ``power`` names.
    study: Literal["confirmatory", "exploratory"] = "confirmatory"
    power: dict[str, Any] | None = None


SCHEMA: dict[str, Any] = Handoff.model_json_schema()
Draft202012Validator.check_schema(SCHEMA)
_VALIDATOR = Draft202012Validator(SCHEMA)


def schema_errors(document: dict[str, Any]) -> list[str]:
    """The ways ``document`` breaks ``SCHEMA``; empty when it is valid."""
    return [e.message for e in _VALIDATOR.iter_errors(document)]


def _fields(model: type[BaseModel], item: Any, **given: Any) -> dict[str, Any]:
    def plain(value: Any) -> Any:
        return value.model_dump() if isinstance(value, BaseModel) else value

    return {
        name: given[name] if name in given else plain(getattr(item, name))
        for name in model.model_fields
    }


def _evidence(record: StudyRecord) -> Evidence:
    cards = current_cards(record)
    ids = {c.id for c in cards}
    rules = review.protocol(record)
    return Evidence(
        protocol=None
        if rules is None
        else rules.model_dump(include={"include", "exclude", "queries", "version", "reason"}),
        prisma=review.prisma(record),
        cards=[HandedCard(**_fields(HandedCard, c)) for c in cards],
        appraisals=[
            a.model_dump(exclude={"id", "based_on", "version"})
            for a in review.appraisals(record).values()
        ],
        gaps=[
            HandedGap(id=g.id, kind=g.kind, text=g.text, cards=[b for b in g.based_on if b in ids])
            for g in record.items(Gap)  # type: ignore[attr-defined]
        ],
    )


def handoff(
    record: StudyRecord, data_version: str | None = None, data: DataView | None = None
) -> dict[str, Any]:
    """The handoff document of ``record``: the chosen main question, or the researcher's stop.
    Refused until a person chose exactly one main question or stopped. With ``data``, the
    question carries its feasibility and each hypothesis where it may be confirmed (one stated
    after looking: only on unseen rows or new data)."""
    if data is not None and data_version is None:
        data_version = data.version
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    hypotheses = current_hypotheses(record)
    main = [q for q in questions if q.main and q.chosen_by]
    stop = stopped_of(record)
    if len(main) != 1 and stop is None:
        raise HandoffRefused(
            "a person chooses exactly one main question, or stops saying why, before the handoff"
        )
    chosen = main[0] if main else None
    mine = [h for h in hypotheses if chosen and h.question == chosen.id]
    if chosen is not None:
        weak = [f"{h.id}: {p}" for h in mine for p in chain_problems(h)]
        if problems := set_problems(chosen, hypotheses) + weak:
            raise HandoffRefused("; ".join(problems))
        if not purpose_fit(record):
            raise HandoffRefused(
                "the researcher must confirm that the current main question serves "
                "the current purpose"
            )
        if chosen.family in THREATENED and (
            not (chosen.threats or chosen.rivals) or not review_approved(record, RIVALS, chosen.id)
        ):
            raise HandoffRefused("the researcher must review the current main question's threats")
    considered = [
        Considered(id=q.id, kind="question", text=q.text, kept=q is chosen, family=q.family)
        for q in questions
    ] + [
        Considered(id=h.id, kind="hypothesis", text=h.statement, kept=h in mine, form=h.form)
        for h in hypotheses
    ]
    requests = [
        RequestBack(asked=d.choice, reason=d.reason, by=d.by)
        for d in record.items(Decision)
        if d.stop == REQUEST_BACK  # type: ignore[attr-defined]
    ]
    tested = None if chosen is None else power(chosen, mine, data)
    document = Handoff(
        study="exploratory" if tested is not None and not tested["powered"] else "confirmatory",
        power=tested,
        data_version=data_version,
        outcome="handed" if chosen else "stopped",
        question=None
        if chosen is None
        else HandedQuestion(
            **_fields(
                HandedQuestion,
                chosen,
                feasibility=feasibility(chosen, mine, data),
                dag=[]
                if (g := framing.sketch(record, chosen.id)) is None
                else [e.model_dump() for e in g.edges],
            )
        ),
        stopped=None
        if chosen or stop is None
        else StopResult(why=stop.why, needs=stop.needs, by=stop.by),
        evidence=_evidence(record),
        purpose=None
        if (p := framing.purpose(record)) is None
        else p.model_dump(include={"use", "users", "if_a", "if_b", "same_action", "by"}),
        ethics=ethics.checklist(record, [chosen] if chosen else questions, data),
        hypotheses=[
            HandedHypothesis(**_fields(HandedHypothesis, h, confirm_on=confirm_on(h, data)))
            for h in mine
        ],
        considered=considered,
        requests_back=requests,
        limitations=list(
            dict.fromkeys(
                carried(record)
                + (issues_for(chosen, mine, data) if chosen else [])
                + ([power_item(tested)["text"]] if tested and not tested["powered"] else [])
            )
        ),
    ).model_dump(mode="json")
    if errors := schema_errors(document):
        raise HandoffRefused(f"the handoff breaks its schema: {errors}")
    return document
